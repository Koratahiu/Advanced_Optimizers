"""
Triton kernels for the two symmetric matmuls of a Newton-Schulz iteration:

    A = X @ X.T
    B = beta * A + alpha * (A @ A)      (A symmetric, so A @ A = A @ A.T)

Both results are symmetric, so the kernels compute only the output tiles on and above the
diagonal and write each tile a second time, transposed, into the lower triangle. This roughly
halves the work of these two matmuls. Accumulation is in fp32, as in torch.matmul.

Kernels adapted from modded-nanogpt (MIT License, Copyright (c) 2024 Keller Jordan),
https://github.com/KellerJordan/modded-nanogpt, track_1_short/perf/kernels/polar_express.py,
kernels by @byronxu99. Changed here: tile sizes chosen by triton.autotune instead of fixed
H100 values, and registered as opaque torch.library.custom_op instead of triton_op: torch.compile
otherwise absorbs the traced @triton.autotune kernels and freezes the config it benchmarked
(pytorch#164124). Kept opaque, the ops run eagerly, so Triton's autotuner selects per key.
"""
import threading

import torch
import triton
import triton.language as tl


def _configs():
    configs = [
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 64}, num_stages=s, num_warps=w)
        for s in (2, 3, 4) for w in (4, 8)
    ]
    configs += [
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64}, num_stages=3, num_warps=8),
        # H100 values of modded-nanogpt; skipped by the autotuner where shared memory is too small
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 64}, num_stages=4, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 128}, num_stages=4, num_warps=8),
    ]
    return configs


@triton.jit
def _pid_to_block(pid, M, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(M, BLOCK_SIZE_N)

    batch_idx = pid // (num_pid_m * num_pid_n)
    pid = pid % (num_pid_m * num_pid_n)

    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)
    return batch_idx, pid_m * BLOCK_SIZE_M, pid_n * BLOCK_SIZE_N


@triton.autotune(configs=_configs(), key=['M', 'K'])
@triton.jit
def _xxt_kernel(
    A_ptr, C_ptr,
    M, K,
    a_stride_b, a_stride_r, a_stride_c,
    c_stride_b, c_stride_r, c_stride_c,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    batch_idx, m_idx, n_idx = _pid_to_block(pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, 8)

    # Tiles entirely above the diagonal are written as the mirror of a tile below it
    if m_idx + BLOCK_SIZE_M <= n_idx:
        return

    A_ptr += batch_idx * a_stride_b
    C_ptr += batch_idx * c_stride_b

    offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
    at_ptrs = A_ptr + (offs_n[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_remaining = K - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
        at = tl.load(at_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
        accumulator = tl.dot(a, tl.trans(at), accumulator)
        a_ptrs += BLOCK_SIZE_K * a_stride_c
        at_ptrs += BLOCK_SIZE_K * a_stride_c

    output = accumulator.to(C_ptr.dtype.element_ty)

    offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
    tl.store(c_ptrs, output, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < M))
    c_ptrs_t = C_ptr + (offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c)
    tl.store(c_ptrs_t, output.T, mask=(offs_cn[:, None] < M) & (offs_cm[None, :] < M))


@triton.autotune(configs=_configs(), key=['M'])
@triton.jit
def _ba_plus_caa_kernel(
    A_ptr, C_ptr,
    M,
    a_stride_b, a_stride_r, a_stride_c,
    c_stride_b, c_stride_r, c_stride_c,
    alpha, beta,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    batch_idx, m_idx, n_idx = _pid_to_block(pid, M, BLOCK_SIZE_M, BLOCK_SIZE_N, 8)

    if m_idx + BLOCK_SIZE_M <= n_idx:
        return

    A_ptr += batch_idx * a_stride_b
    C_ptr += batch_idx * c_stride_b

    offs_m = (m_idx + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_n = (n_idx + tl.arange(0, BLOCK_SIZE_N)) % M
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A_ptr + (offs_m[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)
    at_ptrs = A_ptr + (offs_n[:, None] * a_stride_r + offs_k[None, :] * a_stride_c)

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in tl.range(0, tl.cdiv(M, BLOCK_SIZE_K)):
        k_remaining = M - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
        at = tl.load(at_ptrs, mask=offs_k[None, :] < k_remaining, other=0.0)
        accumulator = tl.dot(a, tl.trans(at), accumulator)
        a_ptrs += BLOCK_SIZE_K * a_stride_c
        at_ptrs += BLOCK_SIZE_K * a_stride_c

    offs_am = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_an = n_idx + tl.arange(0, BLOCK_SIZE_N)
    a_add_ptrs = A_ptr + (offs_am[:, None] * a_stride_r + offs_an[None, :] * a_stride_c)
    a_add = tl.load(a_add_ptrs, mask=(offs_am[:, None] < M) & (offs_an[None, :] < M), other=0.0).to(tl.float32)

    accumulator *= alpha
    accumulator += a_add * beta
    output = accumulator.to(C_ptr.dtype.element_ty)

    offs_cm = m_idx + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = n_idx + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C_ptr + (offs_cm[:, None] * c_stride_r + offs_cn[None, :] * c_stride_c)
    tl.store(c_ptrs, output, mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < M))
    c_ptrs_t = C_ptr + (offs_cn[:, None] * c_stride_r + offs_cm[None, :] * c_stride_c)
    tl.store(c_ptrs_t, output.T, mask=(offs_cn[:, None] < M) & (offs_cm[None, :] < M))


def _grid(batch_size, M):
    return lambda meta: (batch_size * triton.cdiv(M, meta['BLOCK_SIZE_M']) * triton.cdiv(M, meta['BLOCK_SIZE_N']),)


@torch.library.custom_op("adv_optm::xxt", mutates_args=())
def xxt(X: torch.Tensor) -> torch.Tensor:
    """X @ X.mT for a 2D or 3D (batched) X."""
    X = X.contiguous()
    M, K = X.shape[-2:]
    batch_size = X.size(0) if X.ndim == 3 else 1
    out = torch.empty((*X.shape[:-2], M, M), device=X.device, dtype=X.dtype)
    _xxt_kernel[_grid(batch_size, M)](
        X, out, M, K,
        X.stride(0) if X.ndim == 3 else 0, X.stride(-2), X.stride(-1),
        out.stride(0) if out.ndim == 3 else 0, out.stride(-2), out.stride(-1),
    )
    return out


@torch.library.custom_op("adv_optm::ba_plus_caa", mutates_args=())
def ba_plus_caa(A: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    """beta * A + alpha * (A @ A) for a symmetric 2D or 3D (batched) A."""
    A = A.contiguous()
    M = A.size(-1)
    batch_size = A.size(0) if A.ndim == 3 else 1
    out = torch.empty_like(A)
    _ba_plus_caa_kernel[_grid(batch_size, M)](
        A, out, M,
        A.stride(0) if A.ndim == 3 else 0, A.stride(-2), A.stride(-1),
        out.stride(0) if out.ndim == 3 else 0, out.stride(-2), out.stride(-1),
        alpha, beta,
    )
    return out


@xxt.register_fake
def _(X: torch.Tensor) -> torch.Tensor:
    return X.new_empty((*X.shape[:-2], X.size(-2), X.size(-2)))


@ba_plus_caa.register_fake
def _(A: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    return torch.empty_like(A, memory_format=torch.contiguous_format)


# -----------------------------------------------------------------------------
# int8 variants for a low-precision Newton-Schulz iteration.
#
# Every int8 operand has one fp32 scale per tile of T x T elements. Each kernel computes one T x T output tile; per
# step of T along the reduction dimension it computes an int32 tl.dot and adds it, times the product of the two tile
# scales (one number), to an fp32 accumulator. A tile scale is constant along both dimensions, so the same int8
# values serve a matrix and its transpose. A = X @ X.T has a large diagonal, which would set the scale of the tile
# it lies in and crush the other entries of that tile, so A and B are split into their diagonal D and the rest O:
#     A @ A = O @ O + D O + O D + D^2,      B @ X = O_B @ X + D_B X
# Only O @ O and O_B @ X are int8 matmuls; the D terms are added in fp32 in the epilogues.
#
# The output of each matmul is the input of the next one: X -> A -> B -> X. So each epilogue quantizes its own
# output tile for the next matmul and the iteration needs no separate quantization kernels. Only the first X is
# quantized in torch.
#
# Both operands of every int8 tl.dot are loaded with the reduction dimension contiguous: Ada has no 8-bit
# ldmatrix.trans, and a second operand that is contiguous along N makes the 8-bit mma emulate the transpose. For
# the third matmul X is therefore also stored transposed.

@triton.jit
def _tile_accumulate(a_ptrs, b_ptrs, sa_ptr, sb_ptr, K, T: tl.constexpr):
    """sum over K of a[m, k] * b[n, k] * sa[k // T] * sb[k // T] for a T x T tile. a_ptrs and b_ptrs (T x T) point
    along a contiguous K, sa_ptr and sb_ptr to the scale of the first tile of their row of tiles."""
    acc = tl.zeros((T, T), dtype=tl.float32)
    for _ in range(K // T):
        p = tl.dot(tl.load(a_ptrs), tl.trans(tl.load(b_ptrs)), out_dtype=tl.int32)
        acc += p.to(tl.float32) * (tl.load(sa_ptr) * tl.load(sb_ptr))
        a_ptrs += T
        b_ptrs += T
        sa_ptr += 1
        sb_ptr += 1
    return acc


@triton.jit
def _store_quantized_tile(Q_ptr, S_ptr, QT_ptr, ST_ptr, x, offs_r, offs_c, tile_r, tile_c, rows, cols, T: tl.constexpr):
    """Quantizes the T x T tile x at (offs_r, offs_c) of a rows x cols matrix with one scale and stores it into Q
    (rows x cols, scales S: rows // T x cols // T) and transposed into QT (cols x rows, scales ST). For a symmetric
    matrix (QT = Q, ST = S) this writes the tile and its mirror."""
    scale = tl.maximum(tl.max(tl.abs(x)) / 127.0, 1e-30)
    q = tl.clamp(tl.floor(x * (1.0 / scale) + 0.5), -128.0, 127.0).to(tl.int8)
    tl.store(Q_ptr + offs_r[:, None] * cols + offs_c[None, :], q)
    tl.store(S_ptr + tile_r * (cols // T) + tile_c, scale)
    tl.store(QT_ptr + offs_c[:, None] * rows + offs_r[None, :], tl.trans(q))
    tl.store(ST_ptr + tile_c * (rows // T) + tile_r, scale)


@triton.jit
def _store_mirrored(C_ptr, output, offs_cm, offs_cn, M):
    tl.store(C_ptr + offs_cm[:, None] * M + offs_cn[None, :], output)
    tl.store(C_ptr + offs_cn[:, None] * M + offs_cm[None, :], tl.trans(output))


@triton.jit
def _xxt_q_kernel(QX_ptr, SX_ptr, A_ptr, D_ptr, QO_ptr, SO_ptr, M, K, T: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    """A = X @ X.T for X (M x K) as int8 QX with tile scales SX. Writes A in bf16, its diagonal D in fp32 and
    O = A - diag(D) as int8 QO with tile scales SO. Only the tiles on and below the diagonal are computed, then
    mirrored. M and K are multiples of T."""
    pid = tl.program_id(axis=0)
    _, m_idx, n_idx = _pid_to_block(pid, M, T, T, GROUP_SIZE_M)
    if m_idx + T <= n_idx:
        return
    offs_m = m_idx + tl.arange(0, T)
    offs_n = n_idx + tl.arange(0, T)
    offs_k = tl.arange(0, T)
    acc = _tile_accumulate(QX_ptr + offs_m[:, None] * K + offs_k[None, :], QX_ptr + offs_n[:, None] * K + offs_k[None, :],
                           SX_ptr + (m_idx // T) * (K // T), SX_ptr + (n_idx // T) * (K // T), K, T)
    _store_mirrored(A_ptr, acc.to(A_ptr.dtype.element_ty), offs_m, offs_n, M)
    on_diag = offs_m[:, None] == offs_n[None, :]
    tl.store(D_ptr + offs_m[:, None] + 0 * offs_n[None, :], acc, mask=on_diag)
    o_q = tl.where(on_diag, 0.0, acc)
    _store_quantized_tile(QO_ptr, SO_ptr, QO_ptr, SO_ptr, o_q, offs_m, offs_n, m_idx // T, n_idx // T, M, M, T)


@triton.jit
def _ba_plus_caa_q_kernel(QO_ptr, SO_ptr, A_ptr, D_ptr, DB_ptr, QB_ptr, SB_ptr, M, alpha, beta,
                          T: tl.constexpr, GROUP_SIZE_M: tl.constexpr):
    """B = beta * A + alpha * (O @ O + D O + O D + D^2) for a symmetric A (bf16) = diag(D) + O, O as int8 QO with
    tile scales SO. Writes the diagonal DB of B in fp32 and O_B = B - diag(DB) as int8 QB with tile scales SB.
    Only the tiles on and below the diagonal are computed, then mirrored."""
    pid = tl.program_id(axis=0)
    _, m_idx, n_idx = _pid_to_block(pid, M, T, T, GROUP_SIZE_M)
    if m_idx + T <= n_idx:
        return
    offs_m = m_idx + tl.arange(0, T)
    offs_n = n_idx + tl.arange(0, T)
    offs_k = tl.arange(0, T)
    oo = _tile_accumulate(QO_ptr + offs_m[:, None] * M + offs_k[None, :], QO_ptr + offs_n[:, None] * M + offs_k[None, :],
                          SO_ptr + (m_idx // T) * (M // T), SO_ptr + (n_idx // T) * (M // T), M, T)
    a_tile = tl.load(A_ptr + offs_m[:, None] * M + offs_n[None, :]).to(tl.float32)
    d_m = tl.load(D_ptr + offs_m)
    d_n = tl.load(D_ptr + offs_n)
    on_diag = offs_m[:, None] == offs_n[None, :]
    o_tile = tl.where(on_diag, 0.0, a_tile)
    aa = oo + (d_m[:, None] + d_n[None, :]) * o_tile + tl.where(on_diag, d_m[:, None] * d_n[None, :], 0.0)
    b_tile = beta * a_tile + alpha * aa
    tl.store(DB_ptr + offs_m[:, None] + 0 * offs_n[None, :], b_tile, mask=on_diag)
    o_q = tl.where(on_diag, 0.0, b_tile)
    _store_quantized_tile(QB_ptr, SB_ptr, QB_ptr, SB_ptr, o_q, offs_m, offs_n, m_idx // T, n_idx // T, M, M, T)


@triton.jit
def _bx_q_kernel(
    QB_ptr, SB_ptr, QXT_ptr, SXT_ptr, X_ptr, DB_ptr,
    XN_ptr, QXN_ptr, SXN_ptr, QXTN_ptr, SXTN_ptr,
    M, N, a,
    QUANTIZE_OUTPUT: tl.constexpr, T: tl.constexpr, GROUP_SIZE_M: tl.constexpr,
):
    """X_new = (a + D_B) X + O_B @ X for X (M x N, bf16), O_B (M x M) as int8 QB with tile scales SB, X as int8
    QXT = X.T (N x M) with tile scales SXT. Writes X_new in bf16 and, with QUANTIZE_OUTPUT, as int8 for the next
    iteration: QXN (M x N, tile scales SXN) and QXTN = X_new.T (N x M, tile scales SXTN = SXN.T)."""
    #grouped launch order: consecutive pids walk down GROUP_SIZE_M M-blocks before advancing
    #to the next N-block, so the concurrent wave covers a rectangle of blocks and each B panel
    #is read from DRAM once and reused by GROUP_SIZE_M CTAs out of L2. A naive row-major grid
    #re-reads all of B per M-row instead, which makes the mm DRAM-bound
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, T)
    num_pid_n = tl.cdiv(N, T)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * T + tl.arange(0, T)
    offs_n = pid_n * T + tl.arange(0, T)
    offs_k = tl.arange(0, T)
    acc = _tile_accumulate(QB_ptr + offs_m[:, None] * M + offs_k[None, :], QXT_ptr + offs_n[:, None] * M + offs_k[None, :],
                           SB_ptr + pid_m * (M // T), SXT_ptr + pid_n * (M // T), M, T)
    x_tile = tl.load(X_ptr + offs_m[:, None] * N + offs_n[None, :]).to(tl.float32)
    d_m = tl.load(DB_ptr + offs_m)
    out = acc + (a + d_m[:, None]) * x_tile
    tl.store(XN_ptr + offs_m[:, None] * N + offs_n[None, :], out.to(XN_ptr.dtype.element_ty))
    if QUANTIZE_OUTPUT:
        _store_quantized_tile(QXN_ptr, SXN_ptr, QXTN_ptr, SXTN_ptr, out, offs_m, offs_n, pid_m, pid_n, M, N, T)


# from OneTrainer, modules/util/triton_mm_8bit.py (same author)
#Since Triton 3.8, the prefetch pass (sm_8x only, i.e. Ampere and Ada) carries the 8-bit operands
#of the next loop iteration one byte per register. _mm_kernel then spills and is ~30% slower:
#https://github.com/triton-lang/triton/issues/12486. Skip the pass when compiling the int8 kernels below
def _skip_prefetch_pass(kernel_name: str):
    try:
        from triton._C.libtriton import passes
        from triton.backends.nvidia.compiler import CUDABackend
        add_prefetch = passes.ttgpuir.add_prefetch
        make_ttgir = CUDABackend.make_ttgir
    except (ImportError, AttributeError):
        return

    skip = threading.local()

    def add_prefetch_unless_skipped(pm):
        if not getattr(skip, "active", False):
            add_prefetch(pm)

    def make_ttgir_with_skip(mod, metadata, opt, capability):
        skip.active = mod.get_entry_func_name() == kernel_name
        try:
            return make_ttgir(mod, metadata, opt, capability)
        finally:
            skip.active = False

    passes.ttgpuir.add_prefetch = add_prefetch_unless_skipped
    CUDABackend.make_ttgir = staticmethod(make_ttgir_with_skip)

_KERNELS = {'_xxt_q_kernel': _xxt_q_kernel, '_ba_plus_caa_q_kernel': _ba_plus_caa_q_kernel, '_bx_q_kernel': _bx_q_kernel}
for _name in _KERNELS:
    _skip_prefetch_pass(_name)

# the tile is T x T, so only warps and stages are tuned
_CONFIGS = [triton.Config({'GROUP_SIZE_M': 8}, num_stages=s, num_warps=w) for w in (4, 8) for s in (2, 3, 4)]
_KEYS = {'_xxt_q_kernel': ['M', 'K', 'T'], '_ba_plus_caa_q_kernel': ['M', 'T'], '_bx_q_kernel': ['M', 'N', 'QUANTIZE_OUTPUT', 'T']}
_tuned = {name: triton.autotune(configs=_CONFIGS, key=_KEYS[name])(kernel) for name, kernel in _KERNELS.items()}


def int8_block_size(M: int) -> int:
    """Tile size T for an int8 Newton-Schulz on M rows: 128 once 128x128 tiles fill the SMs, else 64 (64x64 fastest
    for M = 768 on an RTX 4070 Ti SUPER, 128x128 for M = 3072)."""
    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    tiles_128 = triton.cdiv(M, 128)
    return 128 if tiles_128 * (tiles_128 + 1) // 2 >= 4 * sms else 64


# Opaque custom ops, as in OneTrainer: torch.compile otherwise absorbs the traced @triton.autotune kernels and
# freezes the config it benchmarked (pytorch#164124). Kept opaque, the ops run eagerly, so Triton's autotuner
# selects per key.
@torch.library.custom_op("adv_optm::xxt_q", mutates_args=())
def xxt_q(QX: torch.Tensor, SX: torch.Tensor, T: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A = X @ X.mT for X as contiguous int8 QX (M x K, multiples of T) with tile scales SX (M // T x K // T).
    Returns A (bf16), its diagonal D (fp32) and O = A - diag(D) as int8 with tile scales."""
    M, K = QX.shape
    A = torch.empty((M, M), device=QX.device, dtype=torch.bfloat16)
    D = torch.empty((M,), device=QX.device, dtype=torch.float32)
    QO = torch.empty((M, M), device=QX.device, dtype=torch.int8)
    SO = torch.empty((M // T, M // T), device=QX.device, dtype=torch.float32)
    _tuned['_xxt_q_kernel'][((M // T) ** 2,)](QX, SX, A, D, QO, SO, M, K, T=T)
    return A, D, QO, SO


@torch.library.custom_op("adv_optm::ba_plus_caa_q", mutates_args=())
def ba_plus_caa_q(QO: torch.Tensor, SO: torch.Tensor, A: torch.Tensor, D: torch.Tensor, alpha: float, beta: float,
                  T: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """B = beta * A + alpha * (A @ A) with A = diag(D) + O, O as int8 QO with tile scales SO. Returns the diagonal
    D_B of B (fp32) and O_B = B - diag(D_B) as int8 with tile scales."""
    M = A.size(-1)
    DB = torch.empty((M,), device=A.device, dtype=torch.float32)
    QB = torch.empty((M, M), device=A.device, dtype=torch.int8)
    SB = torch.empty((M // T, M // T), device=A.device, dtype=torch.float32)
    _tuned['_ba_plus_caa_q_kernel'][((M // T) ** 2,)](QO, SO, A, D, DB, QB, SB, M, alpha, beta, T=T)
    return DB, QB, SB


@torch.library.custom_op("adv_optm::bx_q", mutates_args=())
def bx_q(QB: torch.Tensor, SB: torch.Tensor, QXT: torch.Tensor, SXT: torch.Tensor, X: torch.Tensor, DB: torch.Tensor,
         a: float, T: int, quantize_output: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """X_new = a * X + B @ X with B = diag(DB) + O_B, O_B as int8 QB (tile scales SB), X (M x N, bf16) also as int8
    QXT = X.mT (N x M, tile scales SXT). Returns X_new (bf16) and, with quantize_output, X_new as int8 with tile
    scales for the next iteration, as (M x N) and transposed (N x M); otherwise these are empty."""
    M, N = X.shape
    XN = torch.empty_like(X)
    shape_q, shape_qt = ((M, N), (N, M)) if quantize_output else ((0, 0), (0, 0))
    QXN = torch.empty(shape_q, device=X.device, dtype=torch.int8)
    SXN = torch.empty((shape_q[0] // T, shape_q[1] // T), device=X.device, dtype=torch.float32)
    QXTN = torch.empty(shape_qt, device=X.device, dtype=torch.int8)
    SXTN = torch.empty((shape_qt[0] // T, shape_qt[1] // T), device=X.device, dtype=torch.float32)
    _tuned['_bx_q_kernel'][((M // T) * (N // T),)](
        QB, SB, QXT, SXT, X, DB, XN, QXN, SXN, QXTN, SXTN, M, N, a, QUANTIZE_OUTPUT=quantize_output, T=T)
    return XN, QXN, SXN, QXTN, SXTN


@xxt_q.register_fake
def _(QX: torch.Tensor, SX: torch.Tensor, T: int):
    M = QX.size(0)
    return (QX.new_empty((M, M), dtype=torch.bfloat16), QX.new_empty((M,), dtype=torch.float32),
            QX.new_empty((M, M), dtype=torch.int8), QX.new_empty((M // T, M // T), dtype=torch.float32))


@ba_plus_caa_q.register_fake
def _(QO: torch.Tensor, SO: torch.Tensor, A: torch.Tensor, D: torch.Tensor, alpha: float, beta: float, T: int):
    M = A.size(-1)
    return (A.new_empty((M,), dtype=torch.float32), A.new_empty((M, M), dtype=torch.int8),
            A.new_empty((M // T, M // T), dtype=torch.float32))


@bx_q.register_fake
def _(QB, SB, QXT, SXT, X, DB, a: float, T: int, quantize_output: bool):
    M, N = X.shape
    shape_q, shape_qt = ((M, N), (N, M)) if quantize_output else ((0, 0), (0, 0))
    return (torch.empty_like(X), X.new_empty(shape_q, dtype=torch.int8),
            X.new_empty((shape_q[0] // T, shape_q[1] // T), dtype=torch.float32),
            X.new_empty(shape_qt, dtype=torch.int8), X.new_empty((shape_qt[0] // T, shape_qt[1] // T), dtype=torch.float32))


# from OneTrainer, modules/util/quantization_util.py (same author)
def quantize_int8(x: torch.Tensor, scale: float | torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32, copy=True)
    return xf.mul_(1.0 / scale).round_().clamp_(-128.0, 127.0).to(torch.int8)


def quantize_int8_tilewise(x: torch.Tensor, T: int) -> tuple[torch.Tensor, torch.Tensor]:
    """int8 of a 2D x (sizes multiples of T) with one fp32 scale per T x T tile: (rows x cols), (rows // T x cols // T)."""
    rows, cols = x.shape
    xb = x.reshape(rows // T, T, cols // T, T)
    scale = (xb.abs().amax(dim=(1, 3), keepdim=True).float() / 127.0).clamp(min=1e-30)
    return quantize_int8(xb, scale).reshape(rows, cols), scale.reshape(rows // T, cols // T)
