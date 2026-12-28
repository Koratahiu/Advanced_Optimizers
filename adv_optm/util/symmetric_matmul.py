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
