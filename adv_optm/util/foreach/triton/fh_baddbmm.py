"""Fused Triton batched matrix-multiply-accumulate (baddbmm) -- the torch.addmm/baddbmm
analogue of fh_bmm, built for the foreach Newton-Schulz orthogonalization paths.

Drop-in replacement for the ``[torch.baddbmm(inp, A, B, beta=beta, alpha=alpha)
for ...]`` pattern used in foreach optimizer paths (there is no ``torch._foreach_baddbmm``
in torch, so this provides the same fused list semantics).

Semantics mirror ``torch.baddbmm`` / ``torch.addmm``::

    out = beta * input + alpha * (batch1 @ batch2)

with:
  * ``input`` per pair may be a (B, M, N) tensor, broadcastable (M, N) / (N,) / scalar
    views (consumed via strides, never materialized), or None -- meaning "no input
    term", in which case beta is forced to 0 (mirrors torch's "input is ignored when
    beta == 0", so garbage/NaN in an unused input buffer can never leak into the result)
  * ``beta`` / ``alpha`` may be a single float or a per-pair list/tuple
  * ``(batch, M, K) @ (batch, K, N) -> (batch, M, N)``, arbitrary input strides (so
    ``G.mT`` views work without a copy), fp16 / bf16 / fp32 with fp32 accumulation
      - fp32 uses IEEE dot precision to match torch's non-TF32 fp32 matmul
      - the epilogue (beta * input + alpha * acc) is computed in fp32 and rounded to
        the output dtype once, matching the cuBLAS baddbmm epilogue

Why this exists: the quintic Newton-Schulz iteration of Muon_adv/AdaMuon_adv is three
fused matmuls per step (``A = X @ X^T``, ``B = b*A + c*(A@A)``, ``X' = a*X + B@X``),
i.e. 15 ``addmm``/``baddbmm`` launches per parameter per step. The grouped persistent
machinery (one launch per (dtype, device) bucket) fuses the whole list into 3 launches
per step regardless of how many parameters there are.

Fallbacks (no error, torch is used instead):
  * CPU tensors, fp64 (tl.dot has no f64 support), complex / int / bool dtypes
  * non-3-D batch inputs, mismatched shapes, empty dims (batch / M / K / N == 0)
  * N == 1: no dedicated GEMV path here (Newton-Schulz never hits it); falls back to
    torch.baddbmm / torch.bmm
  * input dtype != batch1 dtype: torch's own promotion rules are preserved there

Tolerances:
  Results match ``torch.baddbmm`` to ~1e-6 relative for fp32 and ~1e-3 (fp16) / ~1e-2
  (bf16) because accumulation order differs; never compare fused matmul kernels bitwise.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import triton
import triton.language as tl

from .fh_bmm import _pair_ok
from .fh_grouped import _get_meta_table, num_sms
from .fh_norm import _get_x_table

__all__ = ["triton_baddbmm", "triton_foreach_baddbmm"]

# tl.dot supports fp32 but not fp64 -> fp64 falls back to torch.baddbmm.
_BMM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BMM_TL_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}

# Per-group (beta, alpha) table cache. Newton-Schulz reuses the same coefficient
# pairs across all steps, so steady-state optimizer loops hit the cache and skip
# the H2D copy entirely.
_AB_TABLE_CACHE_MAX = 64
_ab_table_cache: OrderedDict = OrderedDict()


# kernels

@triton.jit
def _baddbmm_gemm_kernel(
    a_ptr, b_ptr, c_in_ptr, c_ptr,
    M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    stride_ib, stride_im, stride_in,
    beta, alpha,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Tiled GEMM with a fused input epilogue:
    C[b, M, N] = beta * C_in[b, M, N] + alpha * (A[b, M, K] @ B[b, K, N]).
    One program per (batch, MxN tile). beta/alpha are runtime scalars; the input is
    NOT loaded when beta == 0 (torch/cuBLAS ignores it there)."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    tiles = num_pid_m * num_pid_n
    bi = pid // tiles
    tile = pid - bi * tiles
    pid_m = tile // num_pid_n
    pid_n = tile - pid_m * num_pid_n

    # rank-2 offset grids via tl.reshape (numpy-style [:, None] subscripting is
    # unreliable in Triton 3.9 -- see AGENTS.md).
    m2 = tl.reshape(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), (BLOCK_M, 1))
    n2 = tl.reshape(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), (1, BLOCK_N))
    kb = tl.reshape(tl.arange(0, BLOCK_K), (BLOCK_K, 1))
    ka = tl.reshape(tl.arange(0, BLOCK_K), (1, BLOCK_K))
    mask_m = m2 < M
    mask_n = n2 < N

    a_ptrs = a_ptr + bi.to(tl.int64) * stride_ab + m2 * stride_am + ka * stride_ak
    b_ptrs = b_ptr + bi.to(tl.int64) * stride_bb + kb * stride_bk + n2 * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=mask_m & (ka < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(kb < k_rem) & mask_n, other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    # Fused epilogue. Cast the input to fp32 before the math: Triton would otherwise
    # keep bf16/fp16 elementwise math in bf16/fp16 (see AGENTS.md).
    mask_mn = mask_m & mask_n
    if beta != 0.0:
        c_in_ptrs = (c_in_ptr
                     + bi.to(tl.int64) * stride_ib
                     + m2 * stride_im
                     + n2 * stride_in)
        c_in = tl.load(c_in_ptrs, mask=mask_mn, other=0.0).to(tl.float32)
        val = beta * c_in + alpha * acc
    else:
        val = alpha * acc

    c = val.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + bi.to(tl.int64) * stride_cb + m2 * stride_cm + n2 * stride_cn
    tl.store(c_ptrs, c, mask=mask_mn)


@triton.jit
def _baddbmm_grouped_gemm_kernel(
    a_table, b_table, c_in_table, c_table, meta, ab_table,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Grouped persistent GEMM with fused input epilogue over a list of pairs with
    *different* shapes.

    One fixed grid of NUM_SM CTAs; each CTA walks the group list on device (tutorial
    grouped-GEMM pattern). Per-group meta row (int32, 16 values):
      B, M, N, K, stride_ab, stride_am, stride_ak,
      stride_bb, stride_bk, stride_bn, stride_cb, stride_cm, stride_cn,
      stride_ib, stride_im, stride_in.
    Per-group ab_table row (fp32, 2 values): beta, alpha.
    Tile sizes are constexpr (sized from the max dims across groups); per-group masks
    handle ragged edges, so groups may differ in shape and strides freely."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 16
        B = tl.load(mb + 0)
        M = tl.load(mb + 1)
        N = tl.load(mb + 2)
        K = tl.load(mb + 3)
        stride_ab = tl.load(mb + 4)
        stride_am = tl.load(mb + 5)
        stride_ak = tl.load(mb + 6)
        stride_bb = tl.load(mb + 7)
        stride_bk = tl.load(mb + 8)
        stride_bn = tl.load(mb + 9)
        stride_cb = tl.load(mb + 10)
        stride_cm = tl.load(mb + 11)
        stride_cn = tl.load(mb + 12)
        stride_ib = tl.load(mb + 13)
        stride_im = tl.load(mb + 14)
        stride_in = tl.load(mb + 15)
        beta = tl.load(ab_table + g * 2)
        alpha = tl.load(ab_table + g * 2 + 1)

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_tiles = B * num_pid_m * num_pid_n

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            a_ptr = tl.load(a_table + g).to(tl.pointer_type(DTYPE))
            b_ptr = tl.load(b_table + g).to(tl.pointer_type(DTYPE))
            c_in_ptr = tl.load(c_in_table + g).to(tl.pointer_type(DTYPE))
            c_ptr = tl.load(c_table + g).to(tl.pointer_type(DTYPE))

            tile = tile_idx - last_end
            bi = tile // (num_pid_m * num_pid_n)
            tile2 = tile - bi * (num_pid_m * num_pid_n)
            pid_m = tile2 // num_pid_n
            pid_n = tile2 - pid_m * num_pid_n

            m2 = tl.reshape(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), (BLOCK_M, 1))
            n2 = tl.reshape(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), (1, BLOCK_N))
            kb = tl.reshape(tl.arange(0, BLOCK_K), (BLOCK_K, 1))
            ka = tl.reshape(tl.arange(0, BLOCK_K), (1, BLOCK_K))
            mask_m = m2 < M
            mask_n = n2 < N

            a_ptrs = a_ptr + bi.to(tl.int64) * stride_ab + m2 * stride_am + ka * stride_ak
            b_ptrs = b_ptr + bi.to(tl.int64) * stride_bb + kb * stride_bk + n2 * stride_bn

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                k_rem = K - k * BLOCK_K
                a = tl.load(a_ptrs, mask=mask_m & (ka < k_rem), other=0.0)
                b = tl.load(b_ptrs, mask=(kb < k_rem) & mask_n, other=0.0)
                acc = tl.dot(a, b, acc, input_precision="ieee")
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk

            mask_mn = mask_m & mask_n
            if beta != 0.0:
                c_in_ptrs = (c_in_ptr
                             + bi.to(tl.int64) * stride_ib
                             + m2 * stride_im
                             + n2 * stride_in)
                c_in = tl.load(c_in_ptrs, mask=mask_mn, other=0.0).to(tl.float32)
                val = beta * c_in + alpha * acc
            else:
                val = alpha * acc

            c = val.to(c_ptr.dtype.element_ty)
            c_ptrs = c_ptr + bi.to(tl.int64) * stride_cb + m2 * stride_cm + n2 * stride_cn
            tl.store(c_ptrs, c, mask=mask_mn)

            tile_idx += NUM_SM
        last_end += num_tiles


# helpers

def _input_shape_ok(input: torch.Tensor, B: int, M: int, N: int) -> bool:
    """True when `input` is broadcast-compatible with a (B, M, N) baddbmm input."""
    if input.dim() == 3:
        return input.shape[0] == B and input.shape[1] == M and input.shape[2] == N
    if input.dim() == 2:
        return input.shape[0] == M and input.shape[1] == N
    if input.dim() == 1:
        return input.shape[0] == N
    return input.dim() == 0  # scalar


def _input_strides(input: torch.Tensor, B: int, M: int, N: int) -> tuple[int, int, int]:
    """Broadcast strides for a torch.baddbmm-compatible input (0 = broadcast dim)."""
    if input.dim() == 3:
        return input.stride(0), input.stride(1), input.stride(2)
    if input.dim() == 2:
        return 0, input.stride(0), input.stride(1)
    if input.dim() == 1:
        return 0, 0, input.stride(0)
    return 0, 0, 0


def _baddbmm_pair_ok(input, a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when the triple can be handled by the Triton kernels."""
    if not _pair_ok(a, b) or b.shape[2] == 1:  # no GEMV path here (NS never hits N==1)
        return False
    if input is None:
        return True
    return (
        input.is_cuda and input.device == a.device
        and not input.is_complex() and input.dtype == a.dtype
        and _input_shape_ok(input, a.shape[0], a.shape[1], b.shape[2])
    )


def _gemm_blocks(M: int, N: int, K: int) -> tuple[int, int, int]:
    # tl.dot requires >= 16 per dim; keep tiles small (these matrices are tiny).
    bm = min(32, max(16, triton.next_power_of_2(M)))
    bn = min(32, max(16, triton.next_power_of_2(N)))
    bk = min(32, max(16, triton.next_power_of_2(K)))
    return bm, bn, bk


def _torch_fallback(input, a: torch.Tensor, b: torch.Tensor, beta: float, alpha: float):
    """torch path for pairs the kernels cannot handle (surfaces torch's own errors)."""
    if input is None:
        out = torch.bmm(a, b)
        return out.mul_(alpha) if alpha != 1.0 else out
    return torch.baddbmm(input, a, b, beta=beta, alpha=alpha)


def _launch(input, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor,
            beta: float, alpha: float) -> None:
    B, M, K = a.shape
    N = b.shape[2]
    if input is not None:
        sb, sm, sn = _input_strides(input, B, M, N)
        c_in = input
    else:
        sb = sm = sn = 0
        c_in = c  # placeholder pointer; never loaded (beta forced to 0)
    bm, bn, bk = _gemm_blocks(M, N, K)
    _baddbmm_gemm_kernel[(B * triton.cdiv(M, bm) * triton.cdiv(N, bn),)](
        a, b, c_in, c, M, N, K,
        a.stride(0), a.stride(1), a.stride(2),
        b.stride(0), b.stride(1), b.stride(2),
        c.stride(0), c.stride(1), c.stride(2),
        sb, sm, sn,
        beta, alpha,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
    )


def _get_ab_table(pairs: list[tuple[float, float]], device) -> torch.Tensor:
    """Device-side fp32 (beta, alpha) table, content-cached (Newton-Schulz reuses
    the same coefficient pairs across steps)."""
    key = (device, tuple(pairs))
    table = _ab_table_cache.get(key)
    if table is None:
        table = torch.tensor([list(p) for p in pairs], device=device, dtype=torch.float32)
        _ab_table_cache[key] = table
        if len(_ab_table_cache) > _AB_TABLE_CACHE_MAX:
            _ab_table_cache.popitem(last=False)
    return table


def _grouped_baddbmm(
    inputs: list,
    a_tensors: list[torch.Tensor],
    b_tensors: list[torch.Tensor],
    betas: list[float],
    alphas: list[float],
) -> list[torch.Tensor]:
    """One grouped persistent launch over pairs that may have *different*
    shapes/strides (same dtype/device). Returns one output per pair."""
    device = a_tensors[0].device
    dtype = a_tensors[0].dtype
    n = len(a_tensors)
    outs: list[torch.Tensor] = [None] * n

    meta_rows: list[list[int]] = []
    in_ptrs: list[int] = []
    ab_pairs: list[tuple[float, float]] = []
    for inp, a, b, beta, alpha in zip(inputs, a_tensors, b_tensors, betas, alphas):
        B, M, K = a.shape
        N = b.shape[2]
        c = torch.empty((B, M, N), device=device, dtype=dtype)
        # meta row = B, M, N, K, a/b/c/i strides (16)
        if inp is not None:
            sb, sm, sn = _input_strides(inp, B, M, N)
            in_ptrs.append(inp.data_ptr())
        else:
            sb = sm = sn = 0
            in_ptrs.append(c.data_ptr())  # placeholder; never loaded (beta == 0)
        meta_rows.append([
            B, M, N, K,
            a.stride(0), a.stride(1), a.stride(2),
            b.stride(0), b.stride(1), b.stride(2),
            c.stride(0), c.stride(1), c.stride(2),
            sb, sm, sn,
        ])
        ab_pairs.append((beta, alpha))
        outs[len(meta_rows) - 1] = c

    meta = _get_meta_table(meta_rows, device)
    ab_table = _get_ab_table(ab_pairs, device)
    a_table = _get_x_table([a.data_ptr() for a in a_tensors], device, dtype)
    b_table = _get_x_table([b.data_ptr() for b in b_tensors], device, dtype)
    c_in_table = _get_x_table(in_ptrs, device, dtype)
    c_table = _get_x_table([c.data_ptr() for c in outs], device, dtype)

    Ms = [a.shape[1] for a in a_tensors]
    Ns = [b.shape[2] for b in b_tensors]
    Ks = [a.shape[2] for a in a_tensors]
    bm = min(32, max(16, triton.next_power_of_2(max(Ms))))
    bn = min(32, max(16, triton.next_power_of_2(max(Ns))))
    bk = min(32, max(16, triton.next_power_of_2(max(Ks))))

    _baddbmm_grouped_gemm_kernel[(num_sms(device),)](
        a_table, b_table, c_in_table, c_table, meta, ab_table, n,
        NUM_SM=num_sms(device), DTYPE=_BMM_TL_DTYPES[dtype],
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
    )
    return outs


# public API

def triton_baddbmm(
    input,
    batch1: torch.Tensor,
    batch2: torch.Tensor,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    ``torch.baddbmm(input, batch1, batch2, beta=beta, alpha=alpha)`` with a fused
    Triton kernel.

    ``input`` may be None (no input term; beta is then forced to 0). Falls back to
    ``torch.baddbmm`` for CPU / fp64 / complex inputs, non-3-D tensors, incompatible
    or empty shapes, N == 1, and input dtypes differing from batch1's (torch's own
    promotion rules are preserved there). Strided inputs (e.g. ``G.mT``) are consumed
    as-is.
    """
    if input is None:
        beta = 0.0
    if not _baddbmm_pair_ok(input, batch1, batch2):
        return _torch_fallback(input, batch1, batch2, beta, alpha)

    B, M, K = batch1.shape
    N = batch2.shape[2]
    c = torch.empty((B, M, N), device=batch1.device, dtype=batch1.dtype)
    _launch(input, batch1, batch2, c, beta, alpha)
    return c


def triton_foreach_baddbmm(
    input_list: list,
    a_list: list[torch.Tensor],
    b_list: list[torch.Tensor],
    beta=1.0,
    alpha=1.0,
) -> list[torch.Tensor]:
    """
    ``torch._foreach_baddbmm``-style list API (which does not exist in torch).

    ``beta`` / ``alpha`` may be a single float or a per-pair list/tuple; pairs with
    ``input=None`` get beta forced to 0. All valid pairs fuse into one grouped
    persistent launch per (dtype, device) bucket regardless of whether their
    shapes/strides match (heterogeneous-shape support; see ``fh_grouped``).
    Single-element lists (and single-member buckets) route to ``triton_baddbmm``;
    pairs Triton cannot handle fall back to ``torch.baddbmm`` / ``torch.bmm``.
    """
    if not a_list:
        return []
    n = len(a_list)
    if len(input_list) != n or len(b_list) != n:
        raise RuntimeError(
            f"triton_foreach_baddbmm: list lengths differ "
            f"({len(input_list)} vs {n} vs {len(b_list)})"
        )
    betas = list(beta) if isinstance(beta, (list, tuple)) else [beta] * n
    alphas = list(alpha) if isinstance(alpha, (list, tuple)) else [alpha] * n
    if len(betas) != n or len(alphas) != n:
        raise RuntimeError(
            f"triton_foreach_baddbmm: beta/alpha length mismatch "
            f"({n} pairs vs {len(betas)}/{len(alphas)} scalars)"
        )
    # No-input pairs: force beta = 0 (matches torch's "input ignored when beta == 0").
    betas = [0.0 if inp is None else betas[i] for i, inp in enumerate(input_list)]

    if n == 1:
        # single tensor: original single-pair fn (routes to torch itself if needed)
        return [triton_baddbmm(input_list[0], a_list[0], b_list[0], betas[0], alphas[0])]

    results: list = [None] * n

    buckets: dict = {}
    for i, (inp, a, b) in enumerate(zip(input_list, a_list, b_list)):
        if not _baddbmm_pair_ok(inp, a, b):
            results[i] = _torch_fallback(inp, a, b, betas[i], alphas[i])
            continue
        buckets.setdefault((a.dtype, a.device), []).append(i)

    for members in buckets.values():
        if len(members) == 1:
            i = members[0]
            results[i] = triton_baddbmm(input_list[i], a_list[i], b_list[i],
                                        betas[i], alphas[i])
            continue
        outs = _grouped_baddbmm(
            [input_list[i] for i in members],
            [a_list[i] for i in members],
            [b_list[i] for i in members],
            [betas[i] for i in members],
            [alphas[i] for i in members],
        )
        for j, i in enumerate(members):
            results[i] = outs[j]
    return results