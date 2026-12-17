"""Fused Triton kernel for the OFT skew-symmetric Sinkhorn normalization.

Fuses the entire ``_apply_oft_sinkhorn_single`` pipeline into ONE kernel launch:

  1. build the skew-symmetric G block  (batch, bs, bs)  from the packed upper-
     triangular ``update`` entries via the cached triu structural indices,
  2. optionally build the parameter block Q the same way (OrthoGrad),
  3. run the full Sinkhorn iteration loop *in registers* (one program per batch
     element):  row-norm -> clamp -> sqrt -> outer-product divide, and per
     iteration the optional ortho projection + magnitude restoration,
  4. gather the upper-triangular entries back into ``update`` in-place.

This replaces the per-iteration chain of torch ops
(vector_norm / clamp / sqrt / div / sum / addcmul / mul / index_put / gather),
which costs ~5 launches per iteration per tensor, with a single launch.

Everything is kept in fp32 registers (torch's reductions also accumulate in
fp32 for half dtypes, but the torch path rounds intermediates back to the
storage dtype each iteration; this kernel is strictly more precise there).

NOTE (degenerate regime, pre-existing in the torch path too): when
``block_size == 2`` (n_el == 1) with ``ortho_project=True``, the post-Sinkhorn
G is always parallel to Q, so the Frobenius projection annihilates it and the
magnitude-restoration step divides by ||G|| ~ 0. The output is then pure
amplified floating-point noise (~1e16 amplification, ill-conditioned even in
float64) and differs between any two implementations, including between runs
of the original torch path with different reduction orders. All well-conditioned
cases (block_size >= 3, or ortho_project=False) match the torch path exactly
within tolerance.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

__all__ = ["oft_sinkhorn_single", "oft_sinkhorn_supported"]

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


@triton.jit
def _oft_sinkhorn_kernel(
    upd_ptr,             # (batch, n_el) fp tensor, updated in-place
    rows_ptr, cols_ptr,  # triu structural indices, int64 (n_el,)
    p_ptr,               # (batch, n_el) parameter tensor (HAS_ORTHO only)
    partial_ptr,         # (batch,) fp32 scratch: per-batch sum-of-squares of update
    n_el, block_size, iters,
    BLOCK_R: tl.constexpr,   # next_pow2(block_size)
    BLOCK_N: tl.constexpr,   # next_pow2(n_el)
    HAS_ORTHO: tl.constexpr,
):
    b = tl.program_id(0)

    k_off = tl.arange(0, BLOCK_N)
    mask_k = k_off < n_el
    i_k = tl.load(rows_ptr + k_off, mask=mask_k, other=0).to(tl.int32)
    j_k = tl.load(cols_ptr + k_off, mask=mask_k, other=0).to(tl.int32)

    upd_row = upd_ptr + b.to(tl.int64) * n_el
    v = tl.load(upd_row + k_off, mask=mask_k, other=0.0).to(tl.float32)

    # --- build the (bs, bs) block from packed entries: G[i_k, j_k] = v ---
    i_off = tl.arange(0, BLOCK_R)
    row_ok = i_off < block_size
    mask_rc = tl.reshape(row_ok, (BLOCK_R, 1)) & tl.reshape(row_ok, (1, BLOCK_R))  # (R, R)
    # selection mask (R, R, N): true at the (i, j) slot of each packed entry
    i3 = tl.reshape(i_off, (BLOCK_R, 1, 1))
    j3 = tl.reshape(i_off, (1, BLOCK_R, 1))
    k3 = tl.reshape(i_k, (1, 1, BLOCK_N))
    j3k = tl.reshape(j_k, (1, 1, BLOCK_N))
    sel = (i3 == k3) & (j3 == j3k)

    v3 = tl.reshape(v, (1, 1, BLOCK_N))
    G = tl.sum(tl.where(sel, v3, 0.0), axis=2)   # (R, R)
    G = tl.where(mask_rc, G, 0.0)
    G = G - tl.trans(G)  # skew-symmetric

    q_sq = 0.0
    if HAS_ORTHO:
        pv = tl.load(p_ptr + b.to(tl.int64) * n_el + k_off, mask=mask_k, other=0.0).to(tl.float32)
        Q = tl.sum(tl.where(sel, tl.reshape(pv, (1, 1, BLOCK_N)), 0.0), axis=2)
        Q = tl.where(mask_rc, Q, 0.0)
        Q = Q - tl.trans(Q)
        q_sq = tl.sum(Q * Q) + 1e-30

    target_norm = tl.sqrt(block_size.to(tl.float32))

    # --- Sinkhorn iterations, entirely in registers ---
    for _ in range(iters):
        # row L2 norms (dim=2), clamp_min(1e-12), sqrt -> S; G /= S * S^T
        ss = tl.sum(G * G, axis=1, keep_dims=True)          # (R, 1)
        norms = tl.maximum(tl.sqrt(ss), 1e-12)
        S = tl.sqrt(norms)                                   # (R, 1)
        G = G / (S * tl.trans(S))

        if HAS_ORTHO:
            # batch-wise Frobenius projection against Q, then restore magnitude
            proj = tl.sum(Q * G) / q_sq
            G = G - proj * Q
            g_orth = tl.maximum(tl.sqrt(tl.sum(G * G)), 1e-12)
            G = G * (target_norm / g_orth)

    # --- gather upper-triangular entries back into update (in-place) ---
    # out[k] = G[i_k, j_k]: select via the (R, R, N) mask, then reduce over R.
    G3 = tl.reshape(G, (BLOCK_R, BLOCK_R, 1))
    out = tl.sum(tl.sum(tl.where(sel, G3, 0.0), axis=0), axis=0)   # (N,)
    tl.store(upd_row + k_off, out.to(upd_ptr.dtype.element_ty), mask=mask_k)

    # sum-of-squares partial for the global normalization pass:
    # sum(update^2) = sum(G^2) / 2  (G is skew-symmetric: lower tri mirrors upper)
    tl.store(partial_ptr + b, tl.sum(G * G) * 0.5)


@triton.jit
def _global_scale_kernel(
    upd_ptr,        # (numel,) fp tensor, scaled in-place
    partial_ptr,    # (batch,) fp32 per-batch sum-of-squares partials
    numel, batch, target_norm,
    BLOCK_B: tl.constexpr,   # next_pow2(batch)
    BLOCK_E: tl.constexpr,   # element chunk size
):
    """Single-program kernel: global L2 normalization of ``update`` in-place.

    norm = max(sqrt(sum(partials)), 1e-12);  update *= target_norm / norm.
    Deterministic (fixed reduction order, no atomics). Replaces the torch
    chain vector_norm -> clamp_min_ -> div -> mul_ (4 launches) with one.
    """
    b_off = tl.arange(0, BLOCK_B)
    S = tl.sum(tl.load(partial_ptr + b_off, mask=b_off < batch, other=0.0))
    norm = tl.maximum(tl.sqrt(S), 1e-12)
    scale = target_norm / norm

    for start in range(0, numel, BLOCK_E):
        off = start + tl.arange(0, BLOCK_E)
        m = off < numel
        x = tl.load(upd_ptr + off, mask=m, other=0.0)
        tl.store(upd_ptr + off, x * scale, mask=m)


def oft_sinkhorn_supported(update: torch.Tensor, p: torch.Tensor | None,
                           ortho_project: bool, block_size: int, n_el: int) -> bool:
    """Whether the fused kernel can handle this (update, param) pair."""
    if not (update.is_cuda and update.is_contiguous() and update.dtype in _SUPPORTED_DTYPES):
        return False
    if update.ndim != 2 or update.shape[-1] != n_el:
        return False
    if n_el != block_size * (block_size - 1) // 2:
        return False
    if ortho_project and p is not None:
        if not (p.is_cuda and p.is_contiguous() and p.dtype == update.dtype
                and p.shape == update.shape):
            return False
    return True


def oft_sinkhorn_single(
    update: torch.Tensor,
    block_size: int,
    iters: int = 5,
    rows: torch.Tensor | None = None,
    cols: torch.Tensor | None = None,
    p: torch.Tensor | None = None,
    ortho_project: bool = False,
) -> torch.Tensor:
    """
    Runs the fused OFT Sinkhorn loop on ``update`` in-place, including the
    global L2 normalization (two kernel launches total).

    Caller must have verified ``oft_sinkhorn_supported`` and supplied the cached
    triu structural index tensors ``rows`` / ``cols`` (length C(block_size, 2)).
    """
    n_el = update.shape[-1]
    batch_size = update.shape[0]
    has_ortho = ortho_project and p is not None

    BLOCK_R = triton.next_power_of_2(block_size)
    BLOCK_N = triton.next_power_of_2(n_el)
    tile = BLOCK_R * BLOCK_R * BLOCK_N
    num_warps = 1 if tile <= 128 else (2 if tile <= 512 else 4)

    partials = torch.empty(batch_size, device=update.device, dtype=torch.float32)
    _oft_sinkhorn_kernel[(batch_size,)](
        update, rows, cols,
        p if has_ortho else update,
        partials,
        n_el, block_size, iters,
        BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N, HAS_ORTHO=has_ortho,
        num_warps=num_warps,
    )

    # Global normalization: norm = max(||update||_2, 1e-12), update *= sqrt(numel)/norm
    numel = update.numel()
    BLOCK_B = triton.next_power_of_2(batch_size)
    BLOCK_E = min(1024, triton.next_power_of_2(numel))
    _global_scale_kernel[(1,)](
        update, partials,
        numel, batch_size, math.sqrt(numel),
        BLOCK_B=BLOCK_B, BLOCK_E=BLOCK_E,
        num_warps=4,
    )
    return update