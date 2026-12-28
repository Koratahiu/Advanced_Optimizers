"""Grouped Newton-Schulz (quintic + CANS) for foreach Muon/AdaMuon via triton_foreach_baddbmm: 3 grouped launches/step vs 15 per-param launches. 2-D inputs only; heterogeneous shapes/dtypes fine. The bf16 conversion happens on the fly in a fused prep kernel (cast, Frobenius norm, divide, store bf16) -- no full-size bf16 copy of the input list via _foreach_cast_to; the last step writes directly in the input dtype (fp32 epilogue, no bf16 round-trip)."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .triton import triton_foreach_baddbmm

__all__ = ["foreach_newton_schulz"]


@triton.jit
def _ns_prep_kernel(
    x_table, out_table, meta, min_vals,
    G,
    IN_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per-tensor: norm over bf16-rounded values (fp32 accumulation), then
    divide in fp32 and store bf16 -- the reference's `G.to(bf16)` +
    `div_(norm.clamp_min(eps))` in one launch, no intermediate copy."""
    pid = tl.program_id(0)
    mb = meta + pid * 4
    nrows = tl.load(mb + 0)
    ncols = tl.load(mb + 1)
    s0 = tl.load(mb + 2)
    s1 = tl.load(mb + 3)
    numel = nrows * ncols
    x_ptr = tl.load(x_table + pid).to(tl.pointer_type(IN_DTYPE))
    out_ptr = tl.load(out_table + pid).to(tl.pointer_type(tl.bfloat16))

    # Pass 1: sum of squares over bf16-rounded values, fp32 accumulation.
    ssq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, numel, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        r = offs // ncols
        c = offs - r * ncols
        x = tl.load(x_ptr + r.to(tl.int64) * s0 + c.to(tl.int64) * s1, mask=mask, other=0.0)
        xf = x.to(tl.bfloat16).to(tl.float32)
        ssq += tl.where(mask, xf * xf, 0.0)
    # torch.norm returns the norm rounded to bf16 (and clamp_min_ applies in
    # bf16); round the norm before dividing so X matches the reference's
    # bf16 div_ to within the accumulation order of the ssq sum.
    norm = tl.sqrt(tl.sum(ssq, axis=0)).to(tl.bfloat16)
    norm = tl.maximum(norm, tl.load(min_vals + pid).to(tl.bfloat16)).to(tl.float32)

    # Pass 2: divide in fp32, store bf16.
    for off in range(0, numel, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        r = offs // ncols
        c = offs - r * ncols
        x = tl.load(x_ptr + r.to(tl.int64) * s0 + c.to(tl.int64) * s1, mask=mask, other=0.0)
        val = (x.to(tl.bfloat16).to(tl.float32) / norm).to(tl.bfloat16)
        tl.store(out_ptr + r.to(tl.int64) * s0 + c.to(tl.int64) * s1, val, mask=mask)


def _ns_prep(G_list: list[torch.Tensor], eps: float | None) -> list[torch.Tensor]:
    """Fused bf16 cast + spectral-norm normalization, one launch per dtype bucket (CPU falls back to a torch cast + norm/div)."""
    if not all(g.is_cuda for g in G_list):
        from .fh_cast_util import _foreach_cast_to
        Xs = _foreach_cast_to(G_list, [torch.bfloat16] * len(G_list))
        norms = torch._foreach_norm(Xs)
        if eps is not None:
            torch._foreach_clamp_min_(norms, eps)
        else:
            torch._foreach_clamp_min_(norms, [1.0 / math.sqrt(g.numel()) for g in G_list])
        torch._foreach_div_(Xs, norms)
        return Xs
    outs: list[torch.Tensor] = [None] * len(G_list)
    buckets: dict = {}
    for i, g in enumerate(G_list):
        buckets.setdefault(g.dtype, []).append(i)

    for dtype, idxs in buckets.items():
        gs = [G_list[i] for i in idxs]
        device = gs[0].device
        obufs = [torch.empty_like(g, dtype=torch.bfloat16) for g in gs]
        for j, i in enumerate(idxs):
            outs[i] = obufs[j]

        meta_rows = [[g.size(0), g.size(1), g.stride(0), g.stride(1)] for g in gs]
        meta = torch.tensor(meta_rows, device=device, dtype=torch.int32)
        min_vals = torch.tensor(
            [eps if eps is not None else 1.0 / math.sqrt(g.numel()) for g in gs],
            device=device, dtype=torch.float32,
        )
        x_table = torch.tensor([g.data_ptr() for g in gs], device=device, dtype=torch.int64)
        out_table = torch.tensor([o.data_ptr() for o in obufs], device=device, dtype=torch.int64)

        _ns_prep_kernel[(len(gs),)](
            x_table, out_table, meta, min_vals, len(gs),
            IN_DTYPE={torch.float16: tl.float16, torch.bfloat16: tl.bfloat16,
                      torch.float32: tl.float32, torch.float64: tl.float64}[dtype],
            BLOCK=1024, num_warps=4,
        )
    return outs


@torch.no_grad()
def foreach_newton_schulz(
    G_list: list[torch.Tensor],
    steps: int = 5,
    eps: float | None = 1e-7,
    coeffs: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
    cns: bool = False,
    cns_a_bound: float | None = None,
) -> list[torch.Tensor]:
    """foreach analogue of Muon_util._newton_schulz_iteration over 2-D matrices; inputs are not mutated."""
    if not G_list:
        return []
    for g in G_list:
        assert g.dim() == 2, f"foreach_newton_schulz: expected 2-D matrices, got {g.dim()}D"

    a, b, c = coeffs

    # Per-matrix prep: bf16 cast + spectral-norm normalization fused in one
    # kernel (no full-size copy of the input list); transpose views go in
    # directly since baddbmm consumes strides.
    Xs = _ns_prep(G_list, eps)
    ts = [x.size(-2) > x.size(-1) for x in Xs]
    X3 = [x.mT.unsqueeze(0) if t else x.unsqueeze(0) for x, t in zip(Xs, ts)]
    del Xs

    if cns:
        # Chebyshev-accelerated Newton-Schulz (CANS): per-matrix dynamic (c1, c3)
        # coefficients from the evolving singular-value bounds [lower, upper].
        lowers: list[float] = []
        uppers: list[float] = []
        for g in G_list:
            if cns_a_bound is not None:
                lowers.append(cns_a_bound)
            else:
                M, N = g.shape
                baseline_bound = 1.0 / math.sqrt(M * N)
                mp_bound = abs(1.0 / math.sqrt(N) - 1.0 / math.sqrt(M))
                lowers.append(max(baseline_bound, mp_bound))
            uppers.append(1.0)

        for step in range(steps):
            c1s: list[float] = []
            c3s: list[float] = []
            new_lowers: list[float] = []
            new_uppers: list[float] = []
            for lb, ub in zip(lowers, uppers):
                lb_ub = lb * ub
                e_sq = (lb * lb + lb_ub + ub * ub) / 3.0
                K = 2.0 * e_sq ** 1.5
                L = lb_ub * (lb + ub)
                denom = K + L
                alpha = 6.0 / denom
                c1s.append(alpha * e_sq)
                c3s.append(-alpha / 3.0)
                eps_val = (K - L) / denom
                new_lowers.append(1.0 - eps_val)
                new_uppers.append(1.0 + eps_val)
            lowers, uppers = new_lowers, new_uppers

            # A = X @ X^T ; X' = c1 * X + c3 * (A @ X); the last step writes
            # directly in the input dtype.
            A = triton_foreach_baddbmm([None] * len(X3), X3, [x.mT for x in X3], beta=0.0, alpha=1.0)
            X3 = triton_foreach_baddbmm(X3, A, X3, beta=c1s, alpha=c3s,
                                        out_dtype=[g.dtype for g in G_list]
                                        if step == steps - 1 else None)
    else:
        # Standard quintic Newton-Schulz
        for step in range(steps):
            # A = X @ X^T
            A = triton_foreach_baddbmm([None] * len(X3), X3, [x.mT for x in X3], beta=0.0, alpha=1.0)
            # B = b * A + c * (A @ A)
            B = triton_foreach_baddbmm(A, A, A, beta=b, alpha=c)
            # X' = a * X + B @ X; the last step writes directly in the input
            # dtype.
            X3 = triton_foreach_baddbmm(X3, B, X3, beta=a, alpha=1.0,
                                        out_dtype=[g.dtype for g in G_list]
                                        if step == steps - 1 else None)

    # Transpose back if necessary; the last step already wrote in input dtype.
    outs: list[torch.Tensor] = []
    for x3, t in zip(X3, ts):
        y = x3.mT if t else x3
        outs.append(y.squeeze(0))
    return outs
