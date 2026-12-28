"""Grouped Newton-Schulz (quintic + CANS) for foreach Muon/AdaMuon via triton_foreach_baddbmm: 3 grouped launches/step vs 15 per-param launches. 2-D inputs only; heterogeneous shapes/dtypes fine. The bf16 conversion happens on the fly in a fused prep kernel (cast, Frobenius norm, divide, store bf16) -- no full-size bf16 copy of the input list via _foreach_cast_to; the last step writes directly in the input dtype (fp32 epilogue, no bf16 round-trip)."""

from __future__ import annotations

import math

import torch

from .triton import triton_foreach_baddbmm, triton_foreach_ns_prep

__all__ = ["foreach_newton_schulz"]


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
    Xs = triton_foreach_ns_prep(G_list, eps)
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
