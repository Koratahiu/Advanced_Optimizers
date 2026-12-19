"""Grouped Newton-Schulz orthogonalization for the foreach Muon/AdaMuon paths.

List API mirror of ``Muon_util._newton_schulz_iteration`` (quintic) and its CANS
variant, fused via ``triton_foreach_baddbmm``: instead of 15 ``addmm``/``baddbmm``
launches per parameter per step, the whole list runs 3 grouped persistent launches
per step regardless of how many parameters there are.

Semantics per matrix mirror the reference exactly:
  * bf16 cast, transpose view when rows > cols, spectral-norm normalization
    (foreach norm/clamp/div -- bitwise identical to the reference), contiguous
    copy for the transposed case
  * quintic: A = X @ X^T; B = b*A + c*(A@A); X' = a*X + B@X
  * CANS: per-matrix dynamic (c1, c3) from the evolving singular-value bounds
  * transpose back + cast to the input dtype

Only 2-D inputs are supported (Muon_adv/AdaMuon_adv flatten conv/4-D params to
2-D before calling); heterogeneous shapes across the list are fine.
"""

from __future__ import annotations

import math

import torch

from .triton import triton_foreach_baddbmm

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
    """
    foreach analogue of ``Muon_util._newton_schulz_iteration`` over a list of 2-D
    matrices. Per-matrix scalar parameters mirror ``newton_schulz()``: ``eps=None``
    -> ``1/sqrt(numel)``, ``cns_a_bound=None`` -> max(baseline, Marchenko-Pastur)
    bound. Note: like the reference, bf16 inputs are consumed in place (the
    normalization ``div_`` mutates them).

    Returns a list of tensors with the same shapes/dtypes as ``G_list``.
    """
    if not G_list:
        return []
    for g in G_list:
        assert g.dim() == 2, f"foreach_newton_schulz: expected 2-D matrices, got {g.dim()}D"

    a, b, c = coeffs

    # Per-matrix prep: bf16 cast, transpose view, spectral-norm normalization.
    # bf16 inputs are used as-is (their normalization mutates them, mirroring the
    # reference); only non-bf16 inputs get a cast copy, in one foreach copy.
    Xs: list[torch.Tensor] = list(G_list)
    cast_idx = [i for i, g in enumerate(G_list) if g.dtype != torch.bfloat16]
    if cast_idx:
        bufs = torch._foreach_copy_(
            [torch.empty_like(G_list[i], dtype=torch.bfloat16) for i in cast_idx],
            [G_list[i] for i in cast_idx],
        )
        for i, x in zip(cast_idx, bufs):
            Xs[i] = x

    ts = [x.size(-2) > x.size(-1) for x in Xs]
    views = [x.mT if t else x for x, t in zip(Xs, ts)]

    # The full Frobenius norm is transpose-invariant, so normalize the contiguous
    # pre-transpose tensors (torch._foreach_* handles mixed devices; a plain
    # float/scalar-list min avoids any intermediate tensor for the bounds).
    norms = torch._foreach_norm(Xs)
    if eps is not None:
        torch._foreach_clamp_min_(norms, eps)
    else:
        torch._foreach_clamp_min_(norms, [1.0 / math.sqrt(g.numel()) for g in G_list])
    torch._foreach_div_(Xs, norms)

    # Materialize the transposed views; the reference's .contiguous() is a no-op
    # for the non-transposed case (it returns the normalized tensor itself).
    Ys: list[torch.Tensor] = list(views)
    copy_idx = [i for i, t in enumerate(ts) if t]
    if copy_idx:
        bufs = torch._foreach_copy_(
            [torch.empty_like(views[i]) for i in copy_idx],
            [views[i] for i in copy_idx],
        )
        for i, x in zip(copy_idx, bufs):
            Ys[i] = x

    # baddbmm operates on 3-D tensors; unsqueeze is a free view.
    X3 = [x.unsqueeze(0) for x in Ys]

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

        for _ in range(steps):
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

            # A = X @ X^T ; X' = c1 * X + c3 * (A @ X)
            A = triton_foreach_baddbmm([None] * len(X3), X3, [x.mT for x in X3], beta=0.0, alpha=1.0)
            X3 = triton_foreach_baddbmm(X3, A, X3, beta=c1s, alpha=c3s)
    else:
        # Standard quintic Newton-Schulz
        for _ in range(steps):
            # A = X @ X^T
            A = triton_foreach_baddbmm([None] * len(X3), X3, [x.mT for x in X3], beta=0.0, alpha=1.0)
            # B = b * A + c * (A @ A)
            B = triton_foreach_baddbmm(A, A, A, beta=b, alpha=c)
            # X' = a * X + B @ X
            X3 = triton_foreach_baddbmm(X3, B, X3, beta=a, alpha=1.0)

    # Transpose back if necessary and cast to the input dtype.
    outs: list[torch.Tensor] = []
    for x3, t, g in zip(X3, ts, G_list):
        y = x3.mT if t else x3
        outs.append(y.squeeze(0).to(g.dtype))
    return outs