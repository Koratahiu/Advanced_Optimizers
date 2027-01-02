import math
import torch
from torch import Tensor

from .. import scaled_optm
from .fh_cast_util import _foreach_cast_to
from .triton import (
    triton_foreach_atan2_,
    triton_foreach_bmm,
    triton_foreach_index_gather_,
    triton_foreach_mean,
    triton_foreach_norm,
    triton_foreach_prodsum,
    triton_foreach_sum,
    oft_sinkhorn_single,
    oft_sinkhorn_supported,
    triton_foreach_index_put_,
)

# foreach version of adv_optm\util\sinkhorn.py

# Small groups use the fused single-tensor OFT Sinkhorn kernel (2 launches per
# tensor) instead of the foreach path (~5*iters + ~10 launches per group).
_FUSED_OFT_SINKHORN_MAX = 8


# OFT block dtypes the fused gather kernel supports (mirrors fh_index_put).
_GATHER_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _foreach_norm_by_dims(
    ts: list[Tensor],
    dims: list[int],
    keepdim: bool = True,
    ord=2,
) -> list[Tensor]:
    """triton_foreach_norm grouped by per-tensor dim value."""
    results: list[Tensor] = [None] * len(ts)
    for dval in sorted(set(dims)):
        idx = [j for j, d in enumerate(dims) if d == dval]
        sub = triton_foreach_norm([ts[j] for j in idx], dim=dval, keepdim=keepdim, ord=ord)
        for j, v in zip(idx, sub):
            results[j] = v
    return results


def _foreach_sum_by_dims(
    ts: list[Tensor],
    dims: list[int],
    keepdim: bool = True,
) -> list[Tensor]:
    """triton_foreach_sum grouped by per-tensor dim value."""
    results: list[Tensor] = [None] * len(ts)
    for dval in sorted(set(dims)):
        idx = [j for j, d in enumerate(dims) if d == dval]
        sub = triton_foreach_sum([ts[j] for j in idx], dim=dval, keepdim=keepdim)
        for j, v in zip(idx, sub):
            results[j] = v
    return results


def _foreach_prodsum_by_dims(
    ts: list[Tensor],
    ys: list[Tensor],
    dims: list[int],
    keepdim: bool = True,
) -> list[Tensor]:
    """triton_foreach_prodsum grouped by per-tensor dim value."""
    results: list[Tensor] = [None] * len(ts)
    for dval in sorted(set(dims)):
        idx = [j for j, d in enumerate(dims) if d == dval]
        sub = triton_foreach_prodsum([ts[j] for j in idx], [ys[j] for j in idx],
                                     dim=dval, keepdim=keepdim)
        for j, v in zip(idx, sub):
            results[j] = v
    return results


def foreach_apply_sr_sinkhorn(
    updates: list[Tensor] | tuple[Tensor, ...],
    iters: int = 5,
    params: list[Tensor] | tuple[Tensor, ...] | None = None,
    ortho_project: bool = False,
) -> tuple[Tensor, ...]:
    """
    Applies Square-Root Sinkhorn (SR-Sinkhorn) multi-normalization to a list of
    update tensors using torch._foreach ops where available.

    As described in 'Gradient Multi-Normalization for Efficient LLM Training'.

    This technique normalizes each 2D matrix alternatively by its row-wise L2 norm
    and column-wise L2 norm, driving it toward a fixed point that uniformly
    distributes update magnitudes.
    """
    original_shapes = [u.shape for u in updates]
    original_dtypes = [u.dtype for u in updates]

    mat_updates = [u.view(u.shape[0], -1) for u in updates]
    mat_params = [
        p.view(p.shape[0], -1) if p is not None else None for p in (params if params is not None else [None] * len(updates))
    ]

    mat_results = _foreach_sinkhorn_matrix(mat_updates, mat_params, iters, ortho_project)

    # .to(d) is a no-op here (sinkhorn preserves each update's dtype), but keep
    # it as a defensive cast -- via one foreach copy, not per-tensor launches.
    return _foreach_cast_to(
        [r.view(s) for r, s in zip(mat_results, original_shapes)],
        original_dtypes,
    )


def _foreach_sinkhorn_matrix(
    updates_2d: list[Tensor] | tuple[Tensor, ...],
    params_2d: list[Tensor] | tuple[Tensor, ...],
    iters: int,
    ortho_project: bool,
) -> tuple[Tensor, ...]:
    """
    Foreach implementation of SR-Sinkhorn for 2D matrices.
    """
    g = updates_2d
    w = params_2d

    # Determine per-tensor normalization order based on each tensor's aspect ratio
    # (mirrors the original per-tensor logic in apply_sr_sinkhorn)
    scale_firsts = []
    scale_seconds = []
    dims = []
    norm_lb_dims = []
    norm_lb_adims = []
    for g_i in g:
        m_i, n_i = g_i.shape
        scale_cond_i = m_i > n_i
        dim_i = 0 if scale_cond_i else 1
        dims.append(dim_i)
        scale_firsts.append(math.sqrt(m_i if scale_cond_i else n_i))
        scale_seconds.append(math.sqrt(n_i if scale_cond_i else m_i))
        norm_lb_dims.append(1 / math.sqrt(g_i.shape[dim_i]))
        norm_lb_adims.append(1 / math.sqrt(g_i.shape[1 - dim_i]))

    # Pre-compute per-tensor norm-squared along each dim for ortho projection.
    # Fused product-sum: never materializes the full-size w*w temp. The product
    # rounds in the input dtype and accumulates in fp32, matching the reference
    # sum(p * p, dim) (mul->sum) up to <=1 ulp FMA contraction on fp32
    # column-class reductions (fh_prodsum docstring).
    if ortho_project and w[0] is not None:
        p_norm_sq_dim = _foreach_prodsum_by_dims(w, w, dims)
        torch._foreach_add_(p_norm_sq_dim, 1e-30)
        p_norm_sq_adim = _foreach_prodsum_by_dims(w, w, [1 - d for d in dims])
        torch._foreach_add_(p_norm_sq_adim, 1e-30)
    else:
        p_norm_sq_dim = None
        p_norm_sq_adim = None

    # Pre-computed per-iteration invariants (hoisted out of the sinkhorn loop)
    adims = [1 - d for d in dims]
    n = len(g)

    for it in range(iters):
        # First normalization step (per-tensor dim)
        norm1 = _foreach_norm_by_dims(g, dims)
        torch._foreach_clamp_min_(norm1, norm_lb_dims)
        # Batched reciprocal chain (bitwise vs per-tensor `scale / norm`):
        # reciprocal then multiply by the python-float scale list.
        torch._foreach_reciprocal_(norm1)
        torch._foreach_mul_(norm1, scale_firsts)
        torch._foreach_mul_(g, norm1)

        if ortho_project and w[0] is not None:
            g = _foreach_ortho_project_matrix(g, w, p_norm_sq_dim, dims, scale_firsts)

        # Second normalization step (1 - per-tensor dim)
        norm2 = _foreach_norm_by_dims(g, adims)
        torch._foreach_clamp_min_(norm2, norm_lb_adims)
        torch._foreach_reciprocal_(norm2)
        torch._foreach_mul_(norm2, scale_seconds)
        torch._foreach_mul_(g, norm2)

        if ortho_project and w[0] is not None:
            g = _foreach_ortho_project_matrix(g, w, p_norm_sq_adim, adims, scale_seconds)

    return g


def _foreach_ortho_project_matrix(
    grads: list[Tensor] | tuple[Tensor, ...],
    params: list[Tensor] | tuple[Tensor, ...],
    p_norm_sq: list[Tensor] | tuple[Tensor, ...],
    dim: int | list[int],
    scale_factors: list[float],
) -> tuple[Tensor, ...]:
    """
    Projects each gradient to be orthogonal to the corresponding parameter
    along `dim` and restores the original norm.
    """
    # Resolve per-tensor dims
    dims = [dim] * len(grads) if isinstance(dim, int) else dim

    target_norm = torch._foreach_zero_([torch.empty_like(g_i[:, :1]) for g_i in grads])
    torch._foreach_add_(target_norm, scale_factors)
    # Per-tensor norm lower bound (mirrors ortho_normed, which derives it from
    # each tensor's own shape — a shared bound is wrong for mixed shapes).
    norm_lbs = [1 / math.sqrt(g_i.shape[dims[i]]) for i, g_i in enumerate(grads)]
    torch._foreach_clamp_min_(target_norm, 1e-8)

    # Project: g_orth = g - (p * <p, g> / ||p||^2)
    # Fused product-sum reduction for <p, g>
    dots = _foreach_prodsum_by_dims(params, grads, dims)
    projs = torch._foreach_div_(dots, p_norm_sq)
    torch._foreach_addcmul_(grads, projs, params, value=-1.0)

    # Magnitude Preservation
    g_orth_norms = _foreach_norm_by_dims(grads, dims)
    torch._foreach_clamp_min_(g_orth_norms, norm_lbs)
    scales = torch._foreach_div(target_norm, g_orth_norms)
    torch._foreach_mul_(grads, scales)
    return grads


def foreach_get_sinkhorn_wd_scaler(
    params: list[Tensor] | tuple[Tensor, ...],
    row_denom: list[Tensor] | tuple[Tensor, ...] | None = None,
    col_denom: list[Tensor] | tuple[Tensor, ...] | None = None,
) -> tuple[Tensor, ...]:
    """
    Computes a structural weight decay multiplier for a list of parameters
    using foreach operations where available.
    Penalizes parameters belonging to dominant rows/columns more heavily,
    while protecting parameters in under-utilized/noisy rows/columns from decay.
    """
    results = []

    p_2d = [p.view(p.shape[0], -1) for p in params]
    row_norms = triton_foreach_norm(p_2d, ord=2, dim=1, keepdim=True)
    col_norms = triton_foreach_norm(p_2d, ord=2, dim=0, keepdim=True)
    # Shape-derived lower bounds (mirror the reference's 1/sqrt(dim_size) clamps)
    row_lb = [1.0 / math.sqrt(x.shape[1]) for x in p_2d]
    col_lb = [1.0 / math.sqrt(x.shape[0]) for x in p_2d]
    torch._foreach_clamp_min_(row_norms, row_lb)
    torch._foreach_clamp_min_(col_norms, col_lb)
    torch._foreach_sqrt_(row_norms)
    torch._foreach_sqrt_(col_norms)

    if row_denom and col_denom:
        # Non-mutating sqrt: the caller's denom tensors must stay intact
        row_denom = torch._foreach_sqrt(row_denom)
        col_denom = torch._foreach_sqrt(col_denom)
        triton_foreach_atan2_(row_norms, row_denom)
        triton_foreach_atan2_(col_norms, col_denom)

    # Outer product: merges the row and column confidences into a 2D matrix
    wd_scaler = torch._foreach_mul(row_norms, col_norms)

    # Normalize the scaler so its mean is 1.0
    means = triton_foreach_mean(wd_scaler)
    torch._foreach_clamp_min_(means, 1e-12)
    torch._foreach_div_(wd_scaler, means)

    # Reshape back to original parameter shapes
    return [ws.reshape(p.shape) for ws, p in zip(wd_scaler, params)]


def foreach_apply_oft_sinkhorn(
    updates: list[Tensor] | tuple[Tensor, ...],
    iters: int = 5,
    params: list[Tensor] | tuple[Tensor, ...] | None = None,
    ortho_project: bool = False,
) -> tuple[Tensor, ...]:
    """
    Foreach version of apply_oft_sinkhorn: applies OFT-specific skew-symmetric
    Sinkhorn normalization to a list of OFT block updates of shape
    [batch_size, C(b, 2)].

    Tensors are grouped by block size (n_el = C(block_size, 2) determines it,
    so block sizes may differ across tensors) and by device; each group runs
    the skew-symmetric Sinkhorn loop with ``torch._foreach_*`` ops and Triton
    foreach kernels (``triton_foreach_norm`` / ``triton_foreach_sum``), so the
    per-iteration work is a constant number of launches regardless of the
    number of tensors. Updates are normalized in-place.
    """
    results: list[Tensor | None] = [None] * len(updates)
    if not updates:
        return results

    # Group by (block size, device): n_el = C(bs, 2) <=> bs = (1 + sqrt(1 + 8*n_el)) / 2.
    # torch._foreach ops require a single device per list; dtype/shape differences
    # within a group are handled by the foreach/triton kernels' internal grouping.
    groups: dict[tuple[int, torch.device], list[int]] = {}
    for i, u in enumerate(updates):
        n_el = u.shape[-1]
        bs = int((1 + math.sqrt(1 + 8 * n_el)) / 2)
        groups.setdefault((bs, u.device), []).append(i)

    for (bs, _device), idx in groups.items():
        sub_u = [updates[i] for i in idx]
        sub_p = [params[i] for i in idx] if params is not None else None

        n_with_p = 0 if sub_p is None else sum(p is not None for p in sub_p)
        has_ortho = ortho_project and n_with_p == len(sub_u)
        if ortho_project and 0 < n_with_p < len(sub_u):
            # Mixed ortho eligibility within a group: per-tensor torch fallback.
            for j, i in enumerate(idx):
                results[i] = _apply_oft_sinkhorn_single_torch(sub_u[j], iters, sub_p[j], ortho_project)
            continue

        # Small groups: the fused single-tensor kernel beats the foreach path
        # on launch count. Note it keeps intermediates in fp32 registers, so it
        # is slightly more precise than the foreach path (which rounds to the
        # storage dtype each iteration).
        if len(idx) <= _FUSED_OFT_SINKHORN_MAX and all(
            oft_sinkhorn_supported(u, sub_p[j] if sub_p is not None else None, has_ortho, bs, u.shape[-1])
            for j, u in enumerate(sub_u)
        ):
            for j, u in enumerate(sub_u):
                rows, cols, _ = scaled_optm.get_cached_structural_tensors(bs, bs, u.device)
                results[idx[j]] = oft_sinkhorn_single(
                    u, bs, iters=iters, rows=rows, cols=cols,
                    p=sub_p[j] if sub_p is not None else None,
                    ortho_project=has_ortho,
                )
            continue

        group_results = _foreach_oft_sinkhorn_group(sub_u, sub_p, bs, iters, has_ortho)
        for i, r in zip(idx, group_results):
            results[i] = r
    return results


def _build_oft_blocks(
    updates: list[Tensor],
    params: list[Tensor] | None,
    block_size: int,
    has_ortho: bool,
) -> tuple[list[Tensor], list[Tensor] | None, list[Tensor] | None]:
    """
    Builds the per-tensor skew-symmetric OFT blocks: Gs (batch, bs, bs) from
    the packed updates and, when has_ortho, the parameter blocks Qs plus the
    per-block squared Frobenius norms q_norm_sq (batch, 1). Shared by the
    plain and spectral OFT Sinkhorn paths.
    """
    # Allocate (alloc only), zero the scatter bases in one batched
    # _foreach_zero_ launch, then scatter with one grouped Triton kernel
    Gs = [torch.empty(u.shape[0], block_size, block_size, device=u.device, dtype=u.dtype) for u in updates]
    torch._foreach_zero_(Gs)
    triton_foreach_index_put_(Gs, updates, block_size)
    Gs = torch._foreach_sub(Gs, [g.mT for g in Gs])

    Qs: list[Tensor] | None = None
    q_norm_sq: list[Tensor] | None = None
    if has_ortho:
        assert params is not None
        Qs = [torch.empty_like(g) for g in Gs]
        torch._foreach_zero_(Qs)
        triton_foreach_index_put_(Qs, [p.view(p.shape[0], -1) for p in params], block_size)
        Qs = torch._foreach_sub(Qs, [q.mT for q in Qs])
        # Fused sum-of-squares per block
        q_norm_sq = triton_foreach_prodsum(
            [t.view(t.shape[0], -1) for t in Qs], None, dim=1, keepdim=True)
        torch._foreach_add_(q_norm_sq, 1e-30)
    return Gs, Qs, q_norm_sq


def _gather_oft_blocks(updates: list[Tensor], Gs: list[Tensor], block_size: int) -> None:
    """Gathers the upper-triangular entries of the skew-symmetric blocks back
    into the packed updates (in-place)."""
    if all(u.is_cuda and u.is_contiguous() and u.dtype in _GATHER_DTYPES for u in updates):
        triton_foreach_index_gather_(Gs, updates, block_size)
        return
    gathered = []
    for u, G in zip(updates, Gs):
        rows, cols, batch_idx = scaled_optm.get_cached_structural_tensors(block_size, u.shape[0], u.device)
        gathered.append(G[batch_idx, rows, cols])
    torch._foreach_copy_(updates, gathered)


def _foreach_oft_sinkhorn_iters(
    Gs: list[Tensor],
    Qs: list[Tensor] | None,
    q_norm_sq: list[Tensor] | None,
    block_size: int,
    iters: int,
    has_ortho: bool,
) -> None:
    """
    Skew-symmetric Sinkhorn normalization loop, in-place on Gs: row L2 norms
    -> G /= S * S^T, plus the optional per-block OrthoGrad projection against
    Qs and magnitude restoration. Mirrors the per-tensor loop in
    adv_optm.util.sinkhorn.apply_oft_sinkhorn with torch._foreach_* ops and
    Triton foreach kernels.
    """
    # Theoretical norm of a Sinkhorn-normalized block, used for magnitude restoration
    target_norm = math.sqrt(block_size)

    for _ in range(iters):
        # Row L2 norms across the block: G /= S * S^T (outer product in one mul,
        # then a single broadcast divide -- matches the reference arithmetic)
        norms = triton_foreach_norm(Gs, dim=2, keepdim=True)  # (batch, bs, 1)
        torch._foreach_clamp_min_(norms, 1e-12)
        torch._foreach_sqrt_(norms)
        outer = torch._foreach_mul(norms, [s.mT for s in norms])
        torch._foreach_div_(Gs, outer)

        if has_ortho:
            # Batch-wise Frobenius projection against Q, then restore magnitude
            qg = torch._foreach_mul(Qs, Gs)
            dots = triton_foreach_sum([t.view(t.shape[0], -1) for t in qg], dim=1, keepdim=True)  # (batch, 1)
            torch._foreach_div_(dots, q_norm_sq)
            torch._foreach_addcmul_(Gs, [d.view(t.shape[0], 1, 1) for d, t in zip(dots, Gs)], Qs, value=-1.0)
            g_orth = triton_foreach_norm([t.view(t.shape[0], -1) for t in Gs], dim=1, keepdim=True)
            torch._foreach_clamp_min_(g_orth, 1e-12)
            scales = torch._foreach_reciprocal(g_orth)
            torch._foreach_mul_(scales, target_norm)
            torch._foreach_mul_(Gs, [s.view(t.shape[0], 1, 1) for s, t in zip(scales, Gs)])


def _foreach_stability_mask(norms: list[Tensor], threshold: float) -> list[Tensor]:
    """
    mask = float(norm >= threshold) via the sign trick used by the other
    foreach spectral paths (foreach_spectral_normalization, ...
    apply_foreach_spectral_riemannian_oft). Equivalent to the reference's
    torch.where(norm >= threshold, ...) except at exactly norm == threshold
    (a measure-zero event).
    """
    diff = torch._foreach_sub(norms, threshold)
    torch._foreach_sign_(diff)
    return torch._foreach_div_(torch._foreach_add_(diff, 1.0), 2.0)


def _foreach_oft_sinkhorn_group(
    updates: list[Tensor],
    params: list[Tensor] | None,
    block_size: int,
    iters: int,
    has_ortho: bool,
) -> list[Tensor]:
    """
    Skew-symmetric OFT Sinkhorn for a list of updates sharing one block size and
    device, using ``torch._foreach_*`` ops and Triton foreach kernels. Mirrors
    adv_optm.util.sinkhorn.apply_oft_sinkhorn for each tensor; updates in-place.
    """
    Gs, Qs, q_norm_sq = _build_oft_blocks(updates, params, block_size, has_ortho)
    _foreach_oft_sinkhorn_iters(Gs, Qs, q_norm_sq, block_size, iters, has_ortho)
    _gather_oft_blocks(updates, Gs, block_size)

    # Global L2 normalization: update *= sqrt(numel) / max(||update||_2, 1e-12)
    norms = triton_foreach_norm([u.reshape(-1) for u in updates], dim=0, keepdim=True)
    torch._foreach_clamp_min_(norms, 1e-12)
    # norms are discarded after this: reciprocal in place, then scale by
    # sqrt(numel) via a batched float-list mul.
    torch._foreach_reciprocal_(norms)
    torch._foreach_mul_(norms, [math.sqrt(u.numel()) for u in updates])
    torch._foreach_mul_(updates, norms)
    return updates


def _apply_oft_sinkhorn_single_torch(
    update: Tensor,
    iters: int = 5,
    p: Tensor | None = None,
    ortho_project: bool = False,
) -> Tensor:
    """
    Pure-torch fallback / reference implementation of apply_oft_sinkhorn.
    """
    n_el = update.shape[-1]
    block_size = int((1 + math.sqrt(1 + 8 * n_el)) / 2)
    device, dtype = update.device, update.dtype
    batch_size = update.shape[0]
    rows, cols, batch_idx = scaled_optm.get_cached_structural_tensors(block_size, batch_size, device)

    # Initialize matrices
    G = torch.zeros(batch_size, block_size, block_size, device=device, dtype=dtype)

    # Construct skew-symmetric gradient matrix G
    G.index_put_((batch_idx, rows, cols), update)
    G = G - G.transpose(-2, -1)

    # If OrthoGrad is enabled, construct the skew-symmetric parameter matrix Q
    if ortho_project and p is not None:
        Q = torch.zeros_like(G)
        p_flat = p.view(batch_size, -1)
        Q.index_put_((batch_idx, rows, cols), p_flat)
        Q = Q - Q.transpose(-2, -1)
        # Compute the squared Frobenius norm for each block (batch-wise)
        Q_norm_sq = torch.sum(Q * Q, dim=(1, 2), keepdim=True).add_(1e-30)
        # Theoretical norm of a Sinkhorn-normalized matrix to restore magnitude
        target_norm = math.sqrt(block_size)

    for _ in range(iters):
        norms = torch.linalg.vector_norm(G, ord=2, dim=2, keepdim=True).clamp_min_(1e-12)
        S = norms.sqrt_()
        G.div_(S * S.mT)

        # OrthoGrad step
        if ortho_project and p is not None:
            # Batch-wise Frobenius inner product
            dot_prod = torch.sum(Q * G, dim=(1, 2), keepdim=True)
            proj = dot_prod / Q_norm_sq
            # Subtract projection
            G.addcmul_(proj, Q, value=-1.0)
            # Restore magnitude
            g_orth_norm = torch.linalg.vector_norm(G, ord=2, dim=(1, 2), keepdim=True).clamp_min_(1e-12)
            G.mul_(target_norm / g_orth_norm)

    update.copy_(G[batch_idx, rows, cols])

    # Global normalization
    norm = torch.linalg.vector_norm(update).clamp_min_(1e-12)
    target_norm_global = math.sqrt(update.numel())
    update.mul_(target_norm_global / norm)

    return update


def foreach_apply_spectral_oft_sinkhorn(
    self,
    params: list[Tensor] | tuple[Tensor, ...],
    updates: list[Tensor] | tuple[Tensor, ...],
    lr: float,
    iters: int = 5,
    ortho_project: bool = False,
) -> tuple[Tensor, ...]:
    """
    Foreach version of apply_spectral_oft_sinkhorn: applies Spectral
    Normalization directly on the skew-symmetric OFT gradient blocks,
    including the power-iteration state updates. Tensors are grouped by
    (block size, device, dtype); each group runs the skew-symmetric Sinkhorn
    loop, the per-block power-iteration update of the spectral state and the
    spectral scaling with ``torch._foreach_*`` ops and Triton foreach kernels
    (``triton_foreach_bmm`` / ``triton_foreach_norm`` / ``triton_foreach_sum``),
    so each group costs a constant number of launches regardless of the number
    of tensors. Updates are normalized and scaled in-place.
    """
    results: list[Tensor | None] = [None] * len(updates)
    if not updates:
        return results

    # Group by (block size, device, dtype): n_el = C(bs, 2) determines the block
    # size; the fused bmm/norm kernels and torch._foreach ops need a single
    # device/dtype per list.
    groups: dict[tuple[int, torch.device, torch.dtype], list[int]] = {}
    for i, p in enumerate(params):
        n_el = p.shape[-1]
        bs = int((1 + math.sqrt(1 + 8 * n_el)) / 2)
        groups.setdefault((bs, p.device, p.dtype), []).append(i)

    for (bs, _device, _dtype), idx in groups.items():
        g_params = [params[i] for i in idx]
        g_updates = [updates[i] for i in idx]
        _foreach_spectral_oft_sinkhorn_group(self, g_params, g_updates, bs, iters, ortho_project, lr)
        for i in idx:
            results[i] = updates[i]
    return results


def _foreach_spectral_oft_sinkhorn_group(
    self,
    params: list[Tensor],
    updates: list[Tensor],
    block_size: int,
    iters: int,
    has_ortho: bool,
    lr: float | Tensor,
) -> None:
    """
    Spectral OFT Sinkhorn for a list of updates sharing one block size, device
    and dtype. Mirrors adv_optm.util.sinkhorn.apply_spectral_oft_sinkhorn per
    tensor: the skew-symmetric Sinkhorn loop (shared with the plain OFT path,
    but without its final global L2 normalization), the per-block
    power-iteration update of the spectral state and the spectral scaling.
    Updates in-place.
    """
    # Build skew-symmetric update blocks G (+ parameter blocks Q for OrthoGrad)
    Gs, Qs, q_norm_sq = _build_oft_blocks(updates, params, block_size, has_ortho)

    # Skew-symmetric Sinkhorn loop
    _foreach_oft_sinkhorn_iters(Gs, Qs, q_norm_sq, block_size, iters, has_ortho)
    _gather_oft_blocks(updates, Gs, block_size)

    # ---- Power iteration for the per-block spectral norm estimate ----
    dtype = updates[0].dtype
    u_states = [self.state[p]['spectral_u'] for p in params]
    v_states = [self.state[p]['spectral_v'] for p in params]
    u_3d = _foreach_cast_to([u.unsqueeze(-1) for u in u_states], [dtype] * len(u_states))
    v_3d = _foreach_cast_to([v.unsqueeze(-1) for v in v_states], [dtype] * len(v_states))

    # v_raw = G^T @ u (triton_foreach_bmm handles the G.mT views without a copy)
    v_raws = triton_foreach_bmm([g.mT for g in Gs], u_3d)
    v_norms = triton_foreach_norm(v_raws, dim=1, keepdim=True)

    # Stability mask: mask = (sign(norm - 1e-6) + 1) / 2  (1.0 if >= 1e-6 else 0.0)
    mask_v = _foreach_stability_mask(v_norms, 1e-6)

    # candidate_v = v_raws / clamp_min(v_norms, 1e-8)
    torch._foreach_clamp_min_(v_norms, 1e-8)
    torch._foreach_div_(v_raws, v_norms)

    # next_v = v_state + mask_v * (candidate_v - v_state), in-place on v_raws
    torch._foreach_sub_(v_raws, v_3d)
    torch._foreach_mul_(v_raws, mask_v)
    torch._foreach_add_(v_raws, v_3d)
    next_v = v_raws

    # u_raw = G @ next_v (kept raw: sigma below needs the unnormalized product)
    u_raws = triton_foreach_bmm(Gs, next_v)
    u_norms = triton_foreach_norm(u_raws, dim=1, keepdim=True)
    mask_u = _foreach_stability_mask(u_norms, 1e-6)

    torch._foreach_clamp_min_(u_norms, 1e-8)
    candidate_u = torch._foreach_div(u_raws, u_norms)

    # next_u = u_state + mask_u * (candidate_u - u_state)
    torch._foreach_sub_(candidate_u, u_3d)
    torch._foreach_mul_(candidate_u, mask_u)
    torch._foreach_add_(candidate_u, u_3d)
    next_u = candidate_u

    # Write the power-iteration state back in-place (the lists above are
    # rebuilt from self.state[p] every step; the state tensors persist)
    torch._foreach_copy_(
        [self.state[p]['spectral_u'] for p in params],
        [t.squeeze(-1) for t in next_u])
    torch._foreach_copy_(
        [self.state[p]['spectral_v'] for p in params],
        [t.squeeze(-1) for t in next_v])

    # ---- Spectral scaling ----
    # sigma = sum(next_u * u_raw, dim=1) -> (batch, 1), the per-block spectral
    # norm estimate; mirror the reference arithmetic scale = lr * (ts / sigma)
    sigmas = triton_foreach_sum(torch._foreach_mul(next_u, u_raws), dim=1)

    spectral_eps = 1.0 / (2.0 * math.sqrt(block_size))
    torch._foreach_clamp_min_(sigmas, spectral_eps)
    scale_factors = [getattr(p, '_oft_scale_factor', 1.0) for p in params]
    target_buf = torch.tensor(
        [0.5 * sf for sf in scale_factors],
        device=updates[0].device,
        dtype=sigmas[0].dtype,
    )
    scales = torch._foreach_div(target_buf.unbind(0), sigmas)  # ts / sigma
    torch._foreach_mul_(scales, lr)                                  # lr * (ts / sigma)
    torch._foreach_mul_(updates, scales)
