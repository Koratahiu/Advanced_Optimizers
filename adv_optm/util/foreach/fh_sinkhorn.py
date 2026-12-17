import math
import torch
from torch import Tensor

from .. import scaled_optm
from .triton import triton_bmm, triton_foreach_atan2_, triton_foreach_norm, triton_foreach_sum, triton_vector_sum, oft_sinkhorn_single, oft_sinkhorn_supported

# foreach version of adv_optm\util\sinkhorn.py


def _foreach_norm_by_dims(
    ts: list[Tensor],
    dims: list[int],
    keepdim: bool = True,
    ord=2,
) -> list[Tensor]:
    """triton_foreach_norm grouped by per-tensor dim value (dims[j] may differ per tensor)."""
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
    """triton_foreach_sum grouped by per-tensor dim value (dims[j] may differ per tensor)."""
    results: list[Tensor] = [None] * len(ts)
    for dval in sorted(set(dims)):
        idx = [j for j, d in enumerate(dims) if d == dval]
        sub = triton_foreach_sum([ts[j] for j in idx], dim=dval, keepdim=keepdim)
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

    return [r.view(s).to(d) for r, s, d in zip(mat_results, original_shapes, original_dtypes)]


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

    # Pre-compute per-tensor norm-squared along each dim for ortho projection
    if ortho_project and w[0] is not None:
        w_sq = torch._foreach_mul(w, w)
        p_norm_sq_dim = _foreach_sum_by_dims(w_sq, dims)
        torch._foreach_add_(p_norm_sq_dim, 1e-30)
        p_norm_sq_adim = _foreach_sum_by_dims(w_sq, [1 - d for d in dims])
        torch._foreach_add_(p_norm_sq_adim, 1e-30)
        del w_sq
    else:
        p_norm_sq_dim = None
        p_norm_sq_adim = None

    for it in range(iters):
        # First normalization step (per-tensor dim)
        norm1 = _foreach_norm_by_dims(g, dims)
        torch._foreach_clamp_min_(norm1, [norm_lb_dims[j] for j in range(len(g))])
        torch._foreach_mul_(g, [scale_firsts[j] / norm1[j] for j in range(len(g))])

        if ortho_project and w[0] is not None:
            g = _foreach_ortho_project_matrix(g, w, p_norm_sq_dim, dims, scale_firsts)

        # Second normalization step (1 - per-tensor dim)
        norm2 = _foreach_norm_by_dims(g, [1 - d for d in dims])
        torch._foreach_clamp_min_(norm2, [norm_lb_adims[j] for j in range(len(g))])
        torch._foreach_mul_(g, [scale_seconds[j] / norm2[j] for j in range(len(g))])

        if ortho_project and w[0] is not None:
            g = _foreach_ortho_project_matrix(g, w, p_norm_sq_adim, [1 - d for d in dims], scale_seconds)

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
    if isinstance(dim, int):
        dims = [dim] * len(grads)
    else:
        dims = list(dim)

    target_norm = [torch.full_like(g_i[:, :1], scale_factors[i]) for i, g_i in enumerate(grads)]
    # Per-tensor norm lower bound (mirrors ortho_normed, which derives it from
    # each tensor's own shape — a shared bound is wrong for mixed shapes).
    norm_lbs = [1 / math.sqrt(g_i.shape[dims[i]]) for i, g_i in enumerate(grads)]
    torch._foreach_clamp_min_(target_norm, 1e-8)

    # Project: g_orth = g - (p * <p, g> / ||p||^2)
    p_dot_g = torch._foreach_mul(params, grads)
    dots = _foreach_sum_by_dims(p_dot_g, dims)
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
    torch._foreach_clamp_min_(row_norms, 1e-8)
    torch._foreach_clamp_min_(col_norms, 1e-8)
    torch._foreach_sqrt_(row_norms)
    torch._foreach_sqrt_(col_norms)

    if row_denom:
        torch._foreach_sqrt_(row_denom)
        torch._foreach_sqrt_(col_denom)
        triton_foreach_atan2_(row_norms, row_denom)
        triton_foreach_atan2_(col_norms, col_denom)

    # Outer product: merges the row and column confidences into a 2D matrix
    wd_scaler = torch._foreach_mul(row_norms, col_norms)

    # Normalize the scaler so its mean is 1.0
    # TODO, workaround for torch._foreach_mean
    numels = [ws.numel() for ws in wd_scaler]
    sums = torch._foreach_norm(wd_scaler, ord=1)
    means = torch._foreach_div(sums, numels)
    torch._foreach_clamp_min_(means, 1e-8)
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
    [batch_size, C(b, 2)]. Block sizes can differ across tensors, so this runs
    as a per-tensor loop using the cached skew-symmetric structural tensors.
    Updates are normalized in-place.
    """
    results = []
    for i, u in enumerate(updates):
        p = params[i] if params is not None else None
        results.append(_apply_oft_sinkhorn_single(u, iters, p, ortho_project))
    return results


def _apply_oft_sinkhorn_single(
    update: Tensor,
    iters: int = 5,
    p: Tensor | None = None,
    ortho_project: bool = False,
) -> Tensor:
    """
    Per-tensor implementation of apply_oft_sinkhorn, using a single fused Triton
    kernel for the whole Sinkhorn iteration loop when possible (falls back to
    the torch implementation otherwise). Mirrors adv_optm.util.sinkhorn.apply_oft_sinkhorn.
    """
    n_el = update.shape[-1]
    block_size = int((1 + math.sqrt(1 + 8 * n_el)) / 2)
    device, dtype = update.device, update.dtype
    batch_size = update.shape[0]

    if oft_sinkhorn_supported(update, p, ortho_project, block_size, n_el):
        rows, cols, _ = scaled_optm.get_cached_structural_tensors(block_size, batch_size, device)
        # Fused kernel: full Sinkhorn loop + global L2 normalization, 2 launches total.
        oft_sinkhorn_single(
            update, block_size, iters=iters,
            rows=rows, cols=cols, p=p, ortho_project=ortho_project,
        )
        return update

    return _apply_oft_sinkhorn_single_torch(update, iters, p, ortho_project)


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
    including the power-iteration state updates. Updates are normalized
    and scaled in-place.
    """
    results = []
    for p, update in zip(params, updates):
        state = self.state[p]
        results.append(_apply_spectral_oft_sinkhorn_single(p, update, lr, iters, state, ortho_project))
    return results


def _apply_spectral_oft_sinkhorn_single(
    p: Tensor,
    update: Tensor,
    lr: float,
    iters: int = 5,
    state: dict | None = None,
    ortho_project: bool = False,
) -> Tensor:
    """
    Per-tensor implementation of apply_spectral_oft_sinkhorn (mirrors
    adv_optm.util.sinkhorn.apply_spectral_oft_sinkhorn).
    """
    n_el = p.shape[-1]
    block_size = int((1 + math.sqrt(1 + 8 * n_el)) / 2)
    device, dtype = p.device, p.dtype
    batch_size = update.shape[0]
    rows, cols, batch_idx = scaled_optm.get_cached_structural_tensors(block_size, batch_size, device)

    orig_shape = p.shape

    # Align the scale of p with the forward pass
    scale_factor = getattr(p, '_oft_scale_factor', 1.0)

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

    # Spectral Normalization on G
    u_state = state['spectral_u'].unsqueeze(-1).to(dtype)
    v_state = state['spectral_v'].unsqueeze(-1).to(dtype)
    # Power Iteration step to estimate the largest singular value (sigma)
    # Update v (Right Singular Vector)
    v_raw = triton_bmm(G.mT, u_state)
    v_norm = torch.linalg.vector_norm(v_raw, dim=1, keepdim=True)
    candidate_v = v_raw / v_norm.clamp_min(1e-8)
    next_v = torch.where(v_norm >= 1e-6, candidate_v, v_state)
    # Update u (Left Singular Vector)
    u_raw = triton_bmm(G, next_v)
    u_norm = torch.linalg.vector_norm(u_raw, dim=1, keepdim=True)
    candidate_u = u_raw / u_norm.clamp_min(1e-8)
    next_u = torch.where(u_norm >= 1e-6, candidate_u, u_state)
    state['spectral_v'].copy_(next_v.squeeze(-1))
    state['spectral_u'].copy_(next_u.squeeze(-1))

    # Estimate sigma (The spectral norm) for each block
    sigma = triton_vector_sum(next_u * u_raw, dim=1, keepdim=True)

    # Squeeze out the last dimension so shape becomes (batch_size, 1)
    sigma = sigma.squeeze(-1)

    target_scale = 0.5 * scale_factor
    spectral_eps = 1.0 / (2.0 * math.sqrt(block_size))

    # Apply the clamp and scaling block-wise
    scale = lr * (target_scale / sigma.clamp_min(spectral_eps))

    return update.mul_(scale).view(orig_shape)
