import torch
import math

from .fh_cast_util import _foreach_cast_to
from .triton import triton_foreach_dot, triton_foreach_norm, triton_foreach_sum

# foreach version of adv_optm\util\OrthoGrad.py

def _foreach_orthogonalize_gradient(p: list[torch.Tensor], grad: list[torch.Tensor], mode: str) -> list[torch.Tensor]:
    """
    Projects the gradient `grad` to be orthogonal to the parameter `p`.
    Supports three modes: 'flattened' (vectorized), 'iterative' (matrix-wise),
    and 'per_row' (row-wise single pass).
    use torch._foreach ops.
    """
    if mode == 'disabled':
        return grad
    elif mode == 'flattened':
        return foreach_flattened_ortho_project(p, grad)
    elif mode == 'iterative':
        return foreach_iterative_ortho_project(p, grad, iters=3)
    elif mode == 'per_row':
        return foreach_per_row_ortho_project(p, grad)
    else:
        raise ValueError(
            f"Unknown orthogonal_gradient mode {mode!r}. "
            "Expected one of: 'disabled', 'flattened', 'iterative', 'per_row'."
        )


def foreach_per_row_ortho_project(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
) -> list[torch.Tensor]:
    """
    Row-wise OrthoGrad (foreach): projects each row of the gradient to be
    orthogonal to the corresponding row of the parameter matrix in a single
    pass, preserving the original per-row gradient magnitude.
    Uses torch._foreach ops and fused Triton foreach reduction kernels
    (tensors are grouped by shape inside the triton kernels, so differing
    matrix widths/heights still fuse when shapes match).
    Vector tensors fall back to the flattened foreach version.
    """
    vec_params, vec_grads = [], []
    mat_params, mat_grads = [], []
    is_vec_flags = []
    for p, g in zip(params, grads):
        is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
        is_vec_flags.append(is_vector)
        if is_vector:
            vec_params.append(p)
            vec_grads.append(g)
        else:
            mat_params.append(p.view(p.shape[0], -1))
            mat_grads.append(g.view(g.shape[0], -1))

    # fp32 upcast of the matrices in one foreach copy (mirrors the reference's
    # per-tensor .float(); fp32 inputs pass through as-is, so the in-place
    # projection below can still mutate fp32 caller grads -- as before)
    mat_params = _foreach_cast_to(mat_params, [torch.float32] * len(mat_params))
    mat_grads = _foreach_cast_to(mat_grads, [torch.float32] * len(mat_grads))

    # Vector tensors: use flattened foreach version
    vec_results = foreach_flattened_ortho_project(vec_params, vec_grads) if vec_params else []

    # Matrix tensors: per-row projection with foreach + fused triton reductions
    mat_results = _foreach_per_row_ortho_project_matrix(mat_params, mat_grads) if mat_params else []

    # Reassemble in original order, restoring original shapes/dtypes for matrices
    # (the dtype cast is one foreach copy instead of per-tensor .to() launches)
    mat_idx = [j for j, is_vector in enumerate(is_vec_flags) if not is_vector]
    mat_outs = _foreach_cast_to(
        [mat_results[i].view(grads[j].shape) for i, j in enumerate(mat_idx)],
        [grads[j].dtype for j in mat_idx],
    )
    result: list = [None] * len(params)
    vi = mi = 0
    for j, is_vector in enumerate(is_vec_flags):
        if is_vector:
            result[j] = vec_results[vi]
            vi += 1
        else:
            result[j] = mat_outs[mi]
            mi += 1
    return result


def _foreach_per_row_ortho_project_matrix(
    params_2d: list[torch.Tensor],
    grads_2d: list[torch.Tensor],
) -> list[torch.Tensor]:
    """
    Foreach implementation of per_row_ortho_project for 2D matrices
    (mirrors adv_optm.util.OrthoGrad.per_row_ortho_project).

    All reductions use the fused Triton foreach kernels (triton_foreach_norm /
    triton_foreach_sum, which fuse arbitrarily-shaped tensors into grouped
    persistent launches) and everything else uses torch._foreach ops. The per-row
    norm lower bound 1/sqrt(width) differs across tensors, so it is passed as a
    per-tensor scalar list to torch._foreach_clamp_min_.
    """
    # Magnitude Preservation (per row): capture pre-projection norms first
    norm_lb = [1.0 / math.sqrt(g.shape[1]) for g in grads_2d]
    target_norm = triton_foreach_norm(grads_2d, dim=1, keepdim=True)
    torch._foreach_clamp_min_(target_norm, norm_lb)

    # Per-row projection: g_i = g_i - (p_i * <p_i, g_i> / ||p_i||^2)
    w_sq = torch._foreach_mul(params_2d, params_2d)
    p_norm_sq = triton_foreach_sum(w_sq, dim=1, keepdim=True)
    torch._foreach_add_(p_norm_sq, 1e-30)
    dots = triton_foreach_sum(torch._foreach_mul(params_2d, grads_2d), dim=1, keepdim=True)
    projs = torch._foreach_div(dots, p_norm_sq)
    torch._foreach_addcmul_(grads_2d, projs, params_2d, value=-1.0)

    g_orth_norm = triton_foreach_norm(grads_2d, dim=1, keepdim=True)
    torch._foreach_clamp_min_(g_orth_norm, norm_lb)
    scales = torch._foreach_div(target_norm, g_orth_norm)
    torch._foreach_mul_(grads_2d, scales)

    return grads_2d

def foreach_iterative_ortho_project(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    inplace: bool = False,
    iters: int = 3,
) -> list[torch.Tensor]:
    """
    Applies iterative alternating orthogonal projection to 2D parameter/gradient matrices
    using torch._foreach ops. Projects along rows and columns sequentially, alternating dimensions.

    ``inplace`` only controls the VECTOR fallback (foreach_flattened_ortho_project).
    The matrix path ALWAYS mutates ``grads`` in place regardless of this flag,
    mirroring the reference: OrthoGrad.iterative_ortho_project views ``grad``
    without a dtype copy and addcmul_/mul_ into it, so the non-foreach path
    mutates p.grad for every dtype. Do not read ``inplace=False`` as "grads
    stay untouched" for matrices.

    Vector tensors fall back to foreach_flattened_ortho_project.
    """
    vec_params, vec_grads = [], []
    mat_params, mat_grads = [], []
    for p, g in zip(params, grads):
        is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
        if is_vector:
            vec_params.append(p)
            vec_grads.append(g)
        else:
            mat_params.append(p.view(p.shape[0], -1))
            mat_grads.append(g.view(g.shape[0], -1))

    # Vector tensors: use flattened foreach version
    vec_results = foreach_flattened_ortho_project(vec_params, vec_grads, inplace) if vec_params else []

    # Matrix tensors: foreach iterative version
    if mat_params:
        mat_results = _foreach_iterative_ortho_project_matrix(mat_params, mat_grads, iters)
    else:
        mat_results = []

    # Reassemble in original order, restoring original shapes for matrices
    result = []
    vi = mi = 0
    for p, g in zip(params, grads):
        is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
        if is_vector:
            result.append(vec_results[vi])
            vi += 1
        else:
            result.append(mat_results[mi].view(g.shape))
            mi += 1
    return result


def _foreach_iterative_ortho_project_matrix(
    params_2d: list[torch.Tensor],
    grads_2d: list[torch.Tensor],
    iters: int,
) -> list[torch.Tensor]:
    """
    Foreach implementation of iterative_ortho_project for 2D matrices.

    Mirrors util.OrthoGrad.iterative_ortho_project: the projection dim is
    chosen per tensor by aspect ratio (row-first iff m > n), and target norms
    are clamped with the shape-derived lower bound 1/sqrt(dim_size). Since the
    triton reductions take a single dim per launch, tensors are split into the
    two dim groups and each group runs the loop with its own (dim, 1-dim).
    """
    groups: dict[int, list[int]] = {0: [], 1: []}
    for i, w in enumerate(params_2d):
        m, n = w.shape
        groups[0 if m > n else 1].append(i)

    results: list[torch.Tensor | None] = [None] * len(params_2d)

    for dim, idx in groups.items():
        if not idx:
            continue
        w = [params_2d[i] for i in idx]
        g = [grads_2d[i] for i in idx]
        adim = 1 - dim

        # Pre-compute per-tensor norm-squared along each dim
        w_sq = torch._foreach_mul(w, w)
        p_norm_sq_dim = triton_foreach_sum(w_sq, dim=dim, keepdim=True)
        torch._foreach_add_(p_norm_sq_dim, 1e-30)
        p_norm_sq_adim = triton_foreach_sum(w_sq, dim=adim, keepdim=True)
        torch._foreach_add_(p_norm_sq_adim, 1e-30)
        del w_sq
        norm_lb_dim = [1.0 / math.sqrt(x.shape[dim]) for x in w]
        norm_lb_adim = [1.0 / math.sqrt(x.shape[adim]) for x in w]
        target_norm_dim = triton_foreach_norm(g, dim=dim, keepdim=True)
        torch._foreach_clamp_min_(target_norm_dim, norm_lb_dim)
        target_norm_adim = triton_foreach_norm(g, dim=adim, keepdim=True)
        torch._foreach_clamp_min_(target_norm_adim, norm_lb_adim)

        for _ in range(iters):
            # First dimension
            dots = triton_foreach_sum(torch._foreach_mul(w, g), dim=dim, keepdim=True)
            projs = torch._foreach_div_(dots, p_norm_sq_dim)
            torch._foreach_addcmul_(g, projs, w, value=-1.01)
            g_norms = triton_foreach_norm(g, dim=dim, keepdim=True)
            torch._foreach_clamp_min_(g_norms, norm_lb_dim)
            torch._foreach_mul_(g, target_norm_dim)
            torch._foreach_div_(g, g_norms)

            # Second dimension
            dots = triton_foreach_sum(torch._foreach_mul(w, g), dim=adim, keepdim=True)
            projs = torch._foreach_div_(dots, p_norm_sq_adim)
            torch._foreach_addcmul_(g, projs, w, value=-1.01)
            g_norms = triton_foreach_norm(g, dim=adim, keepdim=True)
            torch._foreach_clamp_min_(g_norms, norm_lb_adim)
            torch._foreach_mul_(g, target_norm_adim)
            torch._foreach_div_(g, g_norms)

        for j, i in enumerate(idx):
            results[i] = g[j]

    return results


def foreach_flattened_ortho_project(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    inplace: bool = False,
) -> list[torch.Tensor]:
    """
    Orthogonally projects gradient(s) onto the tangent space of parameter(s)
    and rescales to preserve the original gradient norm using torch._foreach ops.
    """
    if not params:
        return []
    w = params
    g = grads
    # Compute dot(w_i, g_i) -- fused foreach dot (grouped persistent launches per
    # dtype/device bucket; falls back to torch.dot per pair for dtypes/devices
    # Triton cannot handle)
    dots = triton_foreach_dot(
        [w_i.reshape(-1) for w_i in w],
        [g_i.reshape(-1) for g_i in g],
    )
    # Compute ||w||^2 + 1e-30 across all tensors in 1 multi-tensor launch
    w_norms = torch._foreach_norm(w, 2)
    w_norm_sq = torch._foreach_mul(w_norms, w_norms)
    torch._foreach_add_(w_norm_sq, 1e-30)
    # proj = dot(w, g) / (||w||^2 + 1e-30)
    projs = torch._foreach_div_(dots, w_norm_sq)
    # Compute ||g||
    g_norms = torch._foreach_norm(g, 2)
    # g_orth = g - w * proj
    w_projs = torch._foreach_mul(w, projs)
    if inplace:
        # Modify g in-place: g <- g - w * proj
        torch._foreach_sub_(g, w_projs)
        g_orth = g
    else:
        g_orth = torch._foreach_sub(g, w_projs)
    # Compute ||g_orth|| + 1e-30 using foreach norms
    g_orth_norms = torch._foreach_norm(g_orth, 2)
    torch._foreach_add_(g_orth_norms, 1e-30)
    # scale = ||g|| / (||g_orth|| + 1e-30)
    scales = torch._foreach_div(g_norms, g_orth_norms)
    # In-place rescale g_orth: g_orth_scaled = g_orth * scale
    torch._foreach_mul_(g_orth, scales)
    return g_orth
