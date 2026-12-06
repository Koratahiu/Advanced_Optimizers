import torch
import math

def _orthogonalize_gradient(p: torch.Tensor, grad: torch.Tensor, mode: str) -> torch.Tensor:
    """
    Projects the gradient `grad` to be orthogonal to the parameter `p`.
    Supports three modes: 'flattened' (vectorized), 'iterative' (matrix-wise),
    and 'per_row' (row-wise single pass).
    """
    if mode == 'disabled':
        return grad
    elif mode == 'flattened':
        return flattened_ortho_project(p, grad)
    elif mode == 'iterative':
        return iterative_ortho_project(p, grad, iters=3)
    elif mode == 'per_row':
        return per_row_ortho_project(p, grad)
    else:
        raise ValueError(
            f"Unknown orthogonal_gradient mode {mode!r}. "
            "Expected one of: 'disabled', 'flattened', 'iterative', 'per_row'."
        )

def flattened_ortho_project(p: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """
    Projects the flattened gradient `grad` to be orthogonal to the flattened parameter `p`.
    Modified from:
    https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability/blob/720d2444df12b851d6cb417ab08cf125c822b2ae/orthograd.py
    """
    original_shape = grad.shape
    original_dtype = grad.dtype
    w = p.view(-1).float()
    g = grad.view(-1).float()
    w_norm_sq = torch.dot(w, w).add_(1e-30)
    proj = torch.dot(w, g) / w_norm_sq
    g_orth = g.sub(w * proj)
    g_norm = g.norm(2)
    g_orth_norm = g_orth.norm(2).add_(1e-30)
    g_orth_scaled = g_orth * (g_norm / g_orth_norm)
    return g_orth_scaled.view(original_shape).to(original_dtype)


def per_row_ortho_project(p: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """
    Row-wise OrthoGrad: projects each row of the gradient to be orthogonal
    to the corresponding row of the parameter matrix in a single pass.
    The original per-row magnitude of the gradient is preserved after the
    projection. Falls back to flattened OrthoGrad for 1D parameters.
    """
    is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
    if is_vector:
        return flattened_ortho_project(p, grad)

    original_shape = grad.shape
    original_dtype = grad.dtype

    grad_2d = grad.view(grad.shape[0], -1).float()
    param_2d = p.view(p.shape[0], -1).float()

    # Magnitude Preservation (per row): capture pre-projection norms first
    norm_lb = 1 / math.sqrt(grad_2d.shape[1])
    target_norm = grad_2d.norm(p=2, dim=1, keepdim=True).clamp_min_(norm_lb)

    # Per-row projection: g_i = g_i - (p_i * <p_i, g_i> / ||p_i||^2)
    p_norm_sq = torch.sum(param_2d * param_2d, dim=1, keepdim=True).add_(1e-30)
    dot_prod = torch.sum(param_2d * grad_2d, dim=1, keepdim=True)
    proj = dot_prod / p_norm_sq
    grad_2d.addcmul_(proj, param_2d, value=-1.0)

    g_orth_norm = grad_2d.norm(p=2, dim=1, keepdim=True).clamp_min_(norm_lb)
    grad_2d.mul_(target_norm / g_orth_norm)

    return grad_2d.view(original_shape).to(original_dtype)


def iterative_ortho_project(p: torch.Tensor, grad: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """
    Applies iterative alternating orthogonal projection to a 2D matrix.
    Projects the grad to be orthogonal to the parameter matrix along
    rows and columns sequentially, alternating dimensions.
    Inspired from Sinkhorn algorithm, 2-3 iterations is enough to converge
    to cosine similarity of -1e4 to -1e-6 for every row/col (semi orthogonal).
    """
    # 1D Vector Case fallback to the standard OrthoGrad
    is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
    if is_vector:
        return flattened_ortho_project(p, grad)

    original_shape = grad.shape

    # 2D+ Matrix Case
    grad_2d = grad.view(grad.shape[0], -1)
    param_2d = p.view(p.shape[0], -1)

    m, n = grad_2d.shape

    # Dynamically determine the order based on aspect ratio
    row_first = m > n
    dim = 0 if row_first else 1

    p_norm_sq_dim = torch.sum(param_2d * param_2d, dim=dim, keepdim=True).add_(1e-30)
    p_norm_sq_adim = torch.sum(param_2d * param_2d, dim=1-dim, keepdim=True).add_(1e-30)
    norm_lb_dim = 1 / math.sqrt(grad_2d.shape[dim])
    target_norm_dim = grad_2d.norm(p=2, dim=dim, keepdim=True).clamp_min_(norm_lb_dim)
    norm_lb_adim = 1 / math.sqrt(grad_2d.shape[1-dim])
    target_norm_adim = grad_2d.norm(p=2, dim=1-dim, keepdim=True).clamp_min_(norm_lb_adim)

    for _ in range(iters):
        # First dimension
        grad_2d = _ortho_normed_dim(param_2d, grad_2d, p_norm_sq_dim, dim,target_norm_dim, norm_lb_dim)
        # Second dimension
        grad_2d = _ortho_normed_dim(param_2d, grad_2d, p_norm_sq_adim, 1 - dim, target_norm_adim, norm_lb_adim)

    return grad_2d.view(original_shape)


def _ortho_normed_dim(
    p_2d: torch.Tensor, 
    grad_2d: torch.Tensor, 
    p_norm_sq: torch.Tensor, 
    dim: int, 
    target_norm: torch.Tensor, 
    norm_lb: float
) -> torch.Tensor:
    """
    Projects the grad to be orthogonal to p along 'dim' and restores 
    the original pre-computed magnitude of that dimension.
    """
    # Project: g_orth = g - (p * <p, g> / ||p||^2)
    dot_prod = torch.sum(p_2d * grad_2d, dim=dim, keepdim=True)
    proj = dot_prod / p_norm_sq

    # In-place subtraction: grad_2d = grad_2d - (proj * p_2d)
    # Standard gamma is -1, but -1.01 proved to converge faster
    grad_2d.addcmul_(proj, p_2d, value=-1.01)

    # Magnitude Preservation
    g_orth_norm = grad_2d.norm(p=2, dim=dim, keepdim=True).clamp_min_(norm_lb)
    scale_factor = target_norm / g_orth_norm
    return grad_2d.mul_(scale_factor)
