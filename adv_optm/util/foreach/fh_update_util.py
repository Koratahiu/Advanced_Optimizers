import torch

import math

from .triton import triton_foreach_atan2_


def _foreach_get_fisher_wd_scaler(
    group: dict,
    params: list[torch.Tensor],
    denom: list[torch.Tensor],
    atan2: bool = False,
    eps: float | list[torch.Tensor] | tuple[torch.Tensor, ...] | None = None,
) -> tuple | None:
    """Fisher wd scaler (foreach): atan2 branch -> atan2(1, denom)*4/pi; else 1/(denom+eps) with RMS clip. Returns full-shape per-param tensors."""
    if not group.get('fisher_wd', False):
        return None

    if atan2:
        # fills the placeholder buffers (atan2_ overwrites them in place).
        wd_scaler = torch._foreach_zero_([torch.empty_like(d) for d in denom])
        torch._foreach_add_(wd_scaler, 1.0)
        triton_foreach_atan2_(wd_scaler, denom)
        torch._foreach_mul_(wd_scaler, 4.0 / math.pi)
        return wd_scaler

    if eps is not None:
        scaled_denom = torch._foreach_add(denom, eps)
        wd_scaler = torch._foreach_reciprocal_(scaled_denom)
    else:
        wd_scaler = torch._foreach_reciprocal(denom)

    # gw = params * wd_scaler
    gw = torch._foreach_mul(params, wd_scaler)
    # RMS(gw) = norm_2(gw) / sqrt(numel)
    norms = torch._foreach_norm(gw, 2)
    factors = [math.sqrt(p.numel()) for p in params]
    gw_rms = torch._foreach_div_(norms, factors)
    clip_coef = torch._foreach_clamp_min_(gw_rms, 1.0)

    return torch._foreach_div_(wd_scaler, clip_coef)