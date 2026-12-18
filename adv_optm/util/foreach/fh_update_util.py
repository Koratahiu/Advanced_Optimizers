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
    """
    Calculates the Fisher weight decay scaler using foreach ops, mirroring
    util.update_util._get_fisher_wd_scaler per parameter:

      - atan2 branch: atan2(stored_scaler, denom) * 4/pi with clip_coef = 1.
        The stored scaler (state['wd_scaler']) is initialized to 1.0 by
        _init_fisher_wd_scaler and never updated, so this is atan2(1.0, denom).
      - else: 1 / (denom + eps), then clip the coefficient so the RMS of
        params * scaler is at least 1.

    eps may be a float or a per-param list of tensors (e.g. adaptive eps).
    Returns full-shape per-param tensors (the reference multiplies them
    elementwise into the decay target via addcmul_).
    """
    if not group.get('fisher_wd', False):
        return None

    if atan2:
        wd_scaler = [torch.ones_like(d) for d in denom]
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