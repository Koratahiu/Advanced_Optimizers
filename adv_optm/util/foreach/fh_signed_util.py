import torch
import math

from .. import param_update
from .triton import triton_foreach_atan2_, triton_foreach_norm


def _get_random_noise_for_sso_raw(source: torch.Tensor) -> torch.Tensor:
    """Raw U[0, 1) draw for Stochastic Sign, without the *2 - 1 transform.
    Draws must stay per-tensor (generator order is parity-critical); the
    transform is applied batched via ``_scale_sso_noise``."""
    device = source.device
    if device not in param_update._generators:
        param_update.set_seed(device)
    generator = param_update._generators[device]
    return torch.rand(
        source.shape,
        device=source.device,
        dtype=source.dtype,
        generator=generator,
    )


def _scale_sso_noise(noises: list) -> None:
    """Apply the U[0, 1) -> U[-1, 1) transform to a list of raw SSO noises
    (None entries untouched) with two batched foreach launches instead of
    one ``mul_`` + ``sub_`` per tensor."""
    keep = [n for n in noises if n is not None]
    if keep:
        torch._foreach_mul_(keep, 2)
        torch._foreach_sub_(keep, 1)

def apply_stochastic_sign_(
        update: list[torch.Tensor],
        noise: list[torch.Tensor] | None,
        is_vector: bool = False
        ) -> tuple[torch.Tensor, ...]:
    """Iterative L-inf stochastic sign: row/col max-normalize, then sign(v + U[-1,1])."""
    if is_vector:
        torch._foreach_sign_(update)
        return update

    # Iterative L-infinity Sinkhorn algorithm for 2D+ matrices
    # Step 1: Row Max (every row max is 1.0, all values <= 1.0)
    R_row = triton_foreach_norm(update, ord=float('inf'), dim=1, keepdim=True)
    torch._foreach_clamp_min_(R_row, 1e-12)
    torch._foreach_div_(update, R_row)

    # Step 2: Col Max (every col max is 1.0 and every row max stays 1.0)
    R_col = triton_foreach_norm(update, ord=float('inf'), dim=0, keepdim=True)
    torch._foreach_clamp_min_(R_col, 1e-12)
    torch._foreach_div_(update, R_col)

    if noise is None:
        # Draw raw U[0, 1) per tensor (generator order preserved), then
        # apply the *2 - 1 transform batched via foreach ops.
        noise = [_get_random_noise_for_sso_raw(u) for u in update]
        _scale_sso_noise(noise)

    # Final stochastic step: sign(v + U[-1, 1])
    torch._foreach_add_(update, noise)
    torch._foreach_sign_(update)
    return update

def foreach_get_signsgd_wd_target(
    params: list[torch.Tensor],
    denom: list[torch.Tensor] | None = None,
    stochastic_sign: bool = False,
    noise: list[torch.Tensor] | None = None,
    is_vector: bool = False,
    raw_noise: list[torch.Tensor] | None = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, ...]:
    """
    Computes a signed weight decay target.

    noise:     noise reused from the update SSO (tent-mapped in place, the
               compiled-path reuse semantics of signed_util.get_signsgd_wd_target).
    raw_noise: pre-drawn fresh noise used as-is (non-compiled reference
               semantics: get_signsgd_wd_target draws its own noise when the
               caller passes none). Takes precedence over noise.
    inplace:   stochastic-sign may mutate ``params`` instead of cloning
               (p_norm read first); only for scratch tensors.
    """
    # p_norm BEFORE any in-place mutation (inplace mutates params)
    p_norm = torch._foreach_norm(params, ord=2)

    if stochastic_sign:
        if raw_noise is not None:
            noise = raw_noise
        elif noise is not None:
            # Uncorrelated "new" uniform noise in [-1, 1) without calling RNG again.
            # This uses the chaotic Tent Map: f(x) = 2|x| - 1.
            torch._foreach_abs_(noise)
            torch._foreach_mul_(noise, 2)
            torch._foreach_sub_(noise, 1)
        so_params = params if inplace else torch._foreach_clone(params)
        wd_target = apply_stochastic_sign_(so_params, noise, is_vector)
    else:
        wd_target = torch._foreach_sign(params)

    if denom:
        triton_foreach_atan2_(wd_target, denom)
        target_norm = torch._foreach_norm(wd_target, ord=2)
        # Shape-derived lower bound (matches signed_util.get_signsgd_wd_target's
        # 1/sqrt(numel) clamp; a fixed 1e-8 would diverge for large matrices).
        lb = [1.0 / math.sqrt(p.numel()) for p in params]
        torch._foreach_clamp_min_(target_norm, lb)
    else:
        target_norm = [math.sqrt(p.numel()) for p in params]

    # Scale the target so it match L2 wd strength
    torch._foreach_div_(p_norm, target_norm)
    torch._foreach_mul_(wd_target, p_norm)

    return wd_target
