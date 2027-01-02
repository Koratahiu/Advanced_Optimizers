import torch
import math

from .. import param_update
from .triton import (
    triton_foreach_atan2_,
    triton_foreach_norm,
    triton_foreach_sso_noise_,
    triton_foreach_stochastic_sign_,
)
from .triton.fh_philox import extract_philox_draws, philox_draw_advance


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


def reserve_sso_draw(p: torch.Tensor):
    """Reserve one SSO draw from ``p``'s device generator, advancing the
    generator by the draw's philox consumption (so interleaved SR draws
    via ``torch.randint`` start at the right offset). Returns
    ``(seed, counter)`` -- the draw is generated in-kernel by
    ``triton_foreach_stochastic_sign_`` (no noise buffer materialized,
    like the bf16 SR path) -- or ``None`` if ``p`` is not
    philox-eligible (non-CUDA / fp64) -- fall back to a raw draw."""
    if not p.is_cuda or p.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    gen = param_update.get_generator(p.device)
    seed_t, offset_t, _ = gen.philox_state(0)
    ctr = int(offset_t.item()) // 4
    gen.set_offset(4 * (ctr + philox_draw_advance(p.numel(), p.device)))
    return (int(seed_t.item()), ctr)


def reserve_sr_draw(p: torch.Tensor):
    """Reserve one bf16 stochastic-rounding int draw (``torch.randint``
    philox consumption) for ``p`` WITHOUT materializing the noise tensor:
    the fused SR kernel draws it in registers from the returned
    ``(seed, counter)``. Identical philox advance to ``reserve_sso_draw``
    (a ``numel``-sized draw), so it slots into the same per-param
    generator-order contract; ``None`` when ``p`` is not philox-eligible.
    """
    return reserve_sso_draw(p)


_PHILIX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def reserve_draws(ts: list[torch.Tensor]) -> list:
    """Reserve one philox draw per eligible ``ts[i]`` in LIST ORDER with a
    single generator read per device (vs one ``philox_state().item()`` sync
    per param in ``reserve_sso_draw``). Returns ``(seed, counter)`` per
    entry, ``None`` for non-philox-eligible entries (caller falls back to a
    raw draw). Only safe when nothing else consumes the generator between
    the calls -- callers must have finished any state-init draws first.
    """
    idx = [i for i, t in enumerate(ts)
           if t.is_cuda and t.dtype in _PHILIX_DTYPES]
    out: list = [None] * len(ts)
    if not idx:
        return out
    seeds, counters = extract_philox_draws(
        [ts[i].numel() for i in idx],
        [ts[i].device for i in idx],
        param_update.get_generator,
    )
    for k, i in enumerate(idx):
        out[i] = (seeds[k], counters[k])
    return out


def record_sso_draw(p: torch.Tensor):
    """Reserve one SSO draw and allocate a fresh contiguous ``buffer`` to
    be filled by ``fill_sso_draws`` (for noise consumed as tensors, e.g.
    the wd/cwd targets). Returns ``(buffer, seed, counter)`` or ``None``
    if ``p`` is not philox-eligible."""
    r = reserve_sso_draw(p)
    if r is None:
        return None
    return (torch.empty(p.shape, device=p.device, dtype=p.dtype), r[0], r[1])


def fill_sso_draws(specs: list) -> None:
    """Fill buffers recorded by ``record_sso_draw`` with U[-1, 1) SSO
    noise (``*2 - 1`` folded in-kernel, bitwise vs ``.mul_(2).sub_(1)``)
    in one grouped launch per (device, dtype) bucket. ``None`` entries
    (vector params / raw fallback) are untouched."""
    keep = [s for s in specs if s is not None]
    if keep:
        triton_foreach_sso_noise_([s[0] for s in keep], [s[1] for s in keep],
                                  [s[2] for s in keep])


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
    """Iterative L-inf stochastic sign: row/col max-normalize, then
    sign(v + U[-1,1]). ``noise`` entries are ``(seed, counter)`` specs
    (reserved by ``reserve_sso_draw``; drawn in-kernel) or pre-drawn
    noise tensors; ``None`` entries never draw. With ``noise=None`` the
    draws are reserved lazily in generator order."""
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
        # Lazy draws in generator order (reserve/draw per tensor, so
        # interleaved philox and raw draws consume the generator in the
        # reference's order)
        specs, raw = [], []
        for u in update:
            s = reserve_sso_draw(u)
            if s is None:
                specs.append(None)
                raw.append(_get_random_noise_for_sso_raw(u))
            else:
                specs.append(s)
                raw.append(None)
        philox_idx = [i for i, s in enumerate(specs) if s is not None]
        if philox_idx:
            triton_foreach_stochastic_sign_(
                [update[i] for i in philox_idx],
                seed=[specs[i][0] for i in philox_idx],
                counters=[specs[i][1] for i in philox_idx],
            )
        raw_idx = [i for i, r in enumerate(raw) if r is not None]
        if raw_idx:
            raw_keep = [raw[i] for i in raw_idx]
            _scale_sso_noise(raw_keep)
            torch._foreach_add_([update[i] for i in raw_idx], raw_keep)
            torch._foreach_sign_([update[i] for i in raw_idx])
    else:
        # Pre-reserved draws (``(seed, counter)`` specs) and/or pre-drawn
        # noise tensors: one fused launch per mode -- draw + add + sign
        # in-kernel, no separate add/sign passes.
        spec_idx = [i for i, n in enumerate(noise) if isinstance(n, tuple)]
        if spec_idx:
            triton_foreach_stochastic_sign_(
                [update[i] for i in spec_idx],
                seed=[noise[i][0] for i in spec_idx],
                counters=[noise[i][1] for i in spec_idx],
            )
        tens_idx = [i for i, n in enumerate(noise) if isinstance(n, torch.Tensor)]
        if tens_idx:
            triton_foreach_stochastic_sign_(
                [update[i] for i in tens_idx],
                noise=[noise[i] for i in tens_idx],
            )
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
