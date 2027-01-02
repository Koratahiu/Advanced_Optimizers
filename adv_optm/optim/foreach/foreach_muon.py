"""Foreach (multi-tensor) step for Muon_adv / AdaMuon_adv.

Mirrors the per-parameter reference path (``step_parameter`` /
``_muon_step_parameter``) while fusing the elementwise ops with
``torch._foreach_*`` and the Newton-Schulz iteration with grouped
``triton_foreach_baddbmm`` launches (see ``util/foreach/fh_newton_schulz``).
"""

import math

import torch

from ...util.scaled_optm import scale_eps
from ...util.foreach.fh_signed_util import reserve_sr_draw
from ...util.state_util import get_state
from ...util.foreach.fh_cast_util import _foreach_cast_to, _foreach_upcast_grads_for_precision
from ...util.foreach.fh_orthograd import _foreach_orthogonalize_gradient
from ...util.foreach.fh_newton_schulz import foreach_newton_schulz
from .foreach_aux_adam import foreach_step as _foreach_step_aux_adam
from ...util.foreach.fh_param_update import foreach_apply_parameter_update
from ...util.foreach.fh_scaled_optm import _foreach_collect_spectral_vars, foreach_scale_update
from ...util.foreach.triton import (triton_foreach_adam_scale_, triton_foreach_atan2_,
                                   triton_foreach_mean)

# AdaMuon atan2 scaling constant
A = 4 / math.pi


@torch.no_grad()
def foreach_step(self, group: dict) -> None:
    """Foreach step for Muon/AdaMuon: ``is_muon`` params run the fused pipeline; aux-AdamW runs the shared foreach Adam core."""
    params = [p for p in group['params'] if p.grad is not None]
    if not params:
        return

    cwd = group.get('centered_wd', 0.0)
    sr = getattr(self, 'stochastic_rounding', False)
    anchors: list = [None] * len(params)
    anchor_refs: list = [None] * len(params)
    sr_specs: list = [None] * len(params)

    # Per-param prep in ORIGINAL param order: init state, collect the
    # centered-wd anchor, reserve the SR draw. The reference interleaves
    # these draws per param (init_state may draw spectral power-iteration
    # vectors; SR noise is drawn inside apply_parameter_update), so the
    # foreach path must consume the seeded generator in the same order.
    # The SR reservation is host-side only (philox seed/counter); the fused
    # kernel generates the noise in registers.
    for i, p in enumerate(params):
        self._init_state(p, group)
        if cwd != 0.0 and 'anchor_data' in self.state[p]:
            anchor_refs[i] = self.state[p]['anchor_data']
        if sr and p.dtype == torch.bfloat16:
            sr_specs[i] = reserve_sr_draw(p)

    # Batched anchor dtype cast: one foreach copy per device bucket
    if cwd != 0.0:
        anchor_idx = [i for i in range(len(params)) if anchor_refs[i] is not None]
        if anchor_idx:
            dev_buckets: dict = {}
            for i in anchor_idx:
                dev_buckets.setdefault(params[i].device, []).append(i)
            for idxs in dev_buckets.values():
                dtypes = [
                    torch.float32 if (params[i].dtype == torch.bfloat16 and sr) else params[i].dtype
                    for i in idxs
                ]
                cast = _foreach_cast_to([anchor_refs[i] for i in idxs], dtypes)
                for i, x in zip(idxs, cast):
                    anchors[i] = x

    muon_idx = [i for i, p in enumerate(params) if self.state[p]['is_muon']]
    adam_idx = [i for i, p in enumerate(params) if not self.state[p]['is_muon']]

    if adam_idx and self.kourkoutas_helper is not None:
        # Accumulate the aux-Adam params' raw grads for the next prepare_step,
        # before the aux core upcasts/orthonormalizes them. Gate on the helper
        # (not the group flag: _init_state flips it for muon params).
        self.kourkoutas_helper.accumulate(
            [params[i] for i in adam_idx],
            [params[i].grad for i in adam_idx])
    if adam_idx:
        _foreach_step_adam(self, group, [params[i] for i in adam_idx],
                           [sr_specs[i] for i in adam_idx],
                           [anchors[i] for i in adam_idx])

    if muon_idx:
        _foreach_step_muon(self, group,
                           [params[i] for i in muon_idx],
                           [sr_specs[i] for i in muon_idx],
                           [anchors[i] for i in muon_idx])


@torch.no_grad()
def _foreach_step_adam(self, group: dict, params: list, sr_specs: list,
                       anchors: list) -> None:
    """Aux-AdamW subset: shared foreach Adam core (adam_* keys, no normed_momentum)."""
    _foreach_step_aux_adam(self, group, params, sr_specs, anchors)


@torch.no_grad()
def _foreach_step_muon(self, group: dict, params: list, sr_specs: list,
                       anchors: list) -> None:
    """Fully fused foreach muon step for the muon subset of a group."""
    states = [self.state[p] for p in params]
    grads = [p.grad for p in params]

    is_adamuon = 'betas' in group
    beta1 = group['betas'][0] if is_adamuon else group['beta1']
    beta2 = group['betas'][1] if is_adamuon else None
    nesterov = group['nesterov']
    nesterov_coef = group.get('nesterov_coef', None)
    lr = group['lr']
    mutate_grads = group.get('mutate_grads', False)

    for p in params:
        if p.dim() < 2:
            raise ValueError(
                "foreach muon path requires muon params with ndim >= 2 (got a "
                f"{p.dim()}D param {tuple(p.shape)})."
            )

    # state_precision 'fp32' upcast
    grads = _foreach_upcast_grads_for_precision(grads, group)

    if group.get('approx_mars', False):
        # Batched MARS-M: correction = (g - last) * factor + g, then
        # last.copy_(g) -- one _foreach_* launch per op instead of 4 per tensor.
        # (correction is a fresh tensor, so copying last after it is safe.)
        mars_factor = group['mars_gamma'] * beta1 / (1.0 - beta1)
        last_grads = [states[i]['last_grad'] for i in range(len(params))]
        corrections = torch._foreach_sub(grads, last_grads)
        torch._foreach_mul_(corrections, mars_factor)
        torch._foreach_add_(corrections, grads)
        torch._foreach_copy_(last_grads, grads)
        grads = corrections

    grads = _foreach_orthogonalize_gradient(params, grads, group.get('orthogonal_gradient', 'disabled'))

    # Momentum + nesterov, bucketed by (device, dtype) for homogeneous foreach ops
    actual_precision = group['actual_state_precision']
    mt_bufs = [get_state(st, 'momentum_buffer', actual_precision) for st in states]
    nv_coef = beta1 if nesterov_coef is None else nesterov_coef

    updates: list = [None] * len(params)
    buckets: dict = {}
    for i in range(len(params)):
        buckets.setdefault((params[i].device, params[i].dtype), []).append(i)
    for idxs in buckets.values():
        g_mts = [mt_bufs[i] for i in idxs]
        g_grads = [grads[i] for i in idxs]
        torch._foreach_lerp_(g_mts, g_grads, 1.0 - beta1)

        if nesterov:
            u = g_grads if mutate_grads else torch._foreach_clone(g_grads)
            torch._foreach_lerp_(u, g_mts, nv_coef)
        elif mutate_grads:
            u = g_grads
            torch._foreach_copy_(u, g_mts)
        else:
            u = torch._foreach_clone(g_mts)
        for j, i in enumerate(idxs):
            updates[i] = u[j]

    # AdaMuon update geometry (Lion-K auto-projection), applied before the
    # flatten-to-2D like the reference
    if is_adamuon:
        _foreach_auto_projection(updates, params, group)

    # Flatten to 2-D (conv/4-D params -> (O, C*H*W) views), then Newton-Schulz
    flats = [u.flatten(1) for u in updates]
    ns_outs = foreach_newton_schulz(
        flats,
        steps=group['ns_steps'],
        eps=group['ns_eps'],
        coeffs=group['ns_coeffs'],
        cns=group['accelerated_ns'],
        cns_a_bound=group['cns_a_bound'],
    )

    # NorMuon (both variants)
    if group.get('normuon_variant', False):
        nbeta2 = beta2 if is_adamuon else group['beta2_normuon']
        neps = group['eps'] if is_adamuon else group['normuon_eps']
        v_list = [st['normuon_v'] for st in states]
        msu = triton_foreach_mean(ns_outs, dim=1, dtype=v_list[0].dtype, square=True)
        torch._foreach_lerp_(v_list, msu, 1.0 - nbeta2)
        den = torch._foreach_sqrt(v_list)
        torch._foreach_add_(den, [neps] * len(ns_outs))
        torch._foreach_div_(ns_outs, [d.unsqueeze(1) for d in den])
        # free the full-size scratch before the apply peak below
        del msu, den

    # AdaMuon second moment + adaptive scaling
    if is_adamuon and not group.get('normuon_variant', False):
        _foreach_adamuon_second_moment(self, group, states, params, ns_outs, beta2)

    if is_adamuon:
        step_scale = lr * A if group['use_atan2'] and not group.get('normuon_variant', False) else lr
    else:
        step_scale = lr

    if group.get('spectral_normalization', False):
        u_states, v_states, spectral_target = _foreach_collect_spectral_vars(self, params, lr)
        ns_outs = foreach_scale_update(params, ns_outs, lr,
                                       u_state=u_states, v_state=v_states,
                                       target_scale=spectral_target)
    else:
        _foreach_rms_adjustment(ns_outs, step_scale, group.get('rms_rescaling', True))

    ns_outs = [u.reshape(p.shape) for u, p in zip(ns_outs, params)]

    foreach_apply_parameter_update(self, params, group, ns_outs, lr,
                                   sr_specs=sr_specs,
                                   anchors=anchors if group.get('centered_wd', 0.0) != 0.0 else None)


@torch.no_grad()
def _foreach_auto_projection(updates: list, params: list, group: dict) -> None:
    """foreach mirror of Muon_util._auto_projection_for_adamuon: p=1 sign
    (foreach sign_), p=2 no-op, general p per param."""
    auto = group.get('auto_projection', False)
    base_p = group.get('kappa_p', 1.0)
    kappas = [2.0 if (auto and p.ndim >= 4) else base_p for p in params]
    for k in sorted(set(kappas)):
        idx = [i for i, kp in enumerate(kappas) if kp == k]
        if k == 1.0:
            torch._foreach_sign_([updates[i] for i in idx])
        elif k == 2.0:
            continue  # spherical: no-op (Newton-Schulz normalizes it)
        else:
            # General p: direction = sign(x) * |x|^(p-1), renormalized by
            # ||x||_p^(p-1) -- batched, mirroring foreach_lion's general-p path.
            sub = [updates[i] for i in idx]
            sgn = torch._foreach_sign(sub)
            absx = torch._foreach_abs(sub)
            torch._foreach_pow_(absx, k - 1.0)
            torch._foreach_mul_(sgn, absx)
            den = torch._foreach_norm(sub, k)
            torch._foreach_pow_(den, k - 1.0)
            torch._foreach_clamp_min_(den, 1e-12)
            torch._foreach_div_(sgn, den)
            for j, i in enumerate(idx):
                updates[i] = sgn[j]


@torch.no_grad()
def _foreach_adamuon_second_moment(self, group: dict, states: list, params: list,
                                   updates: list, beta2: float) -> None:
    """AdaMuon second-momentum update + adaptive scaling, mirroring the
    reference's non-factored ``second_momentum_buffer`` branch in-place."""
    actual_precision = group['actual_state_precision']
    vts = [get_state(st, 'second_momentum_buffer', actual_precision) for st in states]

    # Reshape updates to the original param shape (the reference's .view)
    updates[:] = [u.reshape(p.shape) for u, p in zip(updates, params)]

    # v_t update + denom/scaling, bucketed by (device, v dtype) for foreach ops
    vbuckets: dict = {}
    for i, v in enumerate(vts):
        vbuckets.setdefault((v.device, v.dtype), []).append(i)
    for idxs in vbuckets.values():
        g_vts = [vts[i] for i in idxs]
        torch._foreach_mul_(g_vts, beta2)
        g_upd = [updates[i] for i in idxs]
        torch._foreach_addcmul_(g_vts, g_upd, g_upd, value=1.0 - beta2)

        # fused denom+scale (fh_adam_scale): denom = sqrt(v)/1.0 [+eps], then
        # update/denom (or atan2)
        use_atan2 = group['use_atan2']
        fused = all(
            u.is_cuda and v.is_cuda and u.is_contiguous()
            and u.dtype == v.dtype
            and u.dtype in (torch.float32, torch.bfloat16, torch.float16)
            for u, v in zip(g_upd, g_vts)
        )
        if fused:
            eps_list = ([0.0] * len(idxs) if use_atan2
                        else [scale_eps(group['eps'], params[i]) for i in idxs])
            triton_foreach_adam_scale_(
                g_upd, g_upd, g_vts,
                [1.0] * len(idxs), eps_list, [1.0] * len(idxs),
                use_atan2,
            )
        else:
            g_den = torch._foreach_sqrt(g_vts)
            if use_atan2:
                # update.atan2_(denom)
                triton_foreach_atan2_(g_upd, g_den)
            else:
                # denom.sqrt_().add_(adaptive_eps); update.div_(denom).
                eps_list = [scale_eps(group['eps'], params[i]) for i in idxs]
                torch._foreach_add_(g_den, eps_list)
                torch._foreach_div_(g_upd, g_den)


@torch.no_grad()
def _foreach_rms_adjustment(updates: list, lr: float, rms_rescaling: bool) -> None:
    """foreach mirror of Muon_util.rms_adjustment (in-place)."""
    if rms_rescaling:
        # RMS-aligned rescaling: target RMS 0.2 (Adam value)
        buckets: dict = {}
        for i, u in enumerate(updates):
            buckets.setdefault((u.device, u.dtype), []).append(i)
        for idxs in buckets.values():
            g_upd = [updates[i] for i in idxs]
            norms = torch._foreach_norm(g_upd, 2)
            torch._foreach_clamp_min_(norms, 1e-8)
            torch._foreach_reciprocal_(norms)
            torch._foreach_mul_(
                norms, [lr * 0.2 * math.sqrt(updates[i].numel()) for i in idxs])
            torch._foreach_mul_(g_upd, norms)
    else:
        # Original Muon scaling
        scaling = [lr * math.sqrt(max(1, u.size(-2) / u.size(-1))) for u in updates]
        torch._foreach_mul_(updates, scaling)