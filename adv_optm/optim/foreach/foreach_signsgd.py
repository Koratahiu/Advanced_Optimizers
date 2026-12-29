import torch
from torch import Tensor

import math

from ...util import param_update
from ...util.foreach.fh_cast_util import _foreach_upcast_grads_for_precision
from ...util.foreach.fh_group import group_by_device_dtype
from ...util.foreach.fh_scaled_optm import foreach_scale_update, _foreach_collect_spectral_vars, foreach_max_abs_normalization
from ...util.foreach.fh_orthograd import _foreach_orthogonalize_gradient
from ...util.foreach.fh_param_update import foreach_apply_parameter_update
from ...util.foreach.fh_signed_util import (
    _get_random_noise_for_sso_raw,
    _scale_sso_noise,
    apply_stochastic_sign_ as _foreach_apply_stochastic_sign_,
    foreach_get_signsgd_wd_target,
    fill_sso_draws,
    record_sso_draw,
    reserve_sso_draw,
)
from ...util.foreach.triton import triton_foreach_atan2_

A = 4 / math.pi


@torch.no_grad()
def foreach_step(self, group: dict) -> None:
    """Foreach step for SignSGD_adv (torch._foreach_* + Triton)."""
    params = [p for p in group['params'] if p.grad is not None]
    if not params:
        return

    grads = [p.grad for p in params]

    # state_precision 'fp32' accumulates in fp32
    grads = _foreach_upcast_grads_for_precision(grads, group)

    momentum_buffers = []
    anchors = []
    cwd = group.get('centered_wd', 0.0)

    for p in params:
        state = self.state[p]
        self._init_state(p, group)
        momentum = group['momentum']
        if momentum > 0:
            momentum_buffers.append(state['exp_avg'])

        # Collect anchor for centered_wd (full mode only in foreach). Keep the
        # list aligned with params: None for params without an anchor (e.g.
        # LoRA/OFT params are exempt from centered wd by _init_anchor); the
        # grouping loop below must not skip entries or indices misalign.
        if cwd != 0.0:
            anchors.append(state['anchor_data'] if 'anchor_data' in state else None)

    # Group anchors by (device, dtype, is_vector) to match the matrix/vector
    # parameter grouping used by the step functions.
    anchor_groups: dict = {}
    for i, p in enumerate(params):
        is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
        key = (p.device, p.dtype, is_vector)
        if cwd != 0.0:
            if key not in anchor_groups:
                anchor_groups[key] = []
            anchor_groups[key].append(anchors[i])

    # Pre-draw stochastic-rounding and SSO noise BEFORE the batched step,
    # consuming the seeded generator in the reference's per-param order: for
    # each param, the SSO sign/wd/cwd noise first (drawn inside the
    # reference's _step_parameter via apply_stochastic_sign_/
    # get_signsgd_wd_target with noise=None), then the SR int tensor (drawn
    # last inside apply_parameter_update). foreach batches per device/dtype
    # group, so drawing lazily would consume the generator in a different
    # order; pre-drawing keeps RNG consumption matching the non-foreach
    # reference's fresh-noise semantics (no tent-map reuse).
    sso = group.get('stochastic_sign', False)
    geo_wd = group.get('geometric_wd', False) and group['weight_decay'] > 0
    cwd = group.get('centered_wd', 0.0)
    sr_noise = sso_upd = sso_wd = sso_cwd = None
    if self.stochastic_rounding or sso:
        sr_noise = []
        if sso:
            sso_upd, sso_wd, sso_cwd = [], [], []
        # SSO draws reserved in the same per-param order as the SR draws
        # below (generator advanced manually by the draw's philox
        # consumption).
        sso_wd_specs = sso_cwd_specs = None
        sso_upd_raw = sso_wd_raw = sso_cwd_raw = None
        if sso:
            sso_wd_specs, sso_cwd_specs = [], []
            sso_upd_raw, sso_wd_raw, sso_cwd_raw = [], [], []
        for p in params:
            is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
            if sso and not is_vector:
                # Update noise first (reference order), reserved only --
                # drawn in-kernel by the fused stochastic-sign kernel.
                spec = reserve_sso_draw(p)
                if spec is None:
                    t = _get_random_noise_for_sso_raw(p)
                    sso_upd.append(t); sso_upd_raw.append(t)
                else:
                    sso_upd.append(spec); sso_upd_raw.append(None)
                for lst, specs, raw, active in (
                        (sso_wd, sso_wd_specs, sso_wd_raw, geo_wd),
                        (sso_cwd, sso_cwd_specs, sso_cwd_raw,
                         cwd > 0 and 'anchor_data' in self.state[p])):
                    if not active:
                        lst.append(None); specs.append(None); raw.append(None)
                        continue
                    spec = record_sso_draw(p)
                    if spec is None:
                        t = _get_random_noise_for_sso_raw(p)
                        lst.append(t); specs.append(None); raw.append(t)
                    else:
                        lst.append(spec[0]); specs.append(spec); raw.append(None)
            elif sso:
                sso_upd.append(None); sso_upd_raw.append(None)
                sso_wd.append(None); sso_wd_specs.append(None); sso_wd_raw.append(None)
                sso_cwd.append(None); sso_cwd_specs.append(None); sso_cwd_raw.append(None)
            sr_noise.append(
                param_update._get_random_int_for_sr(p)
                if (self.stochastic_rounding and p.dtype == torch.bfloat16)
                else None
            )

    if sso:
        fill_sso_draws(sso_wd_specs)
        fill_sso_draws(sso_cwd_specs)
        _scale_sso_noise(sso_upd_raw)
        _scale_sso_noise(sso_wd_raw)
        _scale_sso_noise(sso_cwd_raw)

    _foreach_step(self, group, params, grads, momentum_buffers, anchor_groups,
                  group['lr'], sr_noise, sso_upd, sso_wd, sso_cwd)

    for p in params:
        self.state[p]['step'] += 1


@torch.no_grad()
def _foreach_step(
    self,
    group: dict,
    params,
    grads,
    momentum_buffers,
    anchor_groups,
    lr,
    sr_noise=None,
    sso_upd=None,
    sso_wd=None,
    sso_cwd=None,
) -> None:
    momentum = group['momentum']
    sso = group.get('stochastic_sign', False)
    normed_mt = group.get('normed_momentum', False)
    nesterov = group.get('nesterov', False)
    nesterov_coef = group.get('nesterov_coef', None)
    snr_cond = group.get('snr_cond', False) and normed_mt and momentum > 0
    geometric_wd = group.get('geometric_wd', False)
    cwd = group.get('centered_wd', 0.0)

    ortho_mode = group.get('orthogonal_gradient', 'disabled')
    grads = _foreach_orthogonalize_gradient(params, grads, ortho_mode)

    grouped = group_by_device_dtype(params, grads, momentum_buffers or None, sr_noise, sso_upd, sso_wd, sso_cwd)

    for (g_params, g_grads, g_momentum_buffers, g_sr_noise, g_nupd, g_nwd, g_ncwd) in grouped.values():
        if len(g_params) == 0:
            continue

        # Separate vector and matrix params
        vec_params, vec_grads, vec_mbufs, vec_sr = [], [], [], []
        mat_params, mat_grads, mat_mbufs, mat_sr, mat_nupd, mat_nwd, mat_ncwd = [], [], [], [], [], [], []
        for p, g, mbuf, sn, nu, nw, nc in zip(g_params, g_grads, g_momentum_buffers, g_sr_noise, g_nupd, g_nwd, g_ncwd):
            is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
            if is_vector:
                vec_params.append(p)
                vec_grads.append(g)
                vec_mbufs.append(mbuf)
                vec_sr.append(sn)
            else:
                mat_params.append(p)
                mat_grads.append(g)
                mat_mbufs.append(mbuf)
                mat_sr.append(sn)
                mat_nupd.append(nu)
                mat_nwd.append(nw)
                mat_ncwd.append(nc)

        if mat_params:
            group_anchors = anchor_groups.get(
                (mat_params[0].device, mat_params[0].dtype, False), None) if cwd != 0.0 else None
            mat_updates, mat_wd_targets, mat_cwd_targets = _foreach_step_sign(
                self, mat_params, mat_grads, mat_mbufs, group,
                momentum, sso, normed_mt, nesterov, nesterov_coef,
                snr_cond, geometric_wd, lr, anchors=group_anchors,
                noise_upd=mat_nupd, noise_wd=mat_nwd, noise_cwd=mat_ncwd,
            )
            foreach_apply_parameter_update(
                self, mat_params, group, mat_updates, lr,
                wd_target=mat_wd_targets,
                cwd_target=mat_cwd_targets,
                anchors=group_anchors if cwd != 0.0 else None,
                random_int_tensors=mat_sr,
            )

        if vec_params:
            group_anchors = anchor_groups.get(
                (vec_params[0].device, vec_params[0].dtype, True), None) if cwd != 0.0 else None
            vec_updates, vec_wd_targets, vec_cwd_targets = _foreach_step_sign(
                self, vec_params, vec_grads, vec_mbufs, group,
                momentum, sso, normed_mt, nesterov, nesterov_coef,
                snr_cond, geometric_wd, lr, anchors=group_anchors,
                is_vector=True,
            )
            foreach_apply_parameter_update(
                self, vec_params, group, vec_updates, lr,
                wd_target=vec_wd_targets,
                cwd_target=vec_cwd_targets,
                anchors=group_anchors if cwd != 0.0 else None,
                random_int_tensors=vec_sr,
            )


@torch.no_grad()
def _foreach_step_sign(
    self,
    params,
    grads,
    momentum_buffers,
    group,
    momentum,
    sso,
    normed_mt,
    nesterov,
    nesterov_coef,
    snr_cond,
    geometric_wd,
    lr,
    anchors=None,
    is_vector: bool = False,
    noise_upd=None,
    noise_wd=None,
    noise_cwd=None,
):
    """Foreach sign step shared by the matrix and vector parameter paths.

    noise_upd/noise_wd/noise_cwd: pre-drawn SSO noise aligned with `params`
    (matrix path only; drawn in foreach_step before the batched step; the
    noise_cwd entries are None for params without an anchor). The reference
    path draws noise per parameter — update noise first, then (geometric_wd)
    the wd-target noise, then (centered_wd) the cwd-target noise —
    consecutively per param, with fresh noise (no tent map); pre-drawing in
    that exact order keeps RNG consumption matching the non-foreach
    reference; application stays batched below. Vector params (is_vector)
    never draw SSO noise in the reference, so they pass no noise and every
    sign short-circuits to the plain sign.
    """
    cwd = group.get('centered_wd', 0.0)

    # Apply sign or stochastic sign to gradient if normed_momentum.
    # Vectors use plain sign: the reference never draws SSO noise for 1D
    # params (apply_stochastic_sign_ short-circuits on is_vector), so no
    # noise may be consumed here either.
    if normed_mt:
        if sso:
            _foreach_apply_stochastic_sign_(grads, noise=noise_upd, is_vector=is_vector)
        else:
            torch._foreach_sign_(grads)

    # Compute SNR conditioning denominators if needed
    denom = None
    if snr_cond and momentum > 0:
        # denom = sqrt(1 - buf^2)
        denom = torch._foreach_mul(momentum_buffers, momentum_buffers)
        torch._foreach_sub_(denom, 1.0)
        torch._foreach_neg_(denom)
        torch._foreach_clamp_min_(denom, 1e-30)
        torch._foreach_sqrt_(denom)

    mutate_grads = group.get('mutate_grads', False)
    if momentum > 0:
        # normed_grads uses the previous buffer (matches the non-foreach path)
        normed_grads = None
        if nesterov and normed_mt:
            nv_coef = momentum if nesterov_coef is None else nesterov_coef
            normed_grads = torch._foreach_abs(momentum_buffers)
            torch._foreach_mul_(normed_grads, grads)
        # Update the momentum buffer; the update is then computed from the fresh buffer
        torch._foreach_lerp_(momentum_buffers, grads, 1.0 - momentum)
        if mutate_grads and not (nesterov and not normed_mt):
            updates = grads
            torch._foreach_copy_(updates, momentum_buffers)
            if nesterov and normed_mt:
                torch._foreach_lerp_(updates, normed_grads, 1.0 - nv_coef)
        else:
            updates = torch._foreach_clone(momentum_buffers)
            if nesterov and normed_mt:
                torch._foreach_lerp_(updates, normed_grads, 1.0 - nv_coef)
            elif nesterov:
                nv_coef = momentum if nesterov_coef is None else nesterov_coef
                torch._foreach_lerp_(updates, grads, 1.0 - nv_coef)
    else:
        updates = grads if mutate_grads else torch._foreach_clone(grads)

    # SNR conditioning: atan2 with denom
    if snr_cond and momentum > 0:
        triton_foreach_atan2_(updates, denom)

    if not normed_mt:
        if sso:
            _foreach_apply_stochastic_sign_(updates, noise=noise_upd, is_vector=is_vector)
        else:
            torch._foreach_sign_(updates)

    # Compute geometric_wd target if needed
    wd_targets = None
    cwd_targets = None
    if geometric_wd and group["weight_decay"] > 0:
        # The non-compiled reference draws FRESH noise for the wd/cwd targets
        # (get_signsgd_wd_target with noise=None); the pre-drawn noise is
        # passed raw (no tent map) so values and RNG consumption both match.
        # Vectors draw no SSO noise: stochastic_sign is gated off for them so
        # the wd target takes the plain-sign path (matching the reference).
        wd_targets = foreach_get_signsgd_wd_target(
            params, denom=denom, stochastic_sign=sso and not is_vector,
            raw_noise=noise_wd, is_vector=is_vector)
        if cwd > 0 and anchors is not None:
            idxs = [i for i in range(len(params)) if anchors[i] is not None]
            if idxs:
                deltas = torch._foreach_sub([params[i] for i in idxs],
                                            [anchors[i] for i in idxs])
                sub = foreach_get_signsgd_wd_target(
                    deltas, denom=denom, stochastic_sign=sso and not is_vector,
                    raw_noise=[noise_cwd[i] for i in idxs] if noise_cwd is not None else None,
                    is_vector=is_vector, inplace=True)
                cwd_targets = [None] * len(params)
                for j, i in enumerate(idxs):
                    cwd_targets[i] = sub[j]

    # Scale updates
    if group.get('spectral_normalization', False):
        if is_vector:
            # Vector params carry no spectral state (init_spectral_norm is
            # gated on is_spectral); the reference's scale_update routes them
            # straight to max-abs normalization.
            updates = foreach_max_abs_normalization(updates, lr)
        else:
            u_states, v_states, spectral_targets = _foreach_collect_spectral_vars(self, params, lr)
            updates = foreach_scale_update(params, updates, lr, u_state=u_states, v_state=v_states, target_scale=spectral_targets)
    else:
        scaling = lr
        if snr_cond:
            scaling = scaling * A
        torch._foreach_mul_(updates, scaling)

    return updates, wd_targets, cwd_targets

