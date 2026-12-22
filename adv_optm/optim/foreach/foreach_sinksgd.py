import torch

import math

from ...util import param_update
from ...util.foreach.fh_cast_util import _foreach_cast_to, _foreach_upcast_grads_for_precision
from ...util.foreach.fh_group import group_by_device_dtype
from ...util.foreach.fh_scaled_optm import foreach_scale_update, _foreach_collect_spectral_vars, foreach_max_abs_normalization

from ...util.foreach.fh_orthograd import _foreach_orthogonalize_gradient
from ...util.foreach.fh_param_update import foreach_apply_parameter_update
from ...util.foreach.fh_sinkhorn import (
    foreach_apply_sr_sinkhorn,
    foreach_apply_oft_sinkhorn,
    foreach_apply_spectral_oft_sinkhorn,
    foreach_get_sinkhorn_wd_scaler,
)
from ...util.foreach.fh_signed_util import foreach_get_signsgd_wd_target
from ...util.foreach.triton import triton_foreach_atan2_, triton_foreach_mean


A = 4 / math.pi


@torch.no_grad()
def foreach_step(self, group: dict) -> None:
    """
    Foreach/multi-tensor optimization step for SinkSGD.
    Uses torch._foreach_* ops where available; falls back to iterative
    list-comprehension style for ops without foreach support.
    """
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
        self._SinkSGD_adv__init_state(p, group)
        momentum_buffers.append(state.get('momentum_buffer', None))

        # Collect anchor for centered_wd (full/float8 modes under foreach). Keep the
        # list aligned with params: None for params without an anchor (e.g.
        # LoRA/OFT params are exempt from centered wd by _init_anchor); the
        # grouping loop below must not skip entries or indices misalign.
        if cwd != 0.0:
            anchors.append(state['anchor_data'] if 'anchor_data' in state else None)

    # Pre-draw SR noise per-param
    sr_noise = None
    if self.stochastic_rounding:
        sr_noise = [
            param_update._get_random_int_for_sr(p) if p.dtype == torch.bfloat16 else None
            for p in params
        ]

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

    _foreach_step(self, group, params, grads, momentum_buffers, anchor_groups,
                  group['lr'], sr_noise)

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
) -> None:
    momentum = group['momentum']
    normed_mt = group.get('normed_momentum', False)
    nesterov = group.get('nesterov', False)
    nesterov_coef = group.get('nesterov_coef', None)
    snr_cond = group.get('snr_cond', False)
    sinkhorn_iterations = group['sinkhorn_iterations']
    orthogonal_sinkhorn = group['orthogonal_sinkhorn']
    oft_sym = group.get('oft_mode', False)
    geometric_wd = group.get('geometric_wd', False)
    cwd = group.get('centered_wd', 0.0)

    # Orthogonalize gradients if needed
    ortho_mode = group.get('orthogonal_gradient', 'disabled')
    grads = _foreach_orthogonalize_gradient(params, grads, ortho_mode)

    # Group tensors by (device, dtype) for foreach ops
    grouped = group_by_device_dtype(params, grads, momentum_buffers, sr_noise)

    for (g_params, g_grads, g_momentum_buffers, g_sr_noise) in grouped.values():
        if len(g_params) == 0:
            continue

        # Separate vector and matrix params
        vec_params, vec_grads, vec_mbufs, vec_sr = [], [], [], []
        mat_params, mat_grads, mat_mbufs, mat_sr = [], [], [], []
        for p, g, mbuf, sn in zip(g_params, g_grads, g_momentum_buffers, g_sr_noise):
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

        # Matrix path
        if mat_params:
            mat_updates, mat_wd_scalers = _foreach_step_matrix(
                self, mat_params, mat_grads, mat_mbufs, group,
                sinkhorn_iterations, orthogonal_sinkhorn,
                momentum, normed_mt, nesterov, nesterov_coef,
                snr_cond, geometric_wd, lr,
            )
            group_anchors = anchor_groups.get(
                (mat_params[0].device, mat_params[0].dtype, False), None) if cwd != 0.0 else None
            foreach_apply_parameter_update(
                self, mat_params, group, mat_updates, lr,
                wd_scaler=mat_wd_scalers,
                anchors=group_anchors if cwd != 0.0 else None,
                random_int_tensors=mat_sr,
            )

        # Vector path
        if vec_params:
            group_anchors = anchor_groups.get(
                (vec_params[0].device, vec_params[0].dtype, True), None) if cwd != 0.0 else None
            vec_updates, vec_wd_targets, vec_cwd_targets = _foreach_step_vector(
                self, vec_params, vec_grads, vec_mbufs, group,
                momentum, normed_mt, nesterov, nesterov_coef,
                snr_cond, geometric_wd, lr, anchors=group_anchors,
            )
            foreach_apply_parameter_update(
                self, vec_params, group, vec_updates, lr,
                wd_target=vec_wd_targets,
                cwd_target=vec_cwd_targets,
                anchors=group_anchors if cwd != 0.0 else None,
                random_int_tensors=vec_sr,
            )


@torch.no_grad()
def _foreach_step_matrix(
    self,
    params,
    grads,
    momentum_buffers,
    group,
    sinkhorn_iterations,
    orthogonal_sinkhorn,
    momentum,
    normed_mt,
    nesterov,
    nesterov_coef,
    snr_cond,
    geometric_wd,
    lr,
):
    """Foreach optimization step for 2D+ matrix parameters."""
    oft_sym = group.get('oft_mode', False)

    # Apply Sinkhorn to gradient if normed_momentum
    if normed_mt:
        # Sinkhorn iterative normalization
        if not oft_sym:
            grads = foreach_apply_sr_sinkhorn(grads, iters=sinkhorn_iterations, params=params, ortho_project=orthogonal_sinkhorn)
        else:
            grads = foreach_apply_oft_sinkhorn(grads, iters=sinkhorn_iterations, params=params, ortho_project=orthogonal_sinkhorn)

    normed_grads = None
    if momentum != 0 and nesterov and normed_mt:
        normed_grads = torch._foreach_abs(momentum_buffers)
        torch._foreach_mul_(normed_grads, grads)

    # Compute SNR conditioning denominators if needed
    vt_row = []
    vt_col = []
    if snr_cond and momentum != 0:
        # Compute buf^2, then mean along each dim. The buf^2 temp stays
        # materialized: the product must round in the buffer dtype for bitwise
        # parity with the reference (buf_2d_sq.mean(dim=...)) on bf16 buffers.
        # The per-tensor triton_vector_mean loop becomes two grouped
        # foreach_mean calls (<=2 launches per dim, same per-row reduction).
        buf_sq = torch._foreach_mul(momentum_buffers, momentum_buffers)
        buf_sq_2d = [b.view(b.shape[0], -1) for b in buf_sq]
        vt_row = triton_foreach_mean(buf_sq_2d, dim=1)
        vt_col = triton_foreach_mean(buf_sq_2d, dim=0)
        del buf_sq

        for v_list in (vt_row, vt_col):
            torch._foreach_sub_(v_list, 1.0)
            torch._foreach_neg_(v_list)
            torch._foreach_clamp_min_(v_list, 1e-30)
        # Keep the RAW (1 - mean(buf^2)) denominators for the geometric_wd
        # scaler: foreach_get_sinkhorn_wd_scaler applies its own sqrt (mirroring
        # get_sinkhorn_wd_scaler, which receives the raw vt from the reference).
        # An earlier in-place rsqrt here corrupted the wd denominators (their
        # exponent went from +1/2 to -1/4); only the SNR preconditioning uses
        # the rsqrt, via separate copies.
        vt_row = [v.unsqueeze(1) for v in vt_row]
        vt_col = [v.unsqueeze(0) for v in vt_col]
        vt_row_pre = torch._foreach_rsqrt(vt_row)
        vt_col_pre = torch._foreach_rsqrt(vt_col)

    # Update momentum buffer
    if momentum != 0:
        torch._foreach_lerp_(momentum_buffers, grads, 1.0 - momentum)

    # Compute update (keep as list for in-place mutation). Under mutate_grads
    # the (dead) grad buffers are reused as the update scratch instead of a
    # full-size clone: raw grads are fully consumed by the normed_grads
    # product / momentum lerp above. Exception: plain nesterov reads grads in
    # its lerp AFTER the clone, so it keeps the separate buffer.
    mutate_grads = group.get('mutate_grads', False)
    if momentum != 0:
        if mutate_grads and not (nesterov and not normed_mt):
            updates = grads
            torch._foreach_copy_(updates, momentum_buffers)
            if nesterov and normed_mt:
                # normed_grads was computed from the pre-update buffer above
                nv_coef = momentum if nesterov_coef is None else nesterov_coef
                torch._foreach_lerp_(updates, normed_grads, 1.0 - nv_coef)
                del normed_grads
        else:
            updates = torch._foreach_clone(momentum_buffers)
            if nesterov and normed_mt:
                # When normed_momentum is True, scale the normalized gradient
                # using empirical buffer magnitude (SNR recovery)
                nv_coef = momentum if nesterov_coef is None else nesterov_coef
                # normed_grads was computed from the pre-update buffer above
                torch._foreach_lerp_(updates, normed_grads, 1.0 - nv_coef)
                del normed_grads
            elif nesterov:
                nv_coef = momentum if nesterov_coef is None else nesterov_coef
                torch._foreach_lerp_(updates, grads, 1.0 - nv_coef)
    else:
        updates = grads if mutate_grads else torch._foreach_clone(grads)

    # SNR conditioning: row/col precondition + atan
    if snr_cond and momentum != 0:
        update_2d = [updates[i].view(updates[i].shape[0], -1) for i, _ in enumerate(params)]
        torch._foreach_mul_(update_2d, vt_row_pre)
        torch._foreach_mul_(update_2d, vt_col_pre)
        torch._foreach_atan_(update_2d)

    # Apply Sinkhorn to update if not normed_momentum
    spectral_sinkhorn_applied = False
    if not normed_mt:
        # Sinkhorn iterative normalization
        if not oft_sym:
            updates = foreach_apply_sr_sinkhorn(updates, iters=sinkhorn_iterations, params=params, ortho_project=orthogonal_sinkhorn)
        else:
            if group.get('spectral_normalization', False):
                updates = foreach_apply_spectral_oft_sinkhorn(self, params, updates, lr, iters=sinkhorn_iterations, ortho_project=orthogonal_sinkhorn)
                spectral_sinkhorn_applied = True
            else:
                updates = foreach_apply_oft_sinkhorn(updates, iters=sinkhorn_iterations, params=params, ortho_project=orthogonal_sinkhorn)

    # Compute geometric_wd scaler if needed
    wd_scalers = None
    if geometric_wd and group["weight_decay"] > 0:
        wd_scalers = foreach_get_sinkhorn_wd_scaler(params, row_denom=vt_row, col_denom=vt_col)

    # Scale updates
    # If spectral normalization was already applied natively in the OFT sinkhorn, skip the scaling block
    if group.get('spectral_normalization', False) and not spectral_sinkhorn_applied:
        u_states, v_states, spectral_targets = _foreach_collect_spectral_vars(self, params, lr)
        updates = foreach_scale_update(params, updates, lr, u_state=u_states, v_state=v_states, target_scale=spectral_targets)
    elif not spectral_sinkhorn_applied:
        scaling = lr
        if snr_cond:
            scaling = scaling * A
        torch._foreach_mul_(updates, scaling)

    return updates, wd_scalers


@torch.no_grad()
def _foreach_step_vector(
    self,
    params,
    grads,
    momentum_buffers,
    group,
    momentum,
    normed_mt,
    nesterov,
    nesterov_coef,
    snr_cond,
    geometric_wd,
    lr,
    anchors=None,
):
    """Foreach optimization step for 1D vector parameters."""
    # Apply sign to gradient if normed_momentum
    if normed_mt:
        torch._foreach_sign_(grads)

    normed_grads = None
    if momentum != 0 and nesterov and normed_mt:
        normed_grads = torch._foreach_abs(momentum_buffers)
        torch._foreach_mul_(normed_grads, grads)

    # Compute SNR conditioning denominator if needed
    denom = None
    if snr_cond and momentum != 0:
        denom = torch._foreach_mul(momentum_buffers, momentum_buffers)
        torch._foreach_sub_(denom, 1.0)
        torch._foreach_neg_(denom)
        torch._foreach_clamp_min_(denom, 1e-30)
        torch._foreach_sqrt_(denom)

    # Update momentum buffer
    if momentum != 0:
        torch._foreach_lerp_(momentum_buffers, grads, 1.0 - momentum)

    # Compute update. Under mutate_grads the (dead) grad buffers are reused
    # as the update scratch instead of a full-size clone (plain nesterov keeps
    # the separate buffer: it reads grads in its lerp after the clone).
    mutate_grads = group.get('mutate_grads', False)
    if momentum != 0:
        if mutate_grads and not (nesterov and not normed_mt):
            updates = grads
            torch._foreach_copy_(updates, momentum_buffers)
            if nesterov and normed_mt:
                nv_coef = momentum if nesterov_coef is None else nesterov_coef
                # normed_grads was computed from the pre-update buffer above
                torch._foreach_lerp_(updates, normed_grads, 1.0 - nv_coef)
                del normed_grads
        else:
            updates = torch._foreach_clone(momentum_buffers)
            if nesterov and normed_mt:
                # When normed_momentum is True, scale the normalized gradient
                # using empirical buffer magnitude (SNR recovery)
                nv_coef = momentum if nesterov_coef is None else nesterov_coef
                # normed_grads was computed from the pre-update buffer above
                torch._foreach_lerp_(updates, normed_grads, 1.0 - nv_coef)
                del normed_grads
            elif nesterov:
                nv_coef = momentum if nesterov_coef is None else nesterov_coef
                torch._foreach_lerp_(updates, grads, 1.0 - nv_coef)
    else:
        updates = grads if mutate_grads else torch._foreach_clone(grads)

    # SNR conditioning: atan2 with denom
    if snr_cond and momentum != 0:
        triton_foreach_atan2_(updates, denom)

    if not normed_mt:
        torch._foreach_sign_(updates)

    # Compute geometric_wd target if needed
    wd_targets = None
    cwd_targets = None
    if geometric_wd and group["weight_decay"] > 0:
        wd_targets = foreach_get_signsgd_wd_target(params, denom=denom)
        # Mirror SinkSGD_adv: centered wd target from (p - anchor) for vectors
        cwd = group.get('centered_wd', 0.0)
        if cwd > 0 and anchors is not None:
            idxs = [i for i in range(len(params)) if anchors[i] is not None]
            if idxs:
                # Dequantize anchors to the param dtype (mirrors the reference's
                # dequantize_anchor(p, state, group, p.dtype)); float8 anchors
                # arrive quantized and torch._foreach needs matching dtypes.
                anc = _foreach_cast_to([anchors[i] for i in idxs],
                                       [params[i].dtype for i in idxs])
                deltas = torch._foreach_sub([params[i] for i in idxs], anc)
                sub = foreach_get_signsgd_wd_target(deltas, denom=denom)
                cwd_targets = [None] * len(params)
                for j, i in enumerate(idxs):
                    cwd_targets[i] = sub[j]

    if group.get('spectral_normalization', False):
        updates = foreach_max_abs_normalization(updates, lr)
    else:
        # Scale updates
        scaling = lr
        if snr_cond:
            scaling = scaling * A
        torch._foreach_mul_(updates, scaling)

    return updates, wd_targets, cwd_targets
