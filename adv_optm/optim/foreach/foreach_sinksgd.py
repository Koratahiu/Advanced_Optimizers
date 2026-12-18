import torch

import math

from ...util.foreach.fh_scaled_optm import foreach_scale_update, _foreach_collect_spectral_vars, foreach_max_abs_normalization

from ...util.foreach.fh_orthograd import _foreach_orthogonalize_gradient
from ...util.foreach.fh_param_update import foreach_apply_parameter_update, foreach_precompute_sr_noise
from ...util.foreach.fh_sinkhorn import (
    foreach_apply_sr_sinkhorn,
    foreach_apply_oft_sinkhorn,
    foreach_apply_spectral_oft_sinkhorn,
    foreach_get_sinkhorn_wd_scaler,
)
from ...util.foreach.fh_signed_util import foreach_get_signsgd_wd_target
from ...util.foreach.triton import triton_foreach_atan2_, triton_vector_mean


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

    momentum_buffers = []
    state_steps = []
    anchors = []
    cwd = group.get('centered_wd', 0.0)

    for p in params:
        state = self.state[p]
        self._SinkSGD_adv__init_state(p, group)
        momentum_buffers.append(state.get('momentum_buffer', None))
        state['step'] += 1
        state_steps.append(torch.tensor(state['step']))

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

    lr = torch.as_tensor(group['lr']) if group.get('compiled_optimizer', False) else group['lr']

    # Pre-generate stochastic-rounding noise OUTSIDE the compiled region
    # (Generator ops are not fullgraph-compile friendly), in param order so
    # RNG consumption matches the non-foreach reference.
    sr_noise = foreach_precompute_sr_noise(self, params)

    if group.get('compiled_optimizer', False):
        self._compiled_foreach_step = torch.compile(
            _foreach_step,
            fullgraph=True,
            dynamic=False
        )
        foreach_step_fn = self._compiled_foreach_step
    else:
        foreach_step_fn = _foreach_step

    foreach_step_fn(self, group, params, grads, momentum_buffers, state_steps, anchor_groups, lr, sr_noise)


@torch.no_grad()
def _foreach_step(
    self,
    group: dict,
    params,
    grads,
    momentum_buffers,
    state_steps,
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
    grouped = _group_by_device_dtype(params, grads, momentum_buffers, state_steps, sr_noise)

    for (g_params, g_grads, g_momentum_buffers, g_steps, g_sr_noise) in grouped.values():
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
                self, mat_params, mat_grads, mat_mbufs, g_steps, group,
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
                self, vec_params, vec_grads, vec_mbufs, g_steps, group,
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
    state_steps,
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
        # Compute buf^2, then mean along each dim
        buf_sq = torch._foreach_mul(momentum_buffers, momentum_buffers)
        for i, b_sq in enumerate(buf_sq):
            b_sq_2d = b_sq.view(b_sq.shape[0], -1)
            vt_row.append(triton_vector_mean(b_sq_2d, dim=1))
            vt_col.append(triton_vector_mean(b_sq_2d, dim=0))
        del buf_sq

        for v_list in (vt_row, vt_col):
            torch._foreach_sub_(v_list, 1.0)
            torch._foreach_neg_(v_list)
            torch._foreach_clamp_min_(v_list, 1e-30)
            torch._foreach_rsqrt_(v_list)
        vt_row = [v.unsqueeze_(1) for v in vt_row]
        vt_col = [v.unsqueeze_(0) for v in vt_col]

    # Update momentum buffer
    if momentum != 0:
        torch._foreach_lerp_(momentum_buffers, grads, 1.0 - momentum)

    # Compute update (keep as list for in-place mutation)
    if momentum != 0:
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
        updates = torch._foreach_clone(grads)

    # SNR conditioning: row/col precondition + atan
    if snr_cond and momentum != 0:
        update_2d = [updates[i].view(updates[i].shape[0], -1) for i, _ in enumerate(params)]
        torch._foreach_mul_(update_2d, vt_row)
        torch._foreach_mul_(update_2d, vt_col)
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
    state_steps,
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

    # Compute update
    if momentum != 0:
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
        updates = torch._foreach_clone(grads)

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
            valid = [(i, params[i] - anchors[i]) for i in range(len(params)) if anchors[i] is not None]
            if valid:
                idxs = [i for i, _ in valid]
                deltas = [d for _, d in valid]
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


def _group_by_device_dtype(params, grads, momentum_buffers, state_steps, sr_noise=None):
    """Groups tensors by (device, dtype) for foreach operations."""
    groups: dict = {}
    for i in range(len(params)):
        key = (params[i].device, params[i].dtype)
        if key not in groups:
            groups[key] = [[], [], [], [], []]
        groups[key][0].append(params[i])
        groups[key][1].append(grads[i])
        groups[key][2].append(momentum_buffers[i])
        groups[key][3].append(state_steps[i])
        groups[key][4].append(sr_noise[i] if sr_noise is not None else None)
    return groups
