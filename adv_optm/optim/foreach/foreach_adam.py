import torch

import math

from ...util.scaled_optm import scale_eps
from ...util.foreach.fh_group import group_by_device_dtype
from ...util.foreach.fh_cast_util import _foreach_upcast_grads_for_precision
from ...util.foreach.fh_scaled_optm import foreach_scale_update, _foreach_collect_spectral_vars

from ...util.foreach.fh_orthograd import _foreach_orthogonalize_gradient
from ...util.foreach.fh_param_update import foreach_apply_parameter_update
from ...util.foreach.fh_update_util import _foreach_get_fisher_wd_scaler
from ...util.foreach.triton import triton_foreach_atan2_, triton_foreach_adam_scale_

# A/B switch for the fused adaptive-scaling kernel (debug/parity tooling).
_FUSE_ADAM_SCALE = True

A = 4 / math.pi

@torch.no_grad()
def foreach_step(self, group: dict) -> None:
    """
    Foreach/multi-tensor optimization step.
    Uses torch._foreach_* ops where available; falls back to iterative
    list-comprehension style for ops without foreach support.
    """
    params = [p for p in group['params'] if p.grad is not None]
    if not params:
        return

    grads = [p.grad for p in params]

    # state_precision 'fp32' accumulates in fp32 
    grads = _foreach_upcast_grads_for_precision(grads, group)

    beta1 = group['betas'][0]
    cwd = group.get('centered_wd', 0.0)
    exp_avgs = []
    exp_avg_sqs = []
    state_steps = []
    anchors = []
    adaptive_eps = []

    for p in params:
        state = self.state[p]
        self._init_state(p, group)
        if beta1 > 0:
            exp_avgs.append(state['exp_avg'])
        exp_avg_sqs.append(state['exp_avg_sq'])
        state['step'] += 1
        state_steps.append(torch.tensor(state['step']))

        # Collect anchor for centered_wd (full mode only in foreach). Keep the
        # list aligned with params: None for params without an anchor (e.g.
        # LoRA/OFT params are exempt from centered wd by _init_anchor); the
        # grouping loop below must not skip entries or indices misalign.
        if cwd != 0.0:
            anchors.append(state['anchor_data'] if 'anchor_data' in state else None)

        eps = group['eps']
        adaptive_eps.append(scale_eps(eps, p))

    # Group anchors and adaptive_eps by (device, dtype) to match the parameter grouping
    anchor_groups: dict = {}
    eps_groups: dict = {}
    for i, p in enumerate(params):
        key = (p.device, p.dtype)
        if cwd != 0.0:
            if key not in anchor_groups:
                anchor_groups[key] = []
            anchor_groups[key].append(anchors[i])
        if key not in eps_groups:
            eps_groups[key] = []
        eps_groups[key].append(adaptive_eps[i])

    _foreach_step(self, group, params, grads, exp_avgs, exp_avg_sqs, state_steps,
                  anchor_groups, eps_groups, group['lr'])


@torch.no_grad()
def _foreach_step(self, group: dict, params, grads, exp_avgs, exp_avg_sqs, state_steps, anchor_groups, eps_groups, lr) -> None:
    beta1, beta2 = group['betas']
    use_atan2 = group['use_atan2']
    nesterov = group.get('nesterov', False)
    nesterov_coef = group.get('nesterov_coef', None)
    use_mt = beta1 > 0
    use_bias_correction = group.get('use_bias_correction', True)
    fisher_wd = group.get('fisher_wd', False)
    cwd = group.get('centered_wd', 0.0)
    mutate_grads = group.get('mutate_grads', False)

    # Orthogonalize gradients if needed
    ortho_mode = group.get('orthogonal_gradient', 'disabled')
    grads = _foreach_orthogonalize_gradient(params, grads, ortho_mode)

    normed_mt = group.get('normed_momentum', False)

    # Group tensors by (device, dtype) for foreach ops
    grouped = group_by_device_dtype(params, grads, exp_avgs or None, exp_avg_sqs, state_steps)

    for (g_params, g_grads, g_exp_avgs, g_exp_avg_sqs, g_steps) in grouped.values():
        if len(g_params) == 0:
            continue

        # Bias correction. Per-parameter: state steps can diverge within a
        # (device, dtype) group when params join the group at different times;
        # the reference corrects each param by its own step. Steps are
        # integers: computing the corrections as Python floats (fp64 pow,
        # matching the reference's Python-float math) keeps the foreach ops
        # on float scalar lists -- a CPU-tensor pow loop would launch one
        # tiny kernel per param per step.
        if use_bias_correction:
            steps = [int(s) for s in g_steps]
            sbc2s = [(1.0 - beta2 ** s) ** 0.5 for s in steps]
            step_sizes = [lr / (1.0 - beta1 ** s) for s in steps]
        else:
            sbc2s = None
            step_sizes = [lr] * len(g_params)

        # Second moment update
        torch._foreach_mul_(g_exp_avg_sqs, beta2)
        torch._foreach_addcmul_(g_exp_avg_sqs, g_grads, g_grads, value=1.0 - beta2)

        # ---- Fused adaptive scaling (no full-size denom temp) ----
        # triton_foreach_adam_scale_ computes denom = sqrt(v)/sbc2 [+ eps] and
        # the division/atan2 + step scaling in ONE grouped launch, bitwise-
        # identical to the torch chain below (see fh_adam_scale docstring).
        # Gated off for fisher_wd (it consumes the materialized denom) and for
        # any non-triton-ok / fp64 / dtype-mixed bucket.
        spectral = group.get('spectral_normalization', False)
        n_bucket = len(g_params)
        scale_tensors = g_grads + g_exp_avg_sqs + (g_exp_avgs if use_mt else [])
        fused_scale = (
            _FUSE_ADAM_SCALE
            and not fisher_wd
            and all(
                t.is_cuda and t.is_contiguous()
                and t.dtype in (torch.float32, torch.bfloat16, torch.float16)
                for t in scale_tensors
            )
            and len({t.dtype for t in scale_tensors}) == 1
        )
        if fused_scale:
            sbc_list = sbc2s if sbc2s is not None else [1.0] * n_bucket
            eps_list = [0.0] * n_bucket if use_atan2 else list(eps_groups[(g_params[0].device, g_params[0].dtype)])
            one_list = [1.0] * n_bucket
            if normed_mt:
                # Normalize the (dead) grads into the update scratch; denom is
                # never materialized. Step scaling applies to the updates below
                # (torch-chain parity), so the kernel step stays 1.0.
                g_norm = g_grads if mutate_grads else [torch.empty_like(t) for t in g_grads]
                triton_foreach_adam_scale_(g_grads, g_norm, g_exp_avg_sqs, sbc_list, eps_list, one_list, use_atan2)
                if use_mt:
                    torch._foreach_lerp_(g_exp_avgs, g_norm, 1.0 - beta1)
                if use_mt:
                    if mutate_grads and not nesterov:
                        updates = g_grads
                        torch._foreach_copy_(updates, g_exp_avgs)
                    else:
                        updates = [torch.empty_like(t) for t in g_exp_avgs]
                        torch._foreach_copy_(updates, g_exp_avgs)
                        if nesterov:
                            nv_coef = beta1 if nesterov_coef is None else nesterov_coef
                            # nesterov reads the NORMALIZED grads: the torch path
                            # normalizes g_grads in place, the fused path writes
                            # them into g_norm (grads stay untouched when
                            # mutate_grads=False) -- read g_norm in both cases.
                            torch._foreach_lerp_(updates, g_norm, 1.0 - nv_coef)
                else:
                    # beta1 == 0: the normalized grads ARE the update
                    updates = g_norm
                if not spectral:
                    if use_atan2:
                        torch._foreach_mul_(updates, [s * A for s in step_sizes])
                    else:
                        torch._foreach_mul_(updates, step_sizes)
            else:
                # Fold the step scaling into the kernel. Spectral folds lr via
                # foreach_scale_update instead, so the kernel step is 1.0 there.
                if spectral:
                    step_list = one_list
                elif use_atan2:
                    step_list = [s * A for s in step_sizes]
                else:
                    step_list = list(step_sizes)
                if use_mt:
                    torch._foreach_lerp_(g_exp_avgs, g_grads, 1.0 - beta1)
                    if mutate_grads and not nesterov:
                        updates = g_grads
                        triton_foreach_adam_scale_(g_exp_avgs, updates, g_exp_avg_sqs, sbc_list, eps_list, step_list, use_atan2)
                    else:
                        updates = [torch.empty_like(t) for t in g_exp_avgs]
                        torch._foreach_copy_(updates, g_exp_avgs)
                        if nesterov:
                            nv_coef = beta1 if nesterov_coef is None else nesterov_coef
                            torch._foreach_lerp_(updates, g_grads, 1.0 - nv_coef)
                        # in == out: tile-local load-before-store, safe in place
                        triton_foreach_adam_scale_(updates, updates, g_exp_avg_sqs, sbc_list, eps_list, step_list, use_atan2)
                else:
                    updates = g_grads if mutate_grads else [torch.empty_like(t) for t in g_grads]
                    triton_foreach_adam_scale_(g_grads, updates, g_exp_avg_sqs, sbc_list, eps_list, step_list, use_atan2)
            # Spectral: lr folds in via foreach_scale_update (the kernel step
            # stayed 1.0 above), exactly as the old chain does for its updates.
            if spectral:
                u_states, v_states, spectral_targets = _foreach_collect_spectral_vars(self, g_params, step_sizes)
                updates = foreach_scale_update(
                    g_params, updates, step_sizes,
                    u_state=u_states, v_state=v_states,
                    target_scale=spectral_targets,
                )
        else:
            # Compute denom: sqrt(exp_avg_sq) / sbc2 [+ eps]
            denom = torch._foreach_sqrt(g_exp_avg_sqs)
            if sbc2s is not None:
                torch._foreach_div_(denom, sbc2s)
            if not use_atan2:
                group_adaptive_eps = eps_groups.get((g_params[0].device, g_params[0].dtype), None)
                torch._foreach_add_(denom, group_adaptive_eps)

            if normed_mt:
                if use_atan2:
                    triton_foreach_atan2_(g_grads, denom)
                else:
                    torch._foreach_div_(g_grads, denom)

            # First moment update (on normalized grads when normed_momentum)
            if use_mt:
                torch._foreach_lerp_(g_exp_avgs, g_grads, 1.0 - beta1)

            # Compute updates (unscaled). With mutate_grads the raw-grad buffers
            # are reused as the update scratch instead of allocating a full-size
            # clone: grads are fully consumed by the second-moment / first-moment
            # updates above. Exception: the nesterov lerp reads grads AFTER the
            # clone, so nesterov keeps the separate buffer.
            if use_mt:
                if mutate_grads and not nesterov:
                    updates = g_grads
                    torch._foreach_copy_(updates, g_exp_avgs)
                else:
                    updates = torch._foreach_clone(g_exp_avgs)
                    if nesterov:
                        nv_coef = beta1 if nesterov_coef is None else nesterov_coef
                        torch._foreach_lerp_(updates, g_grads, 1.0 - nv_coef)
            else:
                updates = g_grads if mutate_grads else torch._foreach_clone(g_grads)

            # Adaptive scaling of the update: skipped when the grads were already
            # normalized above
            if not normed_mt:
                if use_atan2:
                    triton_foreach_atan2_(updates, denom)
                else:
                    torch._foreach_div_(updates, denom)

            # Spectral normalization via foreach_scale_update
            if group.get('spectral_normalization', False):
                u_states, v_states, spectral_targets = _foreach_collect_spectral_vars(self, g_params, step_sizes)
                updates = foreach_scale_update(
                    g_params, updates, step_sizes,
                    u_state=u_states, v_state=v_states,
                    target_scale=spectral_targets,
                )
            else:
                if use_atan2:
                    step_sizes = [s * A for s in step_sizes]
                torch._foreach_mul_(updates, step_sizes)

        # Compute fisher_wd scalers if needed.
        # denom already carries the adaptive eps (non-atan2 branch), and the
        # reference passes eps=None to _get_fisher_wd_scaler here, so pass
        # None to avoid double-adding eps.
        wd_scalers = None
        if fisher_wd:
            wd_scalers = _foreach_get_fisher_wd_scaler(group, g_params, denom, use_atan2, None)

        # Apply update and weight decay via foreach helper.
        # NOTE: weight decay uses the plain lr (not the bias-corrected
        # step_size), mirroring AdamW_adv which passes group['lr'] to
        # apply_parameter_update.
        group_anchors = anchor_groups.get((g_params[0].device, g_params[0].dtype), None) if cwd != 0.0 else None
        foreach_apply_parameter_update(
            self, g_params, group, updates, lr,
            wd_scaler=wd_scalers,
            anchors=group_anchors if cwd != 0.0 else None,
        )
