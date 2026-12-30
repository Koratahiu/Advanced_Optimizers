import torch

import math

from ...util.scaled_optm import scale_eps
from ...util.foreach.fh_cast_util import _foreach_upcast_grads_for_precision
from ...util.foreach.fh_group import group_by_device_dtype
from ...util.foreach.fh_scaled_optm import foreach_scale_update, _foreach_collect_spectral_vars

from ...util.foreach.fh_orthograd import _foreach_orthogonalize_gradient
from ...util.foreach.fh_param_update import foreach_apply_parameter_update
from ...util.foreach.fh_update_util import _foreach_get_fisher_wd_scaler
from ...util.foreach.fh_kbeta import foreach_beta2_update
from ...util.foreach.triton import triton_foreach_atan2_, triton_foreach_adam_scale_

A = 4 / math.pi


@torch.no_grad()
def foreach_step(self, group: dict) -> None:
    """Foreach step for Adopt_adv (torch._foreach_* + Triton)."""
    params = [p for p in group['params'] if p.grad is not None]
    if not params:
        return
    all_params = params

    raw_grads = [p.grad for p in params]

    beta1 = group['betas'][0]
    cwd = group.get('centered_wd', 0.0)
    exp_avgs = []
    exp_avg_sqs = []
    state_steps = []
    clip_vals = []
    anchors = []
    adaptive_eps = []
    beta2s = []

    # Kourkoutas-β: prepare once per distinct pre-increment step (mirrors the
    # reference) and collect the dynamic beta2 per param.
    use_kbeta = group.get('kourkoutas_beta', False)
    for p in params:
        state = self.state[p]
        self._init_state(p, group)
        if use_kbeta:
            self.kourkoutas_helper.maybe_prepare_step(state['step'], p.device)
            beta2s.append(self.kourkoutas_helper.get_beta2(p, group))
        if beta1 > 0:
            exp_avgs.append(state['exp_avg'])
        exp_avg_sqs.append(state['exp_avg_sq'])
        # clip_lambda takes the plain int step (before tensorification below),
        # so its return is a plain float (Callable[[int], float]).
        clip_vals.append(self.clip_lambda(state['step']) if self.clip_lambda is not None else None)
        state_steps.append(torch.tensor(state['step']))

        # Collect anchor for centered_wd (full mode only in foreach). Keep the
        # list aligned with params: None for params without an anchor (e.g.
        # LoRA/OFT params are exempt from centered wd by _init_anchor).
        if cwd != 0.0:
            anchors.append(state['anchor_data'] if 'anchor_data' in state else None)

        eps = group['eps']
        adaptive_eps.append(scale_eps(eps, p))
        if state['step'] == 0:
            _foreach_init_vt(state, p.grad)

    if use_kbeta:
        # Accumulate this step's raw grads for the next prepare_step, before
        # the first-step skip below (the reference accumulates even on step 0).
        self.kourkoutas_helper.accumulate(params, raw_grads)

    # state_precision 'fp32' accumulates in fp32
    grads = _foreach_upcast_grads_for_precision(raw_grads, group)

    # First-step skip for non-atan2, non-spectral modes (v is already
    # initialized above; no update needed on step 0). The reference skips
    # per-parameter, so only params NOT on their first step are processed;
    # first-step params still get their step incremented below.
    if not self.use_atan2 and not group.get('spectral_normalization', False):
        keep = [i for i, s in enumerate(state_steps) if s > 0]
        if not keep:
            for p in all_params:
                self.state[p]['step'] += 1
            return
        if len(keep) < len(params):
            params = [params[i] for i in keep]
            grads = [grads[i] for i in keep]
            exp_avgs = [exp_avgs[i] for i in keep]
            exp_avg_sqs = [exp_avg_sqs[i] for i in keep]
            state_steps = [state_steps[i] for i in keep]
            clip_vals = [clip_vals[i] for i in keep]
            adaptive_eps = [adaptive_eps[i] for i in keep]
            anchors = [anchors[i] for i in keep] if anchors else anchors
            beta2s = [beta2s[i] for i in keep] if beta2s else beta2s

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
                  clip_vals, anchor_groups, eps_groups, group['lr'],
                  beta2s if use_kbeta else None)

    for p in all_params:
        self.state[p]['step'] += 1

@torch.no_grad()
def _foreach_step(self, group: dict, params, grads, exp_avgs, exp_avg_sqs, state_steps, clip_vals, anchor_groups, eps_groups, lr, beta2s=None) -> None:
    beta1, beta2 = group['betas']
    use_atan2 = self.use_atan2
    nesterov = group.get('nesterov', False)
    nesterov_coef = group.get('nesterov_coef', None)
    use_mt = beta1 > 0
    fisher_wd = group.get('fisher_wd', False)
    cwd = group.get('centered_wd', 0.0)
    clip_lambda = self.clip_lambda
    mutate_grads = group.get('mutate_grads', False)

    ortho_mode = group.get('orthogonal_gradient', 'disabled')
    grads = _foreach_orthogonalize_gradient(params, grads, ortho_mode)

    grouped = group_by_device_dtype(params, grads, exp_avgs or None, exp_avg_sqs,
                                    state_steps, clip_vals, beta2s)

    for (g_params, g_grads, g_exp_avgs, g_exp_avg_sqs, g_steps, g_clip_vals,
         g_beta2s) in grouped.values():

        # Fused denom+normalize (fh_adam_scale), reading v BEFORE the v_t
        # update below. Off for fisher_wd (needs the pre-eps denom) and for
        # mutate_grads (the kernel would clobber the raw grads the v_t update
        # still needs).
        spectral = group.get('spectral_normalization', False)
        n_bucket = len(g_params)
        scale_tensors = g_grads + g_exp_avg_sqs + (g_exp_avgs if use_mt else [])
        fused_norm = (
            not fisher_wd
            and not mutate_grads
            and all(
                t.is_cuda and t.is_contiguous()
                and t.dtype in (torch.float32, torch.bfloat16, torch.float16)
                for t in scale_tensors
            )
            and len({t.dtype for t in scale_tensors}) == 1
        )
        if fused_norm:
            eps_list = [0.0] * n_bucket if use_atan2 else eps_groups[(g_params[0].device, g_params[0].dtype)]
            g_norm = [torch.empty_like(t) for t in g_grads]
            triton_foreach_adam_scale_(g_grads, g_norm, g_exp_avg_sqs, [1.0] * n_bucket, eps_list, [1.0] * n_bucket, use_atan2)
        else:
            # Compute denom = sqrt(v_{t-1}) for normalization BEFORE updating v_t
            denom = torch._foreach_sqrt(g_exp_avg_sqs)

        # Update second moment v_t for the next step using raw g_t
        if g_beta2s is not None and g_beta2s[0] is not None:
            foreach_beta2_update(g_exp_avg_sqs, g_grads, g_beta2s)
        else:
            torch._foreach_mul_(g_exp_avg_sqs, beta2)
            torch._foreach_addcmul_(g_exp_avg_sqs, g_grads, g_grads, value=1.0 - beta2)

        # Compute fisher_wd scaler using the fresh denom (before modifying it).
        # denom does not carry eps yet here, so pass the adaptive eps list
        wd_scalers = None
        if fisher_wd:
            eps_for_fisher = None if use_atan2 else eps_groups.get((g_params[0].device, g_params[0].dtype), None)
            wd_scalers = _foreach_get_fisher_wd_scaler(group, g_params, denom, use_atan2, eps_for_fisher)

        if not fused_norm:
            # Add eps to denom (unless atan2, which is scale-invariant)
            if not use_atan2:
                group_adaptive_eps = eps_groups.get((g_params[0].device, g_params[0].dtype), None)
                torch._foreach_add_(denom, group_adaptive_eps)

            # Normalize gradient: g / denom  (or atan2)
            if use_atan2:
                g_norm = g_grads if mutate_grads else torch._foreach_clone(g_grads)
                triton_foreach_atan2_(g_norm, denom)
            else:
                if mutate_grads:
                    g_norm = g_grads
                    torch._foreach_div_(g_norm, denom)
                else:
                    g_norm = torch._foreach_div(g_grads, denom)

        # Clip the div path only (atan2 is bounded in [-pi/2, pi/2]; the
        # reference skips clip there).
        if clip_lambda is not None and not use_atan2:
            torch._foreach_clamp_min_(g_norm, [-cv for cv in g_clip_vals])
            torch._foreach_clamp_max_(g_norm, g_clip_vals)

        # First moment update: m_t = lerp(m_{t-1}, normalized_grad, 1 - beta1)
        if use_mt:
            torch._foreach_lerp_(g_exp_avgs, g_norm, 1.0 - beta1)

        # mutate_grads (no nesterov -- its lerp reads grads after the clone)
        # reuses the dead grad buffers
        if use_mt:
            if mutate_grads and not nesterov:
                updates = g_grads
                torch._foreach_copy_(updates, g_exp_avgs)
            else:
                updates = torch._foreach_clone(g_exp_avgs)
                if nesterov:
                    nv_coef = beta1 if nesterov_coef is None else nesterov_coef
                    torch._foreach_lerp_(updates, g_norm, 1.0 - nv_coef)
        else:
            # g_norm is fresh in every non-mutate path (and IS grads under
            # mutate_grads) -- reuse it instead of cloning
            updates = g_norm

        if group.get('spectral_normalization', False):
            u_states, v_states, spectral_targets = _foreach_collect_spectral_vars(self, g_params, lr)
            updates = foreach_scale_update(
                g_params, updates, lr,
                u_state=u_states, v_state=v_states,
                target_scale=spectral_targets,
            )
        else:
            if use_atan2:
                torch._foreach_mul_(updates, lr * A)
            else:
                torch._foreach_mul_(updates, lr)

        group_anchors = anchor_groups.get((g_params[0].device, g_params[0].dtype), None) if cwd != 0.0 else None
        foreach_apply_parameter_update(
            self, g_params, group, updates, lr,
            wd_scaler=wd_scalers,
            anchors=group_anchors if cwd != 0.0 else None,
        )


@torch.no_grad()
def _foreach_init_vt(state, grad):
    # Mirrors Adopt_adv.__init_vt's non-factored branch: vt = grad^2 stored
    # into the (possibly upcast) exp_avg_sq state. The reference routes this
    # through set_state(..., non_neg=True); that flag is a no-op here because
    # grad.pow(2) is always non-negative (and the SR state-precision regimes
    # where non_neg matters are gated off for foreach).
    vt_init = grad.pow(2)
    state['exp_avg_sq'].copy_(vt_init)
    del vt_init