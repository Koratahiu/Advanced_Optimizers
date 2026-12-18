import torch

import math

from ...util.scaled_optm import scale_eps
from ...util.foreach.fh_scaled_optm import foreach_scale_update, _foreach_collect_spectral_vars

from ...util.foreach.fh_orthograd import _foreach_orthogonalize_gradient
from ...util.foreach.fh_param_update import foreach_apply_parameter_update, foreach_precompute_sr_noise
from ...util.foreach.fh_update_util import _foreach_get_fisher_wd_scaler
from ...util.foreach.triton import triton_foreach_atan2_

A = 4 / math.pi


@torch.no_grad()
def foreach_step(self, group: dict) -> None:
    """
    Foreach/multi-tensor optimization step for ADOPT.
    Uses torch._foreach_* ops where available; falls back to iterative
    list-comprehension style for ops without foreach support.
    """
    params = [p for p in group['params'] if p.grad is not None]
    if not params:
        return
    all_params = params

    grads = [p.grad for p in params]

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
            adaptive_eps = [adaptive_eps[i] for i in keep]
            anchors = [anchors[i] for i in keep] if anchors else anchors

    # Pre-generate stochastic-rounding noise OUTSIDE the compiled region
    # (Generator ops are not fullgraph-compile friendly), in param order.
    # Drawn AFTER the first-step skip filter above: the reference skips
    # first-step params entirely (no update, no SR noise draw), so the
    # noise must be aligned with the kept params only.
    sr_noise = foreach_precompute_sr_noise(self, params)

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

    lr = torch.as_tensor(group['lr']) if group.get('compiled_optimizer', False) else group['lr']
    if group.get('compiled_optimizer', False):
        self._compiled_foreach_step = torch.compile(
            _foreach_step,
            fullgraph=True,
            dynamic=False
        )
        foreach_step_fn = self._compiled_foreach_step
    else:
        foreach_step_fn = _foreach_step

    foreach_step_fn(self, group, params, grads, exp_avgs, exp_avg_sqs, state_steps, anchor_groups, eps_groups, lr, sr_noise)

    for p in all_params:
        self.state[p]['step'] += 1

@torch.no_grad()
def _foreach_step(self, group: dict, params, grads, exp_avgs, exp_avg_sqs, state_steps, anchor_groups, eps_groups, lr, sr_noise=None) -> None:
    beta1, beta2 = group['betas']
    use_atan2 = self.use_atan2
    nesterov = group.get('nesterov', False)
    nesterov_coef = group.get('nesterov_coef', None)
    use_mt = beta1 > 0
    fisher_wd = group.get('fisher_wd', False)
    cwd = group.get('centered_wd', 0.0)
    clip_lambda = self.clip_lambda

    # Orthogonalize gradients if needed
    ortho_mode = group.get('orthogonal_gradient', 'disabled')
    grads = _foreach_orthogonalize_gradient(params, grads, ortho_mode)

    # Group tensors by (device, dtype) for foreach ops
    grouped = _group_by_device_dtype(params, grads, exp_avgs, exp_avg_sqs, state_steps, sr_noise)

    for (g_params, g_grads, g_exp_avgs, g_exp_avg_sqs, g_steps, g_sr_noise) in grouped.values():

        # Compute denom = sqrt(v_{t-1}) for normalization BEFORE updating v_t
        denom = torch._foreach_sqrt(g_exp_avg_sqs)

        # Update second moment v_t for the next step using raw g_t
        torch._foreach_mul_(g_exp_avg_sqs, beta2)
        torch._foreach_addcmul_(g_exp_avg_sqs, g_grads, g_grads, value=1.0 - beta2)

        # Compute fisher_wd scaler using the fresh denom (before modifying it).
        # denom does not carry eps yet here, so pass the adaptive eps list
        wd_scalers = None
        if fisher_wd:
            eps_for_fisher = None if use_atan2 else eps_groups.get((g_params[0].device, g_params[0].dtype), None)
            wd_scalers = _foreach_get_fisher_wd_scaler(group, g_params, denom, use_atan2, eps_for_fisher)

        # Add eps to denom (unless atan2, which is scale-invariant)
        if not use_atan2:
            group_adaptive_eps = eps_groups.get((g_params[0].device, g_params[0].dtype), None)
            torch._foreach_add_(denom, group_adaptive_eps)

        # Normalize gradient: g / denom  (or atan2)
        if use_atan2:
            triton_foreach_atan2_(g_grads, denom)
        else:
            torch._foreach_div_(g_grads, denom)
            # Clip normalized gradient
            if clip_lambda is not None:
                clip_val = clip_lambda(g_steps[0])
                torch._foreach_clamp_min_(g_grads, -clip_val)
                torch._foreach_clamp_max_(g_grads, clip_val)

        # First moment update: m_t = lerp(m_{t-1}, normalized_grad, 1 - beta1)
        if use_mt:
            torch._foreach_lerp_(g_exp_avgs, g_grads, 1.0 - beta1)

        # Compute updates
        if use_mt:
            updates = torch._foreach_clone(g_exp_avgs)
            if nesterov:
                nv_coef = beta1 if nesterov_coef is None else nesterov_coef
                torch._foreach_lerp_(updates, g_grads, 1.0 - nv_coef)
        else:
            updates = torch._foreach_clone(g_grads)

        # Spectral normalization via foreach_scale_update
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

        # Apply update and weight decay via foreach helper
        group_anchors = anchor_groups.get((g_params[0].device, g_params[0].dtype), None) if cwd != 0.0 else None
        foreach_apply_parameter_update(
            self, g_params, group, updates, lr,
            wd_scaler=wd_scalers,
            anchors=group_anchors if cwd != 0.0 else None,
            random_int_tensors=g_sr_noise,
        )


def _group_by_device_dtype(params, grads, exp_avgs, exp_avg_sqs, state_steps, sr_noise=None):
    """Groups tensors by (device, dtype) for foreach operations."""
    groups: dict = {}
    for i in range(len(params)):
        key = (params[i].device, params[i].dtype)
        if key not in groups:
            groups[key] = [[], [], [], [], [], []]
        groups[key][0].append(params[i])
        groups[key][1].append(grads[i])
        if exp_avgs:
            groups[key][2].append(exp_avgs[i])
        else:
            groups[key][2].append(None)
        groups[key][3].append(exp_avg_sqs[i])
        groups[key][4].append(state_steps[i])
        groups[key][5].append(sr_noise[i] if sr_noise is not None else None)
    return groups

@torch.no_grad()
def _foreach_init_vt(state, grad):
    vt_init = grad.pow(2)
    state['exp_avg_sq'].copy_(vt_init)
    del vt_init