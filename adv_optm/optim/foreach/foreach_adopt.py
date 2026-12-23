import torch

import math

from ...util.scaled_optm import scale_eps
from ...util.foreach.fh_cast_util import _foreach_upcast_grads_for_precision
from ...util.foreach.fh_group import group_by_device_dtype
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
    Foreach/multi-tensor optimization step for ADOPT.
    Uses torch._foreach_* ops where available; falls back to iterative
    list-comprehension style for ops without foreach support.
    """
    params = [p for p in group['params'] if p.grad is not None]
    if not params:
        return
    all_params = params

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

    for p in all_params:
        self.state[p]['step'] += 1

@torch.no_grad()
def _foreach_step(self, group: dict, params, grads, exp_avgs, exp_avg_sqs, state_steps, anchor_groups, eps_groups, lr) -> None:
    beta1, beta2 = group['betas']
    use_atan2 = self.use_atan2
    nesterov = group.get('nesterov', False)
    nesterov_coef = group.get('nesterov_coef', None)
    use_mt = beta1 > 0
    fisher_wd = group.get('fisher_wd', False)
    cwd = group.get('centered_wd', 0.0)
    clip_lambda = self.clip_lambda
    mutate_grads = group.get('mutate_grads', False)

    # Orthogonalize gradients if needed
    ortho_mode = group.get('orthogonal_gradient', 'disabled')
    grads = _foreach_orthogonalize_gradient(params, grads, ortho_mode)

    # Group tensors by (device, dtype) for foreach ops
    grouped = group_by_device_dtype(params, grads, exp_avgs or None, exp_avg_sqs, state_steps)

    for (g_params, g_grads, g_exp_avgs, g_exp_avg_sqs, g_steps) in grouped.values():

        # ---- Fused normalization (no full-size denom temp) ----
        # denom = sqrt(v_{t-1}) [+ eps] and the g/denom (or atan2) normalization
        # fold into ONE grouped launch writing g_norm directly (bitwise parity,
        # see fh_adam_scale). The kernel must read v BEFORE the v_t update
        # below. Gated off for fisher_wd (it consumes the materialized pre-eps
        # denom), non-triton-ok / fp64 / dtype-mixed buckets, and
        # mutate_grads: under mutate the kernel overwrites the RAW grads with
        # the normalized ones in place, but the v_t update below still needs
        # the raw grads (v_{t-1}-based denom ordering) -- there is no
        # bitwise-safe way to fold the v update into the kernel (addcmul_
        # internal op order matches no eager fp32 variant), so mutate users
        # keep the torch chain (in-place div normalization, denom temp).
        spectral = group.get('spectral_normalization', False)
        n_bucket = len(g_params)
        scale_tensors = g_grads + g_exp_avg_sqs + (g_exp_avgs if use_mt else [])
        fused_norm = (
            _FUSE_ADAM_SCALE
            and not fisher_wd
            and not mutate_grads
            and all(
                t.is_cuda and t.is_contiguous()
                and t.dtype in (torch.float32, torch.bfloat16, torch.float16)
                for t in scale_tensors
            )
            and len({t.dtype for t in scale_tensors}) == 1
        )
        if fused_norm:
            eps_list = [0.0] * n_bucket if use_atan2 else list(eps_groups[(g_params[0].device, g_params[0].dtype)])
            g_norm = g_grads if mutate_grads else [torch.empty_like(t) for t in g_grads]
            triton_foreach_adam_scale_(g_grads, g_norm, g_exp_avg_sqs, [1.0] * n_bucket, eps_list, [1.0] * n_bucket, use_atan2)
        else:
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

        if not fused_norm:
            # Add eps to denom (unless atan2, which is scale-invariant)
            if not use_atan2:
                group_adaptive_eps = eps_groups.get((g_params[0].device, g_params[0].dtype), None)
                torch._foreach_add_(denom, group_adaptive_eps)

            # Normalize gradient: g / denom  (or atan2). With mutate_grads the
            # normalization runs in-place on the (dead) grad buffers -- raw grads
            # are fully consumed by the second-moment update above -- instead of
            # allocating a full-size normalized-grad temp.
            if use_atan2:
                g_norm = g_grads if mutate_grads else torch._foreach_clone(g_grads)
                triton_foreach_atan2_(g_norm, denom)
            else:
                if mutate_grads:
                    g_norm = g_grads
                    torch._foreach_div_(g_norm, denom)
                else:
                    g_norm = torch._foreach_div(g_grads, denom)
        # Clip normalized gradient (DIV path only -- the reference skips clip
        # for atan2, which is bounded in [-pi/2, pi/2]; mirror that exactly).
        # Per-parameter: the reference clips with clip_lambda(state['step']) per
        # param, and steps can diverge within a (device, dtype) group when
        # params join it at different times (e.g. a param whose grad was None
        # on an earlier step). foreach lists need device-matched tensors (a
        # single CPU tensor would be treated as a scalar; a list of CPU tensors
        # raises).
        if clip_lambda is not None and not use_atan2:
            device = g_grads[0].device
            clip_vals = []
            for s in g_steps:
                cv = clip_lambda(s)
                clip_vals.append(cv.to(device) if isinstance(cv, torch.Tensor) else torch.tensor(float(cv), device=device))
            torch._foreach_clamp_min_(g_norm, [-cv for cv in clip_vals])
            torch._foreach_clamp_max_(g_norm, clip_vals)

        # First moment update: m_t = lerp(m_{t-1}, normalized_grad, 1 - beta1)
        if use_mt:
            torch._foreach_lerp_(g_exp_avgs, g_norm, 1.0 - beta1)

        # Compute updates. With mutate_grads (and no nesterov -- the nesterov
        # lerp reads g_norm/grads after the clone) the dead grad buffers are
        # reused instead of a full-size clone.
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
            updates = g_norm if mutate_grads else torch._foreach_clone(g_norm)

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