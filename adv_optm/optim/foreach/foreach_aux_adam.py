"""Foreach aux-AdamW step for Muon_adv / AdaMuon_adv (``is_muon`` == False).

State layout mirrors Muon_AuxAdam._init_auxadam_state (non-factored only:
factored/factored_2nd are gated off in check_foreach); math mirrors
Muon_AuxAdam._adam_step_parameter, driven through the shared
foreach_adam._adam_core with the ``adam_*`` group keys.
"""

import torch

from ...util.scaled_optm import scale_eps
from ...util.foreach.fh_cast_util import _foreach_cast_to
from .foreach_adam import _adam_core


@torch.no_grad()
def foreach_step(self, group: dict, params: list, noise_list: list,
                 anchors: list) -> None:
    """Batched aux-AdamW step for the non-muon subset (state already initialized
    and SR noise pre-drawn by foreach_muon.foreach_step, in group order)."""
    beta1, beta2 = group['adam_betas']
    grads = [p.grad for p in params]
    if group.get('adam_state_precision', 'auto') == 'fp32':
        grads = _foreach_cast_to(grads, [torch.float32] * len(grads))

    exp_avgs, exp_avg_sqs, state_steps, beta2s = [], [], [], []
    anchor_groups: dict = {}
    eps_groups: dict = {}
    # Kourkoutas-β (adam_ prefix): prepare once per distinct pre-increment
    # step; bias correction still uses the static adam_betas[1]. Gate on the
    # helper (not the group flag: _init_state flips it for muon params).
    use_kbeta = self.kourkoutas_helper is not None
    for i, p in enumerate(params):
        state = self.state[p]
        if use_kbeta:
            self.kourkoutas_helper.maybe_prepare_step(state['step'], p.device)
            beta2s.append(self.kourkoutas_helper.get_beta2(p, group))
        if beta1 > 0:
            exp_avgs.append(state['exp_avg'])
        exp_avg_sqs.append(state['exp_avg_sq'])
        state['step'] += 1
        state_steps.append(torch.tensor(state['step']))
        key = (p.device, p.dtype)
        if group.get('centered_wd', 0.0) != 0.0:
            anchor_groups.setdefault(key, []).append(anchors[i])
        eps_groups.setdefault(key, []).append(scale_eps(group['adam_eps'], p))

    cfg = dict(
        beta1=beta1, beta2=beta2,
        use_atan2=group.get('adam_use_atan2', False),
        nesterov=group.get('adam_nesterov', False),
        nesterov_coef=group.get('adam_nesterov_coef', None),
        use_bias_correction=group.get('adam_use_bias_correction', True),
        fisher_wd=group.get('adam_fisher_wd', False),
        spectral=group.get('adam_spectral_normalization', False),
        cwd=group.get('centered_wd', 0.0),
        mutate_grads=group.get('mutate_grads', False),
        wd=group['adam_weight_decay'],
        ortho_mode=group.get('adam_orthogonal_gradient', 'disabled'),
        normed_mt=False,
        # The reference resets beta2_adam to the static adam_betas[1] when
        # bias correction is on, so dynamic beta2 feeds the v update only
        # with adam_use_bias_correction=False.
        beta2s=(beta2s if use_kbeta
                and not group.get('adam_use_bias_correction', True) else None),
    )
    _adam_core(self, group, params, grads, exp_avgs, exp_avg_sqs, state_steps,
               anchor_groups, eps_groups, group['lr'], cfg, noise_list)
