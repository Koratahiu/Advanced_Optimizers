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
    reserve_sso_draw,
)


def _resolve_kappas(params: list[torch.Tensor], group: dict) -> list[float]:
    """Per-param Lion-K kappa_p (mirrors the reference's auto_kappa_p branch
    in _step_parameter: p=2.0 for 4-D conv weights, p=1.0 otherwise)."""
    if group.get('auto_kappa_p', False):
        return [2.0 if p.ndim >= 4 else 1.0 for p in params]
    return [group.get('kappa_p', 1.0)] * len(params)


def _foreach_lion_k_update(
    params: list[torch.Tensor],
    updates: list[torch.Tensor] | tuple[torch.Tensor, ...],
    kappas: list[float],
) -> list[torch.Tensor] | tuple[torch.Tensor, ...]:
    """
    Foreach mirror of util.lion_k._get_lion_k_update (auto_scale=True),
    bucketed by kappa value since auto_kappa_p can mix p=1.0/p=2.0 params
    within one group. Operates in-place on `updates` for the sign/spherical
    branches.
    """
    EPS = 1e-12
    uniq = sorted(set(kappas))
    if len(uniq) == 1 and uniq[0] == 1.0:
        # Standard Lion (p=1): sign update
        torch._foreach_sign_(updates)
        return updates

    results: list[torch.Tensor] | None = None
    for k in uniq:
        idx = [i for i, kp in enumerate(kappas) if kp == k]
        if k == 1.0:
            torch._foreach_sign_([updates[i] for i in idx])
        elif k == 2.0:
            # Spherical Lion (p=2): normalize to L2=1, then scale to sqrt(N)
            sub = [updates[i] for i in idx]
            norms = torch._foreach_norm(sub, 2)
            torch._foreach_clamp_min_(norms, EPS)
            torch._foreach_div_(sub, norms)
            torch._foreach_mul_(sub, [math.sqrt(params[i].numel()) for i in idx])
        else:
            # General p: direction = sign(x) * |x|^(p-1), renormalized to L2=sqrt(N)
            sub = [updates[i] for i in idx]
            sgn = torch._foreach_sign(sub)
            absx = torch._foreach_abs(sub)
            torch._foreach_pow_(absx, k - 1.0)
            torch._foreach_mul_(sgn, absx)
            norms = torch._foreach_norm(sgn, 2)
            torch._foreach_clamp_min_(norms, EPS)
            torch._foreach_div_(sgn, norms)
            torch._foreach_mul_(sgn, [math.sqrt(params[i].numel()) for i in idx])
            if results is None:
                results = [u for u in updates]
            for j, i in enumerate(idx):
                results[i] = sgn[j]
    return results if results is not None else updates


@torch.no_grad()
def foreach_step(self, group: dict) -> None:
    """Foreach step for Lion_adv (torch._foreach_* + Triton)."""
    params = [p for p in group['params'] if p.grad is not None]
    if not params:
        return

    grads = [p.grad for p in params]

    # state_precision 'fp32' accumulates in fp32 (reference:
    # upcast_grad_for_precision before any other grad use).
    grads = _foreach_upcast_grads_for_precision(grads, group)

    momentum_buffers = []
    anchors = []
    cwd = group.get('centered_wd', 0.0)

    for p in params:
        state = self.state[p]
        self._init_state(p, group)
        # foreach supports the standard state path only (factored/SMMF state
        # is rejected in the ctor), so exp_avg is always a plain buffer.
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
    # each param, the SSO noise first (drawn inside _step_parameter via
    # apply_stochastic_sign_ with noise=None; vectors short-circuit to the
    # plain sign and never draw), then the SR int tensor (drawn last inside
    # apply_parameter_update). foreach batches per device/dtype group, so
    # drawing lazily would consume the generator in a different order.
    sso = group.get('stochastic_sign', False)
    sr_noise = None
    sso_upd = None
    if self.stochastic_rounding or sso:
        sr_noise = []
        sso_upd = []
        # SSO draws reserved (philox seed/counter only, no noise buffer)
        # before the SR draw, preserving the per-param generator order;
        # the fused stochastic-sign kernel draws in-kernel at apply time
        # (like bf16 SR). Non-philox-eligible params draw raw U[0, 1)
        # here and take the batched *2 - 1 transform below.
        sso_upd_raw = [] if sso else None
        for p in params:
            is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
            if sso and not is_vector:
                spec = reserve_sso_draw(p)
                if spec is None:
                    t = _get_random_noise_for_sso_raw(p)
                    sso_upd.append(t); sso_upd_raw.append(t)
                else:
                    sso_upd.append(spec); sso_upd_raw.append(None)
            else:
                sso_upd.append(None)
                if sso:
                    sso_upd_raw.append(None)
            sr_noise.append(
                param_update._get_random_int_for_sr(p)
                if (self.stochastic_rounding and p.dtype == torch.bfloat16)
                else None
            )

    if sso:
        _scale_sso_noise(sso_upd_raw)

    _foreach_step(self, group, params, grads, momentum_buffers, anchor_groups,
                  group['lr'], sr_noise, sso_upd)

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
) -> None:
    beta1, beta2 = group['betas']
    sso = group.get('stochastic_sign', False)
    cwd = group.get('centered_wd', 0.0)

    ortho_mode = group.get('orthogonal_gradient', 'disabled')
    grads = _foreach_orthogonalize_gradient(params, grads, ortho_mode)

    grouped = group_by_device_dtype(params, grads, momentum_buffers or None, sr_noise, sso_upd)

    for (g_params, g_grads, g_mbufs, g_sr, g_nupd) in grouped.values():
        if len(g_params) == 0:
            continue

        # Separate vector and matrix params
        vec_params, vec_grads, vec_mbufs, vec_sr, vec_nupd = [], [], [], [], []
        mat_params, mat_grads, mat_mbufs, mat_sr, mat_nupd = [], [], [], [], []
        for p, g, mbuf, sn, nu in zip(g_params, g_grads, g_mbufs, g_sr, g_nupd):
            is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
            if is_vector:
                vec_params.append(p)
                vec_grads.append(g)
                vec_mbufs.append(mbuf)
                vec_sr.append(sn)
                vec_nupd.append(nu)
            else:
                mat_params.append(p)
                mat_grads.append(g)
                mat_mbufs.append(mbuf)
                mat_sr.append(sn)
                mat_nupd.append(nu)

        if mat_params:
            group_anchors = anchor_groups.get(
                (mat_params[0].device, mat_params[0].dtype, False), None) if cwd != 0.0 else None
            mat_updates = _foreach_step_lion(
                self, mat_params, mat_grads, mat_mbufs, group,
                beta1, beta2, sso, lr, noise_upd=mat_nupd,
            )
            foreach_apply_parameter_update(
                self, mat_params, group, mat_updates, lr,
                anchors=group_anchors if cwd != 0.0 else None,
                random_int_tensors=mat_sr,
            )

        if vec_params:
            group_anchors = anchor_groups.get(
                (vec_params[0].device, vec_params[0].dtype, True), None) if cwd != 0.0 else None
            vec_updates = _foreach_step_lion(
                self, vec_params, vec_grads, vec_mbufs, group,
                beta1, beta2, sso, lr, is_vector=True, noise_upd=vec_nupd,
            )
            foreach_apply_parameter_update(
                self, vec_params, group, vec_updates, lr,
                anchors=group_anchors if cwd != 0.0 else None,
                random_int_tensors=vec_sr,
            )


@torch.no_grad()
def _foreach_step_lion(
    self,
    params,
    grads,
    momentum_buffers,
    group,
    beta1,
    beta2,
    sso,
    lr,
    is_vector: bool = False,
    noise_upd=None,
):
    """Foreach Lion step shared by the matrix and vector parameter paths.

    Mirrors the reference _step_parameter order: the update term is lerped
    from the OLD momentum buffer, the buffer is updated from the grads, then
    the stochastic sign (mutually exclusive with the Lion-K update in the
    reference) or Lion-K p-norm update is applied, then lr/spectral scaling.

    noise_upd: pre-drawn SSO noise aligned with `params` (drawn in foreach_step
    before the batched step; entries are None for vectors, which never draw
    SSO noise in the reference).
    """
    # Update term from the previous momentum: update = lerp(grad, exp_avg, beta1)
    updates = torch._foreach_lerp(grads, momentum_buffers, beta1)
    # Standard Lion momentum update: m_t = beta2 * m_{t-1} + (1-beta2) * g_t
    torch._foreach_lerp_(momentum_buffers, grads, 1.0 - beta2)

    if sso:
        # Stochastic sign is applied INSTEAD of the Lion-K update (the
        # reference's if/else); vectors short-circuit to the plain sign.
        _foreach_apply_stochastic_sign_(updates, noise=noise_upd, is_vector=is_vector)
    else:
        kappas = _resolve_kappas(params, group)
        updates = _foreach_lion_k_update(params, updates, kappas)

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
        torch._foreach_mul_(updates, lr)

    return updates