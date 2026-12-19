"""Foreach (multi-tensor) step for Muon_adv / AdaMuon_adv.

Mirrors the per-parameter reference path (``step_parameter`` /
``_muon_step_parameter``) while fusing the elementwise ops with
``torch._foreach_*`` and the Newton-Schulz iteration with grouped
``triton_foreach_baddbmm`` launches (see ``util/foreach/fh_newton_schulz``).

Scope (features gated out of foreach mode at construction): factored/bf16_sr/
int8_sr state precision, nnmf/vector_reshape, low_rank_ortho, 1-D muon params
(the reference raises on them anyway), compiled_optimizer, the aux-Adam
kourkoutas variant and quantized/SR aux-Adam state precision (their in-helper
RNG draws cannot be interleaved with the batched SR pre-draws).

SR noise and spectral power-iteration init draws are pre-taken in ORIGINAL
param order (init + anchor + SR draw per param in one loop), mirroring the
reference's per-param interleaved consumption of the seeded generator --
see the foreach-signsgd lesson in AGENTS.md.
"""

import math

import torch

from ...util import param_update
from ...util.Muon_util import approx_mars
from ...util.scaled_optm import scale_eps
from ...util.state_util import get_state
from ...util import Muon_AuxAdam
from ...util.foreach.fh_orthograd import _foreach_orthogonalize_gradient
from ...util.foreach.fh_newton_schulz import foreach_newton_schulz
from ...util.foreach.fh_param_update import foreach_apply_parameter_update
from ...util.foreach.fh_scaled_optm import _foreach_collect_spectral_vars, foreach_scale_update
from ...util.foreach.triton import triton_foreach_atan2_, triton_foreach_mean

# AdaMuon atan2 scaling constant (mirrors AdaMuon_adv.A)
A = 4 / math.pi


@torch.no_grad()
def foreach_step(self, group: dict) -> None:
    """
    Foreach/multi-tensor step for a Muon_adv/AdaMuon_adv parameter group.

    Muon and aux-AdamW params are split (``state['is_muon']``) and processed as
    two batches: the aux-Adam subset defers to the per-param reference helper
    (its math is not worth fusing and parity matters more), the muon subset runs
    the fully fused foreach pipeline.
    """
    params = [p for p in group['params'] if p.grad is not None]
    if not params:
        return

    cwd = group.get('centered_wd', 0.0)
    sr = getattr(self, 'stochastic_rounding', False)
    anchors: list = [None] * len(params)
    random_int_tensors: list = [None] * len(params)

    # Per-param prep in ORIGINAL param order: init state, collect the
    # centered-wd anchor, pre-draw the SR noise. The reference interleaves
    # these draws per param (init_state may draw spectral power-iteration
    # vectors; SR noise is drawn inside apply_parameter_update), so the
    # foreach path must consume the seeded generator in the same order.
    for i, p in enumerate(params):
        self._init_state(p, group)
        if cwd != 0.0 and 'anchor_data' in self.state[p]:
            # Mirror dequantize_anchor(..., p_calc.dtype): the fp32 SR path
            # upcasts bf16 params (and their anchors) before the decay.
            # 'full' mode is the only one supported in foreach (gated).
            dtype = torch.float32 if (p.dtype == torch.bfloat16 and sr) else p.dtype
            anchors[i] = self.state[p]['anchor_data'].to(dtype)
        if sr and p.dtype == torch.bfloat16:
            random_int_tensors[i] = param_update._get_random_int_for_sr(p)

    muon_idx = [i for i, p in enumerate(params) if self.state[p]['is_muon']]
    adam_idx = [i for i, p in enumerate(params) if not self.state[p]['is_muon']]

    if adam_idx:
        _foreach_step_adam(self, group, [params[i] for i in adam_idx],
                           [random_int_tensors[i] for i in adam_idx])

    if muon_idx:
        _foreach_step_muon(self, group,
                           [params[i] for i in muon_idx],
                           [random_int_tensors[i] for i in muon_idx],
                           [anchors[i] for i in muon_idx])


@torch.no_grad()
def _foreach_step_adam(self, group: dict, params: list, noise_list: list) -> None:
    """Aux-AdamW subset: per-param reference step (mirrors Muon_adv's adam branch
    in step_parameter, including the pre-generated SR noise)."""
    beta1_adam, beta2_adam = group['adam_betas']
    for p, noise in zip(params, noise_list):
        state = self.state[p]
        step = state['step']
        if group['adam_use_bias_correction']:
            current_step = step + 1
            bias_correction1 = 1.0 - beta1_adam ** current_step
            sqrt_bias_correction2 = (1.0 - beta2_adam ** current_step) ** 0.5
        else:
            bias_correction1 = 1.0
            sqrt_bias_correction2 = 1.0
        step_size = group['lr'] / bias_correction1
        Muon_AuxAdam._adam_step_parameter(
            self, p, p.grad, state, group, beta1_adam, beta2_adam,
            sqrt_bias_correction2, step_size, noise, None)
        state['step'] += 1


@torch.no_grad()
def _foreach_step_muon(self, group: dict, params: list, noise_list: list,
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

    for p in params:
        if p.dim() < 2:
            raise ValueError(
                "foreach muon path requires muon params with ndim >= 2 (got a "
                f"{p.dim()}D param {tuple(p.shape)}). The reference path raises "
                "on 1-D muon params too; use vector_reshape or a lower rank."
            )

    # MARS-M (per param; mutates grads + last_grad in place, like approx_mars)
    if group.get('approx_mars', False):
        for i in range(len(params)):
            grads[i] = approx_mars(grads[i], states[i]['last_grad'], group['mars_gamma'], beta1)

    # state_precision 'fp32' upcast (factored/bf16_sr/int8_sr are gated out;
    # mirrors upcast_grad_for_precision)
    if group.get('state_precision', 'auto') == 'fp32':
        grads = [g.float() for g in grads]

    # OrthoGrad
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
            u = torch._foreach_clone(g_grads)
            torch._foreach_lerp_(u, g_mts, nv_coef)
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
        sq = torch._foreach_mul(ns_outs, ns_outs)
        msu = triton_foreach_mean(sq, dim=1, dtype=v_list[0].dtype)
        torch._foreach_lerp_(v_list, msu, 1.0 - nbeta2)
        den = torch._foreach_sqrt(v_list)
        torch._foreach_add_(den, [neps] * len(ns_outs))
        torch._foreach_div_(ns_outs, [d.unsqueeze(1) for d in den])

    # AdaMuon second moment + adaptive scaling (in-place; reshapes updates to
    # the original param shape like the reference)
    if is_adamuon and not group.get('normuon_variant', False):
        _foreach_adamuon_second_moment(self, group, states, params, ns_outs, beta2)

    # Spectral normalization / RMS rescaling (operates on the NS output before
    # the final reshape, like the reference; spectral uses the raw lr)
    if is_adamuon:
        step_scale = lr * A if group['use_atan2'] and not group.get('normuon_variant', False) else lr
    else:
        step_scale = lr

    if group.get('spectral_normalization', False):
        u_states = [st['spectral_u'] for st in states]
        v_states = [st['spectral_v'] for st in states]
        _, _, spectral_target = _foreach_collect_spectral_vars(self, params, lr)
        ns_outs = list(foreach_scale_update(params, ns_outs, lr,
                                            u_state=u_states, v_state=v_states,
                                            target_scale=spectral_target))
    else:
        _foreach_rms_adjustment(ns_outs, step_scale, group.get('rms_rescaling', True))

    ns_outs = [u.reshape(p.shape) for u, p in zip(ns_outs, params)]

    # Decoupled/cautious/centered wd + update (bf16 SR with the pre-drawn noise)
    foreach_apply_parameter_update(self, params, group, ns_outs, lr,
                                   random_int_tensors=noise_list,
                                   anchors=anchors if group.get('centered_wd', 0.0) != 0.0 else None)


@torch.no_grad()
def _foreach_auto_projection(updates: list, params: list, group: dict) -> None:
    """foreach mirror of Muon_util._auto_projection_for_adamuon: p=1 sign
    (foreach sign_), p=2 no-op, general p per param."""
    auto = group.get('auto_projection', False)
    base_p = group.get('kappa_p', 1.0)
    sign_idx = []
    for i, p in enumerate(params):
        kp = 2.0 if (auto and p.ndim >= 4) else base_p
        if kp == 1.0:
            sign_idx.append(i)
        elif kp != 2.0:
            u = updates[i]
            num = u.sign() * u.abs().pow_(kp - 1.0)
            den = u.norm(p=kp).pow_(kp - 1.0).clamp_min_(1e-12)
            updates[i] = num.div_(den)
    if sign_idx:
        torch._foreach_sign_([updates[i] for i in sign_idx])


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
        v_dtype = g_vts[0].dtype
        g_upd = [updates[i] for i in idxs]
        if g_upd[0].dtype != v_dtype:
            # reference's addcmul_ casts lower-precision updates up (exact for fp32)
            g_upd = [u.float() if u.dtype != v_dtype else u for u in g_upd]
        torch._foreach_addcmul_(g_vts, g_upd, g_upd, value=1.0 - beta2)

        g_den = torch._foreach_sqrt(g_vts)
        if group['use_atan2']:
            # update.atan2_(denom): fused triton foreach atan2 (falls back to
            # Tensor.atan2_ per pair when dtypes differ, matching torch's
            # mixed-dtype in-place semantics)
            triton_foreach_atan2_(g_upd, g_den)
        elif all(updates[i].dtype == g_den[j].dtype for j, i in enumerate(idxs)):
            # denom.sqrt_().add_(adaptive_eps); update.div_(denom)
            eps_list = [scale_eps(group['eps'], params[i]) for i in idxs]
            torch._foreach_add_(g_den, eps_list)
            torch._foreach_div_(g_upd, g_den)
        else:
            # Mixed update/state dtype: the reference divides the lower-precision
            # update by the higher-precision denom in-place (torch promotes), so
            # mirror it exactly instead of foreach-promoting.
            for j, i in enumerate(idxs):
                updates[i].div_(g_den[j])


@torch.no_grad()
def _foreach_rms_adjustment(updates: list, lr: float, rms_rescaling: bool) -> None:
    """foreach mirror of Muon_util.rms_adjustment (in-place). Per-tensor norms
    keep torch.linalg.vector_norm so the scale is bitwise-identical to the
    reference."""
    if rms_rescaling:
        # RMS-aligned rescaling: target RMS 0.2 (Adam value)
        norms = [torch.linalg.vector_norm(u) for u in updates]
        torch._foreach_clamp_min_(norms, 1e-8)
        scales = [(lr * 0.2 * math.sqrt(u.numel())) / n for n, u in zip(norms, updates)]
        torch._foreach_mul_(updates, scales)
    else:
        # Original Muon scaling
        scaling = [math.sqrt(max(1, u.size(-2) / u.size(-1))) for u in updates]
        torch._foreach_mul_(updates, scaling)