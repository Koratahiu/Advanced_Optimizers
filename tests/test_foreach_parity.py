"""
Foreach-vs-reference parity tests for the Advanced_Optimizers foreach paths.

Each test builds ONE parameter set and ONE grad sequence, clones them per
mode, and runs the optimizer with foreach=True vs foreach=False under
identical seeds/grads, asserting the final parameters match within a
dtype-appropriate tolerance.

Parity mechanics:
  * Build ONE input set and clone per mode -- never regenerate random inputs
    between modes (e.g. mutate_grad option).
  * Reset the per-device generator (adv_optm.util.param_update.set_seed)
    before EACH optimizer construction: the ctors pre-initialize spectral
    state (RNG draws), and SR noise draws during steps leave the generator
    advanced -- resetting only before the step loops would let one mode's
    ctor draw a polluted init while the other draws the seeded one.
  * fp32 parity is ~1e-6 level; tolerances below are loose enough for
    reduction-order noise but tight enough to catch real divergences
    (which are O(1) or O(lr)).

Run with pytest, or standalone (no pytest required):
    PYTHONPATH=. python tests/test_foreach_parity.py
"""
from __future__ import annotations

import torch

from adv_optm.optim import AdamW_adv, AdaMuon_adv, Adopt_adv, Lion_adv, Muon_adv, SignSGD_adv, SinkSGD_adv
from adv_optm.util import param_update

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Mixed shapes: matrix, vector, 3-D matrix
SHAPES = [(8, 16), (16,), (4, 4, 4)]
# Packed OFT shapes: n_el = C(bs, 2) -> bs=4 (n_el=6, batch=1) and
# bs=8 (n_el=28, batch=2); two block sizes exercise the group splitting.
OFT_SHAPES = [(1, 6), (2, 28)]
# Muon/AdaMuon need ndim >= 2: square, tall (transpose path), conv-like 3-D
# (flatten path), and a 4-D conv for AdaMuon auto-projection (p=2).
MUON_SHAPES = [(8, 16), (16, 8), (4, 4, 4)]
MUON4D_SHAPES = [(2, 3, 4, 4), (8, 16)]

STEPS = 3
RTOL = 2e-2
ATOL = 1e-6
MUON_ATOL = 2e-3  # fp32-epilogue NS last step: no bf16 round-trip vs the reference
RTOL_BF16 = 5e-2


def _run_pair(
    cls,
    cfg,
    shapes=SHAPES,
    dtypes=None,
    steps=STEPS,
    seed=0,
    rtol=RTOL,
    atol=ATOL,
    grad_hook=None,
    param_setup=None,
):
    """
    Runs cls(params, foreach=True, **cfg) and cls(params, foreach=False, **cfg)
    on identical cloned params/grads and asserts the final params match.

    grad_hook(grads) may mutate the ONE grad set (e.g. set a grad to None to
    make step counts diverge within a group); param_setup(p, i) may set
    attributes (e.g. _is_oft, _oft_scale_factor).
    """
    dtypes = dtypes or [torch.float32] * len(shapes)
    torch.manual_seed(seed)
    pa = [torch.randn(s, device=DEV, dtype=d) * 0.1 for s, d in zip(shapes, dtypes)]
    torch.manual_seed(seed)
    pb = [torch.randn(s, device=DEV, dtype=d) * 0.1 for s, d in zip(shapes, dtypes)]
    for i, p in enumerate(pa + pb):
        if param_setup is not None:
            param_setup(p, i)

    # ONE grad set, cloned per mode/step (some paths mutate p.grad in-place)
    torch.manual_seed(seed + 1000)
    grads = [[torch.randn(p.shape, device=DEV, dtype=p.dtype) for p in pa] for _ in range(steps)]
    if grad_hook is not None:
        grad_hook(grads)

    dev = pa[0].device
    param_update.set_seed(dev)
    opt_a = cls(pa, foreach=True, **cfg)
    for t in range(steps):
        for p, g in zip(pa, grads[t]):
            p.grad = None if g is None else g.clone()
        opt_a.step()

    param_update.set_seed(dev)
    opt_b = cls(pb, foreach=False, **cfg)
    for t in range(steps):
        for p, g in zip(pb, grads[t]):
            p.grad = None if g is None else g.clone()
        opt_b.step()

    for i, (a, b) in enumerate(zip(pa, pb)):
        torch.testing.assert_close(
            a, b, rtol=rtol, atol=atol, msg=f"param {i} {tuple(a.shape)} mismatch"
        )
    return pa, pb


def _setup_spectral_oft(p, i):
    """Mark a param as packed OFT and give it a distinct _oft_scale_factor."""
    p._is_oft = True
    p._oft_scale_factor = 1.0 if i % 2 == 0 else 0.7


# ---------------------------------------------------------------- SignSGD

def test_signsgd_plain():
    _run_pair(SignSGD_adv, dict(lr=0.1, momentum=0.0))


def test_signsgd_nesterov():
    _run_pair(SignSGD_adv, dict(lr=0.1, momentum=0.9, nesterov=True))


def test_signsgd_snr_normedmt():
    _run_pair(SignSGD_adv, dict(lr=0.1, momentum=0.9, normed_momentum=True, snr_cond=True))


def test_signsgd_sso_geo_wd():
    _run_pair(SignSGD_adv, dict(lr=0.1, stochastic_sign=True, geometric_wd=True, weight_decay=0.1))


def test_signsgd_sso_geo_snr_normedmt():
    _run_pair(
        SignSGD_adv,
        dict(
            lr=0.1, stochastic_sign=True, geometric_wd=True, weight_decay=0.1,
            snr_cond=True, normed_momentum=True, momentum=0.9,
        ),
    )


def test_signsgd_cwd_full():
    _run_pair(
        SignSGD_adv,
        dict(lr=0.1, momentum=0.9, centered_wd=0.1, centered_wd_mode='full'),
    )


def test_signsgd_bf16_sr():
    _run_pair(
        SignSGD_adv,
        dict(lr=0.1, stochastic_sign=True, geometric_wd=True, weight_decay=0.1),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_signsgd_mixed_dtype():
    _run_pair(
        SignSGD_adv,
        dict(lr=0.1, stochastic_sign=True, geometric_wd=True, weight_decay=0.1),
        dtypes=[torch.float32, torch.bfloat16, torch.float32],
        rtol=RTOL_BF16,
    )


def test_signsgd_state_fp32():
    # Regression: the foreach path must upcast grads for state_precision='fp32'
    # (reference: upcast_grad_for_precision in _step_parameter). Without it the
    # fp32 momentum buffers lerp toward bf16 grads and _foreach_lerp_ raises;
    # even with momentum=0 the sign/wd/scaling math would silently run in bf16
    # instead of fp32.
    _run_pair(
        SignSGD_adv,
        dict(lr=0.01, momentum=0.9, state_precision='fp32'),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_signsgd_spectral_vector_state_fp32():
    # 1-D params carry no spectral state (init_spectral_norm is gated by
    # is_spectral), so the reference routes them to max-abs normalization --
    # deterministic, no bf16 power-iteration chaos. Exercises the fp32-state
    # grad upcast + foreach_max_abs_normalization on the vector path.
    _run_pair(
        SignSGD_adv,
        dict(lr=0.05, spectral_normalization=True, state_precision='fp32'),
        shapes=[(16,), (32,)],
        dtypes=[torch.bfloat16] * 2,
        rtol=RTOL_BF16,
    )


# ---------------------------------------------------------------- SinkSGD

def test_sinksgd_sr_sinkhorn():
    _run_pair(SinkSGD_adv, dict(lr=0.1))


def test_sinksgd_momentum_nesterov():
    _run_pair(SinkSGD_adv, dict(lr=0.1, momentum=0.9, nesterov=True))


def test_sinksgd_snr_geo():
    # Regression (wd-scaler exponent): the snr_cond denominators handed to the
    # geometric_wd scaler must be the RAW (1 - mean(buf^2)) values -- the
    # scaler applies its own sqrt (mirroring get_sinkhorn_wd_scaler). An
    # in-place rsqrt on the caller side changed the effective exponent from
    # +1/2 to -1/4 (~5% scaler error); large wd + enough steps make the E2E
    # drift exceed RTOL. Tight rtol: fp32 parity here is ~1e-7, the bug gives
    # ~4e-3 (measured); the vector param is unaffected (signsgd wd target).
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, momentum=0.9, snr_cond=True, geometric_wd=True, weight_decay=1.0),
        steps=6,
        rtol=1e-4,
        atol=1e-6,
    )


def test_sinksgd_normed_mt():
    _run_pair(SinkSGD_adv, dict(lr=0.1, momentum=0.9, normed_momentum=True))


def test_sinksgd_state_fp32():
    # Regression: foreach must upcast grads for state_precision='fp32'
    # (reference: upcast_grad_for_precision). Without it the fp32 momentum
    # buffer lerps toward bf16 grads (_foreach_lerp_ raises), and the sinkhorn
    # iterations silently run in the param dtype instead of fp32.
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, momentum=0.9, state_precision='fp32'),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_sinksgd_oft():
    _run_pair(SinkSGD_adv, dict(lr=0.1, oft_mode=True), shapes=OFT_SHAPES)


def test_sinksgd_spectral_oft():
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, oft_mode=True, spectral_normalization=True),
        shapes=OFT_SHAPES,
        param_setup=_setup_spectral_oft,
    )


def test_sinksgd_spectral_oft_ortho():
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, oft_mode=True, spectral_normalization=True, orthogonal_sinkhorn=True),
        shapes=OFT_SHAPES,
        param_setup=_setup_spectral_oft,
    )


def test_sinksgd_spectral_oft_momentum():
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, oft_mode=True, spectral_normalization=True, momentum=0.9),
        shapes=OFT_SHAPES,
        param_setup=_setup_spectral_oft,
    )


def test_sinksgd_spectral_oft_bf16():
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, oft_mode=True, spectral_normalization=True),
        shapes=OFT_SHAPES,
        dtypes=[torch.bfloat16] * 2,
        param_setup=_setup_spectral_oft,
        rtol=RTOL_BF16,
    )


def test_sinksgd_ortho_sinkhorn():
    # Regression (fused prodsum): the SR-sinkhorn ortho projection computes
    # <p, g> via triton_foreach_prodsum instead of mul-then-sum (product in
    # input dtype, fp32 accum; fp32 col-class reductions may carry <=1 ulp
    # FMA noise). Tight rtol: the projection is semantic, drift here is O(1),
    # fp32 parity noise ~1e-7.
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, momentum=0.9, orthogonal_sinkhorn=True),
        rtol=1e-4,
        atol=1e-6,
    )


def test_sinksgd_cwd_float8():
    # float8 anchors are allowed under foreach: the anchor state stays fp8
    # (4x smaller than 'full') and is dequantized to the compute dtype at
    # apply time (mirrors the reference's dequantize_anchor(p, state, group,
    # p_calc.dtype)). Both modes quantize from identical initial params, so
    # parity is exact up to fp rounding.
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, momentum=0.9, centered_wd=0.1, centered_wd_mode='float8'),
        rtol=1e-4,
        atol=1e-6,
    )


def test_sinksgd_cwd_float8_bf16_sr():
    # float8 anchors + bf16 params + stochastic rounding: the SR path upcasts
    # params to fp32, so the anchor cast must target the fp32 compute dtype
    # (reference: dequantize_anchor(..., p_calc.dtype)).
    _run_pair(
        SinkSGD_adv,
        dict(lr=0.1, momentum=0.9, centered_wd=0.1, centered_wd_mode='float8'),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


# ---------------------------------------------------------------- AdamW

def test_adamw_basic():
    _run_pair(AdamW_adv, dict(lr=1e-3, weight_decay=0.01))


def test_adamw_atan2():
    _run_pair(AdamW_adv, dict(lr=1e-3, weight_decay=0.01, use_atan2=True))


def test_adamw_fisher_wd():
    _run_pair(AdamW_adv, dict(lr=1e-3, weight_decay=0.01, fisher_wd=True))


def test_adamw_nesterov():
    _run_pair(AdamW_adv, dict(lr=1e-3, weight_decay=0.01, nesterov=True))


def test_adamw_no_bias_correction():
    _run_pair(AdamW_adv, dict(lr=1e-3, weight_decay=0.01, use_bias_correction=False))


def test_adamw_cautious_wd():
    _run_pair(AdamW_adv, dict(lr=1e-3, weight_decay=0.01, cautious_wd=True))


def test_adamw_normed_momentum():
    # Regression: foreach must normalize the grads BEFORE the momentum update
    # (and mirror the reference's in-place p.grad normalization); skipping the
    # whole normed path diverges O(lr) per step.
    _run_pair(AdamW_adv, dict(lr=0.05, normed_momentum=True))


def test_adamw_normed_momentum_atan2():
    _run_pair(AdamW_adv, dict(lr=0.05, normed_momentum=True, use_atan2=True))


def test_adamw_normed_momentum_nesterov():
    # nesterov + normed_momentum: the nesterov lerp must use the NORMALIZED grads
    _run_pair(AdamW_adv, dict(lr=0.05, normed_momentum=True, nesterov=True))


def test_adamw_state_fp32():
    # Regression: state_precision='fp32' upcasts grads to fp32 (reference:
    # upcast_grad_for_precision); without the foreach upcast, _foreach_* mixes
    # fp32 state with bf16 grads and raises a dtype error.
    _run_pair(
        AdamW_adv,
        dict(lr=0.05, state_precision='fp32'),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


# ---------------------------------------------------------------- Adopt

def test_adopt_basic():
    _run_pair(Adopt_adv, dict(lr=1e-3, weight_decay=0.01))


def test_adopt_atan2():
    _run_pair(Adopt_adv, dict(lr=1e-3, weight_decay=0.01, use_atan2=True))


def test_adopt_fisher_wd():
    _run_pair(Adopt_adv, dict(lr=1e-3, weight_decay=0.01, fisher_wd=True))


def test_adopt_no_clip():
    _run_pair(Adopt_adv, dict(lr=1e-3, weight_decay=0.01, clip_lambda=None))


def test_adopt_float_clip_lambda():
    # clip_lambda returning a plain float (documented Callable[[int], float])
    _run_pair(Adopt_adv, dict(lr=1e-3, weight_decay=0.01, clip_lambda=lambda step: float(step) ** 0.25))


def test_adopt_nesterov():
    _run_pair(Adopt_adv, dict(lr=1e-3, weight_decay=0.01, nesterov=True))


def test_adopt_clip_per_param_steps():
    """
    Regression: the foreach clip must use each param's OWN step, not the
    group's first param's step. p2's grad is None on step 0, so it joins the
    group one step late and its clip_lambda(step) diverges from p1's; the
    large grads then make the clip bind on both.
    """
    def grad_hook(grads):
        grads[0][1] = None       # p2 misses step 0 -> diverging steps
        grads[2][1].mul_(50.0)   # make the clip bind
        grads[3][1].mul_(50.0)

    _run_pair(
        Adopt_adv,
        dict(lr=1e-3, weight_decay=0.0),
        steps=4,
        grad_hook=grad_hook,
        rtol=1e-5,
        atol=1e-7,
    )


def test_adopt_state_fp32():
    # Regression: foreach must upcast grads for state_precision='fp32'
    # (reference: upcast_grad_for_precision). The crash hits from step 2 (the
    # first step only inits v_t from the RAW grad, mirroring the reference's
    # __init_vt-before-upcast order in step_parameter).
    _run_pair(
        Adopt_adv,
        dict(lr=0.01, state_precision='fp32'),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_adopt_atan2_state_fp32():
    # atan2/spectral modes skip the first-step init-only return, so the
    # crash hits on step 1.
    _run_pair(
        Adopt_adv,
        dict(lr=0.01, use_atan2=True, state_precision='fp32'),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_adopt_grad_not_mutated():
    # Regression: foreach_adopt used to normalize INTO the grad tensors
    # (triton_foreach_atan2_(g_grads, ...) / _foreach_div_(g_grads, ...)),
    # corrupting p.grad from step 2 on (step 1 is the vt-init skip for the
    # div mode). The reference writes the normalized grad into a SEPARATE
    # denom tensor (torch.atan2(grad, denom, out=denom) /
    # torch.div(grad, denom.add_(eps), out=denom)), so p.grad survives the
    # step. Params matched bitwise, so param-only parity never caught it.
    shapes = [(8, 16), (16,), (4, 4, 4)]
    steps = 3
    for cfg in (dict(lr=0.05), dict(lr=0.05, use_atan2=True)):
        tag = 'atan2' if cfg.get('use_atan2') else 'div'
        torch.manual_seed(0)
        params = [torch.randn(s, device=DEV, dtype=torch.bfloat16) * 0.1 for s in shapes]
        torch.manual_seed(1000)
        grads = [[torch.randn(p.shape, device=DEV, dtype=torch.bfloat16) for p in params] for _ in range(steps)]

        param_update.set_seed(params[0].device)
        opt = Adopt_adv(params, foreach=True, mutate_grads=False, **cfg)
        for t in range(steps):
            for p, g in zip(params, grads[t]):
                p.grad = g.clone()
            raw = [p.grad.clone() for p in params]
            opt.step()
            for i, (p, r) in enumerate(zip(params, raw)):
                assert torch.equal(p.grad, r), (
                    f"param {i} {tuple(p.shape)} ({tag} mode): foreach_adopt "
                    f"mutated p.grad in place at step {t}"
                )
                assert torch.isfinite(p).all(), f"param {i} ({tag} mode) went non-finite"


# ---------------------------------------------------------------- Muon

def test_muon_basic():
    _run_pair(Muon_adv, dict(lr=0.1), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_muon_nesterov():
    _run_pair(Muon_adv, dict(lr=0.1, nesterov=True), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_muon_aux_adam_mix():
    # The 1-D param in SHAPES is not muon-suitable -> routed to the aux-AdamW
    # batch (per-param reference fallback) while the matrices go through the
    # fused foreach muon path.
    _run_pair(Muon_adv, dict(lr=0.1), atol=MUON_ATOL)


def test_muon_wd_cautious_cwd():
    _run_pair(
        Muon_adv,
        dict(lr=0.1, weight_decay=0.1, cautious_wd=True, centered_wd=0.1, centered_wd_mode='full'),
        shapes=MUON_SHAPES,
        atol=MUON_ATOL,
    )


def test_muon_ortho_flattened():
    _run_pair(
        Muon_adv,
        dict(lr=0.1, orthogonal_gradient='flattened'),
        shapes=MUON_SHAPES,
        atol=MUON_ATOL,
    )


def test_muon_ortho_per_row():
    _run_pair(
        Muon_adv,
        dict(lr=0.1, orthogonal_gradient='per_row'),
        shapes=MUON_SHAPES,
        atol=MUON_ATOL,
    )


def test_muon_cns():
    _run_pair(
        Muon_adv,
        dict(lr=0.1, accelerated_ns=True),
        shapes=MUON_SHAPES,
        atol=MUON_ATOL,
    )


def test_muon_no_rms_rescaling():
    # Regression: the non-RMS branch of rms_adjustment folds lr into the
    # scaling (lr * sqrt(max(1, r/c))); omitting lr scaled updates by 1/lr.
    _run_pair(
        Muon_adv,
        dict(lr=0.05, rms_rescaling=False),
        shapes=MUON_SHAPES,
        atol=MUON_ATOL,
    )


def test_adamuon_no_rms_rescaling():
    # Same branch via AdaMuon (step_scale = lr * A for use_atan2)
    _run_pair(
        AdaMuon_adv,
        dict(lr=0.05, rms_rescaling=False),
        shapes=MUON_SHAPES,
        atol=MUON_ATOL,
    )


def test_muon_spectral():
    _run_pair(
        Muon_adv,
        dict(lr=0.1, spectral_normalization=True),
        shapes=MUON_SHAPES,
        atol=MUON_ATOL,
    )


def test_muon_spectral_bf16():
    # bf16 spectral power iteration is CHAOTIC: a 1e-3 perturbation of the
    # initial spectral_u drifts O(1) after 3 steps even between two reference
    # runs (bf16 mv rounding feeds back through u -> scale -> update -> u),
    # so exact foreach-vs-reference parity cannot be asserted here (same
    # lesson class as the degenerate OFT-Sinkhorn regime in AGENTS.md).
    # Single-step check: finiteness + loose agreement only.
    torch.manual_seed(0)
    params = [torch.nn.Parameter(
        torch.randn(s, device=DEV, dtype=torch.bfloat16) * 0.1) for s in MUON_SHAPES]
    torch.manual_seed(1000)
    grads = [torch.randn(p.shape, device=DEV, dtype=p.dtype) for p in params]

    results = []
    for foreach in (True, False):
        ps = [torch.nn.Parameter(p.detach().clone()) for p in params]
        opt = Muon_adv(ps, lr=0.1, spectral_normalization=True, foreach=foreach)
        for p, g in zip(ps, grads):
            p.grad = g.clone()
        opt.step()
        results.append([p.detach().float().clone() for p in ps])

    for i, p in enumerate(params):
        a, b = results[0][i], results[1][i]
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"non-finite param {i}"
        diff = (a - b).abs().max().item()
        assert diff <= 0.05, (
            f"param {i} ({tuple(p.shape)}) foreach-vs-ref diff {diff:.3g} exceeds "
            f"the loose single-step bound (bf16 spectral is chaotic)")


def test_muon_spectral_state_fp32():
    # Regression: spectral state is created with the PARAM dtype
    # (init_spectral_norm), so fp32-upcast grads (state_precision='fp32')
    # hit torch.mv's same-dtype requirement in triton_foreach_mv's fallback;
    # foreach_spectral_normalization must cast the update to u_state.dtype
    # first (reference: update.to(u_state.dtype) in spectral_normalization).
    # bf16 spectral power iteration is CHAOTIC (see test_muon_spectral_bf16),
    # so single-step: finiteness + loose bound only.
    torch.manual_seed(0)
    params = [torch.nn.Parameter(
        torch.randn(s, device=DEV, dtype=torch.bfloat16) * 0.1) for s in MUON_SHAPES]
    torch.manual_seed(1000)
    grads = [torch.randn(p.shape, device=DEV, dtype=p.dtype) for p in params]

    results = []
    for foreach in (True, False):
        ps = [torch.nn.Parameter(p.detach().clone()) for p in params]
        opt = Muon_adv(ps, lr=0.1, spectral_normalization=True,
                       state_precision='fp32', foreach=foreach)
        for p, g in zip(ps, grads):
            p.grad = g.clone()
        opt.step()
        results.append([p.detach().float().clone() for p in ps])

    for i, p in enumerate(params):
        a, b = results[0][i], results[1][i]
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"non-finite param {i}"
        diff = (a - b).abs().max().item()
        assert diff <= 0.05, (
            f"param {i} ({tuple(p.shape)}) foreach-vs-ref diff {diff:.3g} exceeds "
            f"the loose single-step bound (bf16 spectral is chaotic)")


def _spectral_mixed_pair(cls, cfg, tag):
    """Mixed matrix+vector+4D group with spectral_normalization: 1-D params
    carry no spectral state (init_spectral_norm gated on is_spectral), so the
    foreach collector must tolerate missing state and route them to max-abs
    (previously: KeyError 'spectral_u'). bf16 spectral is chaotic -> single
    step, finiteness + loose bound."""
    torch.manual_seed(0)
    params = [torch.nn.Parameter(
        torch.randn(s, device=DEV, dtype=torch.bfloat16) * 0.1) for s in SHAPES]
    torch.manual_seed(1000)
    grads = [torch.randn(p.shape, device=DEV, dtype=p.dtype) for p in params]

    results = []
    for foreach in (True, False):
        ps = [torch.nn.Parameter(p.detach().clone()) for p in params]
        opt = cls(ps, foreach=foreach, **cfg)
        for p, g in zip(ps, grads):
            p.grad = g.clone()
        opt.step()
        results.append([p.detach().float().clone() for p in ps])

    for i, p in enumerate(params):
        a, b = results[0][i], results[1][i]
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), f"{tag}: non-finite param {i}"
        diff = (a - b).abs().max().item()
        assert diff <= 0.05, (
            f"{tag}: param {i} ({tuple(p.shape)}) foreach-vs-ref diff {diff:.3g} "
            f"exceeds the loose single-step bound (bf16 spectral is chaotic)")


def test_adamw_spectral_mixed_state_fp32():
    # Regression: _foreach_collect_spectral_vars read state['spectral_u'] for
    # EVERY param in the bucket; 1-D params (no spectral state) raised
    # KeyError. The collector is now None-tolerant and foreach_scale_update
    # routes stateless params to max-abs normalization.
    _spectral_mixed_pair(AdamW_adv,
                         dict(lr=0.1, spectral_normalization=True, state_precision='fp32'),
                         'adamw_spectral_mixed')


def test_muon_spectral_mixed_state_fp32():
    # Same regression for the Muon path (foreach_muon used to read
    # st['spectral_u'] directly for every param).
    _spectral_mixed_pair(Muon_adv,
                         dict(lr=0.1, spectral_normalization=True, state_precision='fp32'),
                         'muon_spectral_mixed')


def test_muon_bf16_sr():

    _run_pair(
        Muon_adv,
        dict(lr=0.1),
        shapes=MUON_SHAPES,
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
        atol=MUON_ATOL,
    )


def test_muon_cwd_bf16():
    # centered_wd with bf16 SR: anchors upcast fp32 like dequantize_anchor
    _run_pair(
        Muon_adv,
        dict(lr=0.1, centered_wd=0.1, centered_wd_mode='full'),
        shapes=MUON_SHAPES,
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
        atol=MUON_ATOL,
    )


def test_muon_mixed_dtype():
    _run_pair(
        Muon_adv,
        dict(lr=0.1),
        shapes=MUON_SHAPES,
        dtypes=[torch.float32, torch.bfloat16, torch.float32],
        rtol=RTOL_BF16,
        atol=MUON_ATOL,
    )


def test_muon_state_fp32():
    _run_pair(
        Muon_adv,
        dict(lr=0.1, state_precision='fp32'),
        shapes=MUON_SHAPES,
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
        atol=MUON_ATOL,
    )


def test_muon_mars_state_fp32():
    # Regression: the fp32 grad upcast must run BEFORE approx_mars (the
    # reference upcasts first in _muon_step_parameter), else the MARS
    # correction is computed in bf16 instead of fp32 (~5e-3 E2E drift).
    _run_pair(
        Muon_adv,
        dict(lr=0.1, approx_mars=True, state_precision='fp32'),
        shapes=MUON_SHAPES,
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
        atol=MUON_ATOL,
    )


def test_muon_foreach_gate():
    # Gated features must raise at construction, not silently misbehave
    p = torch.nn.Parameter(torch.randn(8, 16, device=DEV))
    for cfg in (dict(low_rank_ortho=True), dict(state_precision='bf16_sr'),
                dict(compiled_optimizer=True), dict(vector_reshape=True)):
        try:
            Muon_adv([p], foreach=True, **cfg)
            raise AssertionError(f"foreach gate missed {cfg}")
        except ValueError:
            pass


# ---------------------------------------------------------------- AdaMuon

def test_adamuon_basic():
    _run_pair(AdaMuon_adv, dict(lr=0.1), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_adamuon_atan2():
    _run_pair(AdaMuon_adv, dict(lr=0.1, use_atan2=True), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_adamuon_auto_projection_conv():
    # 4-D params take the p=2 (spherical, no-op) branch; matrices p=1 (sign)
    _run_pair(AdaMuon_adv, dict(lr=0.1), shapes=MUON4D_SHAPES, atol=MUON_ATOL)


def test_adamuon_kappa_general_p():
    _run_pair(AdaMuon_adv, dict(lr=0.1, kappa_p=1.5, auto_projection=False), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_adamuon_normuon():
    _run_pair(AdaMuon_adv, dict(lr=0.1, normuon_variant=True), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_muon_normuon():
    _run_pair(Muon_adv, dict(lr=0.1, normuon_variant=True), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_adamuon_mars():
    _run_pair(AdaMuon_adv, dict(lr=0.1, approx_mars=True), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_adamuon_spectral():
    _run_pair(AdaMuon_adv, dict(lr=0.1, spectral_normalization=True), shapes=MUON_SHAPES, atol=MUON_ATOL)


def test_adamuon_wd_nesterov():
    _run_pair(
        AdaMuon_adv,
        dict(lr=0.1, weight_decay=0.1, nesterov=True, nesterov_coef=0.8,
               cautious_wd=True, centered_wd=0.1, centered_wd_mode='full'),
        shapes=MUON_SHAPES,
        atol=MUON_ATOL,
    )


def test_adamuon_bf16_sr():
    _run_pair(
        AdaMuon_adv,
        dict(lr=0.1),
        shapes=MUON_SHAPES,
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
        atol=MUON_ATOL,
    )


def test_adamuon_mixed_dtype():
    # Mixed param dtypes across the muon bucket: bf16 and fp32 second-moment
    # buckets; _foreach_addcmul_/_foreach_div_ must mirror the reference's
    # per-tensor promoted in-place ops (the removed mixed-dtype fallback).
    _run_pair(
        AdaMuon_adv,
        dict(lr=0.1),
        shapes=MUON_SHAPES,
        dtypes=[torch.float32, torch.bfloat16, torch.bfloat16],
        rtol=RTOL_BF16,
        atol=MUON_ATOL,
    )


def test_adamuon_aux_adam_mix():
    # 1-D param -> aux-AdamW batch; matrices -> fused foreach muon path
    _run_pair(AdaMuon_adv, dict(lr=0.1), atol=MUON_ATOL)


def test_muon_aux_adam_atan2():
    _run_pair(Muon_adv, dict(lr=0.1, adam_use_atan2=True, adam_weight_decay=0.1), atol=MUON_ATOL)


def test_muon_aux_adam_nesterov_no_bias():
    _run_pair(Muon_adv, dict(lr=0.1, adam_nesterov=True, adam_nesterov_coef=0.8,
                             adam_use_bias_correction=False), atol=MUON_ATOL)


def test_muon_aux_adam_fisher_wd():
    _run_pair(Muon_adv, dict(lr=0.1, adam_fisher_wd=True, adam_weight_decay=0.1), atol=MUON_ATOL)


def test_muon_aux_adam_fisher_atan2():
    # atan2 branch uses the stored wd_scaler (now initialized via adam_fisher_wd)
    _run_pair(Muon_adv, dict(lr=0.1, adam_fisher_wd=True, adam_use_atan2=True,
                             adam_weight_decay=0.1), atol=MUON_ATOL)


def test_muon_aux_adam_state_fp32():
    _run_pair(Muon_adv, dict(lr=0.1, adam_state_precision='fp32'), atol=MUON_ATOL)


def test_muon_aux_adam_spectral():
    _run_pair(Muon_adv, dict(lr=0.1, adam_spectral_normalization=True), atol=MUON_ATOL)


def test_adamuon_aux_adam_atan2_nesterov():
    _run_pair(AdaMuon_adv, dict(lr=0.1, adam_use_atan2=True, adam_nesterov=True), atol=MUON_ATOL)


def test_adamuon_cns():
    _run_pair(AdaMuon_adv, dict(lr=0.1, accelerated_ns=True), shapes=MUON_SHAPES, atol=MUON_ATOL)


# ---------------------------------------------------------------- Lion

def test_lion_basic():
    _run_pair(Lion_adv, dict(lr=0.1))


def test_lion_betas():
    _run_pair(Lion_adv, dict(lr=0.1, betas=(0.95, 0.98)))


def test_lion_wd_cautious_scaled():
    _run_pair(Lion_adv, dict(lr=0.1, weight_decay=0.1, cautious_wd=True, scaled_wd=True))


def test_lion_cwd_full():
    _run_pair(
        Lion_adv,
        dict(lr=0.1, weight_decay=0.05, centered_wd=0.1, centered_wd_mode='full'),
    )


def test_lion_sso():
    # stochastic_sign applies the L-inf Sinkhorn stochastic sign INSTEAD of
    # the Lion-K update (reference if/else); the 1-D param short-circuits to
    # the plain sign (no SSO noise draw).
    _run_pair(Lion_adv, dict(lr=0.1, stochastic_sign=True))


def test_lion_sso_wd_cwd():
    _run_pair(
        Lion_adv,
        dict(lr=0.1, stochastic_sign=True, weight_decay=0.1,
             centered_wd=0.1, centered_wd_mode='full'),
    )


def test_lion_kappa_p2():
    # Spherical Lion: L2-normalize then scale by sqrt(N)
    _run_pair(Lion_adv, dict(lr=0.1, kappa_p=2.0))


def test_lion_kappa_general_p():
    # General p: sign(x) * |x|^(p-1), renormalized to L2=sqrt(N)
    _run_pair(Lion_adv, dict(lr=0.1, kappa_p=1.5))


def test_lion_auto_kappa():
    # 4-D params take p=2 (spherical), matrices p=1 (sign)
    _run_pair(Lion_adv, dict(lr=0.1, auto_kappa_p=True), shapes=MUON4D_SHAPES)


def test_lion_ortho_flattened():
    _run_pair(
        Lion_adv,
        dict(lr=0.1, orthogonal_gradient='flattened'),
    )


def test_lion_spectral():
    _run_pair(Lion_adv, dict(lr=0.1, spectral_normalization=True))


def test_lion_state_fp32():
    # Regression: foreach must upcast grads for state_precision='fp32'
    # (reference: upcast_grad_for_precision before any other grad use);
    # bf16 params + SR exercise the fp32-upcast + SR-back path.
    _run_pair(
        Lion_adv,
        dict(lr=0.1, state_precision='fp32'),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_lion_bf16_sr_mixed_dtype():
    _run_pair(
        Lion_adv,
        dict(lr=0.1),
        dtypes=[torch.bfloat16, torch.float32, torch.float16],
        rtol=RTOL_BF16,
    )


def test_lion_sso_bf16():
    # bf16 params + stochastic_sign: exercises the RNG draw ORDER -- the
    # reference draws SSO noise per param first (apply_stochastic_sign_ inside
    # _step_parameter), then the SR int (apply_parameter_update); swapping the
    # pre-draw order desyncs the generator and flips signs from step 2 on.
    _run_pair(
        Lion_adv,
        dict(lr=0.1, stochastic_sign=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_lion_foreach_gate():
    # Gated features must raise at construction, not silently misbehave
    p = torch.nn.Parameter(torch.randn(8, 16, device=DEV))
    for cfg in (dict(state_precision='bf16_sr'), dict(nnmf_factor=True),
                dict(compiled_optimizer=True), dict(vector_reshape=True),
                dict(centered_wd=0.1, centered_wd_mode='int8')):
        try:
            Lion_adv([p], foreach=True, **cfg)
            raise AssertionError(f"foreach gate missed {cfg}")
        except ValueError:
            pass


# ---------------------------------------------------------------- mutate_grads

def test_mutate_grads_adamw():
    # mutate_grads reuses the (dead) grad buffers as the update scratch:
    # beta1>0 copies exp_avg INTO the grad buffers, beta1==0 aliases grads
    # directly. Params must still match the non-mutating reference exactly.
    _run_pair(AdamW_adv, dict(lr=0.1, mutate_grads=True), atol=MUON_ATOL)
    _run_pair(AdamW_adv, dict(lr=0.1, betas=(0.0, 0.999), mutate_grads=True), atol=MUON_ATOL)
    _run_pair(AdamW_adv, dict(lr=0.1, use_atan2=True, mutate_grads=True), atol=MUON_ATOL)
    _run_pair(AdamW_adv, dict(lr=0.1, normed_momentum=True, mutate_grads=True), atol=MUON_ATOL)


def test_mutate_grads_adopt():
    # Adopt normalizes IN-PLACE on the grad buffers under mutate_grads
    # (g_norm aliases grads); the reference keeps p.grad intact, so this is
    # the optimizer where the option changes observable grad state most.
    _run_pair(Adopt_adv, dict(lr=0.05, mutate_grads=True))
    _run_pair(Adopt_adv, dict(lr=0.05, use_atan2=True, mutate_grads=True))
    _run_pair(Adopt_adv, dict(lr=0.05, betas=(0.0, 0.999), mutate_grads=True))


def test_mutate_grads_muon():
    # nesterov aliases grads (lerp reads mts + grads, no self-aliasing);
    # non-nesterov copies the momentum buffer into the grad buffers.
    _run_pair(Muon_adv, dict(lr=0.1, mutate_grads=True), atol=MUON_ATOL)
    _run_pair(Muon_adv, dict(lr=0.1, nesterov=True, mutate_grads=True), atol=MUON_ATOL)
    _run_pair(AdaMuon_adv, dict(lr=0.1, normuon_variant=True, mutate_grads=True), atol=MUON_ATOL)


def test_mutate_grads_signsgd_sinksgd():
    # momentum=0: updates alias grads (sign/atan2/scaling mutate them).
    # momentum>0 without plain nesterov: momentum buffer is copied into the
    # grad buffers. Plain nesterov keeps the separate clone (documented).
    _run_pair(SignSGD_adv, dict(lr=0.1, momentum=0.0, mutate_grads=True))
    _run_pair(SignSGD_adv, dict(lr=0.1, momentum=0.9, mutate_grads=True))
    _run_pair(SignSGD_adv, dict(lr=0.1, momentum=0.9, nesterov=True, mutate_grads=True))
    _run_pair(SinkSGD_adv, dict(lr=0.1, mutate_grads=True))
    _run_pair(SinkSGD_adv, dict(lr=0.1, momentum=0.9, mutate_grads=True))
    _run_pair(SinkSGD_adv, dict(lr=0.1, momentum=0.9, normed_momentum=True, snr_cond=True,
                                mutate_grads=True))


def test_mutate_grads_bf16_sr():
    # bf16 params + stochastic rounding: the SR upcast reads the aliased
    # update list; noise draw order must be unaffected by the aliasing.
    _run_pair(
        Muon_adv,
        dict(lr=0.1, stochastic_rounding=True, mutate_grads=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )
    _run_pair(
        SignSGD_adv,
        dict(lr=0.1, momentum=0.0, stochastic_sign=True, mutate_grads=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_mutate_grads_off_keeps_grads_intact():
    # mutate_grads=False (now an explicit opt-out; the ctor default is True):
    # p.grad must survive the step for every foreach optimizer (reference
    # parity contract; Adopt is covered by test_adopt_grad_not_mutated).
    shapes = [(8, 16), (16,), (4, 4, 4)]
    steps = 2
    cases = [
        (AdamW_adv, dict(lr=0.1)),
        (Muon_adv, dict(lr=0.1)),
        (SignSGD_adv, dict(lr=0.1, momentum=0.9)),
        (SinkSGD_adv, dict(lr=0.1, momentum=0.9)),
    ]
    for cls, cfg in cases:
        torch.manual_seed(0)
        params = [torch.randn(s, device=DEV) * 0.1 for s in shapes]
        torch.manual_seed(1000)
        grads = [[torch.randn(p.shape, device=DEV) for p in params] for _ in range(steps)]
        param_update.set_seed(params[0].device)
        opt = cls(params, foreach=True, mutate_grads=False, **cfg)
        for t in range(steps):
            for p, g in zip(params, grads[t]):
                p.grad = g.clone()
            raw = [p.grad.clone() for p in params]
            opt.step()
            for i, (p, r) in enumerate(zip(params, raw)):
                assert torch.equal(p.grad, r), (
                    f"{cls.__name__} param {i} {tuple(p.shape)}: foreach path "
                    f"mutated p.grad with mutate_grads=False at step {t}"
                )


def test_mutate_grads_on_mutates_grads():
    # mutate_grads=True must actually reuse the grad buffers (otherwise the
    # option is a silent no-op and the memory win is fake).
    shapes = [(8, 16), (4, 4, 4)]
    cases = [
        (AdamW_adv, dict(lr=0.1)),
        (Muon_adv, dict(lr=0.1)),
        (Adopt_adv, dict(lr=0.05)),
        (SignSGD_adv, dict(lr=0.1, momentum=0.0)),
    ]
    for cls, cfg in cases:
        torch.manual_seed(0)
        params = [torch.randn(s, device=DEV) * 0.1 for s in shapes]
        param_update.set_seed(params[0].device)
        opt = cls(params, foreach=True, mutate_grads=True, **cfg)
        torch.manual_seed(2000)
        g1 = [torch.randn(p.shape, device=DEV) for p in params]
        for p, g in zip(params, g1):
            p.grad = g.clone()
        opt.step()  # warm-up: Adopt skips the update on the first step (vt init)
        g2 = [torch.randn(p.shape, device=DEV) for p in params]
        for p, g in zip(params, g2):
            p.grad = g.clone()
        raw = [p.grad.clone() for p in params]
        opt.step()
        changed = any(not torch.equal(p.grad, r) for p, r in zip(params, raw))
        assert changed, f"{cls.__name__}: mutate_grads=True did not mutate p.grad"


# ---------------------------------------------------------------- SR fused apply

def test_sr_apply_kernel_bitwise():
    # triton_foreach_sr_apply_ must be BITWISE identical to the upcast path it
    # replaces: fp32 upcast + _foreach_add_(alpha=-1) + _copy_stochastic_core_.
    # NOTE: _copy_stochastic_core_(inplace=True) mutates the noise tensor, so
    # the reference gets a clone.
    from adv_optm.util.foreach.triton import triton_foreach_sr_apply_

    shapes = [(8, 16), (16,), (4, 4, 4), (1024, 1023), (1,), (3, 5, 7, 2)]
    for udt in (torch.bfloat16, torch.float32):
        torch.manual_seed(0)
        targets = [torch.randn(s, device=DEV, dtype=torch.bfloat16) for s in shapes]
        sources = [torch.randn(s, device=DEV, dtype=udt) * 0.5 for s in shapes]
        noises = [param_update._get_random_int_for_sr(t) for t in targets]
        ref_t = [t.clone() for t in targets]
        ref_p = [t.float() for t in targets]
        ref_u = [u.float() for u in sources]
        torch._foreach_add_(ref_p, ref_u, alpha=-1.0)
        for i, (t, p, nz) in enumerate(zip(ref_t, ref_p, noises)):
            param_update._copy_stochastic_core_(t, p, nz.clone(), inplace=True)
        triton_foreach_sr_apply_(targets, sources, noises)
        assert all(torch.equal(a, b) for a, b in zip(targets, ref_t)), \
            f"sr_apply kernel diverges from upcast path (source {udt})"

    # mixed source dtypes in one call (two buckets)
    torch.manual_seed(1)
    targets = [torch.randn(s, device=DEV, dtype=torch.bfloat16) for s in shapes]
    sources = [torch.randn(s, device=DEV, dtype=(torch.bfloat16 if i % 2 else torch.float32)) * 0.5
               for i, s in enumerate(shapes)]
    noises = [param_update._get_random_int_for_sr(t) for t in targets]
    ref_t = [t.clone() for t in targets]
    ref_p = [t.float() for t in targets]
    ref_u = [u.float() for u in sources]
    torch._foreach_add_(ref_p, ref_u, alpha=-1.0)
    for i, (t, p, nz) in enumerate(zip(ref_t, ref_p, noises)):
        param_update._copy_stochastic_core_(t, p, nz.clone(), inplace=True)
    triton_foreach_sr_apply_(targets, sources, noises)
    assert all(torch.equal(a, b) for a, b in zip(targets, ref_t)), "sr_apply mixed-dtype buckets"


def test_sr_fused_apply_e2e_bitwise():
    # E2E: bf16 params + SR + wd=0 take the fused path; params must match the
    # reference BITWISE (noise is pre-drawn in sr_idx order == the reference's
    # per-param consumption, and the kernel replicates the SR core exactly).
    # wd != 0 also fuses now (test_sr_fused_apply_wd_bitwise).
    _run_pair(
        Muon_adv,
        dict(lr=0.1, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )
    _run_pair(
        SignSGD_adv,
        dict(lr=0.1, momentum=0.9, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )
    _run_pair(
        AdamW_adv,
        dict(lr=0.1, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )


def test_sr_fused_apply_wd_muon():
    # Muon + bf16 + SR + weight_decay: matrix bucket fuses wd into the SR
    # apply kernel; vector bucket carries wd=None (skipped bitwise-
    # identically by the kernel's per-group zero check). Parity bitwise.
    _run_pair(
        Muon_adv,
        dict(lr=0.1, weight_decay=0.1, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )


def test_sr_fused_apply_wd_bitwise():
    # E2E: bf16 params + SR + standard weight decay now take the FUSED path
    # (the wd scalar is folded into the SR-apply kernel); params must match
    # the reference BITWISE. Uniform floats use the alpha form
    # (tl.math.fma(-w, target, p), bitwise == torch._foreach_add_(p, target,
    # alpha=-w)); the kernel then subtracts the update and SR-rounds, all in
    # registers -- no fp32 upcast temporaries.
    _run_pair(
        AdamW_adv,
        dict(lr=0.1, weight_decay=0.1, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )
    _run_pair(
        Adopt_adv,
        dict(lr=1e-3, weight_decay=0.1, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )
    # Mixed-dtype bucket: bf16 params fuse, fp32 params take the torch wd
    # path (_apply_wd_fixed_form). The pre-existing AdamW fp32 foreach-vs-
    # reference ~1-ulp drift (_foreach_div_ float-list rounding, documented
    # in test_adam_fused_norm_e2e_bitwise) needs a small atol.
    _run_pair(
        AdamW_adv,
        dict(lr=0.1, weight_decay=0.1, stochastic_rounding=True),
        dtypes=[torch.bfloat16, torch.float32, torch.bfloat16],
        rtol=0.0, atol=1e-6,
    )
    # SignSGD geometric_wd: per-param wd_target tensors override the decay
    # target (kernel decay-target table); SR noise pre-drawn interleaved.
    _run_pair(
        SignSGD_adv,
        dict(lr=0.1, momentum=0.9, stochastic_sign=True, geometric_wd=True,
             weight_decay=0.1, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )


def test_sr_fused_apply_wd_fallbacks():
    # Fused-wd gate FALLBACKS (upcast path) -- parity still holds:
    #   * cautious_wd (update-sign mask),
    #   * centered_wd (anchor dequant),
    #   * fisher_wd (FULL-SHAPE per-element scaler, not a per-group scalar).
    _run_pair(
        AdamW_adv,
        dict(lr=1e-3, weight_decay=0.01, cautious_wd=True, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )
    _run_pair(
        AdamW_adv,
        dict(lr=1e-3, weight_decay=0.01, fisher_wd=True, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=0.0, atol=0.0,
    )
    _run_pair(
        Muon_adv,
        dict(lr=0.1, centered_wd=0.1, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3,
        rtol=RTOL_BF16,
    )


def test_sr_wd_kernel_bitwise():
    # Unit: triton_foreach_sr_apply_ with wd, per form, vs the upcast torch
    # chain (fp32 upcast -> wd -> update -> _copy_stochastic_core_), BITWISE.
    # Covers: alpha (uniform floats), mulsub (non-uniform floats / 0-dim
    # tensors / mixed), None and 0.0 entries (skipped bitwise-identically),
    # decay_targets override, fp32 sources. Also asserts the mulsub kernel
    # form equals BOTH non-fused wd paths (mul-then-add == addcmul).
    from adv_optm.util.foreach.triton import triton_foreach_sr_apply_
    from adv_optm.util import param_update
    from adv_optm.util.foreach.fh_param_update import _wd_vals_to_tensors
    torch.manual_seed(0)
    shapes = [(8, 16), (16,), (4, 4, 4)]

    def make_inputs(dtype_u=torch.bfloat16):
        ps = [torch.randn(s, device=DEV, dtype=torch.bfloat16) for s in shapes]
        ts = [torch.randn(s, device=DEV, dtype=torch.bfloat16) for s in shapes]
        us = [torch.randn(s, device=DEV, dtype=dtype_u) for s in shapes]
        nzs = [param_update._get_random_int_for_sr(p) for p in ps]
        return ps, ts, us, nzs

    def ref_chain(ps, ts, us, nzs, wd_vals, form, wd_targets=None):
        """Upcast path mirror: fp32 upcast -> standard wd -> update -> SR."""
        out = [p.clone() for p in ps]
        pc = [p.float() for p in out]
        tgt = [
            (wd_targets[i] if wd_targets is not None else ps[i]).float()
            for i in range(len(ps))
        ]
        active = [i for i, v in enumerate(wd_vals) if v is not None]
        if active:
            vals = [wd_vals[i] for i in active]
            tg = [tgt[i] for i in active]
            pa = [pc[i] for i in active]
            if form == 'alpha':
                torch._foreach_add_(pa, tg, alpha=-vals[0])
            elif all(isinstance(v, torch.Tensor) for v in vals):
                torch._foreach_addcmul_(pa, tg, vals, value=-1.0)
            elif all(isinstance(v, float) for v in vals):
                # non-fused mul-then-add path for pure-float non-uniform lists
                scaled = torch._foreach_mul(pa, vals)
                torch._foreach_add_(pa, scaled, alpha=-1.0)
            else:
                # mixed float/tensor: tensorize like _wd_vals_to_tensors, addcmul
                vals = _wd_vals_to_tensors(vals, DEV)
                torch._foreach_addcmul_(pa, tg, vals, value=-1.0)
        torch._foreach_add_(pc, us, alpha=-1.0)
        for p, p32, nz in zip(out, pc, nzs):
            # _copy_stochastic_core_ MUTATES the noise -- clone per consumer
            param_update._copy_stochastic_core_(p, p32, nz.clone(), inplace=True)
        return out

    def fused(ps, us, nzs, wd_vals, form, wd_targets=None, dtype_u=torch.bfloat16):
        out = [p.clone() for p in ps]
        nz = [n.clone() for n in nzs]
        triton_foreach_sr_apply_(
            out, us, nz, wd=wd_vals, wd_form=form, decay_targets=wd_targets,
        )
        return out

    t3 = lambda v: torch.tensor(v, device=DEV, dtype=torch.float32)
    cases = [
        # (wd list, form, decay_targets, source dtype)
        ([0.037, 0.037, 0.037], 'alpha', None, torch.bfloat16),
        ([0.037, 0.011, 0.029], 'mulsub', None, torch.bfloat16),
        ([t3(0.037), t3(0.011), t3(0.029)], 'mulsub', None, torch.bfloat16),
        ([0.037, t3(0.011), 0.029], 'mulsub', None, torch.bfloat16),
        ([None, 0.011, 0.029], 'mulsub', None, torch.bfloat16),
        ([0.0, 0.011, 0.029], 'mulsub', None, torch.bfloat16),
        ([0.037, 0.037, 0.037], 'alpha', None, torch.float32),
    ]
    for wd_vals, form, wd_targets, dtype_u in cases:
        ps, ts, us, nzs = make_inputs(dtype_u)
        r = ref_chain(ps, ts, us, nzs, wd_vals, form, wd_targets)
        f = fused(ps, us, nzs, wd_vals, form, wd_targets, dtype_u)
        for i, (a, b) in enumerate(zip(r, f)):
            assert torch.equal(a, b), f"wd kernel {form} case {i} shape {shapes[i]}"

    # decay_targets override (SignSGD geometric-wd style): alpha form with
    # explicit bf16 targets
    ps, ts, us, nzs = make_inputs()
    tg = [torch.randn(s, device=DEV, dtype=torch.bfloat16) for s in shapes]
    r = ref_chain(ps, ts, us, nzs, [0.037] * 3, 'alpha', wd_targets=tg)
    f = fused(ps, us, nzs, [0.037] * 3, 'alpha', wd_targets=tg)
    for i, (a, b) in enumerate(zip(r, f)):
        assert torch.equal(a, b), f"decay_targets override case {i}"

    # mulsub kernel form == both non-fused wd paths in FP32 (probe_wd_forms:
    # both are p - round(w*t) in fp32). NOTE: in bf16/fp16 the two torch
    # forms differ by opmath rounding -- hence _apply_wd_fixed_form mirrors
    # the non-fused branch structure instead of using addcmul for floats.
    ps, ts, us, nzs = make_inputs()
    wd_vals = [0.037, 0.011, 0.029]
    pc_a = [p.float() for p in ps]
    pc_b = [p.float() for p in ps]
    # mul-then-add (non-fused non-uniform-float path)
    scaled = torch._foreach_mul([p.float() for p in ps], wd_vals)
    torch._foreach_add_(pc_a, scaled, alpha=-1.0)
    # addcmul (tensorized -- _wd_vals_to_tensors leaves pure-float lists
    # unchanged, so build the 0-dim fp32 views directly)
    tv = [t3(v) for v in wd_vals]
    torch._foreach_addcmul_(pc_b, [p.float() for p in ps], tv, value=-1.0)
    for i, (a, b) in enumerate(zip(pc_a, pc_b)):
        assert torch.equal(a, b), f"mul-add vs addcmul form mismatch at {i}"


def test_wd_fixed_form_matches_nonfused():
    # _apply_wd_fixed_form (the fused path's non-SR wd application) must be
    # bitwise-identical to the non-fused _apply_weight_decay ops for the same
    # full list -- including the pure-float non-uniform case, where the
    # non-fused path uses mul-then-add (the fixed form's addcmul is
    # bitwise-equal to it; _wd_vals_to_tensors leaves pure-float lists
    # unchanged, so the fixed form tensorizes them itself).
    from adv_optm.util.foreach.fh_param_update import (
        _apply_wd_fixed_form, _apply_weight_decay, _pick_wd_form,
    )
    torch.manual_seed(0)
    shapes = [(8, 16), (16,), (4, 4, 4)]
    t3 = lambda v: torch.tensor(v, device=DEV, dtype=torch.float32)
    cases = [
        ([0.037, 0.037, 0.037], 'alpha'),
        ([0.037, 0.011, 0.029], 'mulsub'),              # pure-float non-uniform
        ([t3(0.037), t3(0.011), t3(0.029)], 'mulsub'),  # 0-dim tensors
        ([0.037, t3(0.011), 0.029], 'mulsub'),          # mixed float/tensor
        ([0.0, 0.011, 0.029], 'mulsub'),                # zero entry
        ([None, 0.011, 0.029], 'mulsub'),               # None entry
    ]
    for wd_list, form in cases:
        assert _pick_wd_form(wd_list) == form, wd_list
        ps = [torch.randn(s, device=DEV, dtype=torch.bfloat16) for s in shapes]
        idx = [1, 2]  # subset (e.g. the non-SR params of a fused bucket)
        a = [p.clone() for p in ps]
        b = [p.clone() for p in ps]
        _apply_wd_fixed_form(a, wd_list, form, None, idx)
        # update_calc unused for non-cautious standard wd, but
        # _apply_weight_decay subscripts it -- pass dummies
        upd = [torch.randn_like(p) for p in ps]
        _apply_weight_decay(b, upd, {}, wd_list, None, None, None, None)
        for i in idx:
            assert torch.equal(a[i], b[i]), f"fixed-form mismatch ({form}) at {i}"
        assert torch.equal(a[0], ps[0]), "fixed-form touched a non-subset param"


def test_adam_scale_kernel_bitwise():
    # Unit: fused denom+scale kernel (fh_adam_scale) vs the torch op chain.
    # The div path must match BITWISE (tl.fdiv ieee_rounding for both the
    # /sbc2 and x/denom divisions -- torch._foreach_div_ with a float list is
    # TRUE division, not the single-tensor `t / float` rec-mul -- plus
    # per-step storage-dtype rounding; no contractible mul+add pair, so fp
    # fusion is inert here). The atan2 path must
    # match the standalone triton_foreach_atan2_ kernel bitwise. The identity
    # chain (sbc2=1, eps=0, step=1) must be a pure copy. In-place (in == out)
    # must match too. fp64 is unsupported (gated off at the callers).
    from adv_optm.util.foreach.triton import (
        triton_foreach_adam_scale_, triton_foreach_atan2_,
    )
    torch.manual_seed(0)
    shapes = [(8, 16), (16,), (4, 4, 4)]
    sbc2 = [0.031622776601683795] * 3  # sqrt(1e-3), like beta2=0.999 step 1
    eps = [1e-8] * 3
    steps = [0.01, 0.01, 0.01]
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        ins = [torch.randn(s, device=DEV, dtype=dtype) for s in shapes]
        vs = [torch.rand(s, device=DEV, dtype=dtype) + 0.1 for s in shapes]
        # torch chain reference: denom = sqrt(v)/sbc2 + eps; out = x/denom*step
        denom = torch._foreach_sqrt(vs)
        torch._foreach_div_(denom, sbc2)
        torch._foreach_add_(denom, eps)
        ref = torch._foreach_clone(ins)
        torch._foreach_div_(ref, denom)
        torch._foreach_mul_(ref, steps)
        # fused, out-of-place
        out = [torch.empty_like(t) for t in ins]
        triton_foreach_adam_scale_(ins, out, vs, sbc2, eps, steps, False)
        for a, b in zip(out, ref):
            assert (a == b).all(), f'{dtype}: fused div chain != torch chain'
        # fused, in-place (in == out): tile-local load-before-store
        out2 = [t.clone() for t in ins]
        triton_foreach_adam_scale_(out2, out2, vs, sbc2, eps, steps, False)
        for a, b in zip(out2, ref):
            assert (a == b).all(), f'{dtype}: fused in-place != torch chain'
        # identity chain (sbc2=1, eps=0, step=1, v==1 -> denom==1) is a copy
        ones = [torch.ones_like(t) for t in ins]
        out3 = [torch.empty_like(t) for t in ins]
        triton_foreach_adam_scale_(ins, out3, ones, [1.0] * 3, [0.0] * 3, [1.0] * 3, False)
        for a, b in zip(out3, ins):
            assert (a == b).all(), f'{dtype}: identity chain != copy'
        # atan2 path == standalone triton_foreach_atan2_ on the SAME denom
        # (sqrt(v)/sbc2, no eps -- atan2 is scale-invariant), step=1 so the
        # comparison isolates the atan2 itself.
        denom_at = torch._foreach_sqrt(vs)
        torch._foreach_div_(denom_at, sbc2)
        ref_at = torch._foreach_clone(ins)
        triton_foreach_atan2_(ref_at, denom_at)
        out4 = [torch.empty_like(t) for t in ins]
        triton_foreach_adam_scale_(ins, out4, vs, sbc2, [0.0] * 3, [1.0] * 3, True)
        for a, b in zip(out4, ref_at):
            assert (a == b).all(), f'{dtype}: fused atan2 != triton_foreach_atan2_'


def test_adam_fused_norm_e2e_bitwise():
    # E2E: the fused Adam/Adopt normalization (denom folded into the scale
    # kernel) must match the non-foreach reference BITWISE on the div path:
    # IEEE division both sides; v update / lerp / clip / apply are unchanged
    # torch ops. Adopt is bitwise end-to-end (its sbc2==1.0 makes the
    # _foreach_div_ float-list step exact, so the whole chain matches).
    # AdamW fp32 carries a PRE-EXISTING ~1-ulp foreach-vs-reference drift
    # (fails standalone at HEAD too; it lives downstream of denom+scale, in
    # the apply/wd region -- the fused kernel itself is bitwise-checked by
    # test_adam_scale_kernel_bitwise), so use rtol=1e-6 (>> the ~3e-8 noise,
    # << the 2e-2 semantic threshold). AdamW bf16+SR is bitwise: SR
    # quantization hides the fp32 ulp drift. mutate_grads=True is gated OFF
    # the fused path (v_{t-1} ordering vs in-place grad overwrite) and stays
    # on the torch chain -- checked by test_mutate_grads_adopt.
    _run_pair(Adopt_adv, dict(lr=0.05), rtol=0.0, atol=0.0)
    _run_pair(Adopt_adv, dict(lr=0.05, betas=(0.0, 0.999)), rtol=0.0, atol=0.0)
    _run_pair(
        Adopt_adv, dict(lr=0.05, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3, rtol=0.0, atol=0.0,
    )
    _run_pair(AdamW_adv, dict(lr=0.05), rtol=1e-6, atol=1e-6)
    _run_pair(
        AdamW_adv, dict(lr=0.05, stochastic_rounding=True),
        dtypes=[torch.bfloat16] * 3, rtol=0.0, atol=0.0,
    )


def test_eps_none():
    # eps=None resolves to a per-param scale-invariant float (1/sqrt(numel))
    # via scale_eps BEFORE grouping -- the fused kernel sees the same float
    # list as the torch chain (no None reaches the scalar table).
    _run_pair(Adopt_adv, dict(lr=0.05, eps=None), rtol=0.0, atol=0.0)
    _run_pair(AdamW_adv, dict(lr=0.1, eps=None), rtol=1e-6, atol=1e-6)
    _run_pair(AdamW_adv, dict(lr=0.1, eps=None, use_atan2=True), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------- runner

def main():
    import sys
    sel = sys.argv[1:]  # optional substring filters, e.g. `python test_foreach_parity.py spectral`
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith('test_') and callable(fn)
             and (not sel or any(s in name for s in sel))]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()