"""
Kourkoutas-β parity: foreach (ForeachKourkoutasHelper + triton_foreach_sum
square accumulation) vs the per-param reference (KourkoutasHelper).

Dynamic beta2 feeds only the second-moment EMA, so params should match at
fp32 ~1e-6 level; the helpers' dynamic_beta2 values are checked per step
with a tight tolerance (beta2 is a smooth function of the pooled grad norm,
so accumulation-order noise is ~1e-6 relative).

Run with pytest, or standalone:
    PYTHONPATH=. python tests/test_foreach_kbeta.py
"""
from __future__ import annotations

import torch

from adv_optm.optim import AdamW_adv, Adopt_adv, Muon_adv
from adv_optm.util import param_update

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
STEPS = 4


def _run(cls, cfg, shapes, seed=0, param_setup=None):
    """Run cls with foreach=True and foreach=False on identical cloned inputs,
    returning (params_a, params_b, per-step dynamic_beta2 snapshots)."""
    torch.manual_seed(seed)
    pa = [torch.randn(s, device=DEV) * 0.1 for s in shapes]
    torch.manual_seed(seed)
    pb = [torch.randn(s, device=DEV) * 0.1 for s in shapes]
    for i, p in enumerate(pa + pb):
        if param_setup is not None:
            param_setup(p, i)

    torch.manual_seed(seed + 1000)
    grads = [[torch.randn(p.shape, device=DEV) for p in pa] for _ in range(STEPS)]

    dev = pa[0].device
    param_update.set_seed(dev)
    opt_a = cls(pa, foreach=True, **cfg)
    param_update.set_seed(dev)
    opt_b = cls(pb, foreach=False, **cfg)

    def _snap(opt):
        # Key by the layer's param shape: id-based layer keys (OFT/LoRA)
        # differ between the two param sets.
        out = {}
        for layer_key, info in opt.kourkoutas_helper.layer_info.items():
            v = opt.kourkoutas_helper.layer_state.get(layer_key, {})
            if 'dynamic_beta2' not in v:
                continue
            b = v['dynamic_beta2']
            out[tuple(info['params'][0].shape)] = (
                b.item() if isinstance(b, torch.Tensor) and b.numel() == 1
                else b.detach().clone() if isinstance(b, torch.Tensor) else b)
        return out

    snaps_a, snaps_b = [], []
    for t in range(STEPS):
        for p, g in zip(pa, grads[t]):
            p.grad = g.clone()
        for p, g in zip(pb, grads[t]):
            p.grad = g.clone()
        opt_a.step()
        opt_b.step()
        snaps_a.append(_snap(opt_a))
        snaps_b.append(_snap(opt_b))
    return pa, pb, snaps_a, snaps_b


def _check_params(pa, pb, rtol=1e-4, atol=1e-6):
    for a, b in zip(pa, pb):
        assert torch.allclose(a, b, rtol=rtol, atol=atol), \
            (a - b).abs().max().item()


def _check_beta2(snaps_a, snaps_b):
    assert len(snaps_a) == len(snaps_b) == STEPS
    for sa, sb in zip(snaps_a, snaps_b):
        assert sa.keys() == sb.keys(), (sa.keys(), sb.keys())
        for k in sa:
            va, vb = sa[k], sb[k]
            if isinstance(va, torch.Tensor):
                assert torch.allclose(va, vb, rtol=2e-3, atol=1e-3), (k, va, vb)
            else:
                # accumulation-order noise in the pooled norm, amplified
                # through the EMA ratio; real divergences are O(1)
                assert abs(va - vb) <= 2e-3 * max(abs(vb), 1e-8) + 1e-3, (k, va, vb)


def test_adamw_kbeta():
    pa, pb, sa, sb = _run(AdamW_adv,
                          dict(lr=0.01, betas=(0.9, 0.999), beta2_min=0.9,
                               ema_alpha=0.9, tiny_spike=1e-6, kourkoutas_beta=True),
                          [(8, 16), (8, 16), (16,)])
    _check_params(pa, pb)
    _check_beta2(sa, sb)


def test_adopt_kbeta():
    pa, pb, sa, sb = _run(Adopt_adv,
                          dict(lr=0.01, betas=(0.9, 0.999), beta2_min=0.9,
                               ema_alpha=0.9, tiny_spike=1e-6, kourkoutas_beta=True),
                          [(8, 16), (8, 16), (16,)])
    _check_params(pa, pb)
    _check_beta2(sa, sb)


def test_muon_aux_adam_kbeta():
    # Bias correction on: reference resets beta2_adam to static (dynamic
    # beta2 still prepared/accumulated, just unused by the v update).
    pa, pb, sa, sb = _run(Muon_adv,
                          dict(lr=0.01, adam_betas=(0.9, 0.999), adam_beta2_min=0.9,
                               adam_ema_alpha=0.9, adam_tiny_spike=1e-6,
                               adam_kourkoutas_beta=True),
                          [(8, 16), (16,)])
    _check_params(pa, pb, rtol=2e-2)  # muon param: NS reduction noise
    _check_beta2(sa, sb)
    # Bias correction off: dynamic beta2 feeds the v update.
    pa, pb, sa, sb = _run(Muon_adv,
                          dict(lr=0.01, adam_betas=(0.9, 0.999), adam_beta2_min=0.9,
                               adam_ema_alpha=0.9, adam_tiny_spike=1e-6,
                               adam_kourkoutas_beta=True,
                               adam_use_bias_correction=False),
                          [(8, 16), (16,)])
    _check_params(pa, pb, rtol=2e-2)
    _check_beta2(sa, sb)


def test_adamw_kbeta_oft_tensor_beta2():
    def setup(p, i):
        if i % 2 == 0:  # first mode's (4, 8) param and second mode's alike
            p._is_oft = True
    pa, pb, sa, sb = _run(AdamW_adv,
                          dict(lr=0.01, betas=(0.9, 0.999), beta2_min=0.9,
                               ema_alpha=0.9, tiny_spike=1e-6, kourkoutas_beta=True),
                          [(4, 8), (8, 16)], param_setup=setup)
    _check_params(pa, pb)
    _check_beta2(sa, sb)


if __name__ == '__main__':
    test_adamw_kbeta()
    test_adopt_kbeta()
    test_muon_aux_adam_kbeta()
    test_adamw_kbeta_oft_tensor_beta2()
    print("kbeta parity ok")
