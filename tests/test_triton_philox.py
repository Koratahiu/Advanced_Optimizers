"""Parity tests for the in-kernel Philox draws (fh_sso / fh_state_sr).

Strategy mirrors fh_sr_apply: draw from torch with a seeded generator,
then replay the same draws in-kernel from the extracted (seed,
counter) pairs, advancing the generator by the same amounts. All
comparisons are bitwise (torch.rand / randint / _copy_stochastic_core_
are deterministic given the generator state)."""

import torch

from adv_optm.util import param_update
from adv_optm.util.foreach.triton import (
    triton_foreach_rand_, triton_foreach_sso_noise_,
    triton_foreach_stochastic_sign_,
)
from adv_optm.util.foreach.triton.fh_philox import extract_philox_draws


def _draws(numels, devices):
    """Extract (seed, counters) for draws of the given numels, in order,
    advancing the per-device generators exactly as torch would."""
    return extract_philox_draws(numels, devices, param_update.get_generator)


def test_rand_bitwise():
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for numel in (1, 255, 256, 1000, 50000, 200000, 1000000):
            param_update.set_seed(torch.device("cuda:0"))
            ref = torch.rand((numel,), device="cuda:0", dtype=dtype,
                             generator=param_update.get_generator(torch.device("cuda:0")))
            param_update.set_seed(torch.device("cuda:0"))
            seeds, counters = _draws([numel], [torch.device("cuda:0")])
            out = torch.empty((numel,), device="cuda:0", dtype=dtype)
            triton_foreach_rand_([out], seeds, counters)
            assert torch.equal(out, ref), f"rand {dtype} numel={numel}"


def test_rand_heterogeneous():
    shapes = [(3, 4), (1000,), (257,), (64, 64), (50000,), (1,), (33, 17)]
    dtypes = [torch.float32, torch.bfloat16, torch.float32, torch.float16,
              torch.float32, torch.bfloat16, torch.float32]
    param_update.set_seed(torch.device("cuda:0"))
    refs = [torch.rand(s, device="cuda:0", dtype=d,
                       generator=param_update.get_generator(torch.device("cuda:0")))
            for s, d in zip(shapes, dtypes)]
    param_update.set_seed(torch.device("cuda:0"))
    seeds, counters = _draws([torch.tensor(s).prod().item() for s in shapes],
                             [torch.device("cuda:0")] * len(shapes))
    outs = [torch.empty(s, device="cuda:0", dtype=d) for s, d in zip(shapes, dtypes)]
    triton_foreach_rand_(outs, seeds, counters)
    for o, r in zip(outs, refs):
        assert torch.equal(o, r)


def test_sso_noise_bitwise():
    # torch.rand(...).mul_(2).sub_(1) in the source dtype.
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for numel in (1, 256, 1000, 50000, 200000, 1000000):
            param_update.set_seed(torch.device("cuda:0"))
            ref = torch.rand((numel,), device="cuda:0", dtype=dtype,
                             generator=param_update.get_generator(torch.device("cuda:0")))
            ref.mul_(2).sub_(1)
            param_update.set_seed(torch.device("cuda:0"))
            seeds, counters = _draws([numel], [torch.device("cuda:0")])
            out = torch.empty((numel,), device="cuda:0", dtype=dtype)
            triton_foreach_sso_noise_([out], seeds, counters)
            assert torch.equal(out, ref), f"sso {dtype} numel={numel}"


def test_stochastic_sign_bitwise():
    # Fused draw + add + sign vs torch.rand(...).mul_(2).sub_(1) then
    # add_ + sign_ -- bitwise (in-kernel philox draw, no noise buffer).
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for numel in (1, 255, 256, 1000, 50000, 200000, 1000000):
            src = torch.randn((numel,), device="cuda:0", dtype=dtype) * 0.7
            param_update.set_seed(torch.device("cuda:0"))
            noise = torch.rand((numel,), device="cuda:0", dtype=dtype,
                               generator=param_update.get_generator(torch.device("cuda:0")))
            noise.mul_(2).sub_(1)
            ref = src.clone().add_(noise).sign_()
            param_update.set_seed(torch.device("cuda:0"))
            seeds, counters = _draws([numel], [torch.device("cuda:0")])
            out = src.clone()
            triton_foreach_stochastic_sign_([out], seed=seeds, counters=counters)
            assert torch.equal(out, ref), f"stochastic_sign {dtype} numel={numel}"


def test_stochastic_sign_noise_table_bitwise():
    # Pre-drawn noise tensors consumed by the fused kernel (no separate
    # _foreach_add_ / _foreach_sign_ passes).
    shapes = [(3, 4), (1000,), (257,), (64, 64), (50000,), (1,), (33, 17)]
    dtypes = [torch.float32, torch.bfloat16, torch.float32, torch.float16,
              torch.float32, torch.bfloat16, torch.float32]
    srcs = [torch.randn(s, device="cuda:0", dtype=d) * 0.7
            for s, d in zip(shapes, dtypes)]
    noises = [torch.rand(s, device="cuda:0", dtype=d) * 2 - 1
              for s, d in zip(shapes, dtypes)]
    refs = [s.clone().add_(n).sign_() for s, n in zip(srcs, noises)]
    outs = [s.clone() for s in srcs]
    triton_foreach_stochastic_sign_(outs, noise=noises)
    for o, r in zip(outs, refs):
        assert torch.equal(o, r)



def test_generator_advance_matches_torch():
    # After extract_philox_draws, the next torch draw must equal the
    # draw the kernel would produce at the advanced offset.
    param_update.set_seed(torch.device("cuda:0"))
    torch.rand((50000,), device="cuda:0",
               generator=param_update.get_generator(torch.device("cuda:0")))
    torch.rand((1000,), device="cuda:0",
               generator=param_update.get_generator(torch.device("cuda:0")))
    nxt = torch.rand((256,), device="cuda:0",
                     generator=param_update.get_generator(torch.device("cuda:0")))
    param_update.set_seed(torch.device("cuda:0"))
    seeds, counters = _draws([50000, 1000], [torch.device("cuda:0")] * 2)
    # Replay the two draws (discard), then draw the same 256 with torch.
    outs = [torch.empty((50000,), device="cuda:0"), torch.empty((1000,), device="cuda:0")]
    triton_foreach_rand_(outs, seeds, counters)
    nxt2 = torch.rand((256,), device="cuda:0",
                      generator=param_update.get_generator(torch.device("cuda:0")))
    assert torch.equal(nxt, nxt2)
