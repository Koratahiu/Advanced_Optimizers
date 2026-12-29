"""Fused in-kernel Philox uniform draws for Stochastic Sign (SSO).

``torch.rand`` materializes a full-size noise tensor per draw; this
kernel writes the draw directly into pre-allocated output buffers in
one grouped persistent launch, replicating torch's CUDA uniform
kernel (see ``fh_philox``): element ``i`` is
``fmaf(float32(uint32(philox(seed, counter, subsequence))), 2^-32, 2^-33)``.

With ``sso=True`` the ``*2 - 1`` transform (``torch.rand(...).mul_(2)
.sub_(1)``) is folded in-kernel with the same rounding as the eager
two-op chain: ``(2*u).to(DTYPE)`` then ``-1`` then ``.to(DTYPE)`` --
two roundings on low-precision dtypes, one on fp32 (``2*u`` is exact,
so the fused form is bitwise vs ``.mul_(2).sub_(1)`` for fp32 too).
Outputs are written fresh each launch, so autotune re-runs are safe
without restore hooks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import (
    _RestoreState,
    _autotune_do_bench,
    _elem_configs,
    _get_meta_table,
    num_sms,
)
from .fh_norm import _get_x_table
from .fh_philox import philox_stride

__all__ = [
    "triton_foreach_rand_",
    "triton_foreach_sso_noise_",
    "triton_foreach_stochastic_sign_",
]

# In-place via pointer tables: restore updates around every config trial
# (the kernel is not idempotent -- re-running sign(v + noise) on the
# already-signed output differs).
_STOCHASTIC_SIGN_STATE = _RestoreState()

_TL_DTYPE = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


@triton.autotune(
    _elem_configs(), key=["G", "DTYPE", "SSO"],
    do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _rand_grouped_kernel(
    x_table, ctr_table, stride_table, meta,
    SEED,
    G,
    NUM_SM: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
    SSO: tl.constexpr,
):
    """Grouped persistent uniform draw over heterogeneous shapes. Meta
    (int32): numel per tensor."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        numel = tl.load(meta + g)
        num_tiles = (numel + BLOCK - 1) // BLOCK

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            x_ptr = tl.load(x_table + g).to(tl.pointer_type(DTYPE))

            # int64 pointer-offset product (meta stays int32 -- see fh_grouped)
            off = (tile_idx - last_end).to(tl.int64) * BLOCK
            offs = off + tl.arange(0, BLOCK)
            m = offs < numel

            # torch.rand philox draw (grid-stride, unroll 4; see fh_philox):
            # counter = base + i // (stride*4), subsequence = i % stride,
            # lane = (i // stride) % 4.
            stride = tl.load(stride_table + g).to(tl.int32)
            ctr = tl.load(ctr_table + g).to(tl.int32) + (offs // (stride * 4)).to(tl.int32)
            r0, r1, r2, r3 = tl.philox(
                SEED, ctr + tl.zeros((BLOCK,), tl.int32),
                tl.zeros((BLOCK,), tl.int32), (offs % stride).to(tl.int32),
                tl.zeros((BLOCK,), tl.int32),
            )
            lane = ((offs // stride) % 4).to(tl.int32)
            r = tl.where(
                lane == 0, r0,
                tl.where(lane == 1, r1, tl.where(lane == 2, r2, r3)),
            )
            # curand_uniform: single-rounding fmaf(x, 2^-32, 2^-33)
            # (i.e. (x + 0.5) * 2^-32; verified bitwise vs torch.rand).
            u = tl.math.fma(r.to(tl.uint32).to(tl.float32), 2.0 ** -32, 2.0 ** -33)
            # uniform_kernel bound reversal on the cast value:
            # value == to (1.0) -> from (0.0). Matters for bf16/fp16,
            # whose rounding can land exactly on 1.0.
            v = u.to(DTYPE)
            v = tl.where(v == 1.0, tl.zeros_like(v), v)
            if SSO:
                # Mirror .mul_(2).sub_(1): round to DTYPE after each op.
                v = (v.to(tl.float32) * 2.0).to(DTYPE)
                v = (v.to(tl.float32) - 1.0).to(DTYPE)
            tl.store(x_ptr + offs, v, mask=m)

            tile_idx += NUM_SM
        last_end += num_tiles


def _launch(outputs, seed, counters, sso):
    """One grouped launch per (device, dtype) bucket."""
    buckets: dict = {}
    for j, t in enumerate(outputs):
        assert t.is_cuda and t.is_contiguous() and t.dtype in _TL_DTYPE, (
            "triton_foreach_rand_: outputs must be bf16/fp16/fp32 CUDA contiguous"
        )
        buckets.setdefault((t.device, t.dtype), []).append(j)

    for (device, dtype), members in buckets.items():
        meta = _get_meta_table([[outputs[j].numel()] for j in members], device)
        x_table = _get_x_table([outputs[j].data_ptr() for j in members], device, dtype)
        ctr_table = torch.tensor(
            [counters[j] for j in members], dtype=torch.int32, device=device
        )
        stride_table = torch.tensor(
            [philox_stride(outputs[j].numel(), device) for j in members],
            dtype=torch.int32, device=device,
        )
        _rand_grouped_kernel[(num_sms(device),)](
            x_table, ctr_table, stride_table, meta,
            seed[members[0]],  # one generator per device: seed shared by bucket
            len(members),
            NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype], SSO=sso,
        )


def triton_foreach_rand_(
    outputs: list[torch.Tensor],
    seed: list[int],
    counters: list[int],
) -> None:
    """Fill ``outputs`` with ``torch.rand``-equivalent U[0, 1) draws
    (one draw per tensor, in ``outputs`` order), from per-tensor
    ``seed`` + philox ``counters`` (generator offset // 4 at each
    draw). Outputs must be bf16/fp16/fp32 CUDA contiguous. The caller
    advances the generator (see ``fh_philox.extract_philox_draws``)."""
    if not outputs:
        return
    assert len(seed) == len(outputs) and len(counters) == len(outputs), (
        "triton_foreach_rand_: seed/counters must align with outputs"
    )
    _launch(outputs, seed, counters, sso=False)


@triton.autotune(
    _elem_configs(), key=["G", "DTYPE", "HAS_NOISE"],
    pre_hook=_STOCHASTIC_SIGN_STATE.pre, post_hook=_STOCHASTIC_SIGN_STATE.post,
    do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _stochastic_sign_grouped_kernel(
    u_table, n_table, ctr_table, stride_table, meta,
    SEED,
    G,
    NUM_SM: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
    HAS_NOISE: tl.constexpr,
):
    """Grouped persistent ``sign(v + U[-1, 1))`` in one launch: the SSO
    draw (philox, ``*2 - 1`` folded, or a pre-drawn noise table) is added
    to ``v`` and signed in-kernel -- no noise buffers, no separate
    ``_foreach_add_`` / ``_foreach_sign_`` passes. Meta (int32): numel
    per tensor."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        numel = tl.load(meta + g)
        num_tiles = (numel + BLOCK - 1) // BLOCK

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            u_ptr = tl.load(u_table + g).to(tl.pointer_type(DTYPE))

            # int64 pointer-offset product (meta stays int32 -- see fh_grouped)
            off = (tile_idx - last_end).to(tl.int64) * BLOCK
            offs = off + tl.arange(0, BLOCK)
            m = offs < numel

            v = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
            if HAS_NOISE:
                n_ptr = tl.load(n_table + g).to(tl.pointer_type(DTYPE))
                noise = tl.load(n_ptr + offs, mask=m, other=0.0).to(tl.float32)
            else:
                # torch.rand philox draw (grid-stride, unroll 4; see fh_philox)
                stride = tl.load(stride_table + g).to(tl.int32)
                ctr = tl.load(ctr_table + g).to(tl.int32) + (offs // (stride * 4)).to(tl.int32)
                r0, r1, r2, r3 = tl.philox(
                    SEED, ctr + tl.zeros((BLOCK,), tl.int32),
                    tl.zeros((BLOCK,), tl.int32), (offs % stride).to(tl.int32),
                    tl.zeros((BLOCK,), tl.int32),
                )
                lane = ((offs // stride) % 4).to(tl.int32)
                r = tl.where(
                    lane == 0, r0,
                    tl.where(lane == 1, r1, tl.where(lane == 2, r2, r3)),
                )
                # curand_uniform: single-rounding fmaf(x, 2^-32, 2^-33)
                # (i.e. (x + 0.5) * 2^-32; verified bitwise vs torch.rand).
                u = tl.math.fma(r.to(tl.uint32).to(tl.float32), 2.0 ** -32, 2.0 ** -33)
                # uniform_kernel bound reversal on the cast value:
                # value == to (1.0) -> from (0.0). Matters for bf16/fp16.
                nv = u.to(DTYPE)
                nv = tl.where(nv == 1.0, tl.zeros_like(nv), nv)
                # Mirror .mul_(2).sub_(1): round to DTYPE after each op.
                noise = ((nv.to(tl.float32) * 2.0).to(DTYPE).to(tl.float32) - 1.0).to(DTYPE).to(tl.float32)

            s = v + noise
            # sign, passing s through on zero (preserves -0.0 like sign_)
            s = tl.where(s > 0.0, 1.0, tl.where(s < 0.0, -1.0, s))
            tl.store(u_ptr + offs, s.to(DTYPE), mask=m)

            tile_idx += NUM_SM
        last_end += num_tiles


def triton_foreach_stochastic_sign_(
    updates: list[torch.Tensor],
    seed: list[int] | None = None,
    counters: list[int] | None = None,
    noise: list[torch.Tensor] | None = None,
) -> None:
    """In-place ``update <- sign(update + U[-1, 1))`` in one grouped
    launch per (device, dtype) bucket, bitwise vs ``_foreach_add_`` +
    ``_foreach_sign_`` (the fp32 add's sign is robust to dtype rounding
    for these magnitudes). Noise is either pre-drawn ``noise`` tensors
    (same dtype/shape as the updates, CUDA contiguous) or an in-kernel
    philox draw from ``seed`` + per-tensor ``counters`` (generator offset
    // 4 at each draw; the caller advances the generator). Exactly one
    mode must be given. Updates must be bf16/fp16/fp32 CUDA contiguous."""
    if not updates:
        return
    n = len(updates)
    has_noise = noise is not None
    assert has_noise != (seed is not None and counters is not None), (
        "triton_foreach_stochastic_sign_: give either noise or seed+counters"
    )
    if has_noise:
        assert len(noise) == n, "triton_foreach_stochastic_sign_: noise must align with updates"
    else:
        assert len(seed) == n and len(counters) == n, (
            "triton_foreach_stochastic_sign_: seed/counters must align with updates"
        )

    buckets: dict = {}
    for j, u in enumerate(updates):
        assert u.is_cuda and u.is_contiguous() and u.dtype in _TL_DTYPE, (
            "triton_foreach_stochastic_sign_: updates must be bf16/fp16/fp32 CUDA contiguous"
        )
        if has_noise:
            nz = noise[j]
            assert nz.is_cuda and nz.is_contiguous() and nz.dtype == u.dtype, (
                "triton_foreach_stochastic_sign_: noise must be CUDA contiguous, same dtype as update"
            )
            assert nz.numel() == u.numel(), (
                "triton_foreach_stochastic_sign_: noise shape must match update shape"
            )
        buckets.setdefault((u.device, u.dtype), []).append(j)

    for (device, dtype), members in buckets.items():
        meta = _get_meta_table([[updates[j].numel()] for j in members], device)
        u_table = _get_x_table([updates[j].data_ptr() for j in members], device, dtype)
        if has_noise:
            n_table = _get_x_table([noise[j].data_ptr() for j in members], device, dtype)
            ctr_table = meta  # dead branch
            stride_table = meta
        else:
            n_table = meta  # dead branch
            ctr_table = torch.tensor(
                [counters[j] for j in members], dtype=torch.int32, device=device
            )
            stride_table = torch.tensor(
                [philox_stride(updates[j].numel(), device) for j in members],
                dtype=torch.int32, device=device,
            )
        _STOCHASTIC_SIGN_STATE.tensors = [updates[j] for j in members]
        _stochastic_sign_grouped_kernel[(num_sms(device),)](
            u_table, n_table, ctr_table, stride_table, meta,
            seed[members[0]] if not has_noise else 0,
            len(members),
            NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype], HAS_NOISE=has_noise,
        )


def triton_foreach_sso_noise_(
    outputs: list[torch.Tensor],
    seed: list[int],
    counters: list[int],
) -> None:
    """Fill ``outputs`` with SSO noise in U[-1, 1) -- the
    ``torch.rand(...).mul_(2).sub_(1)`` draw, bitwise -- from
    per-tensor ``seed`` + philox ``counters``. Same contract as
    ``triton_foreach_rand_``."""
    if not outputs:
        return
    assert len(seed) == len(outputs) and len(counters) == len(outputs), (
        "triton_foreach_sso_noise_: seed/counters must align with outputs"
    )
    _launch(outputs, seed, counters, sso=True)
