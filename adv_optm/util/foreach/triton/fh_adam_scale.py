"""Fused Triton kernel for the Adam/Adopt-style adaptive scaling step.

``triton_foreach_adam_scale_`` computes, per tensor j (grouped persistent
launch, heterogeneous shapes OK):

    denom = sqrt(v[j])                       (compute-dtype opmath, rounded
    denom = denom / sbc2[j]                  back to storage dtype at EVERY
    denom = denom + eps[j]                   intermediate -- mirrors the
    out[j] = f(in[j], denom) * step[j]       materialized denom/update tensors
                                             of the torch path)

with f = IEEE-exact division (``tl.fdiv(ieee_rounding=True)``) or
``libdevice.atan2`` when ``use_atan2`` (same function as ``fh_atan2``, so the
documented <=1 ulp libdevice drift applies -- never demand bitwise there).

This is the exact fuse of the Adam/Adopt foreach step's

    denom = _foreach_sqrt(exp_avg_sq)
    _foreach_div_(denom, sbc2s)          # bias correction (sbc2=1.0 default)
    _foreach_add_(denom, eps)            # adaptive eps (0.0 for atan2)
    updates [/= denom] [* step_sizes]    # or atan2_(updates, denom)

in ONE launch with NO full-size denom temp. Default values are bitwise
neutral: x/1.0, x+0.0 (denom is never -0.0: v >= +0.0), x*1.0 are all exact,
so the no-bias-correction / no-eps / no-step regimes collapse onto the same
values the torch path would produce.

Bitwise equivalence vs the torch op chain (verified): tl.sqrt_rn == torch.sqrt
(fp32, and bf16/fp16 via fp32 opmath); torch._foreach_div_ with a FLOAT LIST
does TRUE division (list converted to tensor -- verified != the single-tensor
`t / float` reciprocal-mul form), so both divisions use tl.fdiv(ieee_rounding=
True); intermediate roundings to the storage dtype reproduce the materialized
bf16/fp16 denom/update tensors; the launch uses enable_fp_fusion=False so no
FMA contraction merges the +eps / *step roundings. fp64 is NOT supported
(torch's fp64 scalar div does not match any Triton form probed) -- callers
must fall back.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .fh_grouped import _get_meta_table, num_sms
from .fh_norm import _TL_DTYPE, _get_x_table

__all__ = ["triton_foreach_adam_scale_"]


@triton.jit
def _adam_scale_grouped_kernel(
    in_table, out_table, v_table, s_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    CDTYPE: tl.constexpr,
    USE_ATAN2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Grouped persistent elementwise Adam/Adopt scaling over tensors of
    *different* shapes. One fixed grid of NUM_SM CTAs walking the group list
    on device (tutorial grouped-GEMM pattern). Per-group meta row (int32):
    numel. Per-group scalar row (fp32, 3 values): [sbc2, eps, step]."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        numel = tl.load(meta + g)
        num_tiles = (numel + BLOCK - 1) // BLOCK

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            in_ptr = tl.load(in_table + g).to(tl.pointer_type(DTYPE))
            out_ptr = tl.load(out_table + g).to(tl.pointer_type(DTYPE))
            v_ptr = tl.load(v_table + g).to(tl.pointer_type(DTYPE))
            sbc2 = tl.load(s_table + g * 3)
            eps = tl.load(s_table + g * 3 + 1)
            step = tl.load(s_table + g * 3 + 2)

            off = (tile_idx - last_end).to(tl.int64) * BLOCK
            offs = off + tl.arange(0, BLOCK)
            m = offs < numel

            # denom chain: round to storage dtype at every step (the torch
            # path materializes denom after sqrt, after /sbc2, after +eps).
            # NOTE: torch._foreach_div_(t, float_list) converts the list to a
            # tensor and does TRUE division (verified != single-tensor
            # `t / float` reciprocal-mul form), so /sbc2 must be ieee fdiv.
            vin = tl.load(v_ptr + offs, mask=m, other=0.0).to(CDTYPE)
            denom = tl.sqrt_rn(vin).to(DTYPE)
            denom = tl.fdiv(denom.to(CDTYPE), sbc2, ieee_rounding=True).to(DTYPE)
            denom = (denom.to(CDTYPE) + eps).to(DTYPE)

            x = tl.load(in_ptr + offs, mask=m, other=0.0).to(CDTYPE)
            if USE_ATAN2:
                r = libdevice.atan2(x, denom.to(CDTYPE))
            else:
                r = tl.fdiv(x, denom.to(CDTYPE), ieee_rounding=True)
            out = (r.to(DTYPE).to(CDTYPE) * step).to(DTYPE)

            tl.store(out_ptr + offs, out, mask=m)

            tile_idx += NUM_SM
        last_end += num_tiles


def triton_foreach_adam_scale_(
    ins: list[torch.Tensor],
    outs: list[torch.Tensor],
    vs: list[torch.Tensor],
    sbc2s: list[float],
    eps: list[float],
    steps: list[float],
    use_atan2: bool,
) -> None:
    """
    Fused in-place-style adaptive scaling (see module docstring).

    All lists are index-aligned. ``ins``/``outs``/``vs`` must share device and
    dtype per (device, dtype) bucket; ``ins`` may alias ``outs`` (tile-local
    load-before-store makes in-place safe). fp64 is unsupported -- callers
    gate and fall back to the torch op chain.
    """
    if not ins:
        return
    buckets: dict = {}
    for j, (a, b, v) in enumerate(zip(ins, outs, vs)):
        assert a.dtype == b.dtype == v.dtype, (
            "triton_foreach_adam_scale_: in/out/v dtypes must match per tensor"
        )
        assert a.dtype in (torch.float32, torch.bfloat16, torch.float16), (
            "triton_foreach_adam_scale_: fp64 unsupported, use the torch path"
        )
        buckets.setdefault((a.device, a.dtype), []).append(j)

    for members in buckets.values():
        device = ins[members[0]].device
        dtype = ins[members[0]].dtype
        meta = _get_meta_table([[ins[j].numel()] for j in members], device)
        in_table = _get_x_table([ins[j].data_ptr() for j in members], device, dtype)
        out_table = _get_x_table([outs[j].data_ptr() for j in members], device, dtype)
        v_table = _get_x_table([vs[j].data_ptr() for j in members], device, dtype)
        s_table = torch.tensor(
            [[sbc2s[j], eps[j], steps[j]] for j in members],
            dtype=torch.float32, device=device,
        )
        _adam_scale_grouped_kernel[(num_sms(device),)](
            in_table, out_table, v_table, s_table, meta, len(members),
            NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype],
            CDTYPE=tl.float32, USE_ATAN2=use_atan2, BLOCK=1024,
            num_warps=4,
            # FP fusion OFF: torch's eps-add / step-mul round separately; fused
            # FMA contraction of an adjacent mul+add would diverge ~1 ulp.
            # Verified bitwise with fusion off (div chain); atan2 keeps its
            # documented <=1 ulp libdevice drift either way.
            enable_fp_fusion=False,
        )