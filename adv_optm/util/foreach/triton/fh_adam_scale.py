"""Fused Adam/Adopt scaling, bitwise vs the torch chain: denom = sqrt(v)/sbc2 [+ eps]; out = f(in, denom) * step (f = div | atan2). One grouped launch, no denom temp. Requires tl.fdiv(ieee_rounding=True) and .to(DTYPE) rounding after every intermediate. fp64 unsupported."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .fh_grouped import _RestoreState, _autotune_do_bench, _elem_configs, _get_meta_table, num_sms
from .fh_norm import _TL_DTYPE, _get_x_table

__all__ = ["triton_foreach_adam_scale_"]


# In-place via pointer tables (ins may alias outs): restore ins/outs around
# every config trial with _RestoreState hooks (set before each launch).
_ADAM_SCALE_STATE = _RestoreState()


@triton.autotune(
    _elem_configs(), key=["G", "DTYPE", "CDTYPE", "USE_ATAN2"],
    pre_hook=_ADAM_SCALE_STATE.pre, post_hook=_ADAM_SCALE_STATE.post,
    do_bench=_autotune_do_bench,
    cache_results=True,
)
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
    """Grouped persistent scaling over heterogeneous shapes. Meta (int32):
    numel. Scalar table (fp32 x3/group): [sbc2, eps, step]."""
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

            # round to storage dtype after each denom step (torch materializes
            # denom after sqrt, /sbc2, +eps)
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
    """Fused adaptive scaling (see module docstring). Lists index-aligned; ins may alias outs (tile-local load-before-store). fp64 unsupported."""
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
        _ADAM_SCALE_STATE.tensors = list(dict.fromkeys([*ins, *outs]))
        _adam_scale_grouped_kernel[(num_sms(device),)](
            in_table, out_table, v_table, s_table, meta, len(members),
            NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype],
            CDTYPE=tl.float32, USE_ATAN2=use_atan2,
        )