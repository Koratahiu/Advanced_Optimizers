"""Fused in-place bf16 stochastic-rounding apply, bitwise vs the upcast path.

    target[j] (bf16) <- bf16(fp32(target[j]) - wd[j]*decay_target[j] - fp32(source[j]))

Nerogar implementation of BF16 SR (2010.06192): int32 bit-add of a random int32 in [0, 2^16),
mask & 0xFFFF0000, bf16 store. Replaces the fp32 upcast / add / copy_stochastic_
loop with one grouped launch and no fp32 temps; bitwise because (-1)*update
is exact, the SR integer ops are exact, and the masked value stores exactly.
Noise must be pre-drawn per target in call order (_get_random_int_for_sr) to
match copy_stochastic_'s per-param generator consumption.

Optional fused standard wd (BEFORE the subtraction), op forms mirroring the
non-fused path: 'alpha' (uniform floats) -> tl.math.fma(-w, target, p)
== _foreach_add_(p, target, alpha=-w) bitwise; 'mulsub' (non-uniform floats
or Tensor values) -> p - w*target (fp fusion may contract this to a
single-rounding fma, ~1 ulp vs the mul-then-add reference -- accepted).
wd None/0.0 skips decay; decay_targets[j] overrides the decay target (None ->
target = p). NOT fused (callers fall back): centered wd, cautious wd,
wd_scaler (fisher_wd), non-bf16 targets.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _get_meta_table, num_sms
from .fh_norm import _TL_DTYPE, _get_x_table

__all__ = ["triton_foreach_sr_apply_"]


@triton.jit
def _sr_apply_grouped_kernel(
    t_table, u_table, n_table, meta,
    w_table, x_table,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    XDTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,        # 0: no decay; 1: alpha-FMA; 2: mul-sub (p - w*t)
    HAS_TARGET: tl.constexpr,  # decay target loaded from x_table (else target = p)
):
    """Grouped persistent SR apply over heterogeneous shapes. Meta (int32):
    numel. MODE=2's p - w*t may contract to FMA under fp fusion (~1 ulp vs
    the mul-then-add reference, accepted)."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        numel = tl.load(meta + g)
        num_tiles = (numel + BLOCK - 1) // BLOCK

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            t_ptr = tl.load(t_table + g).to(tl.pointer_type(tl.bfloat16))
            u_ptr = tl.load(u_table + g).to(tl.pointer_type(DTYPE))
            n_ptr = tl.load(n_table + g).to(tl.pointer_type(tl.int32))

            # int64 pointer-offset product (meta stays int32 -- see fh_grouped)
            off = (tile_idx - last_end).to(tl.int64) * BLOCK
            offs = off + tl.arange(0, BLOCK)
            m = offs < numel

            t = tl.load(t_ptr + offs, mask=m, other=0.0).to(tl.float32)
            if MODE != 0:
                # w==0 (incl. None-as-0) skips the decay, mirroring
                # _apply_weight_decay's None handling
                w = tl.load(w_table + g)
                if w != 0.0:
                    if HAS_TARGET:
                        x_ptr = tl.load(x_table + g).to(tl.pointer_type(XDTYPE))
                        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
                    else:
                        x = t  # target defaults to p (already fp32 here)
                    if MODE == 1:
                        # fma == _foreach_add_(p, target, alpha=-w)
                        t = tl.math.fma(-w, x, t)
                    else:
                        # may contract to fma under fp fusion (~1 ulp vs
                        # the non-fused mul-then-add / addcmul)
                        t = t - w * x
            u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
            bits = (t - u).to(tl.int32, bitcast=True)
            noise = tl.load(n_ptr + offs, mask=m, other=0)
            res = (noise + bits) & (-65536)  # mask off the low 16 mantissa bits
            out = res.to(tl.float32, bitcast=True).to(tl.bfloat16)
            tl.store(t_ptr + offs, out, mask=m)

            tile_idx += NUM_SM
        last_end += num_tiles


def _build_w_table(vals: list, device: torch.device) -> torch.Tensor:
    """fp32 1-D CUDA decay-scalar table; floats tensorized in one batched H2D."""
    if all(isinstance(v, float) for v in vals):
        return torch.tensor(vals, dtype=torch.float32, device=device)
    views: list = [None] * len(vals)
    float_idx: list[int] = []
    for i, v in enumerate(vals):
        if isinstance(v, torch.Tensor):
            views[i] = v
        else:
            float_idx.append(i)
    if float_idx:
        buf = torch.tensor([vals[i] for i in float_idx], dtype=torch.float32, device=device)
        for k, i in enumerate(float_idx):
            views[i] = buf[k]
    return torch.stack(views)


def triton_foreach_sr_apply_(
    targets: list[torch.Tensor],
    sources: list[torch.Tensor],
    noise: list[torch.Tensor],
    wd: list | None = None,
    wd_form: str | None = None,
    decay_targets: list | None = None,
) -> None:
    """In-place fused apply (see module docstring). ``targets`` bf16 CUDA
    contiguous; ``sources`` bf16/fp32; ``noise`` int32; ``wd`` floats / 0-dim
    fp32 CUDA / None; ``decay_targets`` bf16/fp32 CUDA / None. One grouped
    launch per (device, source dtype, decay-target dtype) bucket. Callers gate
    on those properties and fall back otherwise (fh_param_update)."""
    if not targets:
        return
    n = len(targets)
    if wd is not None:
        assert len(wd) == n, "triton_foreach_sr_apply_: wd must align with targets"
        if wd_form is None:
            raise ValueError("triton_foreach_sr_apply_: wd requires wd_form")
        assert wd_form in ('alpha', 'mulsub'), (
            f"triton_foreach_sr_apply_: unknown wd_form {wd_form!r}"
        )
        for v in wd:
            if v is None:
                continue
            if isinstance(v, float):
                continue
            assert (
                isinstance(v, torch.Tensor) and v.dim() == 0
                and v.dtype == torch.float32 and v.is_cuda
            ), "triton_foreach_sr_apply_: wd entries must be float or 0-dim fp32 CUDA tensor"
        if wd_form == 'alpha':
            assert all(v is None or isinstance(v, float) for v in wd), (
                "triton_foreach_sr_apply_: wd_form='alpha' requires float entries"
            )
    if decay_targets is not None:
        assert len(decay_targets) == n, (
            "triton_foreach_sr_apply_: decay_targets must align with targets"
        )
        for t in decay_targets:
            if t is None:
                continue
            assert (
                isinstance(t, torch.Tensor) and t.is_cuda and t.is_contiguous()
                and t.dtype in (torch.bfloat16, torch.float32)
            ), "triton_foreach_sr_apply_: decay_targets must be bf16/fp32 CUDA contiguous or None"

    def _xkey(j: int):
        # decay-target dtype bucket key (None unless this tensor carries decay
        # AND has an explicit target)
        if wd is None or wd_form is None or wd[j] is None:
            return None
        dt = decay_targets[j] if decay_targets is not None else None
        return dt.dtype if dt is not None else None

    buckets: dict = {}
    for j, (t, u, nz) in enumerate(zip(targets, sources, noise)):
        assert t.is_cuda and t.is_contiguous() and t.dtype == torch.bfloat16, (
            "triton_foreach_sr_apply_: targets must be bf16 CUDA contiguous"
        )
        assert u.is_cuda and u.is_contiguous() and u.dtype in (torch.bfloat16, torch.float32), (
            "triton_foreach_sr_apply_: sources must be bf16/fp32 CUDA contiguous"
        )
        assert nz.is_cuda and nz.is_contiguous() and nz.dtype == torch.int32, (
            "triton_foreach_sr_apply_: noise must be int32 CUDA contiguous"
        )
        assert nz.numel() == t.numel(), (
            "triton_foreach_sr_apply_: noise shape must match target shape"
        )
        buckets.setdefault((t.device, u.dtype, _xkey(j)), []).append(j)

    mode = 0 if wd_form is None else (1 if wd_form == 'alpha' else 2)
    for members in buckets.values():
        device = targets[members[0]].device
        dtype = sources[members[0]].dtype
        x_dtype = None
        if wd is not None and wd_form is not None:
            x_dtype = next(
                (decay_targets[j].dtype for j in members
                 if decay_targets is not None and decay_targets[j] is not None
                 and wd[j] is not None),
                None,
            )
        has_target = x_dtype is not None
        meta = _get_meta_table([[targets[j].numel()] for j in members], device)
        t_table = _get_x_table([targets[j].data_ptr() for j in members], device, torch.bfloat16)
        u_table = _get_x_table([sources[j].data_ptr() for j in members], device, dtype)
        n_table = _get_x_table([noise[j].data_ptr() for j in members], device, torch.int32)
        if mode == 0:
            # wd tables unused (dead constexpr branches); reuse tables
            w_table, x_table = meta, t_table
        else:
            w_table = _build_w_table(
                [0.0 if wd[j] is None else wd[j] for j in members], device
            )
            if has_target:
                x_table = _get_x_table(
                    [
                        (decay_targets[j] if decay_targets[j] is not None else targets[j]).data_ptr()
                        for j in members
                    ],
                    device, x_dtype,
                )
            else:
                x_table = t_table  # target = p (dead branch; table never loaded)
        _sr_apply_grouped_kernel[(num_sms(device),)](
            t_table, u_table, n_table, meta, w_table, x_table, len(members),
            NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype],
            XDTYPE=_TL_DTYPE[x_dtype] if has_target else _TL_DTYPE[torch.float32],
            BLOCK=1024, MODE=mode, HAS_TARGET=has_target,
            num_warps=4,
        )