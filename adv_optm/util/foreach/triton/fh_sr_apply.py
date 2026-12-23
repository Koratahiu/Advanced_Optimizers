"""Fused in-place bf16 stochastic-rounding apply for the foreach step.

``triton_foreach_sr_apply_`` computes, per tensor,

    target[j] (bf16)  <-  bf16( fp32(target[j]) - fp32(source[j]) )

with Nerogar-style stochastic rounding (Revisiting BFloat16 Training,
2010.06192): the fp32 difference's int32 bit pattern is added to a random
int32 in [0, 2^16), the low 16 mantissa bits are masked off, and the result
is stored as bf16. This is the exact fuse of what
``fh_param_update.foreach_apply_parameter_update`` does the slow way for the
common no-weight-decay case -- upcast bf16 params AND updates to fp32 (two
full-size temporaries), ``_foreach_add_(alpha=-1)``, then a per-param
``_copy_stochastic_core_`` loop -- in a single grouped persistent launch with
no fp32 temporaries.

Bitwise equivalence with the upcast path:
  * ``(-1.0) * update`` is exact (sign flip), so the kernel's fp32 subtraction
    equals the correctly-rounded result of ``_foreach_add_(p_calc, update,
    alpha=-1.0)`` (whose FMA-contracted ``p + (-1)*u`` rounds once either way);
    bf16/fp32 sources are upcast in registers (exact);
  * the SR core is replicated exactly: int32 bit-add + ``& 0xFFFF0000`` are
    exact integer ops, and the masked value's dropped mantissa bits are zero,
    so the fp32->bf16 store conversion is exact (rounding-mode independent) --
    matching ``target.copy_(result.view(fp32))``;
  * noise must be pre-drawn per target in call order (``_get_random_int_for_sr``)
    to match ``copy_stochastic_``'s per-param generator consumption.

Optionally fuses the standard (non-cautious) decoupled weight decay too
(``wd=``/``wd_form=``/``decay_targets=``): the per-group decay scalar is
loaded from an fp32 table and applied BEFORE the update subtraction, in
register, with the op form chosen to mirror the non-fused foreach path
bitwise:
  * ``wd_form='alpha'`` (uniform floats): ``tl.math.fma(-w, target, p)`` ==
    ``torch._foreach_add_(p, target, alpha=-w)`` (torch converts the python
    alpha to fp32 once; verified bitwise, probe_wd_forms);
  * ``wd_form='mulsub'`` (non-uniform floats, or Tensor values): the kernel
    computes ``p - w * target`` with ``enable_fp_fusion=False`` (an FMA
    contraction would merge the two roundings and diverge ~1 ulp) -- bitwise
    equal to BOTH the non-fused mul-then-add path (``_foreach_mul`` +
    ``_foreach_add_(alpha=-1)``) and the addcmul path
    (``_foreach_addcmul_(value=-1)``); all three are ``p - round(w*t)``.
  * ``decay_targets[j]`` overrides the decay target for tensor j (SignSGD /
  SinkSGD geometric wd); ``None`` entries (and ``wd[j]`` values that are
  ``None``/0.0) skip the decay op bitwise-identically, like
  ``_apply_weight_decay`` skipping None entries.
  Centered wd and cautious wd are NOT fused -- callers gate those off this
  path (they need the anchor dequant / update-sign mask).

Only bf16 targets are supported (that is the SR dtype); sources may be bf16 or
fp32 (bucketed). Heterogeneous shapes fuse into one grouped persistent launch
per (device, source dtype[, decay-target dtype]) -- see ``fh_grouped``.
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
    """Grouped persistent elementwise SR apply over tensors of *different*
    shapes. One fixed grid of NUM_SM CTAs; each CTA walks the group list on
    device (tutorial grouped-GEMM pattern). Per-group meta row (int32, 1 value):
    numel. One tile per BLOCK-sized flattened chunk; BLOCK is a fixed constexpr
    (elementwise, so the last tile of each group is the only ragged edge).

    MODE selects the fused standard-wd form (see module docstring); the kernel
    MUST launch with enable_fp_fusion=False so MODE=2's ``p - w*t`` keeps its
    two roundings (an FMA contraction would merge them and diverge ~1 ulp from
    torch's mul/addcmul kernels). MODE=0 has no fp mul-add, so the fusion flag
    is inert there."""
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
                # Per-group decay scalar (fp32). Zero (or None-as-zero) groups
                # skip the decay op bitwise-identically, mirroring
                # _apply_weight_decay skipping None entries.
                w = tl.load(w_table + g)
                if w != 0.0:
                    if HAS_TARGET:
                        x_ptr = tl.load(x_table + g).to(tl.pointer_type(XDTYPE))
                        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
                    else:
                        x = t  # target defaults to p (already fp32 here)
                    if MODE == 1:
                        # alpha form: fma(-w, target, p) -- one rounding, ==
                        # torch._foreach_add_(p, target, alpha=-w)
                        t = tl.math.fma(-w, x, t)
                    else:
                        # mul-sub: p - round(w * target) -- two roundings, ==
                        # the non-fused mul-then-add AND addcmul paths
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
    """fp32 1-D CUDA tensor of per-group decay scalars. Entries are python
    floats or 0-dim fp32 CUDA tensors. Floats are tensorized in ONE batched
    H2D allocation (fp32 round-to-nearest -- matches the fp32 conversion
    torch's alpha/mul/addcmul kernels apply to the same python floats)."""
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
    """
    In-place fused apply: ``targets[j] <- bf16(target - source)`` with
    stochastic rounding driven by ``noise[j]`` (int32, same shape as
    ``targets[j]``), optionally preceded by standard decoupled weight decay
    ``target <- target - wd[j] * decay_target`` (see module docstring for the
    bitwise op forms).

    ``targets`` must be bf16 CUDA contiguous; ``sources`` bf16 or fp32 CUDA
    contiguous; ``noise`` int32 CUDA contiguous; ``wd`` entries python floats
    or 0-dim fp32 CUDA tensors or None (no decay); ``decay_targets`` entries
    bf16/fp32 CUDA contiguous tensors or None (target = targets[j]). One
    grouped launch per (device, source dtype, decay-target dtype) bucket.
    Callers must gate on those properties and fall back to the upcast path
    otherwise (see ``fh_param_update.foreach_apply_parameter_update``).
    """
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
        # Decay-target dtype for bucketing: only meaningful when this tensor
        # actually carries decay AND has an explicit target (else target = p).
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
            # bucket key carries the decay-target dtype (or None)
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
            # No decay: tables unused (dead constexpr branches); reuse tables.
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
            enable_fp_fusion=False,
        )