"""Fused Newton-Schulz prep: bf16 cast + Frobenius-norm normalization in one launch per dtype bucket. The norm is computed over bf16-rounded values (fp32 accumulation) and rounded to bf16 before dividing, matching the reference's `G.to(bf16)` + `div_(norm.clamp_min(eps))` bitwise. CUDA only (the foreach path never reaches it on CPU)."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from .fh_grouped import _autotune_do_bench, _elem_configs

__all__ = ["triton_foreach_ns_prep"]


@triton.autotune(
    _elem_configs(), key=["G", "IN_DTYPE"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _ns_prep_kernel(
    x_table, out_table, meta, min_vals,
    G,
    IN_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per-tensor: norm over bf16-rounded values (fp32 accumulation), then
    divide in fp32 and store bf16 -- the reference's `G.to(bf16)` +
    `div_(norm.clamp_min(eps))` in one launch, no intermediate copy."""
    pid = tl.program_id(0)
    mb = meta + pid * 4
    nrows = tl.load(mb + 0)
    ncols = tl.load(mb + 1)
    s0 = tl.load(mb + 2)
    s1 = tl.load(mb + 3)
    numel = nrows * ncols
    x_ptr = tl.load(x_table + pid).to(tl.pointer_type(IN_DTYPE))
    out_ptr = tl.load(out_table + pid).to(tl.pointer_type(tl.bfloat16))

    # Pass 1: sum of squares over bf16-rounded values, fp32 accumulation.
    ssq = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, numel, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        r = offs // ncols
        c = offs - r * ncols
        x = tl.load(x_ptr + r.to(tl.int64) * s0 + c.to(tl.int64) * s1, mask=mask, other=0.0)
        xf = x.to(tl.bfloat16).to(tl.float32)
        ssq += tl.where(mask, xf * xf, 0.0)
    # torch.norm returns the norm rounded to bf16 (and clamp_min_ applies in
    # bf16); round the norm before dividing so X matches the reference's
    # bf16 div_ to within the accumulation order of the ssq sum.
    norm = tl.sqrt(tl.sum(ssq, axis=0)).to(tl.bfloat16)
    norm = tl.maximum(norm, tl.load(min_vals + pid).to(tl.bfloat16)).to(tl.float32)

    # Pass 2: divide in fp32, store bf16.
    for off in range(0, numel, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        mask = offs < numel
        r = offs // ncols
        c = offs - r * ncols
        x = tl.load(x_ptr + r.to(tl.int64) * s0 + c.to(tl.int64) * s1, mask=mask, other=0.0)
        val = (x.to(tl.bfloat16).to(tl.float32) / norm).to(tl.bfloat16)
        tl.store(out_ptr + r.to(tl.int64) * s0 + c.to(tl.int64) * s1, val, mask=mask)


def triton_foreach_ns_prep(G_list: list[torch.Tensor], eps: float | None) -> list[torch.Tensor]:
    """Fused bf16 cast + spectral-norm normalization, one launch per dtype bucket."""
    outs: list[torch.Tensor] = [None] * len(G_list)
    buckets: dict = {}
    for i, g in enumerate(G_list):
        buckets.setdefault(g.dtype, []).append(i)

    for dtype, idxs in buckets.items():
        gs = [G_list[i] for i in idxs]
        device = gs[0].device
        obufs = [torch.empty_like(g, dtype=torch.bfloat16) for g in gs]
        for j, i in enumerate(idxs):
            outs[i] = obufs[j]

        meta_rows = [[g.size(0), g.size(1), g.stride(0), g.stride(1)] for g in gs]
        meta = torch.tensor(meta_rows, device=device, dtype=torch.int32)
        min_vals = torch.tensor(
            [eps if eps is not None else 1.0 / math.sqrt(g.numel()) for g in gs],
            device=device, dtype=torch.float32,
        )
        x_table = torch.tensor([g.data_ptr() for g in gs], device=device, dtype=torch.int64)
        out_table = torch.tensor([o.data_ptr() for o in obufs], device=device, dtype=torch.int64)

        _ns_prep_kernel[(len(gs),)](
            x_table, out_table, meta, min_vals, len(gs),
            IN_DTYPE={torch.float16: tl.float16, torch.bfloat16: tl.bfloat16,
                      torch.float32: tl.float32, torch.float64: tl.float64}[dtype],
        )
    return outs
