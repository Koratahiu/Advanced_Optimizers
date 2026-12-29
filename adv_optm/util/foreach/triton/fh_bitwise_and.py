"""Grouped persistent Triton ``bitwise_and_`` over heterogeneous shapes.

Batch replacement for the per-tensor ``bitwise_and_`` loop in
``_foreach_stochastic_round_`` (no ``torch._foreach_bitwise_and_`` exists).
In-place and idempotent (``x & VALUE`` is a fixed point), so autotune
re-runs are safe without restore hooks.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _autotune_do_bench, _elem_configs, _get_meta_table, num_sms
from .fh_norm import _get_x_table

__all__ = ["triton_foreach_bitwise_and_"]


@triton.autotune(
    _elem_configs(), key=["G"],
    do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _bitwise_and_grouped_kernel(
    x_table, meta,
    G,
    NUM_SM: tl.constexpr,
    BLOCK: tl.constexpr,
    VALUE: tl.constexpr,
):
    """Grouped persistent bitwise_and_ over int32 tensors. Meta (int32):
    numel per tensor."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        numel = tl.load(meta + g)
        num_tiles = (numel + BLOCK - 1) // BLOCK

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            x_ptr = tl.load(x_table + g).to(tl.pointer_type(tl.int32))

            # int64 pointer-offset product (meta stays int32 -- see fh_grouped)
            off = (tile_idx - last_end).to(tl.int64) * BLOCK
            offs = off + tl.arange(0, BLOCK)
            m = offs < numel

            x = tl.load(x_ptr + offs, mask=m, other=0)
            tl.store(x_ptr + offs, x & VALUE, mask=m)

            tile_idx += NUM_SM
        last_end += num_tiles


def triton_foreach_bitwise_and_(tensors: list[torch.Tensor], value: int) -> None:
    """In-place ``tensors[i].bitwise_and_(value)`` for all tensors, one
    grouped launch per device. Tensors must be int32 CUDA contiguous."""
    if not tensors:
        return
    buckets: dict = {}
    for t in tensors:
        assert t.is_cuda and t.is_contiguous() and t.dtype == torch.int32, (
            "triton_foreach_bitwise_and_: tensors must be int32 CUDA contiguous"
        )
        buckets.setdefault(t.device, []).append(t)
    for device, members in buckets.items():
        meta = _get_meta_table([[t.numel()] for t in members], device)
        x_table = _get_x_table([t.data_ptr() for t in members], device, torch.int32)
        _bitwise_and_grouped_kernel[(num_sms(device),)](
            x_table, meta, len(members),
            NUM_SM=num_sms(device), VALUE=value,
        )
