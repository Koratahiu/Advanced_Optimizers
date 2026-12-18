"""Fused Triton kernels for dim-reductions -- a torch.sum fallback for foreach paths.

Drop-in replacement for the ``[torch.sum(t, dim=..., keepdim=...) for t in tensors]``
pattern used in the foreach optimizer paths (analogous to ``torch._foreach_sum`` but
with ``dim`` / ``keepdim`` support and a real fused single-pass reduction).

Supported:
  * single int ``dim`` (negative allowed), any tensor rank >= 1
  * fp16 / bf16 / fp32 / fp64 inputs
      - fp16/bf16/fp32 accumulate in fp32 (matches torch's CUDA sum behavior)
      - fp64 accumulates in fp64
  * ``keepdim=True`` and ``keepdim=False``
  * foreach fusion: every list -- same shape or not -- is reduced with grouped
    persistent launches, one per (dtype, device) bucket split into at most two
    launches (row class + col class), via device-side size tables + pointer tables
    (like ``torch._foreach_*``; see ``fh_grouped`` and the Triton grouped-GEMM
    tutorial). Single-element lists use the dedicated single-tensor kernels.

Fallbacks (no error, torch is used instead):
  * CPU tensors, non-contiguous tensors, complex / int / bool dtypes
  * tuple/list ``dim`` (multi-axis reductions)
  * empty reductions (``dim_size == 0`` or ``inner_size == 0``)
  * 0-dim tensors

Layout note:
  A reduction over ``dim`` of a contiguous tensor is a view as (outer, dim, inner) with
  ``outer = numel(shape[:dim])`` and ``inner = numel(shape[dim+1:])``.
    * ``inner == 1``  -> contiguous row reduction  (``_sum_row_kernel``, e.g. last-dim sums)
    * ``inner > 1``   -> strided column reduction  (``_sum_col_kernel``, e.g. dim=0 sums)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _get_meta_table, num_sms
from .fh_norm import _TL_DTYPE, _get_x_table, _resolve_dim, _triton_ok

__all__ = ["triton_vector_sum", "triton_foreach_sum"]


def _acc_dtype(dtype: torch.dtype):
    """Accumulation dtype: fp64 for fp64 inputs, fp32 otherwise (matches torch CUDA)."""
    return tl.float64 if dtype == torch.float64 else tl.float32


# kernels

@triton.jit
def _sum_row_kernel(
    x_ptr, out_ptr,
    dim_size, stride_row,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Reduce the contiguous axis (inner == 1). One program per row -> scalar sum."""
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * stride_row
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, dim_size, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < dim_size
        x = tl.load(base + offs, mask=m, other=0.0)
        acc += x.to(ACC)
    r = tl.sum(acc, axis=0)
    tl.store(out_ptr + row.to(tl.int64), r.to(out_ptr.dtype.element_ty))


@triton.jit
def _sum_col_kernel(
    x_ptr, out_ptr,
    dim_size, inner_size,
    stride_outer, stride_dim,
    BLOCK_I: tl.constexpr,
    ACC: tl.constexpr,
):
    """Reduce a strided axis (inner > 1). One program per (outer-row, inner-block)."""
    pid = tl.program_id(0)
    num_ib = tl.cdiv(inner_size, BLOCK_I)
    o = pid // num_ib
    ib = pid - o * num_ib
    offs_i = ib * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < inner_size
    base = x_ptr + o.to(tl.int64) * stride_outer + offs_i
    acc = tl.zeros((BLOCK_I,), dtype=ACC)
    for d in range(0, dim_size):
        x = tl.load(base + d * stride_dim, mask=mask_i, other=0.0)
        acc += x.to(ACC)
    tl.store(out_ptr + o.to(tl.int64) * inner_size + offs_i,
             acc.to(out_ptr.dtype.element_ty), mask=mask_i)


@triton.jit
def _sum_row_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Grouped persistent row reduction (inner == 1) over tensors of *different*
    shapes. One fixed grid of NUM_SM CTAs; each CTA walks the group list on device
    (tutorial grouped-GEMM pattern). Per-group meta row (int32, 2 values):
    rows, dim_size. One tile per row; BLOCK is sized from the max dim_size."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 2
        rows = tl.load(mb + 0)
        dim_size = tl.load(mb + 1)

        num_tiles = rows

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            x_ptr = tl.load(x_table + g).to(tl.pointer_type(DTYPE))
            out_ptr = tl.load(out_table + g).to(tl.pointer_type(DTYPE))

            row = (tile_idx - last_end).to(tl.int64)
            base = x_ptr + row * dim_size
            acc = tl.zeros((BLOCK,), dtype=ACC)
            for off in range(0, dim_size, BLOCK):
                offs = off + tl.arange(0, BLOCK)
                m = offs < dim_size
                x = tl.load(base + offs, mask=m, other=0.0)
                acc += x.to(ACC)
            r = tl.sum(acc, axis=0)
            tl.store(out_ptr + row, r.to(out_ptr.dtype.element_ty))

            tile_idx += NUM_SM
        last_end += num_tiles


@triton.jit
def _sum_col_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_I: tl.constexpr,
    ACC: tl.constexpr,
):
    """Grouped persistent column reduction (inner > 1) over tensors of *different*
    shapes. Per-group meta row (int32, 3 values): rows, dim_size, inner_size.
    Tiles per group: rows * cdiv(inner_size, BLOCK_I); contiguous inputs assumed.
    BLOCK_I is sized from the max inner_size across groups."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 3
        rows = tl.load(mb + 0)
        dim_size = tl.load(mb + 1)
        inner_size = tl.load(mb + 2)

        num_ib = tl.cdiv(inner_size, BLOCK_I)
        num_tiles = rows * num_ib

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            x_ptr = tl.load(x_table + g).to(tl.pointer_type(DTYPE))
            out_ptr = tl.load(out_table + g).to(tl.pointer_type(DTYPE))

            tile = (tile_idx - last_end).to(tl.int64)
            o = tile // num_ib
            ib = tile - o * num_ib

            offs_i = ib * BLOCK_I + tl.arange(0, BLOCK_I)
            mask_i = offs_i < inner_size
            base = x_ptr + o * dim_size.to(tl.int64) * inner_size + offs_i
            acc = tl.zeros((BLOCK_I,), dtype=ACC)
            for d in range(0, dim_size):
                x = tl.load(base + d * inner_size, mask=mask_i, other=0.0)
                acc += x.to(ACC)
            tl.store(out_ptr + o * inner_size + offs_i,
                     acc.to(out_ptr.dtype.element_ty), mask=mask_i)

            tile_idx += NUM_SM
        last_end += num_tiles


# helpers

def _launch(x: torch.Tensor, d: int, dim_size: int, inner_size: int,
            out_shape) -> torch.Tensor:
    """Single-tensor launch. Output is written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    outer = out.numel() // inner_size if inner_size else 0
    acc = _acc_dtype(x.dtype)

    if inner_size == 1:
        BLOCK = min(1024, triton.next_power_of_2(dim_size))
        num_warps = 8 if BLOCK >= 1024 else 4
        _sum_row_kernel[(outer,)](
            x, out, dim_size, dim_size,
            BLOCK=BLOCK, ACC=acc, num_warps=num_warps,
        )
    else:
        BLOCK_I = min(1024, triton.next_power_of_2(inner_size))
        num_warps = 8 if BLOCK_I >= 1024 else 4
        _sum_col_kernel[(outer * triton.cdiv(inner_size, BLOCK_I),)](
            x, out, dim_size, inner_size,
            dim_size * inner_size, inner_size,
            BLOCK_I=BLOCK_I, ACC=acc, num_warps=num_warps,
        )
    return out


def _out_shape(x: torch.Tensor, d: int):
    out_shape = list(x.shape)
    out_shape[d] = 1
    return tuple(out_shape)


def _grouped_sum(
    tensors: list[torch.Tensor],
    members: list[int],
    dim: int,
    keepdim: bool,
) -> dict[int, torch.Tensor]:
    """Grouped persistent sum over tensors that may have *different* shapes
    (same dtype/device, contiguous, non-empty reduction). Two launches at most
    (row class + col class). Returns {member index: result} with keepdim applied."""
    device = tensors[members[0]].device
    dtype = tensors[members[0]].dtype
    tl_dtype = _TL_DTYPE[dtype]
    acc = _acc_dtype(dtype)

    resolved: list[tuple[int, int, int, int, int]] = []  # (i, d, dim_size, inner, outer)
    outs: dict[int, torch.Tensor] = {}
    for i in members:
        t = tensors[i]
        d, dim_size, inner_size = _resolve_dim(t, dim)
        outer = t.numel() // (dim_size * inner_size)
        out_shape = list(t.shape)
        out_shape[d] = 1
        outs[i] = torch.empty(tuple(out_shape), device=t.device, dtype=t.dtype)
        resolved.append((i, d, dim_size, inner_size, outer))

    row_members = [r for r in resolved if r[3] == 1]
    col_members = [r for r in resolved if r[3] > 1]

    if row_members:
        idx = [r[0] for r in row_members]
        meta = _get_meta_table([[r[4], r[2]] for r in row_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        BLOCK = min(1024, triton.next_power_of_2(max(r[2] for r in row_members)))
        _sum_row_grouped_kernel[(num_sms(device),)](
            x_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype,
            BLOCK=BLOCK, ACC=acc,
            num_warps=8 if BLOCK >= 1024 else 4,
        )

    if col_members:
        idx = [r[0] for r in col_members]
        meta = _get_meta_table([[r[4], r[2], r[3]] for r in col_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        BLOCK_I = min(1024, triton.next_power_of_2(max(r[3] for r in col_members)))
        _sum_col_grouped_kernel[(num_sms(device),)](
            x_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype,
            BLOCK_I=BLOCK_I, ACC=acc,
            num_warps=8 if BLOCK_I >= 1024 else 4,
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}


# public API

def triton_vector_sum(
    x: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    """
    ``torch.sum`` with a fused Triton reduction (dim-aware, foreach-friendly).

    Falls back to ``torch.sum`` for CPU / non-contiguous / non-float inputs, tuple
    dims, 0-dim tensors, and empty reductions.
    """
    if isinstance(dim, (tuple, list)) or not _triton_ok(x) or x.dim() == 0:
        return torch.sum(x, dim=dim, keepdim=keepdim)

    d, dim_size, inner_size = _resolve_dim(x, dim)
    if dim_size == 0 or inner_size == 0:
        return torch.sum(x, dim=dim, keepdim=keepdim)

    out_shape = _out_shape(x, d)
    out = _launch(x, d, dim_size, inner_size, out_shape)
    return out if keepdim else out.squeeze(d)


def triton_foreach_sum(
    tensors: list[torch.Tensor],
    dim: int = -1,
    keepdim: bool = False,
) -> list[torch.Tensor]:
    """
    ``torch._foreach_sum``-style list API with ``dim`` / ``keepdim`` support.

    All valid tensors fuse into grouped persistent launches -- one per (dtype, device)
    bucket, split into at most two launches (row class + col class) -- regardless of
    whether their shapes match (heterogeneous-shape support; see ``fh_grouped``).
    Single-element lists (and single-member buckets) route to ``triton_vector_sum``;
    tensors Triton cannot handle fall back to ``torch.sum``.
    """
    if not tensors:
        return []
    if len(tensors) == 1:
        # single tensor: original fn (routes to torch.sum itself)
        return [triton_vector_sum(tensors[0], dim=dim, keepdim=keepdim)]

    if isinstance(dim, (tuple, list)):
        return [torch.sum(t, dim=dim, keepdim=keepdim) for t in tensors]

    results: list[torch.Tensor] = [None] * len(tensors)

    buckets: dict = {}
    for i, t in enumerate(tensors):
        if not _triton_ok(t) or t.dim() == 0:
            results[i] = torch.sum(t, dim=dim, keepdim=keepdim)
            continue
        # raises IndexError like torch.sum for out-of-range dims
        _, dim_size, inner_size = _resolve_dim(t, dim)
        if dim_size == 0 or inner_size == 0:
            results[i] = torch.sum(t, dim=dim, keepdim=keepdim)
            continue
        buckets.setdefault((t.dtype, t.device), []).append(i)

    for members in buckets.values():
        if len(members) == 1:
            i = members[0]
            results[i] = triton_vector_sum(tensors[i], dim=dim, keepdim=keepdim)
            continue
        for i, r in _grouped_sum(tensors, members, dim, keepdim).items():
            results[i] = r
    return results