"""Fused Triton kernels for dim-reductions of element-wise products.

``sum(x * y, dim=...)`` (or ``sum(x * x, dim=...)`` when ``y`` is None) for
lists of tensors, eliminating the full-size ``torch._foreach_mul`` intermediate
that the foreach optimizer paths currently materialize before reducing
(e.g. OrthoGrad's ``w_sq``/``p_dot_g`` temporaries, SR-Sinkhorn's ortho
projection dot).

Numerics (deliberate, matches the ``mul -> sum`` pattern these kernels replace):
  * the element-wise product ``x * y`` is computed in the INPUT dtype (torch's
    ``_foreach_mul`` rounds the product to the input dtype), then
  * the accumulation happens in fp32 (fp64 for fp64 inputs), exactly like
    ``triton_foreach_sum`` over the product tensor (which mirrors torch's CUDA
    sum behavior).
So ``triton_foreach_prodsum(x, y, dim=d)`` matches
``triton_foreach_sum(torch._foreach_mul(x, y), dim=d)`` -- no parity drift --
while never allocating the product tensor. Exactness caveat (same class as the
fused-atan2 lesson in AGENTS.md): LLVM contracts ``acc += x * y`` into an FMA
for fp32 COLUMN-class reductions (inner > 1), skipping the intermediate product
rounding -> <= 1 ulp vs the two-kernel path (the fused form is strictly more
accurate). Row-class reductions and all fp64/fp16/bf16 inputs match bitwise.

Structure mirrors ``fh_sum.py``: grouped persistent launches (tutorial
grouped-GEMM pattern, see ``fh_grouped``), one per (dtype, device) bucket split
into at most two launches (row class + col class); single-tensor lists route to
the dedicated single-tensor kernels; Triton-incapable inputs fall back to
``torch.sum(x * y, ...)``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _get_meta_table, num_sms
from .fh_norm import _TL_DTYPE, _get_x_table, _resolve_dim, _triton_ok

__all__ = ["triton_vector_prodsum", "triton_foreach_prodsum"]


def _acc_dtype(dtype: torch.dtype):
    """Accumulation dtype: fp64 for fp64 inputs, fp32 otherwise (matches torch CUDA)."""
    return tl.float64 if dtype == torch.float64 else tl.float32


# kernels

@triton.jit
def _prodsum_row_kernel(
    x_ptr, y_ptr, out_ptr,
    dim_size, stride_row,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
    HAS_Y: tl.constexpr,
):
    """Reduce the contiguous axis (inner == 1) of x*y (or x*x). One program
    per row -> scalar sum."""
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * stride_row
    ybase = y_ptr + row.to(tl.int64) * stride_row
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, dim_size, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < dim_size
        x = tl.load(base + offs, mask=m, other=0.0)
        if HAS_Y:
            y = tl.load(ybase + offs, mask=m, other=0.0)
            prod = x * y
        else:
            prod = x * x
        acc += prod.to(ACC)
    r = tl.sum(acc, axis=0)
    tl.store(out_ptr + row.to(tl.int64), r.to(out_ptr.dtype.element_ty))


@triton.jit
def _prodsum_col_kernel(
    x_ptr, y_ptr, out_ptr,
    dim_size, inner_size,
    stride_outer, stride_dim,
    BLOCK_I: tl.constexpr,
    ACC: tl.constexpr,
    HAS_Y: tl.constexpr,
):
    """Reduce a strided axis (inner > 1) of x*y (or x*x). One program per
    (outer-row, inner-block)."""
    pid = tl.program_id(0)
    num_ib = tl.cdiv(inner_size, BLOCK_I)
    o = pid // num_ib
    ib = pid - o * num_ib
    offs_i = ib * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < inner_size
    base = x_ptr + o.to(tl.int64) * stride_outer + offs_i
    ybase = y_ptr + o.to(tl.int64) * stride_outer + offs_i
    acc = tl.zeros((BLOCK_I,), dtype=ACC)
    for d in range(0, dim_size):
        x = tl.load(base + d * stride_dim, mask=mask_i, other=0.0)
        if HAS_Y:
            y = tl.load(ybase + d * stride_dim, mask=mask_i, other=0.0)
            prod = x * y
        else:
            prod = x * x
        acc += prod.to(ACC)
    tl.store(out_ptr + o.to(tl.int64) * inner_size + offs_i,
             acc.to(out_ptr.dtype.element_ty), mask=mask_i)


@triton.jit
def _prodsum_row_grouped_kernel(
    x_table, y_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
    HAS_Y: tl.constexpr,
):
    """Grouped persistent row reduction of x*y (or x*x) over tensors of
    *different* shapes. Per-group meta row (int32, 2 values): rows, dim_size.
    One tile per row; BLOCK is sized from the max dim_size."""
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
            if HAS_Y:
                y_ptr = tl.load(y_table + g).to(tl.pointer_type(DTYPE))
            else:
                y_ptr = x_ptr

            row = (tile_idx - last_end).to(tl.int64)
            base = x_ptr + row * dim_size
            ybase = y_ptr + row * dim_size
            acc = tl.zeros((BLOCK,), dtype=ACC)
            for off in range(0, dim_size, BLOCK):
                offs = off + tl.arange(0, BLOCK)
                m = offs < dim_size
                x = tl.load(base + offs, mask=m, other=0.0)
                if HAS_Y:
                    y = tl.load(ybase + offs, mask=m, other=0.0)
                    prod = x * y
                else:
                    prod = x * x
                acc += prod.to(ACC)
            r = tl.sum(acc, axis=0)
            tl.store(out_ptr + row, r.to(out_ptr.dtype.element_ty))

            tile_idx += NUM_SM
        last_end += num_tiles


@triton.jit
def _prodsum_col_grouped_kernel(
    x_table, y_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_I: tl.constexpr,
    ACC: tl.constexpr,
    HAS_Y: tl.constexpr,
):
    """Grouped persistent column reduction of x*y (or x*x) over tensors of
    *different* shapes. Per-group meta row (int32, 3 values): rows, dim_size,
    inner_size. Tiles per group: rows * cdiv(inner_size, BLOCK_I)."""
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
            if HAS_Y:
                y_ptr = tl.load(y_table + g).to(tl.pointer_type(DTYPE))
            else:
                y_ptr = x_ptr

            tile = (tile_idx - last_end).to(tl.int64)
            o = tile // num_ib
            ib = tile - o * num_ib

            offs_i = ib * BLOCK_I + tl.arange(0, BLOCK_I)
            mask_i = offs_i < inner_size
            base = x_ptr + o * dim_size.to(tl.int64) * inner_size + offs_i
            ybase = y_ptr + o * dim_size.to(tl.int64) * inner_size + offs_i
            acc = tl.zeros((BLOCK_I,), dtype=ACC)
            for d in range(0, dim_size):
                x = tl.load(base + d * inner_size, mask=mask_i, other=0.0)
                if HAS_Y:
                    y = tl.load(ybase + d * inner_size, mask=mask_i, other=0.0)
                    prod = x * y
                else:
                    prod = x * x
                acc += prod.to(ACC)
            tl.store(out_ptr + o * inner_size + offs_i,
                     acc.to(out_ptr.dtype.element_ty), mask=mask_i)

            tile_idx += NUM_SM
        last_end += num_tiles


# helpers

def _launch(x: torch.Tensor, y: torch.Tensor | None, d: int, dim_size: int,
            inner_size: int, out_shape) -> torch.Tensor:
    """Single-tensor launch. Output is written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    outer = out.numel() // inner_size if inner_size else 0
    acc = _acc_dtype(x.dtype)
    # squaring mode passes x as y with HAS_Y=False (kernel ignores the pointer)
    y_arg = y if y is not None else x

    if inner_size == 1:
        BLOCK = min(1024, triton.next_power_of_2(dim_size))
        num_warps = 8 if BLOCK >= 1024 else 4
        _prodsum_row_kernel[(outer,)](
            x, y_arg, out, dim_size, dim_size,
            BLOCK=BLOCK, ACC=acc, HAS_Y=y is not None, num_warps=num_warps,
        )
    else:
        BLOCK_I = min(1024, triton.next_power_of_2(inner_size))
        num_warps = 8 if BLOCK_I >= 1024 else 4
        _prodsum_col_kernel[(outer * triton.cdiv(inner_size, BLOCK_I),)](
            x, y_arg, out, dim_size, inner_size,
            dim_size * inner_size, inner_size,
            BLOCK_I=BLOCK_I, ACC=acc, HAS_Y=y is not None, num_warps=num_warps,
        )
    return out


def _grouped_prodsum(
    tensors: list[torch.Tensor],
    ys: list[torch.Tensor] | None,
    members: list[int],
    dim: int,
    keepdim: bool,
) -> dict[int, torch.Tensor]:
    """Grouped persistent product-sum over tensors that may have *different*
    shapes (same dtype/device, contiguous, non-empty reduction). Two launches at
    most (row class + col class). Returns {member index: result} with keepdim
    applied."""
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
        outs[i] = torch.empty(out_shape, device=t.device, dtype=t.dtype)
        resolved.append((i, d, dim_size, inner_size, outer))

    row_members = [r for r in resolved if r[3] == 1]
    col_members = [r for r in resolved if r[3] > 1]

    if ys is None:
        has_y = False
    else:
        has_y = True

    if row_members:
        idx = [r[0] for r in row_members]
        meta = _get_meta_table([[r[4], r[2]] for r in row_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        y_table = x_table if not has_y else _get_x_table([ys[i].data_ptr() for i in idx], device, dtype)
        BLOCK = min(1024, triton.next_power_of_2(max(r[2] for r in row_members)))
        _prodsum_row_grouped_kernel[(num_sms(device),)](
            x_table, y_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype,
            BLOCK=BLOCK, ACC=acc, HAS_Y=has_y,
            num_warps=8 if BLOCK >= 1024 else 4,
        )

    if col_members:
        idx = [r[0] for r in col_members]
        meta = _get_meta_table([[r[4], r[2], r[3]] for r in col_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        y_table = x_table if not has_y else _get_x_table([ys[i].data_ptr() for i in idx], device, dtype)
        BLOCK_I = min(1024, triton.next_power_of_2(max(r[3] for r in col_members)))
        _prodsum_col_grouped_kernel[(num_sms(device),)](
            x_table, y_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype,
            BLOCK_I=BLOCK_I, ACC=acc, HAS_Y=has_y,
            num_warps=8 if BLOCK_I >= 1024 else 4,
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}


# public API

def triton_vector_prodsum(
    x: torch.Tensor,
    y: torch.Tensor | None = None,
    dim: int = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    """
    ``sum(x * y, dim=...)`` (or ``sum(x * x, dim=...)`` when ``y`` is None) with a
    fused Triton reduction. The product is computed in the input dtype and
    accumulated in fp32 (fp64 for fp64), matching ``torch.sum((x * y), dim=...)``
    up to FMA contraction on fp32 column reductions (<= 1 ulp).

    Falls back to ``torch.sum(x * y, ...)`` for CPU / non-contiguous / non-float
    inputs, tuple dims, 0-dim tensors, empty reductions, and mismatched ``y``.
    """
    def _torch_fallback():
        prod = x * x if y is None else x * y
        return torch.sum(prod, dim=dim, keepdim=keepdim)

    if y is not None and (
        not _triton_ok(y) or y.shape != x.shape or y.dtype != x.dtype
    ):
        return _torch_fallback()
    if isinstance(dim, (tuple, list)) or not _triton_ok(x) or x.dim() == 0:
        return _torch_fallback()

    d, dim_size, inner_size = _resolve_dim(x, dim)
    if dim_size == 0 or inner_size == 0:
        return _torch_fallback()

    out_shape = list(x.shape)
    out_shape[d] = 1
    out = _launch(x, y, d, dim_size, inner_size, out_shape)
    return out if keepdim else out.squeeze(d)


def triton_foreach_prodsum(
    x_list: list[torch.Tensor],
    y_list: list[torch.Tensor] | None = None,
    dim: int = -1,
    keepdim: bool = False,
) -> list[torch.Tensor]:
    """
    ``triton_foreach_sum``-style list API for ``sum(x_i * y_i, dim)`` (or
    ``sum(x_i * x_i, dim)`` when ``y_list`` is None), with ``dim`` / ``keepdim``
    support.

    All valid tensors fuse into grouped persistent launches -- one per
    (dtype, device) bucket, split into at most two launches (row class + col
    class) -- regardless of whether their shapes match (heterogeneous-shape
    support; see ``fh_grouped``). Single-element lists (and single-member
    buckets) route to ``triton_vector_prodsum``; tensors Triton cannot handle
    (and pairs whose ``y`` is not the same shape/dtype as ``x``) fall back to
    ``torch.sum(x * y, ...)``.
    """
    if not x_list:
        return []
    if y_list is not None and len(y_list) != len(x_list):
        raise RuntimeError(
            f"triton_foreach_prodsum: x/y list lengths differ ({len(x_list)} vs {len(y_list)})"
        )
    if len(x_list) == 1:
        return [triton_vector_prodsum(x_list[0], None if y_list is None else y_list[0],
                                      dim=dim, keepdim=keepdim)]

    if isinstance(dim, (tuple, list)):
        return [
            torch.sum(x * x if y is None else x * y, dim=dim, keepdim=keepdim)
            for x, y in zip(x_list, y_list if y_list is not None else [None] * len(x_list))
        ]

    results: list[torch.Tensor] = [None] * len(x_list)

    buckets: dict = {}
    for i, t in enumerate(x_list):
        y = None if y_list is None else y_list[i]
        if not _triton_ok(t) or t.dim() == 0:
            results[i] = torch.sum(t * t if y is None else t * y, dim=dim, keepdim=keepdim)
            continue
        if y is not None and (not _triton_ok(y) or y.shape != t.shape or y.dtype != t.dtype):
            results[i] = torch.sum(t * y, dim=dim, keepdim=keepdim)
            continue
        # raises IndexError like torch.sum for out-of-range dims
        _, dim_size, inner_size = _resolve_dim(t, dim)
        if dim_size == 0 or inner_size == 0:
            results[i] = torch.sum(t * t if y is None else t * y, dim=dim, keepdim=keepdim)
            continue
        buckets.setdefault((t.dtype, t.device), []).append(i)

    for members in buckets.values():
        if len(members) == 1:
            i = members[0]
            results[i] = triton_vector_prodsum(x_list[i], None if y_list is None else y_list[i],
                                               dim=dim, keepdim=keepdim)
            continue
        for i, r in _grouped_prodsum(x_list, y_list, members, dim, keepdim).items():
            results[i] = r
    return results