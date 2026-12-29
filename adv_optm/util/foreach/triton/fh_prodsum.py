"""Fused sum(x*y, dim) / sum(x*x): product rounded to input dtype, accumulate fp32/fp64, no product temp. Bitwise vs sum(_foreach_mul(x, y))."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import (
    _acc_dtype, _autotune_do_bench, _col_configs, _get_meta_table,
    _grouped_configs, _prune_col, _prune_row, _row_configs, num_sms,
)
from .fh_norm import _TL_DTYPE, _get_x_table, _resolve_dim, _triton_ok

__all__ = ["triton_vector_prodsum", "triton_foreach_prodsum"]



@triton.autotune(
    _row_configs(), key=["dim_size", "ACC", "HAS_Y"],
    prune_configs_by={"early_config_prune": _prune_row}, do_bench=_autotune_do_bench,
    cache_results=True,
)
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


@triton.autotune(
    _col_configs(), key=["dim_size", "inner_size", "ACC", "HAS_Y"],
    prune_configs_by={"early_config_prune": _prune_col}, do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _prodsum_col_kernel(
    x_ptr, y_ptr, out_ptr,
    dim_size, inner_size, outer,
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


@triton.autotune(
    _grouped_configs(), key=["G", "ACC", "HAS_Y"], do_bench=_autotune_do_bench,
    cache_results=True,
)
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
    """Grouped persistent prodsum row reduction; int32 meta: rows, dim_size."""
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


@triton.autotune(
    _grouped_configs(), key=["G", "ACC", "HAS_Y"], do_bench=_autotune_do_bench,
    cache_results=True,
)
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
    """Grouped persistent prodsum col reduction; int32 meta: rows, dim_size, inner_size."""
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



def _launch(x: torch.Tensor, y: torch.Tensor | None, d: int, dim_size: int,
            inner_size: int, out_shape) -> torch.Tensor:
    """Single-tensor launch. Output is written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    outer = out.numel() // inner_size if inner_size else 0
    acc = _acc_dtype(x.dtype)
    # squaring mode passes x as y with HAS_Y=False (kernel ignores the pointer)
    y_arg = y if y is not None else x

    if inner_size == 1:
        _prodsum_row_kernel[(outer,)](
            x, y_arg, out, dim_size, dim_size, ACC=acc, HAS_Y=y is not None,
        )
    else:
        _prodsum_col_kernel[
            lambda META: (META["outer"] * triton.cdiv(META["inner_size"], META["BLOCK_I"]),)
        ](
            x, y_arg, out, dim_size, inner_size, outer,
            dim_size * inner_size, inner_size, ACC=acc, HAS_Y=y is not None,
        )
    return out


def _grouped_prodsum(
    tensors: list[torch.Tensor],
    ys: list[torch.Tensor] | None,
    members: list[int],
    dim: int,
    keepdim: bool,
) -> dict[int, torch.Tensor]:
    """Grouped persistent prodsum over differing shapes; at most two launches (row + col)."""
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
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}



def triton_vector_prodsum(
    x: torch.Tensor,
    y: torch.Tensor | None = None,
    dim: int = -1,
    keepdim: bool = False,
) -> torch.Tensor:
    """sum(x*y, dim) / sum(x*x) with fused Triton reduction; torch fallback for CPU / non-contig / tuple dim / empty / 0-dim."""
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
    """List prodsum: grouped persistent launches per (dtype, device) bucket, row/col classes; torch fallback per tensor."""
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