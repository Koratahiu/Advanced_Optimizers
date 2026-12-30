"""Fused torch.sum(dim, keepdim) + square=True (fused x*x, bitwise vs materialized product). Row/col kernels; grouped persistent launches per (dtype, device) bucket. Fallback: torch for CPU / non-contig / tuple dim / empty / 0-dim."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import (
    _acc_dtype, _autotune_do_bench, _col_configs, _dim_out_shape,
    _get_meta_table, _grouped_configs, _prune_col, _prune_row, _row_configs,
    num_sms,
)
from .fh_norm import _TL_DTYPE, _get_x_table, _resolve_dim, _triton_ok

__all__ = ["triton_vector_sum", "triton_foreach_sum"]



@triton.autotune(
    _row_configs(), key=["dim_size", "ACC", "SQUARE"],
    prune_configs_by={"early_config_prune": _prune_row}, do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _sum_row_kernel(
    x_ptr, out_ptr,
    dim_size, stride_row,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
    SQUARE: tl.constexpr,
):
    """Reduce the contiguous axis (inner == 1). One program per row -> scalar sum."""
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * stride_row
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, dim_size, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < dim_size
        x = tl.load(base + offs, mask=m, other=0.0)
        if SQUARE:
            # fused t*t: square in ACC (fp32 opmath for bf16/fp16), round to
            # storage dtype before accumulating (see _launch)
            x = (x.to(ACC) * x.to(ACC)).to(x_ptr.dtype.element_ty)
        acc += x.to(ACC)
    r = tl.sum(acc, axis=0)
    tl.store(out_ptr + row.to(tl.int64), r.to(out_ptr.dtype.element_ty))


@triton.autotune(
    _col_configs(), key=["dim_size", "inner_size", "ACC", "SQUARE"],
    prune_configs_by={"early_config_prune": _prune_col}, do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _sum_col_kernel(
    x_ptr, out_ptr,
    dim_size, inner_size, outer,
    stride_outer, stride_dim,
    BLOCK_I: tl.constexpr,
    ACC: tl.constexpr,
    SQUARE: tl.constexpr,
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
        if SQUARE:
            x = (x.to(ACC) * x.to(ACC)).to(x_ptr.dtype.element_ty)
        acc += x.to(ACC)
    tl.store(out_ptr + o.to(tl.int64) * inner_size + offs_i,
             acc.to(out_ptr.dtype.element_ty), mask=mask_i)


@triton.autotune(
    _grouped_configs(), key=["G", "ACC", "SQUARE"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _sum_row_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
    SQUARE: tl.constexpr,
):
    """Grouped persistent row sum; int32 meta: rows, dim_size."""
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
                if SQUARE:
                    x = (x.to(ACC) * x.to(ACC)).to(DTYPE)
                acc += x.to(ACC)
            r = tl.sum(acc, axis=0)
            tl.store(out_ptr + row, r.to(out_ptr.dtype.element_ty))

            tile_idx += NUM_SM
        last_end += num_tiles


@triton.autotune(
    _grouped_configs(), key=["G", "ACC", "SQUARE"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _sum_col_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_I: tl.constexpr,
    ACC: tl.constexpr,
    SQUARE: tl.constexpr,
):
    """Grouped persistent col sum; int32 meta: rows, dim_size, inner_size."""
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
                if SQUARE:
                    x = (x.to(ACC) * x.to(ACC)).to(DTYPE)
                acc += x.to(ACC)
            tl.store(out_ptr + o * inner_size + offs_i,
                     acc.to(out_ptr.dtype.element_ty), mask=mask_i)

            tile_idx += NUM_SM
        last_end += num_tiles



def _launch(x: torch.Tensor, d: int, dim_size: int, inner_size: int,
            out_shape, square: bool = False) -> torch.Tensor:
    """Single-tensor launch. Output is written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    outer = out.numel() // inner_size if inner_size else 0
    acc = _acc_dtype(x.dtype)

    if inner_size == 1:
        _sum_row_kernel[(outer,)](
            x, out, dim_size, dim_size, ACC=acc, SQUARE=square,
        )
    else:
        _sum_col_kernel[
            lambda META: (META["outer"] * triton.cdiv(META["inner_size"], META["BLOCK_I"]),)
        ](
            x, out, dim_size, inner_size, outer,
            dim_size * inner_size, inner_size, ACC=acc, SQUARE=square,
        )
    return out


def _grouped_sum(
    tensors: list[torch.Tensor],
    members: list[int],
    dim: int,
    keepdim: bool,
    square: bool = False,
) -> dict[int, torch.Tensor]:
    """Grouped persistent sum over differing shapes; at most two launches (row + col)."""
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

    if row_members:
        idx = [r[0] for r in row_members]
        meta = _get_meta_table([[r[4], r[2]] for r in row_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        BLOCK = min(1024, triton.next_power_of_2(max(r[2] for r in row_members)))
        _sum_row_grouped_kernel[(num_sms(device),)](
            x_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype,
            BLOCK=BLOCK, ACC=acc, SQUARE=square,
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
            BLOCK_I=BLOCK_I, ACC=acc, SQUARE=square,
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}



def triton_vector_sum(
    x: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
    square: bool = False,
) -> torch.Tensor:
    """torch.sum(dim, keepdim) with fused Triton reduction; torch fallback for CPU / non-contig / tuple dim / empty / 0-dim. square=True sums x*x without materializing the product."""
    if isinstance(dim, (tuple, list)) or not _triton_ok(x) or x.dim() == 0:
        return torch.sum(x * x if square else x, dim=dim, keepdim=keepdim)

    d, dim_size, inner_size = _resolve_dim(x, dim)
    if dim_size == 0 or inner_size == 0:
        return torch.sum(x * x if square else x, dim=dim, keepdim=keepdim)

    out_shape = _dim_out_shape(x, d)
    out = _launch(x, d, dim_size, inner_size, out_shape, square=square)
    return out if keepdim else out.squeeze(d)


def triton_foreach_sum(
    tensors: list[torch.Tensor],
    dim: int = -1,
    keepdim: bool = False,
    square: bool = False,
) -> list[torch.Tensor]:
    """List torch.sum: grouped persistent launches per (dtype, device) bucket, row/col classes; torch fallback per tensor. square=True sums x*x without materializing the product."""
    if not tensors:
        return []
    if len(tensors) == 1:
        # single tensor: original fn (routes to torch.sum itself)
        return [triton_vector_sum(tensors[0], dim=dim, keepdim=keepdim, square=square)]

    if isinstance(dim, (tuple, list)):
        return [torch.sum(t * t if square else t, dim=dim, keepdim=keepdim) for t in tensors]

    results: list[torch.Tensor] = [None] * len(tensors)

    buckets: dict = {}
    for i, t in enumerate(tensors):
        if not _triton_ok(t) or t.dim() == 0:
            results[i] = torch.sum(t * t if square else t, dim=dim, keepdim=keepdim)
            continue
        # raises IndexError like torch.sum for out-of-range dims
        _, dim_size, inner_size = _resolve_dim(t, dim)
        if dim_size == 0 or inner_size == 0:
            results[i] = torch.sum(t * t if square else t, dim=dim, keepdim=keepdim)
            continue
        buckets.setdefault((t.dtype, t.device), []).append(i)

    for members in buckets.values():
        if len(members) == 1:
            i = members[0]
            results[i] = triton_vector_sum(tensors[i], dim=dim, keepdim=keepdim, square=square)
            continue
        for i, r in _grouped_sum(tensors, members, dim, keepdim, square=square).items():
            results[i] = r
    return results