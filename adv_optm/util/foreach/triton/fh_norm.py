"""Fused dim-aware vector_norm (ord 2/'fro'/inf). Row (inner==1) vs col (inner>1) kernels; split-row two-stage reduction when few long rows under-subscribe SMs. Fallback: torch for CPU / non-contig / tuple dim / other ord."""

from __future__ import annotations

from collections import OrderedDict

import torch
import triton
import triton.language as tl

from .fh_grouped import (
    _col_configs, _dot_configs, _grouped_configs, _prune_col, _prune_row,
    _row_configs, _autotune_do_bench, _get_meta_table, num_sms,
)

__all__ = ["triton_vector_norm", "triton_foreach_norm"]

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}



@triton.autotune(
    _row_configs(), key=["dim_size", "IS_INF"], prune_configs_by={"early_config_prune": _prune_row},
    do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _vec_norm_row_kernel(
    x_ptr, out_ptr,
    dim_size, stride_row,
    BLOCK: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Reduce the contiguous axis (inner == 1). One program per row -> scalar norm."""
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * stride_row
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, dim_size, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < dim_size
        x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        if IS_INF:
            acc = tl.maximum(acc, tl.abs(x))
        else:
            acc += x * x
    if IS_INF:
        r = tl.max(acc, axis=0)
    else:
        r = tl.sqrt(tl.sum(acc, axis=0))
    tl.store(out_ptr + row.to(tl.int64), r.to(out_ptr.dtype.element_ty))


@triton.autotune(
    _col_configs(), key=["dim_size", "inner_size", "IS_INF"],
    prune_configs_by={"early_config_prune": _prune_col}, do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _vec_norm_col_kernel(
    x_ptr, out_ptr,
    dim_size, inner_size, outer,
    stride_outer, stride_dim,
    BLOCK_I: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Reduce a strided axis (inner > 1). One program per (outer-row, inner-block)."""
    pid = tl.program_id(0)
    num_ib = tl.cdiv(inner_size, BLOCK_I)
    o = pid // num_ib
    ib = pid - o * num_ib
    offs_i = ib * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < inner_size
    base = x_ptr + o.to(tl.int64) * stride_outer + offs_i
    acc = tl.zeros((BLOCK_I,), dtype=tl.float32)
    for d in range(0, dim_size):
        x = tl.load(base + d * stride_dim, mask=mask_i, other=0.0).to(tl.float32)
        if IS_INF:
            acc = tl.maximum(acc, tl.abs(x))
        else:
            acc += x * x
    r = acc if IS_INF else tl.sqrt(acc)
    tl.store(out_ptr + o.to(tl.int64) * inner_size + offs_i,
             r.to(out_ptr.dtype.element_ty), mask=mask_i)


@triton.autotune(
    _grouped_configs(), key=["G", "IS_INF"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _vec_norm_row_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Grouped persistent row norm; int32 meta: rows, dim_size."""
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
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            for off in range(0, dim_size, BLOCK):
                offs = off + tl.arange(0, BLOCK)
                m = offs < dim_size
                x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
                if IS_INF:
                    acc = tl.maximum(acc, tl.abs(x))
                else:
                    acc += x * x
            if IS_INF:
                r = tl.max(acc, axis=0)
            else:
                r = tl.sqrt(tl.sum(acc, axis=0))
            tl.store(out_ptr + row, r.to(out_ptr.dtype.element_ty))

            tile_idx += NUM_SM
        last_end += num_tiles


@triton.autotune(
    _row_configs(), key=["dim_size", "split", "IS_INF"],
    prune_configs_by={"early_config_prune": _prune_row}, do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _vec_norm_row_split_kernel(
    x_ptr, ws_ptr,
    dim_size, split, chunk_len,
    BLOCK: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Split-row stage 1 (single tensor): one program per (row, chunk). Reduces
    ``chunk_len`` contiguous elements of one row and stores the fp32 partial
    sum-of-squares (L2) or partial max (IS_INF) to ``ws_ptr[row*split + chunk]``.
    ``chunk_len = cdiv(dim_size, split)``; the last chunk of a row may be shorter."""
    pid = tl.program_id(0)
    row_t = pid // split
    cid = pid - row_t * split
    start = cid * chunk_len
    base = x_ptr + row_t.to(tl.int64) * dim_size + start.to(tl.int64)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for off in range(0, chunk_len, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        # both bounds: chunk-local length AND global tensor end (last chunk short)
        m = (offs < chunk_len) & (start + offs < dim_size)
        x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
        if IS_INF:
            acc = tl.maximum(acc, tl.abs(x))
        else:
            acc += x * x
    if IS_INF:
        r = tl.max(acc, axis=0)
    else:
        r = tl.sum(acc, axis=0)
    tl.store(ws_ptr + pid, r)


@triton.autotune(
    [triton.Config({"BLOCK_S": b}, num_warps=w, num_stages=s)
     for b in (32, 64, 128, 256, 512, 1024) for w in (1, 2, 4) for s in (1, 2)],
    key=["split", "IS_INF"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _vec_norm_row_split_finish_kernel(
    ws_ptr, out_ptr,
    split,
    BLOCK_S: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Split-row stage 2 (single tensor): one program per row; combines the
    ``split`` fp32 partials of stage 1 into the final norm."""
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_S)
    p = tl.load(ws_ptr + row * split + offs, mask=offs < split, other=0.0)
    if IS_INF:
        r = tl.max(p, axis=0)
    else:
        r = tl.sqrt(tl.sum(p, axis=0))
    tl.store(out_ptr + row, r.to(out_ptr.dtype.element_ty))


@triton.autotune(
    _grouped_configs(), key=["G", "IS_INF"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _vec_norm_row_split_grouped_kernel(
    x_table, ws_ptr, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Grouped persistent split-row stage 1 over tensors of *different* shapes.
    Per-group meta row (int32, 3 values): rows, dim_size, split (uniform across
    the bucket). Tiles per group: rows*split; tile t of group g handles row
    t//split, chunk t%split of chunk_len = cdiv(dim_size, split)."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 3
        rows = tl.load(mb + 0)
        dim_size = tl.load(mb + 1)
        split = tl.load(mb + 2)
        chunk_len = (dim_size + split - 1) // split

        num_tiles = rows * split

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            x_ptr = tl.load(x_table + g).to(tl.pointer_type(DTYPE))
            t = tile_idx - last_end
            row_t = t // split
            cid = t - row_t * split
            start = cid * chunk_len
            base = x_ptr + row_t.to(tl.int64) * dim_size + cid.to(tl.int64) * chunk_len
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            for off in range(0, chunk_len, BLOCK):
                offs = off + tl.arange(0, BLOCK)
                m = (offs < chunk_len) & (start + offs < dim_size)
                # NOTE: offs already includes `off` — load base + offs, NOT base + off + offs.
                x = tl.load(base + offs, mask=m, other=0.0).to(tl.float32)
                if IS_INF:
                    acc = tl.maximum(acc, tl.abs(x))
                else:
                    acc += x * x
            if IS_INF:
                r = tl.max(acc, axis=0)
            else:
                r = tl.sum(acc, axis=0)
            tl.store(ws_ptr + tile_idx, r)

            tile_idx += NUM_SM
        last_end += num_tiles


@triton.autotune(
    _grouped_configs(), key=["G", "IS_INF"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _vec_norm_row_split_finish_grouped_kernel(
    ws_ptr, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Grouped persistent split-row stage 2: one tile per row; combines the
    group's ``split`` fp32 partials (workspace slots [ws_base, ws_base+rows*split))
    into the final norm."""
    tile_idx = tl.program_id(0)
    last_end = 0
    ws_base = 0
    for g in range(G):
        mb = meta + g * 3
        rows = tl.load(mb + 0)
        split = tl.load(mb + 2)

        num_tiles = rows

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            out_ptr = tl.load(out_table + g).to(tl.pointer_type(DTYPE))
            row = (tile_idx - last_end).to(tl.int64)
            offs = tl.arange(0, BLOCK_S)
            p = tl.load(ws_ptr + (ws_base + row * split) + offs, mask=offs < split, other=0.0)
            if IS_INF:
                r = tl.max(p, axis=0)
            else:
                r = tl.sqrt(tl.sum(p, axis=0))
            tl.store(out_ptr + row, r.to(out_ptr.dtype.element_ty))

            tile_idx += NUM_SM
        ws_base += rows * split
        last_end += rows


@triton.autotune(
    _grouped_configs(), key=["G", "IS_INF"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _vec_norm_col_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_I: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Grouped persistent col norm; int32 meta: rows, dim_size, inner_size."""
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
            acc = tl.zeros((BLOCK_I,), dtype=tl.float32)
            for d in range(0, dim_size):
                x = tl.load(base + d * inner_size, mask=mask_i, other=0.0).to(tl.float32)
                if IS_INF:
                    acc = tl.maximum(acc, tl.abs(x))
                else:
                    acc += x * x
            r = acc if IS_INF else tl.sqrt(acc)
            tl.store(out_ptr + o * inner_size + offs_i,
                     r.to(out_ptr.dtype.element_ty), mask=mask_i)

            tile_idx += NUM_SM
        last_end += num_tiles



def _normalize_ord(ord_):
    """Return (is_supported, is_inf)."""
    if ord_ == 2 or ord_ in ("fro", "fro2"):
        return True, False
    if ord_ == float("inf") or ord_ == "inf":
        return True, True
    return False, False


def _triton_ok(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.is_contiguous()
        and not x.is_complex()
        and x.dtype in _TL_DTYPE
    )


# Device pointer-table cache. Keyed by (device, dtype, exact data_ptrs), so a cached
# table is only reused when the current tensors live at exactly those addresses --
# the table stores raw pointers, never references, so reuse is always correct.
# In optimizer loops the tensor list is stable across steps, so this removes the
# per-call H2D copy of the pointer table.
_PTR_TABLE_CACHE: OrderedDict = OrderedDict()
_PTR_TABLE_CACHE_MAX = 64


def _get_x_table(ptrs: list[int], device, dtype) -> torch.Tensor:
    key = (device, dtype, tuple(ptrs))
    tab = _PTR_TABLE_CACHE.get(key)
    if tab is None:
        tab = torch.tensor(ptrs, device=device, dtype=torch.int64)
        _PTR_TABLE_CACHE[key] = tab
        if len(_PTR_TABLE_CACHE) > _PTR_TABLE_CACHE_MAX:
            _PTR_TABLE_CACHE.popitem(last=False)
    else:
        _PTR_TABLE_CACHE.move_to_end(key)
    return tab


def _resolve_dim(x: torch.Tensor, dim: int) -> tuple[int, int, int]:
    """Normalize dim and return (d, dim_size, inner_size)."""
    ndim = x.dim()
    d = dim + ndim if dim < 0 else dim
    if not (0 <= d < ndim):
        raise IndexError(f"Dimension {dim} out of range for tensor with {ndim} dims")
    dim_size = x.shape[d]
    inner_size = 1
    for s in x.shape[d + 1:]:
        inner_size *= s
    return d, dim_size, inner_size


# Split-row tuning: row kernels give one tile per row, so a reduction with few
# but very long rows (e.g. full-norm-of-flattened-tensor: 1 row per tensor) would
# only occupy `total_rows` SMs. Split such rows into chunks so the tile count
# approaches SPLIT_TARGET_MULT * NUM_SM. Chunks stay >= _SPLIT_MIN_CHUNK elements
# and rows shorter than _SPLIT_MIN_DIM keep the single-stage kernels (bitwise-
# identical to pre-split behavior for the common short-row workloads).
_SPLIT_MIN_DIM = 8192
_SPLIT_MIN_CHUNK = 1024
_SPLIT_MAX = 1024
_SPLIT_TARGET_MULT = 4


def _split_factor(device, total_rows: int, dim_sizes: list[int]) -> int:
    """Chunks-per-row for the split-row reduction; 1 means 'do not split'."""
    max_dim = max(dim_sizes)
    if total_rows >= _SPLIT_TARGET_MULT * num_sms(device) or max_dim < _SPLIT_MIN_DIM:
        return 1
    target = _SPLIT_TARGET_MULT * num_sms(device)
    split = -(-target // total_rows)  # ceil
    split = min(split, _SPLIT_MAX, min(-(-d // _SPLIT_MIN_CHUNK) for d in dim_sizes))
    return max(1, split)


def _launch(x: torch.Tensor, d: int, dim_size: int, inner_size: int,
            is_inf: bool, out_shape) -> torch.Tensor:
    """Single-tensor launch. Output is written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    outer = out.numel() // inner_size if inner_size else 0

    if inner_size == 1:
        split = _split_factor(x.device, outer, [dim_size])
        if split > 1:
            chunk_len = triton.cdiv(dim_size, split)
            ws = torch.empty(outer * split, device=x.device, dtype=torch.float32)
            _vec_norm_row_split_kernel[(outer * split,)](
                x, ws, dim_size, split, chunk_len, IS_INF=is_inf,
            )
            _vec_norm_row_split_finish_kernel[(outer,)](
                ws, out, split, IS_INF=is_inf,
            )
        else:
            _vec_norm_row_kernel[(outer,)](
                x, out, dim_size, dim_size, IS_INF=is_inf,
            )
    else:
        # grid depends on the autotuned BLOCK_I; pass outer as a runtime arg
        _vec_norm_col_kernel[
            lambda META: (META["outer"] * triton.cdiv(META["inner_size"], META["BLOCK_I"]),)
        ](
            x, out, dim_size, inner_size, outer,
            dim_size * inner_size, inner_size, IS_INF=is_inf,
        )
    return out


def _grouped_norm(
    tensors: list[torch.Tensor],
    members: list[int],
    dim: int,
    is_inf: bool,
    keepdim: bool,
) -> dict[int, torch.Tensor]:
    """Grouped persistent norm over tensors that may have *different* shapes
    (same dtype/device, contiguous, non-empty reduction). Two launches at most
    (row class + col class). Returns {member index: result} with keepdim applied."""
    device = tensors[members[0]].device
    dtype = tensors[members[0]].dtype
    tl_dtype = _TL_DTYPE[dtype]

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
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        total_rows = sum(r[4] for r in row_members)
        split = _split_factor(device, total_rows, [r[2] for r in row_members])
        if split > 1:
            # two-stage split-row reduction: stage 1 partials -> fp32 workspace,
            # stage 2 combines per row (gating in _split_factor)
            meta = _get_meta_table([[r[4], r[2], split] for r in row_members], device)
            ws = torch.empty(sum(r[4] * split for r in row_members),
                             device=device, dtype=torch.float32)
            max_chunk = max(triton.cdiv(r[2], split) for r in row_members)
            BLOCK = min(1024, triton.next_power_of_2(max_chunk))
            _vec_norm_row_split_grouped_kernel[(num_sms(device),)](
                x_table, ws, meta, len(idx),
                NUM_SM=num_sms(device), DTYPE=tl_dtype,
                BLOCK=BLOCK, IS_INF=is_inf,
            )
            out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
            _vec_norm_row_split_finish_grouped_kernel[(num_sms(device),)](
                ws, out_table, meta, len(idx),
                NUM_SM=num_sms(device), DTYPE=tl_dtype,
                BLOCK_S=triton.next_power_of_2(split), IS_INF=is_inf,
            )
        else:
            meta = _get_meta_table([[r[4], r[2]] for r in row_members], device)
            out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
            BLOCK = min(1024, triton.next_power_of_2(max(r[2] for r in row_members)))
            _vec_norm_row_grouped_kernel[(num_sms(device),)](
                x_table, out_table, meta, len(idx),
                NUM_SM=num_sms(device), DTYPE=tl_dtype,
                BLOCK=BLOCK, IS_INF=is_inf,
            )

    if col_members:
        idx = [r[0] for r in col_members]
        meta = _get_meta_table([[r[4], r[2], r[3]] for r in col_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        BLOCK_I = min(1024, triton.next_power_of_2(max(r[3] for r in col_members)))
        _vec_norm_col_grouped_kernel[(num_sms(device),)](
            x_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype,
            BLOCK_I=BLOCK_I, IS_INF=is_inf,
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}



def triton_vector_norm(
    x: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
    ord=2,
) -> torch.Tensor:
    """torch.linalg.vector_norm with fused Triton reduction; torch fallback for CPU / non-contig / tuple dim / other ord."""
    ok_ord, is_inf = _normalize_ord(ord)
    if not ok_ord or isinstance(dim, tuple) or not _triton_ok(x):
        return torch.linalg.vector_norm(x, ord=ord, dim=dim, keepdim=keepdim)

    d, dim_size, inner_size = _resolve_dim(x, dim)
    if dim_size == 0 or inner_size == 0:
        return torch.linalg.vector_norm(x, ord=ord, dim=dim, keepdim=keepdim)

    out_shape = list(x.shape)
    out_shape[d] = 1
    out = _launch(x, d, dim_size, inner_size, is_inf, out_shape)
    return out if keepdim else out.squeeze(d)


def triton_foreach_norm(
    tensors: list[torch.Tensor],
    dim: int = -1,
    keepdim: bool = False,
    ord=2,
) -> list[torch.Tensor]:
    """List vector_norm: grouped persistent launches per (dtype, device) bucket, row/col classes; torch fallback per tensor."""
    if not tensors:
        return []
    if len(tensors) == 1:
        # single tensor: original fn (routes to torch.linalg.vector_norm itself)
        return [triton_vector_norm(tensors[0], dim=dim, keepdim=keepdim, ord=ord)]

    ok_ord, is_inf = _normalize_ord(ord)
    if not ok_ord or isinstance(dim, tuple):
        return [torch.linalg.vector_norm(t, ord=ord, dim=dim, keepdim=keepdim) for t in tensors]

    results: list[torch.Tensor] = [None] * len(tensors)

    buckets: dict = {}
    for i, t in enumerate(tensors):
        if not _triton_ok(t):
            results[i] = torch.linalg.vector_norm(t, ord=ord, dim=dim, keepdim=keepdim)
            continue
        # raises IndexError like torch.linalg.vector_norm for out-of-range dims
        _, dim_size, inner_size = _resolve_dim(t, dim)
        if dim_size == 0 or inner_size == 0:
            results[i] = torch.linalg.vector_norm(t, ord=ord, dim=dim, keepdim=keepdim)
            continue
        buckets.setdefault((t.dtype, t.device), []).append(i)

    for members in buckets.values():
        if len(members) == 1:
            i = members[0]
            results[i] = triton_vector_norm(tensors[i], dim=dim, keepdim=keepdim, ord=ord)
            continue
        for i, r in _grouped_norm(tensors, members, dim, is_inf, keepdim).items():
            results[i] = r
    return results