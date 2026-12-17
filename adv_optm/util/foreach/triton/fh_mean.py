"""Fused Triton kernels for mean reductions -- a torch.mean fallback for foreach paths.

Drop-in replacement for the ``torch.mean`` / ``torch._foreach_mean`` patterns used in the
foreach optimizer paths (``torch._foreach_mean`` does not exist in torch). Mirrors ``fh_sum`` but divides by the reduction size inside the kernel, so
the whole mean is a single fused pass over memory.

Supported:
  * ``dim=None`` (global mean, like ``torch._foreach_mean``) and single int ``dim``
    (negative allowed), any tensor rank >= 1
  * fp16 / bf16 / fp32 / fp64 inputs
      - fp16/bf16/fp32 accumulate in fp32 (matches torch's CUDA mean behavior)
      - fp64 inputs (or ``dtype=torch.float64`` output) accumulate in fp64
  * ``keepdim=True`` / ``keepdim=False`` (with ``dim=None`` the scalar mean is reshaped
    to all-ones shape, mirroring ``torch.mean``)
  * ``dtype=`` output-cast argument (like ``torch.mean``)
  * foreach fusion: tensors in a list that share shape/dtype/strides are reduced with a
    single kernel launch via a device-side pointer table. Global means of *different*
    sized tensors fuse into one launch too (device-side numel table + chunked two-pass
    reduction). Int-dim means of *differently shaped* tensors also fuse into one
    grouped persistent launch per (dtype, device) (device-side size tables + pointer
    tables; see ``fh_grouped`` and the Triton grouped-GEMM tutorial).

Fallbacks (no error, torch is used instead):
  * CPU tensors, non-contiguous tensors, complex / int / bool dtypes
  * tuple/list ``dim`` (multi-axis reductions)
  * empty reductions (``dim_size == 0`` or ``inner_size == 0``, ``numel == 0`` -> NaN)
  * 0-dim tensors
  * unsupported ``dtype`` values

Layout note:
  A reduction over ``dim`` of a contiguous tensor is a view as (outer, dim, inner) with
  ``outer = numel(shape[:dim])`` and ``inner = numel(shape[dim+1:])``.
    * ``inner == 1``  -> contiguous row reduction  (``_mean_row_kernel``, e.g. last-dim means)
    * ``inner > 1``   -> strided column reduction  (``_mean_col_kernel``, e.g. dim=0 means)
    * ``dim=None``    -> chunked two-pass full reduction (``_mean_full_*_kernels``)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _get_meta_table, num_sms
from .fh_norm import _TL_DTYPE, _get_x_table, _resolve_dim, _triton_ok

__all__ = ["triton_vector_mean", "triton_foreach_mean"]

# chunk length (elements per program) for the two-pass global-mean kernels
_FULL_CHUNK = 16384


def _acc_dtype(in_dtype: torch.dtype, out_dtype: torch.dtype):
    """Accumulation dtype: fp64 for fp64 inputs or fp64 output, fp32 otherwise
    (matches torch CUDA mean)."""
    if in_dtype == torch.float64 or out_dtype == torch.float64:
        return tl.float64
    return tl.float32


def _torch_acc_dtype(in_dtype: torch.dtype, out_dtype: torch.dtype) -> torch.dtype:
    """Torch-dtype counterpart of _acc_dtype (for allocating partial buffers)."""
    return torch.float64 if _acc_dtype(in_dtype, out_dtype) == tl.float64 else torch.float32


# kernels

@triton.jit
def _mean_row_kernel(
    x_ptr, out_ptr,
    dim_size, stride_row,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Reduce the contiguous axis (inner == 1). One program per row -> scalar mean."""
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * stride_row
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, dim_size, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < dim_size
        x = tl.load(base + offs, mask=m, other=0.0)
        acc += x.to(ACC)
    r = tl.sum(acc, axis=0) / dim_size
    tl.store(out_ptr + row.to(tl.int64), r.to(out_ptr.dtype.element_ty))


@triton.jit
def _mean_col_kernel(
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
    r = acc / dim_size
    tl.store(out_ptr + o.to(tl.int64) * inner_size + offs_i,
             r.to(out_ptr.dtype.element_ty), mask=mask_i)


@triton.jit
def _mean_row_fused_kernel(
    x_table, out_ptr,
    rows, dim_size, flat_numel,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Row reduction fused over a list of same-shape tensors (pointer table, one launch).
    Outputs are slices of one flat buffer at offset t * flat_numel."""
    pid = tl.program_id(0)
    t = pid // rows
    row = pid - t * rows
    x_ptr = tl.load(x_table + t).to(tl.pointer_type(DTYPE))
    base = x_ptr + row.to(tl.int64) * dim_size
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, dim_size, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < dim_size
        x = tl.load(base + offs, mask=m, other=0.0)
        acc += x.to(ACC)
    r = tl.sum(acc, axis=0) / dim_size
    tl.store(out_ptr + t.to(tl.int64) * flat_numel + row.to(tl.int64),
             r.to(out_ptr.dtype.element_ty))


@triton.jit
def _mean_col_fused_kernel(
    x_table, out_ptr,
    rows, dim_size, inner_size, flat_numel,
    DTYPE: tl.constexpr,
    BLOCK_I: tl.constexpr,
    ACC: tl.constexpr,
):
    """Column reduction fused over a list of same-shape tensors (pointer table, one launch).
    Outputs are slices of one flat buffer at offset t * flat_numel."""
    pid = tl.program_id(0)
    num_ib = tl.cdiv(inner_size, BLOCK_I)
    tiles_per_t = rows * num_ib
    t = pid // tiles_per_t
    tile = pid - t * tiles_per_t
    o = tile // num_ib
    ib = tile - o * num_ib

    x_ptr = tl.load(x_table + t).to(tl.pointer_type(DTYPE))
    out_base = out_ptr + t.to(tl.int64) * flat_numel

    offs_i = ib * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < inner_size
    base = x_ptr + o.to(tl.int64) * (dim_size * inner_size) + offs_i
    acc = tl.zeros((BLOCK_I,), dtype=ACC)
    for d in range(0, dim_size):
        x = tl.load(base + d * inner_size, mask=mask_i, other=0.0)
        acc += x.to(ACC)
    r = acc / dim_size
    tl.store(out_base + o.to(tl.int64) * inner_size + offs_i,
             r.to(out_base.dtype.element_ty), mask=mask_i)


@triton.jit
def _mean_full_fused_kernel(
    x_table, numel_table, part_ptr,
    split_max, chunk,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Pass 1 of the global mean, fused over a list of tensors of *different* sizes
    (pointer table + device-side numel table, one launch). Program (t, s) sums chunk s of
    tensor t into partials[t * split_max + s]; chunks past the tensor's numel stay zero.
    Partials are written in ACC dtype."""
    pid = tl.program_id(0)
    t = pid // split_max
    s = pid - t * split_max
    numel_t = tl.load(numel_table + t)

    x_ptr = tl.load(x_table + t).to(tl.pointer_type(DTYPE))
    start = s.to(tl.int64) * chunk
    end = tl.minimum(start + chunk, numel_t)

    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(start, end, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < end
        x = tl.load(x_ptr + offs.to(tl.int64), mask=m, other=0.0)
        acc += x.to(ACC)
    tl.store(part_ptr + pid.to(tl.int64), tl.sum(acc, axis=0))


@triton.jit
def _mean_full_final_fused_kernel(
    part_ptr, out_ptr, numel_table,
    split_max,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Pass 2 of the global mean: one program per tensor sums its split_max partials and
    divides by the tensor's numel. Output buffer holds one scalar per tensor."""
    t = tl.program_id(0)
    numel_t = tl.load(numel_table + t)
    base = part_ptr + t.to(tl.int64) * split_max
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, split_max, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < split_max
        acc += tl.load(base + offs, mask=m, other=0.0).to(ACC)
    r = tl.sum(acc, axis=0) / numel_t.to(ACC)
    tl.store(out_ptr + t.to(tl.int64), r.to(out_ptr.dtype.element_ty))


@triton.jit
def _mean_row_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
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
            # OUT_DTYPE may differ from DTYPE (torch.mean dtype= cast): the raw
            # pointer must be cast with the *output* dtype or the stored bits are wrong.
            out_ptr = tl.load(out_table + g).to(tl.pointer_type(OUT_DTYPE))

            row = (tile_idx - last_end).to(tl.int64)
            base = x_ptr + row * dim_size
            acc = tl.zeros((BLOCK,), dtype=ACC)
            for off in range(0, dim_size, BLOCK):
                offs = off + tl.arange(0, BLOCK)
                m = offs < dim_size
                x = tl.load(base + offs, mask=m, other=0.0)
                acc += x.to(ACC)
            r = tl.sum(acc, axis=0) / dim_size.to(ACC)
            tl.store(out_ptr + row, r.to(out_ptr.dtype.element_ty))

            tile_idx += NUM_SM
        last_end += num_tiles


@triton.jit
def _mean_col_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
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
            out_ptr = tl.load(out_table + g).to(tl.pointer_type(OUT_DTYPE))  # see row kernel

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
            r = acc / dim_size.to(ACC)
            tl.store(out_ptr + o * inner_size + offs_i,
                     r.to(out_ptr.dtype.element_ty), mask=mask_i)

            tile_idx += NUM_SM
        last_end += num_tiles


# helpers

def _launch(x: torch.Tensor, d: int, dim_size: int, inner_size: int,
            out_shape, out_dtype) -> torch.Tensor:
    """Single-tensor int-dim launch. Output is written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=out_dtype)
    outer = out.numel() // inner_size if inner_size else 0
    acc = _acc_dtype(x.dtype, out_dtype)

    if inner_size == 1:
        BLOCK = min(1024, triton.next_power_of_2(dim_size))
        num_warps = 8 if BLOCK >= 1024 else 4
        _mean_row_kernel[(outer,)](
            x, out, dim_size, dim_size,
            BLOCK=BLOCK, ACC=acc, num_warps=num_warps,
        )
    else:
        BLOCK_I = min(1024, triton.next_power_of_2(inner_size))
        num_warps = 8 if BLOCK_I >= 1024 else 4
        _mean_col_kernel[(outer * triton.cdiv(inner_size, BLOCK_I),)](
            x, out, dim_size, inner_size,
            dim_size * inner_size, inner_size,
            BLOCK_I=BLOCK_I, ACC=acc, num_warps=num_warps,
        )
    return out


def _out_shape(x: torch.Tensor, d: int):
    out_shape = list(x.shape)
    out_shape[d] = 1
    return tuple(out_shape)


# Device numel-table cache for the global-mean path (same idea as _PTR_TABLE_CACHE in
# fh_norm: keyed by exact contents, so a cached table is only reused for the identical
# tensor-size list -- always correct).
_NUMEL_TABLE_CACHE: dict = {}
_NUMEL_TABLE_CACHE_MAX = 64


def _get_numel_table(numels: list[int], device) -> torch.Tensor:
    key = (device, tuple(numels))
    tab = _NUMEL_TABLE_CACHE.get(key)
    if tab is None:
        tab = torch.tensor(numels, device=device, dtype=torch.int64)
        _NUMEL_TABLE_CACHE[key] = tab
        if len(_NUMEL_TABLE_CACHE) > _NUMEL_TABLE_CACHE_MAX:
            _NUMEL_TABLE_CACHE.pop(next(iter(_NUMEL_TABLE_CACHE)))
    return tab


def _launch_full(tensors: list[torch.Tensor], out_dtype) -> list[torch.Tensor]:
    """Global mean (dim=None) for a list of tensors, fused into two launches regardless
    of differing sizes. Returns one 0-dim tensor per input tensor."""
    n = len(tensors)
    device = tensors[0].device
    numels = [t.numel() for t in tensors]
    acc = _acc_dtype(tensors[0].dtype, out_dtype)
    part_torch_dtype = _torch_acc_dtype(tensors[0].dtype, out_dtype)

    split_max = triton.cdiv(max(numels), _FULL_CHUNK)
    part_buf = torch.empty(n * split_max, device=device, dtype=part_torch_dtype)
    out_buf = torch.empty(n, device=device, dtype=out_dtype)

    x_table = _get_x_table([t.data_ptr() for t in tensors], device, tensors[0].dtype)
    numel_table = _get_numel_table(numels, device)
    tl_dtype = _TL_DTYPE[tensors[0].dtype]

    _mean_full_fused_kernel[(n * split_max,)](
        x_table, numel_table, part_buf, split_max, _FULL_CHUNK,
        DTYPE=tl_dtype, BLOCK=1024, ACC=acc, num_warps=8,
    )
    _mean_full_final_fused_kernel[(n,)](
        part_buf, out_buf, numel_table, split_max,
        BLOCK=1024, ACC=acc, num_warps=4,
    )
    return [out_buf[i] for i in range(n)]


def _supported(x: torch.Tensor, dtype) -> bool:
    return _triton_ok(x) and (dtype is None or dtype in _TL_DTYPE)


def _grouped_mean(
    tensors: list[torch.Tensor],
    members: list[int],
    dim: int,
    out_dtype,
    keepdim: bool,
) -> dict[int, torch.Tensor]:
    """Grouped persistent mean over tensors that may have *different* shapes
    (same input dtype/device, contiguous, non-empty reduction). Two launches at most
    (row class + col class). Returns {member index: result} with keepdim applied."""
    device = tensors[members[0]].device
    dtype = tensors[members[0]].dtype
    tl_dtype = _TL_DTYPE[dtype]
    acc = _acc_dtype(dtype, out_dtype)

    resolved: list[tuple[int, int, int, int, int]] = []  # (i, d, dim_size, inner, outer)
    outs: dict[int, torch.Tensor] = {}
    for i in members:
        t = tensors[i]
        d, dim_size, inner_size = _resolve_dim(t, dim)
        outer = t.numel() // (dim_size * inner_size)
        out_shape = list(t.shape)
        out_shape[d] = 1
        outs[i] = torch.empty(tuple(out_shape), device=t.device, dtype=out_dtype)
        resolved.append((i, d, dim_size, inner_size, outer))

    row_members = [r for r in resolved if r[3] == 1]
    col_members = [r for r in resolved if r[3] > 1]

    if row_members:
        idx = [r[0] for r in row_members]
        meta = _get_meta_table([[r[4], r[2]] for r in row_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        BLOCK = min(1024, triton.next_power_of_2(max(r[2] for r in row_members)))
        _mean_row_grouped_kernel[(num_sms(device),)](
            x_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype, OUT_DTYPE=_TL_DTYPE[out_dtype],
            BLOCK=BLOCK, ACC=acc,
            num_warps=8 if BLOCK >= 1024 else 4,
        )

    if col_members:
        idx = [r[0] for r in col_members]
        meta = _get_meta_table([[r[4], r[2], r[3]] for r in col_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        BLOCK_I = min(1024, triton.next_power_of_2(max(r[3] for r in col_members)))
        _mean_col_grouped_kernel[(num_sms(device),)](
            x_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype, OUT_DTYPE=_TL_DTYPE[out_dtype],
            BLOCK_I=BLOCK_I, ACC=acc,
            num_warps=8 if BLOCK_I >= 1024 else 4,
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}


# public API

def triton_vector_mean(
    x: torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """
    ``torch.mean`` with a fused Triton reduction (dim-aware, foreach-friendly).

    ``dim=None`` computes the global mean (like ``torch._foreach_mean`` for one tensor);
    with ``keepdim=True`` the scalar is reshaped to all-ones shape (torch semantics).
    Falls back to ``torch.mean`` for CPU /
    non-contiguous / non-float inputs, tuple dims, 0-dim tensors, empty reductions, and
    unsupported ``dtype`` values.
    """
    if not _supported(x, dtype):
        return torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)
    if dim is None:
        if x.dim() == 0 or x.numel() == 0:
            return torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)
        out_dtype = dtype if dtype is not None else x.dtype
        out = _launch_full([x], out_dtype)[0]
        if keepdim:
            # torch semantics: keepdim with dim=None reshapes the scalar to all-ones shape
            out = out.view(*([1] * x.dim()))
        return out
        out_dtype = dtype if dtype is not None else x.dtype
        return _launch_full([x], out_dtype)[0]

    if isinstance(dim, (tuple, list)) or x.dim() == 0:
        return torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)

    d, dim_size, inner_size = _resolve_dim(x, dim)
    if dim_size == 0 or inner_size == 0:
        return torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)

    out_dtype = dtype if dtype is not None else x.dtype
    out = _launch(x, d, dim_size, inner_size, _out_shape(x, d), out_dtype)
    return out if keepdim else out.squeeze(d)


def triton_foreach_mean(
    tensors: list[torch.Tensor],
    dim: int | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> list[torch.Tensor]:
    """
    ``torch._foreach_mean``-style list API with optional ``dim`` / ``keepdim`` / ``dtype``.

    Tensors sharing shape/dtype/device/strides are grouped; each group with >1 member is
    reduced with a single fused kernel launch (device-side pointer table). For ``dim=None``
    tensors of differing sizes also fuse into one launch (device-side numel table +
    chunked two-pass reduction). When the valid int-dim tensors span multiple distinct
    shapes, they instead fuse into one grouped persistent launch per (dtype, device)
    (heterogeneous-shape support; see ``fh_grouped``). Groups of one, and tensors
    Triton cannot handle, fall back to ``torch.mean``.
    """
    if not tensors:
        return []

    if isinstance(dim, (tuple, list)) or any(not _supported(t, dtype) for t in tensors):
        return [torch.mean(t, dim=dim, keepdim=keepdim, dtype=dtype) for t in tensors]

    if dim is None:
        if any(t.dim() == 0 or t.numel() == 0 for t in tensors):
            return [torch.mean(t, dim=dim, keepdim=keepdim, dtype=dtype) for t in tensors]
        out_dtype = dtype if dtype is not None else tensors[0].dtype
        # group by (dtype, device): the full-mean kernels take per-tensor numels, so
        # differing shapes/sizes are fine within a group
        groups: dict[tuple, list[int]] = {}
        for i, t in enumerate(tensors):
            groups.setdefault((t.dtype, t.device), []).append(i)
        results: list[torch.Tensor] = [None] * len(tensors)
        for (_, _), members in groups.items():
            rs = _launch_full([tensors[i] for i in members], out_dtype)
            for j, i in enumerate(members):
                r = rs[j]
                if keepdim:
                    r = r.view(*([1] * tensors[i].dim()))  # torch keepdim semantics
                results[i] = r
        return results

    # group by (shape, dtype, device, contiguity, triton_ok)
    def key(t: torch.Tensor):
        return (tuple(t.shape), t.dtype, t.device, t.is_contiguous(), _triton_ok(t))

    groups = {}
    for i, t in enumerate(tensors):
        groups.setdefault(key(t), []).append(i)

    results = [None] * len(tensors)
    out_dtype0 = dtype if dtype is not None else None

    if len(groups) > 1:
        # ---- heterogeneous shapes: grouped persistent launches ------------------
        buckets: dict = {}
        for k, members in groups.items():
            _, dtype_, device, contiguous, triton_ok = k
            if not triton_ok:
                for i in members:
                    results[i] = torch.mean(tensors[i], dim=dim, keepdim=keepdim, dtype=dtype)
                continue
            buckets.setdefault((dtype_, device), []).extend(members)

        for (_, _), members in buckets.items():
            dtype_ = tensors[members[0]].dtype
            out_dtype = out_dtype0 if out_dtype0 is not None else dtype_
            # per-member validity (0-dim / empty reductions fall back to torch)
            ok_members = []
            for i in members:
                t = tensors[i]
                if t.dim() == 0:
                    results[i] = torch.mean(t, dim=dim, keepdim=keepdim, dtype=dtype)
                    continue
                _, dim_size, inner_size = _resolve_dim(t, dim)
                if dim_size == 0 or inner_size == 0:
                    results[i] = torch.mean(t, dim=dim, keepdim=keepdim, dtype=dtype)
                else:
                    ok_members.append(i)
            if not ok_members:
                continue
            if len(ok_members) == 1:
                i = ok_members[0]
                t = tensors[i]
                d, dim_size, inner_size = _resolve_dim(t, dim)
                r = _launch(t, d, dim_size, inner_size, _out_shape(t, d), out_dtype)
                results[i] = r if keepdim else r.squeeze(d)
                continue
            for i, r in _grouped_mean(tensors, ok_members, dim, out_dtype, keepdim).items():
                results[i] = r
        return results

    for k, members in groups.items():
        _, dtype_, device, contiguous, triton_ok = k
        x0 = tensors[members[0]]
        out_dtype = out_dtype0 if out_dtype0 is not None else dtype_

        if not triton_ok or x0.dim() == 0:
            for i in members:
                results[i] = torch.mean(tensors[i], dim=dim, keepdim=keepdim, dtype=dtype)
            continue

        d, dim_size, inner_size = _resolve_dim(x0, dim)
        out_shape = _out_shape(x0, d)

        if dim_size == 0 or inner_size == 0:
            for i in members:
                results[i] = torch.mean(tensors[i], dim=dim, keepdim=keepdim, dtype=dtype)
            continue

        outer = x0.numel() // (dim_size * inner_size)

        if len(members) == 1:
            r = _launch(x0, d, dim_size, inner_size, out_shape, out_dtype)
            results[members[0]] = r if keepdim else r.squeeze(d)
            continue

        # fused multi-tensor launch via device pointer table
        # One flat output buffer; each member's result is a contiguous slice at
        # offset t * flat_numel, so only the input pointers need a device table.
        flat_numel = outer * inner_size
        n = len(members)
        flat_buf = torch.empty(n * flat_numel, device=device, dtype=out_dtype)
        x_table = _get_x_table([tensors[i].data_ptr() for i in members], device, dtype_)
        tl_dtype = _TL_DTYPE[dtype_]
        acc = _acc_dtype(dtype_, out_dtype)
        out_base = flat_buf  # kernel writes via out_ptr + t * flat_numel + ...

        if inner_size == 1:
            BLOCK = min(1024, triton.next_power_of_2(dim_size))
            num_warps = 8 if BLOCK >= 1024 else 4
            _mean_row_fused_kernel[(n * outer,)](
                x_table, out_base, outer, dim_size, flat_numel,
                DTYPE=tl_dtype, BLOCK=BLOCK, ACC=acc, num_warps=num_warps,
            )
        else:
            BLOCK_I = min(1024, triton.next_power_of_2(inner_size))
            num_warps = 8 if BLOCK_I >= 1024 else 4
            _mean_col_fused_kernel[(n * outer * triton.cdiv(inner_size, BLOCK_I),)](
                x_table, out_base, outer, dim_size, inner_size, flat_numel,
                DTYPE=tl_dtype, BLOCK_I=BLOCK_I, ACC=acc, num_warps=num_warps,
            )

        for t_i, i in enumerate(members):
            o = flat_buf[t_i * flat_numel:(t_i + 1) * flat_numel].view(out_shape)
            results[i] = o if keepdim else o.squeeze(d)

    return results