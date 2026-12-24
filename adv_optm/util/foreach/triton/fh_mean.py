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
  * foreach fusion: every list is reduced with fused launches regardless of shapes.
    Global means (``dim=None``) of differently sized tensors fuse into two launches
    (device-side numel table + chunked two-pass reduction); int-dim means fuse into
    grouped persistent launches -- one per (dtype, device) bucket split into at most
    two launches (row class + col class) -- via device-side size tables + pointer
    tables (see ``fh_grouped`` and the Triton grouped-GEMM tutorial). Single-element
    lists use the dedicated single-tensor kernels.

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
    SQUARE: tl.constexpr,
):
    """Reduce the contiguous axis (inner == 1). One program per row -> scalar mean."""
    row = tl.program_id(0)
    base = x_ptr + row.to(tl.int64) * stride_row
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, dim_size, BLOCK):
        offs = off + tl.arange(0, BLOCK)
        m = offs < dim_size
        x = tl.load(base + offs, mask=m, other=0.0)
        if SQUARE:
            # fused t*t: square in ACC (fp32 opmath for bf16/fp16 inputs), round to
            # the storage dtype before accumulating -- bitwise-equal to materializing
            # the product first (gated by _square_supported)
            x = (x.to(ACC) * x.to(ACC)).to(x_ptr.dtype.element_ty)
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
            # fused t*t (see _mean_row_kernel)
            x = (x.to(ACC) * x.to(ACC)).to(x_ptr.dtype.element_ty)
        acc += x.to(ACC)
    r = acc / dim_size
    tl.store(out_ptr + o.to(tl.int64) * inner_size + offs_i,
             r.to(out_ptr.dtype.element_ty), mask=mask_i)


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
    SQUARE: tl.constexpr,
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
                if SQUARE:
                    # fused t*t: square in ACC (fp32 opmath for bf16/fp16 inputs),
                    # round to the storage dtype before accumulating -- bitwise-equal
                    # to materializing the product first (see _square_supported)
                    x = (x.to(ACC) * x.to(ACC)).to(DTYPE)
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
    SQUARE: tl.constexpr,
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
                if SQUARE:
                    # fused t*t (see _mean_row_grouped_kernel)
                    x = (x.to(ACC) * x.to(ACC)).to(DTYPE)
                acc += x.to(ACC)
            r = acc / dim_size.to(ACC)
            tl.store(out_ptr + o * inner_size + offs_i,
                     r.to(out_ptr.dtype.element_ty), mask=mask_i)

            tile_idx += NUM_SM
        last_end += num_tiles


# helpers

def _launch(x: torch.Tensor, d: int, dim_size: int, inner_size: int,
            out_shape, out_dtype, square: bool = False) -> torch.Tensor:
    """Single-tensor int-dim launch. Output is written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=out_dtype)
    outer = out.numel() // inner_size if inner_size else 0
    acc = _acc_dtype(x.dtype, out_dtype)
    # fp32 squares are identity-rounded, so the compiler can see through the
    # .to(DTYPE) and contract acc += x*x into an FMA (skipping the product
    # rounding) -- disable fusion when squaring; bf16/fp16 round for real and
    # are immune, but the flag is harmless there
    kw = {'enable_fp_fusion': False} if square else {}

    if inner_size == 1:
        BLOCK = min(1024, triton.next_power_of_2(dim_size))
        num_warps = 8 if BLOCK >= 1024 else 4
        _mean_row_kernel[(outer,)](
            x, out, dim_size, dim_size,
            BLOCK=BLOCK, ACC=acc, SQUARE=square, num_warps=num_warps, **kw,
        )
    else:
        BLOCK_I = min(1024, triton.next_power_of_2(inner_size))
        num_warps = 8 if BLOCK_I >= 1024 else 4
        _mean_col_kernel[(outer * triton.cdiv(inner_size, BLOCK_I),)](
            x, out, dim_size, inner_size,
            dim_size * inner_size, inner_size,
            BLOCK_I=BLOCK_I, ACC=acc, SQUARE=square, num_warps=num_warps, **kw,
        )
    return out


def _out_shape(x: torch.Tensor, d: int):
    out_shape = list(x.shape)
    out_shape[d] = 1
    return out_shape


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


def _square_supported(x: torch.Tensor, out_dtype) -> bool:
    """Whether ``mean(x*x)`` can fuse the square into the mean kernels bitwise.

    The fused kernel squares in the ACC dtype and rounds to the storage dtype
    before accumulating. torch computes ``t * t`` in fp32 opmath (fp32/bf16/fp16)
    or fp64 (fp64). bf16/fp16 products are exact in both fp32 and fp64, fp64
    products are exact in fp64 ACC, fp32 products are exact in fp32 ACC -- so
    the only broken case is fp32 input with fp64 accumulation (the kernel would
    square in fp64 instead of torch's fp32 opmath).
    """
    if x.dtype not in _TL_DTYPE:
        return False
    if x.dtype == torch.float32 and out_dtype == torch.float64:
        return False
    return True


def _grouped_mean(
    tensors: list[torch.Tensor],
    members: list[int],
    dim: int,
    out_dtype,
    keepdim: bool,
    square: bool = False,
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
        outs[i] = torch.empty(out_shape, device=t.device, dtype=out_dtype)
        resolved.append((i, d, dim_size, inner_size, outer))

    row_members = [r for r in resolved if r[3] == 1]
    col_members = [r for r in resolved if r[3] > 1]
    # see _launch: fp32 squares are identity-rounded, so the compiler can contract
    # acc += x*x into an FMA -- disable fusion when squaring
    kw = {'enable_fp_fusion': False} if square else {}

    if row_members:
        idx = [r[0] for r in row_members]
        meta = _get_meta_table([[r[4], r[2]] for r in row_members], device)
        x_table = _get_x_table([tensors[i].data_ptr() for i in idx], device, dtype)
        out_table = _get_x_table([outs[i].data_ptr() for i in idx], device, dtype)
        BLOCK = min(1024, triton.next_power_of_2(max(r[2] for r in row_members)))
        _mean_row_grouped_kernel[(num_sms(device),)](
            x_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype, OUT_DTYPE=_TL_DTYPE[out_dtype],
            BLOCK=BLOCK, ACC=acc, SQUARE=square,
            num_warps=8 if BLOCK >= 1024 else 4, **kw,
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
            BLOCK_I=BLOCK_I, ACC=acc, SQUARE=square,
            num_warps=8 if BLOCK_I >= 1024 else 4, **kw,
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}


# public API

def triton_vector_mean(
    x: torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
    square: bool = False,
) -> torch.Tensor:
    """
    ``torch.mean`` with a fused Triton reduction (dim-aware, foreach-friendly).

    ``dim=None`` computes the global mean (like ``torch._foreach_mean`` for one tensor);
    with ``keepdim=True`` the scalar is reshaped to all-ones shape (torch semantics).
    ``square=True`` folds ``x * x`` into the reduction (no full-size product temp);
    the kernel squares in the ACC dtype and rounds to the storage dtype before
    accumulating, bitwise-equal to ``torch.mean(x * x, ...)`` whenever
    ``_square_supported`` holds (it gates the one mismatching case: fp32 in + fp64 acc).
    Falls back to ``torch.mean`` for CPU /
    non-contiguous / non-float inputs, tuple dims, 0-dim tensors, empty reductions, and
    unsupported ``dtype`` values.
    """
    if not _supported(x, dtype):
        return torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)
    if square:
        out_dtype = dtype if dtype is not None else x.dtype
        if (dim is None or isinstance(dim, (tuple, list)) or x.dim() == 0
                or not _square_supported(x, out_dtype)):
            return torch.mean(x * x, dim=dim, keepdim=keepdim, dtype=dtype)
    if dim is None:
        if x.dim() == 0 or x.numel() == 0:
            return torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)
        out_dtype = dtype if dtype is not None else x.dtype
        out = _launch_full([x], out_dtype)[0]
        if keepdim:
            # torch semantics: keepdim with dim=None reshapes the scalar to all-ones shape
            out = out.view(*([1] * x.dim()))
        return out

    if isinstance(dim, (tuple, list)) or x.dim() == 0:
        return torch.mean(x, dim=dim, keepdim=keepdim, dtype=dtype)

    d, dim_size, inner_size = _resolve_dim(x, dim)
    if dim_size == 0 or inner_size == 0:
        return torch.mean(x * x if square else x, dim=dim, keepdim=keepdim, dtype=dtype)

    out_dtype = dtype if dtype is not None else x.dtype
    out = _launch(x, d, dim_size, inner_size, _out_shape(x, d), out_dtype, square=square)
    return out if keepdim else out.squeeze(d)


def triton_foreach_mean(
    tensors: list[torch.Tensor],
    dim: int | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
    square: bool = False,
) -> list[torch.Tensor]:
    """
    ``torch._foreach_mean``-style list API with optional ``dim`` / ``keepdim`` / ``dtype``.

    All valid tensors fuse into grouped persistent launches -- one per (dtype, device)
    bucket, split into at most two launches (row class + col class) -- regardless of
    whether their shapes match (heterogeneous-shape support; see ``fh_grouped``).
    Global means (``dim=None``) of differently sized tensors fuse into two launches
    via the numel-table kernels. Single-element lists (and single-member buckets)
    route to ``triton_vector_mean``; tensors Triton cannot handle fall back to
    ``torch.mean``. ``square=True`` folds ``t * t`` into the reduction (no full-size
    product temp; bitwise per ``_square_supported``, others fall back to
    ``torch.mean(t * t, ...)``).
    """
    if not tensors:
        return []
    if len(tensors) == 1:
        # single tensor: original fn (routes to torch.mean itself)
        return [triton_vector_mean(tensors[0], dim=dim, keepdim=keepdim, dtype=dtype,
                                   square=square)]

    def _fb(t: torch.Tensor) -> torch.Tensor:
        return torch.mean(t * t if square else t, dim=dim, keepdim=keepdim, dtype=dtype)

    if isinstance(dim, (tuple, list)) or any(not _supported(t, dtype) for t in tensors):
        return [_fb(t) for t in tensors]

    results: list[torch.Tensor] = [None] * len(tensors)

    if dim is None:
        # global mean: numel-table path handles differing shapes/sizes natively
        if square or any(t.dim() == 0 or t.numel() == 0 for t in tensors):
            return [_fb(t) for t in tensors]
        groups: dict = {}
        for i, t in enumerate(tensors):
            groups.setdefault((t.dtype, t.device), []).append(i)
        for members in groups.values():
            if len(members) == 1:
                i = members[0]
                results[i] = triton_vector_mean(tensors[i], dim=None,
                                                keepdim=keepdim, dtype=dtype)
                continue
            out_dtype = dtype if dtype is not None else tensors[members[0]].dtype
            rs = _launch_full([tensors[i] for i in members], out_dtype)
            for j, i in enumerate(members):
                r = rs[j]
                if keepdim:
                    r = r.view(*([1] * tensors[i].dim()))  # torch keepdim semantics
                results[i] = r
        return results

    buckets: dict = {}
    for i, t in enumerate(tensors):
        if t.dim() == 0:
            results[i] = _fb(t)
            continue
        # raises IndexError like torch.mean for out-of-range dims
        _, dim_size, inner_size = _resolve_dim(t, dim)
        if dim_size == 0 or inner_size == 0:
            results[i] = _fb(t)
            continue
        if square and not _square_supported(t, dtype if dtype is not None else t.dtype):
            results[i] = _fb(t)
            continue
        buckets.setdefault((t.dtype, t.device), []).append(i)

    for members in buckets.values():
        if len(members) == 1:
            i = members[0]
            results[i] = triton_vector_mean(tensors[i], dim=dim,
                                            keepdim=keepdim, dtype=dtype,
                                            square=square)
            continue
        out_dtype = dtype if dtype is not None else tensors[members[0]].dtype
        for i, r in _grouped_mean(tensors, members, dim, out_dtype, keepdim,
                                  square=square).items():
            results[i] = r
    return results