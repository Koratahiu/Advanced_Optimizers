"""Fused torch.mean(dim, keepdim, dtype) + square=True (fused x*x, bitwise when _square_supported). Global mean: two-pass numel-table reduction. Fallback: torch (square falls back to torch.mean(x*x))."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import (
    _autotune_do_bench, _col_configs, _dim_out_shape, _get_meta_table,
    _grouped_configs, _prune_col, _prune_row, _row_configs, num_sms,
)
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



@triton.autotune(
    _row_configs(), key=["dim_size", "ACC", "SQUARE"],
    prune_configs_by={"early_config_prune": _prune_row}, do_bench=_autotune_do_bench,
    cache_results=True,
)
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


@triton.autotune(
    _col_configs(), key=["dim_size", "inner_size", "ACC", "SQUARE"],
    prune_configs_by={"early_config_prune": _prune_col}, do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _mean_col_kernel(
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
            # fused t*t (see _mean_row_kernel)
            x = (x.to(ACC) * x.to(ACC)).to(x_ptr.dtype.element_ty)
        acc += x.to(ACC)
    r = acc / dim_size
    tl.store(out_ptr + o.to(tl.int64) * inner_size + offs_i,
             r.to(out_ptr.dtype.element_ty), mask=mask_i)


@triton.autotune(
    [triton.Config({"BLOCK": b}, num_warps=w, num_stages=s)
     for b in (256, 512, 1024, 2048, 4096) for w in (4, 8) for s in (1, 2)],
    key=["split_max", "chunk", "DTYPE", "ACC"], do_bench=_autotune_do_bench,
    cache_results=True,
)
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


@triton.autotune(
    [triton.Config({"BLOCK": b}, num_warps=w, num_stages=s)
     for b in (32, 64, 128, 256, 512, 1024) for w in (1, 2, 4) for s in (1, 2)],
    key=["split_max", "ACC"], do_bench=_autotune_do_bench,
    cache_results=True,
)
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


@triton.autotune(
    _grouped_configs(), key=["G", "DTYPE", "OUT_DTYPE", "ACC", "SQUARE"],
    do_bench=_autotune_do_bench,
    cache_results=True,
)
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
    """Grouped persistent row mean; int32 meta: rows, dim_size. OUT_DTYPE may differ from DTYPE (dtype= cast): cast out-pointer with OUT_DTYPE."""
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


@triton.autotune(
    _grouped_configs(), key=["G", "DTYPE", "OUT_DTYPE", "ACC", "SQUARE"],
    do_bench=_autotune_do_bench,
    cache_results=True,
)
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
    """Grouped persistent col mean; int32 meta: rows, dim_size, inner_size."""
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



def _launch(x: torch.Tensor, d: int, dim_size: int, inner_size: int,
            out_shape, out_dtype, square: bool = False) -> torch.Tensor:
    """Single-tensor int-dim mean launch; output written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=out_dtype)
    outer = out.numel() // inner_size if inner_size else 0
    acc = _acc_dtype(x.dtype, out_dtype)
    # fp32 squares are identity-rounded, so the compiler can see through the
    # .to(DTYPE) and contract acc += x*x into an FMA (skipping the product
    # rounding) -- disable fusion when squaring; bf16/fp16 round for real and
    # are immune, but the flag is harmless there
    kw = {'enable_fp_fusion': False} if square else {}

    if inner_size == 1:
        _mean_row_kernel[(outer,)](
            x, out, dim_size, dim_size, ACC=acc, SQUARE=square, **kw,
        )
    else:
        _mean_col_kernel[
            lambda META: (META["outer"] * triton.cdiv(META["inner_size"], META["BLOCK_I"]),)
        ](
            x, out, dim_size, inner_size, outer,
            dim_size * inner_size, inner_size, ACC=acc, SQUARE=square, **kw,
        )
    return out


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
    """Global mean for a list, fused into two launches; one 0-dim tensor per input."""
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
        DTYPE=tl_dtype, ACC=acc,
    )
    _mean_full_final_fused_kernel[(n,)](
        part_buf, out_buf, numel_table, split_max, ACC=acc,
    )
    return [out_buf[i] for i in range(n)]


def _supported(x: torch.Tensor, dtype) -> bool:
    return _triton_ok(x) and (dtype is None or dtype in _TL_DTYPE)


def _square_supported(x: torch.Tensor, out_dtype) -> bool:
    """Whether mean(x*x) can fuse the square bitwise: only fp32-in + fp64-acc breaks (kernel would square in fp64, torch uses fp32 opmath)."""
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
    """Grouped persistent mean over differing shapes; at most two launches (row + col)."""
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
            BLOCK=BLOCK, ACC=acc, SQUARE=square, **kw,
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
            BLOCK_I=BLOCK_I, ACC=acc, SQUARE=square, **kw,
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}



def triton_vector_mean(
    x: torch.Tensor,
    dim: int | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
    square: bool = False,
) -> torch.Tensor:
    """torch.mean with fused Triton reduction. square=True folds x*x in (bitwise when _square_supported); torch fallback otherwise."""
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
    out = _launch(x, d, dim_size, inner_size, _dim_out_shape(x, d), out_dtype, square=square)
    return out if keepdim else out.squeeze(d)


def triton_foreach_mean(
    tensors: list[torch.Tensor],
    dim: int | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
    square: bool = False,
) -> list[torch.Tensor]:
    """List torch.mean: grouped persistent launches per (dtype, device) bucket, row/col classes; global mean via numel-table. square=True folds x*x in."""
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