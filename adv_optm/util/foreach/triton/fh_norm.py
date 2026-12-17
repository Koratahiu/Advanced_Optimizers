"""Fused Triton kernels for dim-aware vector norms over tensor lists.

Drop-in replacement for the ``[torch.linalg.vector_norm(u, ord=..., dim=..., keepdim=...) for u in tensors]``
pattern used in the foreach optimizer paths (analogous to ``torch._foreach_norm`` but with
``dim`` / ``keepdim`` support and a real fused single-pass reduction).

Supported:
  * ``ord`` in {2, 'fro', float('inf')}  (L2 / L-inf)
  * negative dims, any tensor rank >= 1
  * fp16 / bf16 / fp32 / fp64 inputs (accumulation in fp32 for low-precision dtypes)
  * ``keepdim=True`` and ``keepdim=False``
  * foreach fusion: tensors in a list that share shape/dtype/strides are reduced with a
    single kernel launch via a device-side pointer table.
  * heterogeneous shapes: tensors of *different* shapes fuse into one grouped
    persistent launch per (dtype, device) (device-side size tables + pointer tables;
    see ``fh_grouped`` and the Triton grouped-GEMM tutorial).

Fallbacks (no error, torch is used instead):
  * CPU tensors, non-contiguous tensors, complex dtypes, tuple ``dim``, other ``ord`` values.

Layout note:
  A reduction over ``dim`` of a contiguous tensor is a view as (outer, dim, inner) with
  ``outer = numel(shape[:dim])`` and ``inner = numel(shape[dim+1:])``.
    * ``inner == 1``  -> contiguous row reduction  (``_vec_norm_row_kernel``, e.g. last-dim norms)
    * ``inner > 1``   -> strided column reduction  (``_vec_norm_col_kernel``, e.g. dim=0 norms)
"""

from __future__ import annotations

from collections import OrderedDict

import torch
import triton
import triton.language as tl

from .fh_grouped import _get_meta_table, num_sms

__all__ = ["triton_vector_norm", "triton_foreach_norm"]

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


# ----------------------------------------------------------------------------- kernels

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


@triton.jit
def _vec_norm_col_kernel(
    x_ptr, out_ptr,
    dim_size, inner_size,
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


@triton.jit
def _vec_norm_row_fused_kernel(
    x_table, out_ptr,
    rows, dim_size, flat_numel,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_INF: tl.constexpr,
):
    """Row reduction fused over a list of same-shape tensors (pointer table, one launch).
    Outputs are slices of one flat buffer at offset t * flat_numel."""
    pid = tl.program_id(0)
    t = pid // rows
    row = pid - t * rows
    x_ptr = tl.load(x_table + t).to(tl.pointer_type(DTYPE))
    base = x_ptr + row.to(tl.int64) * dim_size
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
    tl.store(out_ptr + t.to(tl.int64) * flat_numel + row.to(tl.int64),
             r.to(out_ptr.dtype.element_ty))


@triton.jit
def _vec_norm_col_fused_kernel(
    x_table, out_ptr,
    rows, dim_size, inner_size, flat_numel,
    DTYPE: tl.constexpr,
    BLOCK_I: tl.constexpr,
    IS_INF: tl.constexpr,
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
    acc = tl.zeros((BLOCK_I,), dtype=tl.float32)
    for d in range(0, dim_size):
        x = tl.load(base + d * inner_size, mask=mask_i, other=0.0).to(tl.float32)
        if IS_INF:
            acc = tl.maximum(acc, tl.abs(x))
        else:
            acc += x * x
    r = acc if IS_INF else tl.sqrt(acc)
    tl.store(out_base + o.to(tl.int64) * inner_size + offs_i,
             r.to(out_base.dtype.element_ty), mask=mask_i)


@triton.jit
def _vec_norm_row_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    IS_INF: tl.constexpr,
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


@triton.jit
def _vec_norm_col_grouped_kernel(
    x_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_I: tl.constexpr,
    IS_INF: tl.constexpr,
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


# ----------------------------------------------------------------------------- helpers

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


def _launch(x: torch.Tensor, d: int, dim_size: int, inner_size: int,
            is_inf: bool, out_shape) -> torch.Tensor:
    """Single-tensor launch. Output is written flat as (outer, inner)."""
    out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    outer = out.numel() // inner_size if inner_size else 0

    if inner_size == 1:
        BLOCK = min(1024, triton.next_power_of_2(dim_size))
        num_warps = 8 if BLOCK >= 1024 else 4
        _vec_norm_row_kernel[(outer,)](
            x, out, dim_size, dim_size,
            BLOCK=BLOCK, IS_INF=is_inf, num_warps=num_warps,
        )
    else:
        BLOCK_I = min(1024, triton.next_power_of_2(inner_size))
        num_warps = 8 if BLOCK_I >= 1024 else 4
        _vec_norm_col_kernel[(outer * triton.cdiv(inner_size, BLOCK_I),)](
            x, out, dim_size, inner_size,
            dim_size * inner_size, inner_size,
            BLOCK_I=BLOCK_I, IS_INF=is_inf, num_warps=num_warps,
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
        _vec_norm_row_grouped_kernel[(num_sms(device),)](
            x_table, out_table, meta, len(idx),
            NUM_SM=num_sms(device), DTYPE=tl_dtype,
            BLOCK=BLOCK, IS_INF=is_inf,
            num_warps=8 if BLOCK >= 1024 else 4,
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
            num_warps=8 if BLOCK_I >= 1024 else 4,
        )

    return {i: (outs[i] if keepdim else outs[i].squeeze(r[1]))
            for i, r in zip(members, resolved)}


# ----------------------------------------------------------------------------- public API

def triton_vector_norm(
    x: torch.Tensor,
    dim: int = -1,
    keepdim: bool = False,
    ord=2,
) -> torch.Tensor:
    """
    ``torch.linalg.vector_norm`` with a fused Triton reduction (dim-aware, foreach-friendly).

    Falls back to ``torch.linalg.vector_norm`` for CPU / non-contiguous / complex inputs,
    tuple dims, or unsupported ``ord`` values.
    """
    ok_ord, is_inf = _normalize_ord(ord)
    if not ok_ord or isinstance(dim, tuple) or not _triton_ok(x):
        return torch.linalg.vector_norm(x, ord=ord, dim=dim, keepdim=keepdim)

    d, dim_size, inner_size = _resolve_dim(x, dim)
    if dim_size == 0 or inner_size == 0:
        return torch.linalg.vector_norm(x, ord=ord, dim=dim, keepdim=keepdim)

    out_shape = list(x.shape)
    out_shape[d] = 1
    out = _launch(x, d, dim_size, inner_size, is_inf, tuple(out_shape))
    return out if keepdim else out.squeeze(d)


def triton_foreach_norm(
    tensors: list[torch.Tensor],
    dim: int = -1,
    keepdim: bool = False,
    ord=2,
) -> list[torch.Tensor]:
    """
    ``torch._foreach_norm``-style list API with ``dim`` / ``keepdim`` support.

    Tensors sharing shape/dtype/device/strides are grouped; each group with >1 member is
    reduced with a single fused kernel launch (device-side pointer table). When the
    valid tensors span multiple distinct shapes, they instead fuse into one grouped
    persistent launch per (dtype, device) (heterogeneous-shape support; see
    ``fh_grouped``). Groups of one, and tensors Triton cannot handle, fall back to
    ``torch.linalg.vector_norm``.
    """
    if not tensors:
        return []

    ok_ord, is_inf = _normalize_ord(ord)
    if not ok_ord or isinstance(dim, tuple):
        return [torch.linalg.vector_norm(t, ord=ord, dim=dim, keepdim=keepdim) for t in tensors]

    # ---- group by (shape, dtype, device, contiguity, triton_ok) ----------------
    def key(t: torch.Tensor):
        return (tuple(t.shape), t.dtype, t.device, t.is_contiguous(), _triton_ok(t))

    groups: dict[tuple, list[int]] = {}
    for i, t in enumerate(tensors):
        groups.setdefault(key(t), []).append(i)

    results: list[torch.Tensor] = [None] * len(tensors)

    if len(groups) > 1:
        # ---- heterogeneous shapes: grouped persistent launches ------------------
        buckets: dict = {}
        for k, members in groups.items():
            _, dtype, device, contiguous, triton_ok = k
            if not triton_ok:
                for i in members:
                    results[i] = torch.linalg.vector_norm(
                        tensors[i], ord=ord, dim=dim, keepdim=keepdim)
                continue
            buckets.setdefault((dtype, device), []).extend(members)

        for (_, _), members in buckets.items():
            # per-member empty-reduction check (falls back to torch like before)
            ok_members = []
            for i in members:
                _, dim_size, inner_size = _resolve_dim(tensors[i], dim)
                if dim_size == 0 or inner_size == 0:
                    results[i] = torch.linalg.vector_norm(
                        tensors[i], ord=ord, dim=dim, keepdim=keepdim)
                else:
                    ok_members.append(i)
            if not ok_members:
                continue
            if len(ok_members) == 1:
                i = ok_members[0]
                t = tensors[i]
                d, dim_size, inner_size = _resolve_dim(t, dim)
                out_shape = list(t.shape)
                out_shape[d] = 1
                r = _launch(t, d, dim_size, inner_size, is_inf, tuple(out_shape))
                results[i] = r if keepdim else r.squeeze(d)
                continue
            for i, r in _grouped_norm(tensors, ok_members, dim, is_inf, keepdim).items():
                results[i] = r
        return results

    for k, members in groups.items():
        _, dtype, device, contiguous, triton_ok = k
        x0 = tensors[members[0]]

        if not triton_ok:
            for i in members:
                results[i] = torch.linalg.vector_norm(
                    tensors[i], ord=ord, dim=dim, keepdim=keepdim)
            continue

        d, dim_size, inner_size = _resolve_dim(x0, dim)
        outer = x0.numel() // (dim_size * inner_size) if dim_size > 0 else 0

        out_shape = list(x0.shape)
        out_shape[d] = 1
        out_shape = tuple(out_shape)

        if dim_size == 0 or inner_size == 0:
            for i in members:
                results[i] = torch.linalg.vector_norm(
                    tensors[i], ord=ord, dim=dim, keepdim=keepdim)
            continue

        if len(members) == 1:
            r = _launch(x0, d, dim_size, inner_size, is_inf, out_shape)
            results[members[0]] = r if keepdim else r.squeeze(d)
            continue

        # ---- fused multi-tensor launch via device pointer table ----------------
        # One flat output buffer; each member's result is a contiguous slice at
        # offset t * flat_numel, so only the input pointers need a device table.
        flat_numel = outer * inner_size
        n = len(members)
        flat_buf = torch.empty(n * flat_numel, device=device, dtype=dtype)
        x_table = _get_x_table([tensors[i].data_ptr() for i in members], device, dtype)
        tl_dtype = _TL_DTYPE[dtype]
        out_base = flat_buf  # kernel writes via out_ptr + t * flat_numel + ...

        if inner_size == 1:
            BLOCK = min(1024, triton.next_power_of_2(dim_size))
            num_warps = 8 if BLOCK >= 1024 else 4
            _vec_norm_row_fused_kernel[(n * outer,)](
                x_table, out_base, outer, dim_size, flat_numel,
                DTYPE=tl_dtype, BLOCK=BLOCK, IS_INF=is_inf, num_warps=num_warps,
            )
        else:
            BLOCK_I = min(1024, triton.next_power_of_2(inner_size))
            num_warps = 8 if BLOCK_I >= 1024 else 4
            _vec_norm_col_fused_kernel[(n * outer * triton.cdiv(inner_size, BLOCK_I),)](
                x_table, out_base, outer, dim_size, inner_size, flat_numel,
                DTYPE=tl_dtype, BLOCK_I=BLOCK_I, IS_INF=is_inf, num_warps=num_warps,
            )

        for t_i, i in enumerate(members):
            o = flat_buf[t_i * flat_numel:(t_i + 1) * flat_numel].view(out_shape)
            results[i] = o if keepdim else o.squeeze(d)

    return results