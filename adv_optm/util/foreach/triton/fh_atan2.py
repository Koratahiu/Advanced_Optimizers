"""Fused Triton kernels for in-place atan2 over tensor lists -- a torch.atan2_ fallback
for foreach paths.

Drop-in replacement for the ``[a.atan2_(b) for a, b in zip(xs, ys)]`` pattern used in the
foreach optimizer paths (analogous to ``torch._foreach_atan2_`` but with a real fused
single-pass elementwise kernel and in-place semantics).

Supported:
  * fp16 / bf16 / fp32 / fp64 inputs
      - fp16/bf16/fp32 compute in fp32 (matches torch's CUDA elementwise behavior)
      - fp64 computes in fp64
  * foreach fusion: pairs of tensors that share shape/dtype/device/strides are processed
    with a single kernel launch via device-side pointer tables.

Fallbacks (no error, torch is used instead, per pair):
  * CPU tensors, non-contiguous tensors, complex / int / bool dtypes
  * shape or dtype mismatch between x and y
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .fh_norm import _TL_DTYPE, _get_x_table, _triton_ok

__all__ = ["triton_vector_atan2_", "triton_foreach_atan2_"]


def _compute_dtype(dtype: torch.dtype):
    """fp64 for fp64 inputs, fp32 otherwise (matches torch CUDA elementwise opmath)."""
    return tl.float64 if dtype == torch.float64 else tl.float32


def _pair_ok(x: torch.Tensor, y: torch.Tensor) -> bool:
    """True when the (x, y) in-place atan2 can run on Triton."""
    return (
        _triton_ok(x)
        and _triton_ok(y)
        and x.shape == y.shape
        and x.dtype == y.dtype
    )


# kernels

@triton.jit
def _atan2_kernel(
    x_ptr, y_ptr,
    numel,
    BLOCK: tl.constexpr,
    CDTYPE: tl.constexpr,
):
    """In-place elementwise atan2 on one contiguous tensor: x += atan2(x, y)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(CDTYPE)
    y = tl.load(y_ptr + offs, mask=m, other=0.0).to(CDTYPE)
    r = libdevice.atan2(x, y)
    tl.store(x_ptr + offs, r.to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _atan2_fused_kernel(
    x_table, y_table,
    numel,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
    CDTYPE: tl.constexpr,
):
    """In-place elementwise atan2 fused over a list of same-shape tensors
    (pointer tables, one launch). Tensor t occupies flat slice [t * numel]."""
    pid = tl.program_id(0)
    num_blocks = tl.cdiv(numel, BLOCK)
    t = pid // num_blocks
    blk = pid - t * num_blocks

    x_ptr = tl.load(x_table + t).to(tl.pointer_type(DTYPE))
    y_ptr = tl.load(y_table + t).to(tl.pointer_type(DTYPE))

    offs = blk * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(CDTYPE)
    y = tl.load(y_ptr + offs, mask=m, other=0.0).to(CDTYPE)
    r = libdevice.atan2(x, y)
    tl.store(x_ptr + offs, r.to(DTYPE), mask=m)


# helpers

def _launch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Single-pair in-place launch. Returns x (modified in place)."""
    numel = x.numel()
    if numel == 0:
        return x
    BLOCK = 1024
    _atan2_kernel[(triton.cdiv(numel, BLOCK),)](
        x, y, numel,
        BLOCK=BLOCK, CDTYPE=_compute_dtype(x.dtype), num_warps=4,
    )
    return x


# public API

def triton_vector_atan2_(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """
    In-place ``x.atan2_(y)`` with a fused Triton elementwise kernel.

    Falls back to ``Tensor.atan2_`` for CPU / non-contiguous / non-float inputs,
    and for shape/dtype mismatches between x and y.
    """
    if not _pair_ok(x, y):
        return x.atan2_(y)
    return _launch(x, y)


def triton_foreach_atan2_(
    xs: list[torch.Tensor],
    ys: list[torch.Tensor],
) -> list[torch.Tensor]:
    """
    ``torch._foreach_atan2_``-style in-place list API: ``xs[i].atan2_(ys[i])`` for all i.

    Pairs sharing shape/dtype/device/strides are grouped; each group with >1 member is
    processed with a single fused kernel launch (device-side pointer tables). Groups of
    one, and pairs Triton cannot handle, fall back to ``Tensor.atan2_`` per pair.
    """
    if not xs:
        return xs

    # ---- group by (shape, dtype, device, contiguity, triton_ok) ----------------
    def key(i: int):
        x, y = xs[i], ys[i]
        return (tuple(x.shape), x.dtype, x.device, x.is_contiguous(),
                y.is_contiguous(), _pair_ok(x, y))

    groups: dict[tuple, list[int]] = {}
    for i in range(len(xs)):
        groups.setdefault(key(i), []).append(i)

    for k, members in groups.items():
        _, dtype, device, x_contig, y_contig, pair_ok = k
        x0, y0 = xs[members[0]], ys[members[0]]

        if not pair_ok:
            for i in members:
                xs[i].atan2_(ys[i])
            continue

        numel = x0.numel()
        if numel == 0:
            continue  # in-place no-op

        if len(members) == 1:
            _launch(x0, y0)
            continue

        # fused multi-pair launch via device pointer tables; results are written
        # in place into the x tensors themselves, so only input pointers are needed.
        n = len(members)
        x_table = _get_x_table([xs[i].data_ptr() for i in members], device, dtype)
        y_table = _get_x_table([ys[i].data_ptr() for i in members], device, dtype)
        BLOCK = 1024
        _atan2_fused_kernel[(n * triton.cdiv(numel, BLOCK),)](
            x_table, y_table, numel,
            BLOCK=BLOCK, DTYPE=_TL_DTYPE[dtype], CDTYPE=_compute_dtype(dtype),
            num_warps=4,
        )

    return xs