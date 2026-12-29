"""Fused in-place atan2_ (fp32 opmath; fp64 for fp64 inputs). Fallback: torch per pair."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .fh_grouped import _RestoreState, _autotune_do_bench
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



# In-place kernel: benchmarking re-applies atan2, so restore x after each
# config trial via restore_value (clone/copy_ of the tensor arg).
_ATAN2_FUSED_STATE = _RestoreState()


@triton.autotune(
    [triton.Config({"BLOCK": b}, num_warps=w, num_stages=s)
     for b in (256, 512, 1024, 2048, 4096) for w in (2, 4, 8) for s in (1, 2)],
    key=["numel", "CDTYPE"], restore_value=["x_ptr"], do_bench=_autotune_do_bench,
    cache_results=True,
)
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


# Table-based in-place kernel: tensors live behind x_table, so restore via
# _RestoreState hooks snapshotting the member xs (set before each launch).
@triton.autotune(
    [triton.Config({"BLOCK": b}, num_warps=w, num_stages=s)
     for b in (256, 512, 1024, 2048, 4096) for w in (2, 4, 8) for s in (1, 2)],
    key=["numel", "DTYPE", "CDTYPE"],
    pre_hook=_ATAN2_FUSED_STATE.pre, post_hook=_ATAN2_FUSED_STATE.post,
    do_bench=_autotune_do_bench,
    cache_results=True,
)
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



def _launch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Single-pair in-place launch. Returns x (modified in place)."""
    numel = x.numel()
    if numel == 0:
        return x
    _atan2_kernel[
        lambda META: (triton.cdiv(META["numel"], META["BLOCK"]),)
    ](
        x, y, numel, CDTYPE=_compute_dtype(x.dtype),
    )
    return x



def triton_vector_atan2_(
    x: torch.Tensor,
    y: torch.Tensor,
) -> torch.Tensor:
    """In-place x.atan2_(y) with fused Triton kernel; torch fallback for CPU / non-contig / mismatch."""
    if not _pair_ok(x, y):
        return x.atan2_(y)
    return _launch(x, y)


def triton_foreach_atan2_(
    xs: list[torch.Tensor],
    ys: list[torch.Tensor],
) -> list[torch.Tensor]:
    """List in-place atan2_: groups sharing shape/dtype/device/strides fuse into one launch."""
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
        _ATAN2_FUSED_STATE.tensors = [xs[i] for i in members]
        _atan2_fused_kernel[
            lambda META: (n * triton.cdiv(META["numel"], META["BLOCK"]),)
        ](
            x_table, y_table, numel,
            DTYPE=_TL_DTYPE[dtype], CDTYPE=_compute_dtype(dtype),
        )

    return xs