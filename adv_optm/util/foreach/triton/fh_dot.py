"""Fused Triton kernels for vector dot products -- a torch.dot fallback for foreach paths.

Drop-in replacement for the ``[torch.dot(x, y) for x, y in zip(x_list, y_list)]``
pattern used in the foreach optimizer paths (there is no ``torch._foreach_dot`` in
torch, so this provides the same fused list semantics).

Supported:
  * ``(n,) . (n,) -> scalar`` (0-dim output) with arbitrary strides on both inputs,
    so strided views / slices (e.g. ``W[:, i]`` columns) work without materializing
    a copy
  * fp16 / bf16 / fp32 / fp64 inputs:
      - fp16/bf16/fp32: operands are cast to fp32 before the product and accumulated
        in fp32, matching torch's CUDA dot behavior (see AGENTS.md -- Triton does
        not auto-promote low-precision elementwise math)
      - fp64 accumulates in fp64
  * foreach fusion: pairs that share shape/strides/dtype/device are dotted with a
    single kernel launch via device-side pointer tables (like ``torch._foreach_*``).

Fallbacks (no error, ``torch.dot`` is used instead):
  * CPU tensors, complex / int / bool dtypes
  * non-1-D operands, mismatched shapes, empty vectors (n == 0; torch.dot returns 0)

Tolerances:
  Results match ``torch.dot`` to ~1e-6 relative for well-conditioned fp32 dot
  products (~1e-3 fp16 / ~1e-2 bf16); near-zero dot products carry the usual
  accumulation-order noise (~1e-5 * sum(|x*y|) absolute for fp32), so compare with a
  mixed abs/rel tolerance -- never bitwise.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_norm import _TL_DTYPE, _get_x_table

__all__ = ["triton_dot", "triton_foreach_dot"]

_DOT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _acc_dtype(dtype: torch.dtype):
    """Accumulation dtype: fp64 for fp64 inputs, fp32 otherwise (matches torch CUDA)."""
    return tl.float64 if dtype == torch.float64 else tl.float32


# kernels

@triton.jit
def _dot_kernel(
    x_ptr, y_ptr, out_ptr,
    n, stride_x, stride_y,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """out = sum_k x[k] * y[k]. One program, blocked reduction to a scalar."""
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, n, BLOCK):
        o = off + offs
        m = o < n
        x = tl.load(x_ptr + o * stride_x, mask=m, other=0.0)
        y = tl.load(y_ptr + o * stride_y, mask=m, other=0.0)
        # cast to fp32 (or fp64) before the multiply: Triton would otherwise compute
        # bf16*bf16 in bf16, while torch/cuBLAS accumulates dots of low-precision
        # tensors in the wider dtype (see AGENTS.md).
        acc += x.to(ACC) * y.to(ACC)
    r = tl.sum(acc, axis=0)
    tl.store(out_ptr, r.to(out_ptr.dtype.element_ty))


@triton.jit
def _dot_fused_kernel(
    x_table, y_table, out_ptr,
    n, stride_x, stride_y,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Same as _dot_kernel but fused over a list of same-shape pairs (pointer tables,
    one launch). Pair t's scalar is written at out_ptr + t."""
    t = tl.program_id(0)
    x_ptr = tl.load(x_table + t).to(tl.pointer_type(DTYPE))
    y_ptr = tl.load(y_table + t).to(tl.pointer_type(DTYPE))

    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=ACC)
    for off in range(0, n, BLOCK):
        o = off + offs
        m = o < n
        x = tl.load(x_ptr + o * stride_x, mask=m, other=0.0)
        y = tl.load(y_ptr + o * stride_y, mask=m, other=0.0)
        acc += x.to(ACC) * y.to(ACC)  # fp32 (or fp64) products/accumulation
    r = tl.sum(acc, axis=0)
    tl.store(out_ptr + t, r.to(out_ptr.dtype.element_ty))


# helpers

def _dot_ok(x: torch.Tensor, y: torch.Tensor) -> bool:
    """True when the pair can be handled by the Triton kernels."""
    return (
        x.is_cuda and y.is_cuda and x.device == y.device
        and not x.is_complex() and not y.is_complex()
        and x.dtype in _DOT_DTYPES and x.dtype == y.dtype
        and x.dim() == 1 and y.dim() == 1
        and x.shape[0] == y.shape[0]
        and x.shape[0] > 0
    )


def _dot_blocks(n: int) -> tuple[int, int]:
    BLOCK = min(1024, triton.next_power_of_2(n))
    num_warps = 8 if BLOCK >= 1024 else 4
    return BLOCK, num_warps


def _launch(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    n = x.shape[0]
    BLOCK, num_warps = _dot_blocks(n)
    _dot_kernel[(1,)](
        x, y, out, n,
        x.stride(0), y.stride(0),
        BLOCK=BLOCK, ACC=_acc_dtype(x.dtype), num_warps=num_warps,
    )


# public API

def triton_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    ``torch.dot`` with a fused Triton kernel.

    Falls back to ``torch.dot`` for CPU / complex / int / bool inputs, non-1-D
    operands, mismatched or empty shapes. Strided inputs (views / slices) are
    consumed as-is.
    """
    if not _dot_ok(x, y):
        return torch.dot(x, y)

    out = torch.empty((), device=x.device, dtype=x.dtype)
    _launch(x, y, out)
    return out


def triton_foreach_dot(
    x_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
    y_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> list[torch.Tensor]:
    """
    ``torch._foreach_dot``-style list API (which does not exist in torch).

    Pairs sharing shape/strides/dtype/device are grouped; each group with >1 member is
    dotted with a single fused kernel launch (device-side pointer tables). Groups of
    one, and pairs Triton cannot handle, fall back to ``torch.dot``.
    """
    if not x_list:
        return []
    if len(x_list) != len(y_list):
        raise RuntimeError(
            f"triton_foreach_dot: list lengths differ ({len(x_list)} vs {len(y_list)})"
        )

    results: list[torch.Tensor] = [None] * len(x_list)

    # group pairs by (shape, strides, dtype, device)
    def key(i: int):
        x, y = x_list[i], y_list[i]
        return (tuple(x.shape), x.stride(), tuple(y.shape), y.stride(),
                x.dtype, x.device)

    groups: dict = {}
    for i, (x, y) in enumerate(zip(x_list, y_list)):
        if not _dot_ok(x, y):
            results[i] = torch.dot(x, y)  # surfaces shape/device errors like torch
            continue
        groups.setdefault(key(i), []).append(i)

    for k, members in groups.items():
        i0 = members[0]
        x0, y0 = x_list[i0], y_list[i0]
        n = x0.shape[0]
        dtype = x0.dtype
        device = x0.device

        if len(members) == 1:
            out = torch.empty((), device=device, dtype=dtype)
            _launch(x0, y0, out)
            results[i0] = out
            continue

        # fused multi-pair launch via device pointer tables
        # One scalar per pair; each pair's result is a slice of one flat buffer at
        # offset t, so only the input pointers need device tables.
        m = len(members)
        flat_buf = torch.empty(m, device=device, dtype=dtype)
        x_table = _get_x_table([x_list[i].data_ptr() for i in members], device, dtype)
        y_table = _get_x_table([y_list[i].data_ptr() for i in members], device, dtype)
        tl_dtype = _TL_DTYPE[dtype]

        BLOCK, num_warps = _dot_blocks(n)
        _dot_fused_kernel[(m,)](
            x_table, y_table, flat_buf, n,
            x0.stride(0), y0.stride(0),
            DTYPE=tl_dtype, BLOCK=BLOCK, ACC=_acc_dtype(dtype), num_warps=num_warps,
        )

        for t_i, i in enumerate(members):
            results[i] = flat_buf[t_i:t_i + 1].view(())

    return results