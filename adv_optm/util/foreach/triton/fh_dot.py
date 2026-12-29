"""Fused torch.dot. Operands cast to fp32 before the product (Triton does not auto-promote). ~1e-6 fp32 rel; near-zero dots need mixed abs/rel tolerance, never bitwise."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import (
    _acc_dtype, _autotune_do_bench, _dot_configs, _get_meta_table,
    _grouped_configs, _prune_dot, num_sms,
)
from .fh_norm import _TL_DTYPE, _get_x_table

__all__ = ["triton_dot", "triton_foreach_dot"]

_DOT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)



@triton.autotune(
    _dot_configs(), key=["n", "ACC"],
    prune_configs_by={"early_config_prune": _prune_dot}, do_bench=_autotune_do_bench,
    cache_results=True,
)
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
        # tensors in the wider dtype.
        acc += x.to(ACC) * y.to(ACC)
    r = tl.sum(acc, axis=0)
    tl.store(out_ptr, r.to(out_ptr.dtype.element_ty))


@triton.autotune(
    _grouped_configs(), key=["G", "ACC"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _dot_grouped_kernel(
    x_table, y_table, out_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
    ACC: tl.constexpr,
):
    """Grouped persistent dot over pairs of differing length/stride."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 3
        n = tl.load(mb + 0)
        stride_x = tl.load(mb + 1)
        stride_y = tl.load(mb + 2)

        num_tiles = 1

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            x_ptr = tl.load(x_table + g).to(tl.pointer_type(DTYPE))
            y_ptr = tl.load(y_table + g).to(tl.pointer_type(DTYPE))
            out_ptr = tl.load(out_table + g).to(tl.pointer_type(DTYPE))

            offs = tl.arange(0, BLOCK)
            acc = tl.zeros((BLOCK,), dtype=ACC)
            for off in range(0, n, BLOCK):
                o = off + offs
                m = o < n
                x = tl.load(x_ptr + o * stride_x, mask=m, other=0.0)
                y = tl.load(y_ptr + o * stride_y, mask=m, other=0.0)
                # fp32 (or fp64) products/accumulation
                acc += x.to(ACC) * y.to(ACC)
            r = tl.sum(acc, axis=0)
            tl.store(out_ptr, r.to(out_ptr.dtype.element_ty))

            tile_idx += NUM_SM
        last_end += num_tiles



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


def _launch(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    n = x.shape[0]
    _dot_kernel[(1,)](
        x, y, out, n,
        x.stride(0), y.stride(0),
        ACC=_acc_dtype(x.dtype),
    )


def _grouped_dot(
    x_tensors: list[torch.Tensor],
    y_tensors: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Grouped persistent dot over differing lengths/strides; one scalar per pair."""
    n_pairs = len(x_tensors)
    device = x_tensors[0].device
    dtype = x_tensors[0].dtype

    meta_rows = [[x.shape[0], x.stride(0), y.stride(0)]
                 for x, y in zip(x_tensors, y_tensors)]
    outs = [torch.empty((), device=device, dtype=dtype)
            for _ in range(n_pairs)]

    meta = _get_meta_table(meta_rows, device)
    x_table = _get_x_table([x.data_ptr() for x in x_tensors], device, dtype)
    y_table = _get_x_table([y.data_ptr() for y in y_tensors], device, dtype)
    out_table = _get_x_table([o.data_ptr() for o in outs], device, dtype)

    BLOCK = min(1024, triton.next_power_of_2(max(x.shape[0] for x in x_tensors)))

    _dot_grouped_kernel[(num_sms(device),)](
        x_table, y_table, out_table, meta, n_pairs,
        NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype],
        BLOCK=BLOCK, ACC=_acc_dtype(dtype),
    )
    return outs



def triton_dot(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """torch.dot with fused Triton kernel; torch fallback for CPU / non-1D / mismatch / empty."""
    if not _dot_ok(x, y):
        return torch.dot(x, y)

    out = torch.empty((), device=x.device, dtype=x.dtype)
    _launch(x, y, out)
    return out


def triton_foreach_dot(
    x_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
    y_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> list[torch.Tensor]:
    """List torch.dot: grouped persistent launches per (dtype, device) bucket; torch fallback per pair."""
    if not x_list:
        return []
    if len(x_list) != len(y_list):
        raise RuntimeError(
            f"triton_foreach_dot: list lengths differ ({len(x_list)} vs {len(y_list)})"
        )
    if len(x_list) == 1:
        # single tensor: original single-pair fn (routes to torch.dot itself)
        return [triton_dot(x_list[0], y_list[0])]

    results: list[torch.Tensor] = [None] * len(x_list)

    buckets: dict = {}
    for i, (x, y) in enumerate(zip(x_list, y_list)):
        if not _dot_ok(x, y):
            results[i] = torch.dot(x, y)  # surfaces shape/device errors like torch
            continue
        buckets.setdefault((x.dtype, x.device), []).append(i)

    for members in buckets.values():
        if len(members) == 1:
            i = members[0]
            results[i] = triton_dot(x_list[i], y_list[i])
            continue
        outs = _grouped_dot([x_list[i] for i in members],
                            [y_list[i] for i in members])
        for j, i in enumerate(members):
            results[i] = outs[j]
    return results