"""Fused Triton kernels for matrix-vector products -- a torch.mv fallback for foreach paths.

Drop-in replacement for the ``[torch.mv(A, v) for A, v in zip(a_list, v_list)]`` pattern
used in the foreach optimizer paths (there is no ``torch._foreach_mv`` in torch, so this
provides the same fused list semantics).

Supported:
  * ``(M, K) @ (K,) -> (M,)`` with arbitrary strides on both inputs, so ``W.mT`` views
    (transposed weights, as used by the spectral power iteration in the scaled
    optimizers) work without materializing a copy
  * fp16 / bf16 / fp32 inputs, fp32 accumulation: operands are cast to fp32 before the
    product, matching torch's CUDA gemv behavior (see AGENTS.md)
  * foreach fusion: pairs that share shape/strides/dtype/device are multiplied with a
    single kernel launch via device-side pointer tables (like ``torch._foreach_*``).
  * heterogeneous shapes: lists whose pairs differ in shape/strides fuse into one
    grouped persistent launch per (dtype, device) (device-side size/stride tables +
    pointer tables; see ``fh_grouped`` and the Triton grouped-GEMM tutorial).

Fallbacks (no error, ``torch.mv`` is used instead):
  * CPU tensors, fp64, complex / int / bool dtypes
  * non-2-D matrices / non-1-D vectors, mismatched shapes, empty dims (M / K == 0)

Tolerances:
  Results match ``torch.mv`` to ~1e-6 relative for fp32 and ~1e-3 (fp16) / ~1e-2 (bf16)
  because accumulation order differs; never compare fused matmul kernels bitwise.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _get_meta_table, num_sms
from .fh_norm import _get_x_table

__all__ = ["triton_mv", "triton_foreach_mv"]

# tl.dot is not used here (pure elementwise FMA + row reduction), so fp64 would
# actually work; it is excluded anyway because fp64 gemv is slow on GPU and the
# spectral power-iteration callers use fp16/bf16/fp32 -- fp64 falls back to torch.mv.
_MV_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MV_TL_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


# ----------------------------------------------------------------------------- kernels

@triton.jit
def _mv_kernel(
    a_ptr, v_ptr, c_ptr,
    M, K,
    stride_am, stride_ak,
    stride_v,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """C[m] = sum_k A[m, k] * v[k]. One program per BLOCK_M-row chunk."""
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    m2 = tl.reshape(offs_m, (BLOCK_M, 1))
    mask_m2 = m2 < M  # rank-2 row mask: keep every &-operand at the same rank

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        ka = tl.reshape(offs_k, (1, BLOCK_K))
        # (BLOCK_M, 1) * (1, BLOCK_K) broadcast -> (BLOCK_M, BLOCK_K).
        a = tl.load(a_ptr + m2 * stride_am + ka * stride_ak,
                    mask=mask_m2 & tl.reshape(offs_k < K, (1, BLOCK_K)), other=0.0)
        bv = tl.load(v_ptr + offs_k * stride_v, mask=offs_k < K, other=0.0)
        # cast to fp32 before the multiply: Triton would otherwise compute bf16*bf16 in
        # bf16, while torch/cuBLAS accumulates bf16/fp16 gemv in fp32.
        acc += tl.sum(a.to(tl.float32) * bv.to(tl.float32), axis=1)

    tl.store(c_ptr + offs_m, acc.to(c_ptr.dtype.element_ty), mask=mask_m)


@triton.jit
def _mv_fused_kernel(
    a_table, v_table, c_ptr,
    M, K, flat_numel,
    stride_am, stride_ak,
    stride_v,
    DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Same as _mv_kernel but fused over a list of same-shape pairs (pointer tables,
    one launch). Outputs are slices of one flat buffer at offset t * flat_numel."""
    pid = tl.program_id(0)
    num_mb = tl.cdiv(M, BLOCK_M)
    t = pid // num_mb
    mi = pid - t * num_mb

    a_ptr = tl.load(a_table + t).to(tl.pointer_type(DTYPE))
    v_ptr = tl.load(v_table + t).to(tl.pointer_type(DTYPE))
    out_base = c_ptr + t.to(tl.int64) * flat_numel

    offs_m = mi * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    m2 = tl.reshape(offs_m, (BLOCK_M, 1))
    mask_m2 = m2 < M  # rank-2 row mask: keep every &-operand at the same rank

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        ka = tl.reshape(offs_k, (1, BLOCK_K))
        a = tl.load(a_ptr + m2 * stride_am + ka * stride_ak,
                    mask=mask_m2 & tl.reshape(offs_k < K, (1, BLOCK_K)), other=0.0)
        bv = tl.load(v_ptr + offs_k * stride_v, mask=offs_k < K, other=0.0)
        acc += tl.sum(a.to(tl.float32) * bv.to(tl.float32), axis=1)  # fp32 products/accumulation

    tl.store(out_base + offs_m, acc.to(out_base.dtype.element_ty), mask=mask_m)


@triton.jit
def _mv_grouped_kernel(
    a_table, v_table, c_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Grouped persistent gemv over a list of pairs with *different* shapes.

    One fixed grid of NUM_SM CTAs; each CTA walks the group list on device (tutorial
    grouped-GEMM pattern). Per-group meta row (int32, 5 values):
      M, K, stride_am, stride_ak, stride_v.
    Tile sizes are constexpr (sized from the max dims across groups); per-group masks
    handle ragged edges."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 5
        M = tl.load(mb + 0)
        K = tl.load(mb + 1)
        stride_am = tl.load(mb + 2)
        stride_ak = tl.load(mb + 3)
        stride_v = tl.load(mb + 4)

        num_mb = tl.cdiv(M, BLOCK_M)
        num_tiles = num_mb

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            a_ptr = tl.load(a_table + g).to(tl.pointer_type(DTYPE))
            v_ptr = tl.load(v_table + g).to(tl.pointer_type(DTYPE))
            c_ptr = tl.load(c_table + g).to(tl.pointer_type(DTYPE))

            mi = tile_idx - last_end
            offs_m = mi * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            m2 = tl.reshape(offs_m, (BLOCK_M, 1))
            mask_m2 = m2 < M  # rank-2 row mask: keep every &-operand at the same rank

            acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for k in range(0, K, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                ka = tl.reshape(offs_k, (1, BLOCK_K))
                a = tl.load(a_ptr + m2 * stride_am + ka * stride_ak,
                            mask=mask_m2 & tl.reshape(offs_k < K, (1, BLOCK_K)), other=0.0)
                bv = tl.load(v_ptr + offs_k * stride_v, mask=offs_k < K, other=0.0)
                # fp32 products/accumulation (see AGENTS.md: no fp16/bf16 elementwise math)
                acc += tl.sum(a.to(tl.float32) * bv.to(tl.float32), axis=1)

            tl.store(c_ptr + offs_m, acc.to(c_ptr.dtype.element_ty), mask=mask_m)

            tile_idx += NUM_SM
        last_end += num_tiles


# ----------------------------------------------------------------------------- helpers

def _mv_ok(a: torch.Tensor, v: torch.Tensor) -> bool:
    """True when the pair can be handled by the Triton kernels."""
    return (
        a.is_cuda and v.is_cuda and a.device == v.device
        and not a.is_complex() and not v.is_complex()
        and a.dtype in _MV_DTYPES and a.dtype == v.dtype
        and a.dim() == 2 and v.dim() == 1
        and a.shape[1] == v.shape[0]
        and a.shape[0] > 0 and a.shape[1] > 0
    )


def _mv_blocks(M: int, K: int) -> tuple[int, int]:
    bm = min(64, triton.next_power_of_2(M))
    bk = min(64, triton.next_power_of_2(K))
    while bm * bk > 4096:  # keep the fp32 tile within register budget
        bk = max(8, bk // 2)
    return bm, bk


def _launch(a: torch.Tensor, v: torch.Tensor, c: torch.Tensor) -> None:
    M, K = a.shape
    bm, bk = _mv_blocks(M, K)
    _mv_kernel[(triton.cdiv(M, bm),)](
        a, v, c, M, K,
        a.stride(0), a.stride(1),
        v.stride(0),
        BLOCK_M=bm, BLOCK_K=bk, num_warps=4,
    )


def _grouped_mv(
    a_tensors: list[torch.Tensor],
    v_tensors: list[torch.Tensor],
) -> list[torch.Tensor]:
    """One grouped persistent launch over pairs that may have *different*
    shapes/strides (same dtype/device). Returns one output per pair."""
    n = len(a_tensors)
    device = a_tensors[0].device
    dtype = a_tensors[0].dtype

    meta_rows: list[list[int]] = []
    outs: list[torch.Tensor] = []
    for a, v in zip(a_tensors, v_tensors):
        M, K = a.shape
        c = torch.empty(M, device=device, dtype=dtype)
        outs.append(c)
        meta_rows.append([M, K, a.stride(0), a.stride(1), v.stride(0)])

    meta = _get_meta_table(meta_rows, device)
    a_table = _get_x_table([a.data_ptr() for a in a_tensors], device, dtype)
    v_table = _get_x_table([v.data_ptr() for v in v_tensors], device, dtype)
    c_table = _get_x_table([c.data_ptr() for c in outs], device, dtype)

    bm = min(64, triton.next_power_of_2(max(a.shape[0] for a in a_tensors)))
    bk = min(64, triton.next_power_of_2(max(a.shape[1] for a in a_tensors)))
    while bm * bk > 4096:  # keep the fp32 tile within register budget
        bk = max(8, bk // 2)

    _mv_grouped_kernel[(num_sms(device),)](
        a_table, v_table, c_table, meta, n,
        NUM_SM=num_sms(device), DTYPE=_MV_TL_DTYPES[dtype],
        BLOCK_M=bm, BLOCK_K=bk, num_warps=4,
    )
    return outs


# ----------------------------------------------------------------------------- public API

def triton_mv(a: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """
    ``torch.mv`` with a fused Triton kernel.

    Falls back to ``torch.mv`` for CPU / fp64 / complex inputs, non-2-D / non-1-D
    operands, incompatible or empty shapes. Strided inputs (e.g. ``W.mT``) are
    consumed as-is.
    """
    if not _mv_ok(a, v):
        return torch.mv(a, v)

    c = torch.empty(a.shape[0], device=a.device, dtype=a.dtype)
    _launch(a, v, c)
    return c


def triton_foreach_mv(
    a_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
    v_list: list[torch.Tensor] | tuple[torch.Tensor, ...],
) -> list[torch.Tensor]:
    """
    ``torch._foreach_mv``-style list API (which does not exist in torch).

    Pairs sharing shape/strides/dtype/device are grouped; each group with >1 member is
    multiplied with a single fused kernel launch (device-side pointer tables). When the
    valid pairs span multiple distinct shapes/strides, they instead fuse into one
    grouped persistent launch per (dtype, device) (heterogeneous-shape support; see
    ``fh_grouped``). Groups of one, and pairs Triton cannot handle, fall back to
    ``torch.mv``.
    """
    if not a_list:
        return []
    if len(a_list) != len(v_list):
        raise RuntimeError(
            f"triton_foreach_mv: list lengths differ ({len(a_list)} vs {len(v_list)})"
        )

    results: list[torch.Tensor] = [None] * len(a_list)

    # ---- group pairs by (shape, strides, dtype, device) ----------------------
    def key(i: int):
        a, v = a_list[i], v_list[i]
        return (tuple(a.shape), a.stride(), tuple(v.shape), v.stride(),
                a.dtype, a.device)

    groups: dict = {}
    for i, (a, v) in enumerate(zip(a_list, v_list)):
        if not _mv_ok(a, v):
            results[i] = torch.mv(a, v)  # surfaces shape/device errors like torch
            continue
        groups.setdefault(key(i), []).append(i)

    if len(groups) > 1:
        # ---- heterogeneous shapes: grouped persistent launches ------------------
        buckets: dict = {}
        for k, members in groups.items():
            buckets.setdefault((k[-2], k[-1]), []).extend(members)
        for (_, _), members in buckets.items():
            if len(members) == 1:
                i = members[0]
                a, v = a_list[i], v_list[i]
                c = torch.empty(a.shape[0], device=a.device, dtype=a.dtype)
                _launch(a, v, c)
                results[i] = c
                continue
            outs = _grouped_mv([a_list[i] for i in members],
                               [v_list[i] for i in members])
            for j, i in enumerate(members):
                results[i] = outs[j]
        return results

    for k, members in groups.items():
        i0 = members[0]
        a0, v0 = a_list[i0], v_list[i0]
        M, K = a0.shape
        dtype = a0.dtype
        device = a0.device

        if len(members) == 1:
            c = torch.empty(M, device=device, dtype=dtype)
            _launch(a0, v0, c)
            results[i0] = c
            continue

        # ---- fused multi-pair launch via device pointer tables ---------------
        # One flat output buffer; each pair's result is a contiguous slice at
        # offset t * M, so only the input pointers need device tables.
        n = len(members)
        flat_buf = torch.empty(n * M, device=device, dtype=dtype)
        a_table = _get_x_table([a_list[i].data_ptr() for i in members], device, dtype)
        v_table = _get_x_table([v_list[i].data_ptr() for i in members], device, dtype)
        tl_dtype = _MV_TL_DTYPES[dtype]

        bm, bk = _mv_blocks(M, K)
        _mv_fused_kernel[(n * triton.cdiv(M, bm),)](
            a_table, v_table, flat_buf, M, K, M,
            a0.stride(0), a0.stride(1),
            v0.stride(0),
            DTYPE=tl_dtype, BLOCK_M=bm, BLOCK_K=bk, num_warps=4,
        )

        for t_i, i in enumerate(members):
            results[i] = flat_buf[t_i * M:(t_i + 1) * M]

    return results