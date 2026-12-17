"""Fused Triton kernels for batched matrix multiply -- a torch.bmm fallback for foreach paths.

Drop-in replacement for the ``[torch.bmm(A, B) for A, B in zip(a_list, b_list)]`` pattern
used in the foreach optimizer paths (there is no ``torch._foreach_bmm`` in torch, so this
provides the same fused list semantics).

Supported:
  * ``(batch, M, K) @ (batch, K, N) -> (batch, M, N)``
  * arbitrary strides on the inputs, so ``G.mT`` views (transposed last two dims, as used
    by the spectral power iteration) work without materializing a copy
  * fp16 / bf16 / fp32 inputs, fp32 accumulation
      - fp32 uses IEEE dot precision to match torch's non-TF32 fp32 matmul
      - fp16/bf16 accumulate in fp32 (matches torch's CUDA matmul behavior)
  * specialized ``N == 1`` path (per-batch matrix-vector product, the shape used by the
    spectral power iteration in the OFT/scaled optimizers): no ``tl.dot``, so it works for
    any block size (including < 16, where MMA would pad) and skips the MMA waste
  * foreach fusion: pairs that share shape/strides/dtype/device are multiplied with a
    single kernel launch via device-side pointer tables (like ``torch._foreach_*``).
  * heterogeneous shapes: lists whose pairs differ in shape/strides fuse into one
    grouped persistent launch per (dtype, device) (device-side size/stride tables +
    pointer tables; see ``fh_grouped`` and the Triton grouped-GEMM tutorial).

Fallbacks (no error, ``torch.bmm`` is used instead):
  * CPU tensors, fp64 (tl.dot has no f64 support), complex / int / bool dtypes
  * non-3-D inputs, mismatched shapes, empty dims (batch / M / K / N == 0)

Tolerances:
  Results match ``torch.bmm`` to ~1e-6 relative for fp32 and ~1e-3 (fp16) / ~1e-2 (bf16)
  because accumulation order differs; never compare fused matmul kernels bitwise.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _get_meta_table, num_sms
from .fh_norm import _get_x_table

__all__ = ["triton_bmm", "triton_foreach_bmm"]

# tl.dot supports fp32 but not fp64 -> fp64 falls back to torch.bmm.
_BMM_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_BMM_TL_DTYPES = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}


# ----------------------------------------------------------------------------- kernels

@triton.jit
def _bmm_gemm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Tiled GEMM: C[b, M, N] = A[b, M, K] @ B[b, K, N]. One program per (batch, MxN tile)."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    tiles = num_pid_m * num_pid_n
    bi = pid // tiles
    tile = pid - bi * tiles
    pid_m = tile // num_pid_n
    pid_n = tile - pid_m * num_pid_n

    # rank-2 offset grids via tl.reshape (numpy-style [:, None] subscripting is
    # unreliable in Triton 3.9 -- see AGENTS.md).
    m2 = tl.reshape(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), (BLOCK_M, 1))
    n2 = tl.reshape(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), (1, BLOCK_N))
    kb = tl.reshape(tl.arange(0, BLOCK_K), (BLOCK_K, 1))
    ka = tl.reshape(tl.arange(0, BLOCK_K), (1, BLOCK_K))
    mask_m = m2 < M
    mask_n = n2 < N

    a_ptrs = a_ptr + bi.to(tl.int64) * stride_ab + m2 * stride_am + ka * stride_ak
    b_ptrs = b_ptr + bi.to(tl.int64) * stride_bb + kb * stride_bk + n2 * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=mask_m & (ka < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(kb < k_rem) & mask_n, other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(c_ptr.dtype.element_ty)
    c_ptrs = c_ptr + bi.to(tl.int64) * stride_cb + m2 * stride_cm + n2 * stride_cn
    tl.store(c_ptrs, c, mask=mask_m & mask_n)


@triton.jit
def _bmm_gemv_kernel(
    a_ptr, b_ptr, c_ptr,
    M, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk,
    stride_cb, stride_cm,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Specialized N == 1 path: C[b, m] = sum_k A[b, m, k] * B[b, k].

    No tl.dot, so M/K may be < 16 (typical OFT block sizes). One program per
    (batch, BLOCK_M-row chunk)."""
    pid = tl.program_id(0)
    num_mb = tl.cdiv(M, BLOCK_M)
    bi = pid // num_mb
    mi = pid - bi * num_mb

    offs_m = mi * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    m2 = tl.reshape(offs_m, (BLOCK_M, 1))
    mask_m2 = m2 < M  # rank-2 row mask: keep every &-operand at the same rank

    a_base = a_ptr + bi.to(tl.int64) * stride_ab
    b_base = b_ptr + bi.to(tl.int64) * stride_bb

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        ka = tl.reshape(offs_k, (1, BLOCK_K))
        # (BLOCK_M, 1) * (1, BLOCK_K) broadcast -> (BLOCK_M, BLOCK_K).
        a = tl.load(a_base + m2 * stride_am + ka * stride_ak,
                    mask=mask_m2 & tl.reshape(offs_k < K, (1, BLOCK_K)), other=0.0)
        bv = tl.load(b_base + offs_k * stride_bk, mask=offs_k < K, other=0.0)
        # cast to fp32 before the multiply: Triton would otherwise compute bf16*bf16 in
        # bf16, while torch/cuBLAS accumulates bf16/fp16 matmuls in fp32.
        acc += tl.sum(a.to(tl.float32) * bv.to(tl.float32), axis=1)

    tl.store(c_ptr + bi.to(tl.int64) * stride_cb + offs_m * stride_cm,
             acc.to(c_ptr.dtype.element_ty), mask=mask_m)


@triton.jit
def _bmm_gemm_fused_kernel(
    a_table, b_table, c_ptr,
    M, N, K, batch, flat_numel,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk, stride_bn,
    stride_cb, stride_cm, stride_cn,
    DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """GEMM fused over a list of same-shape pairs (pointer tables, one launch).
    Outputs are slices of one flat buffer at offset t * flat_numel."""
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    tiles_per_t = batch * num_pid_m * num_pid_n
    t = pid // tiles_per_t
    tile = pid - t * tiles_per_t
    bi = tile // (num_pid_m * num_pid_n)
    tile2 = tile - bi * (num_pid_m * num_pid_n)
    pid_m = tile2 // num_pid_n
    pid_n = tile2 - pid_m * num_pid_n

    a_ptr = tl.load(a_table + t).to(tl.pointer_type(DTYPE))
    b_ptr = tl.load(b_table + t).to(tl.pointer_type(DTYPE))
    out_base = c_ptr + t.to(tl.int64) * flat_numel

    m2 = tl.reshape(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), (BLOCK_M, 1))
    n2 = tl.reshape(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), (1, BLOCK_N))
    kb = tl.reshape(tl.arange(0, BLOCK_K), (BLOCK_K, 1))
    ka = tl.reshape(tl.arange(0, BLOCK_K), (1, BLOCK_K))
    mask_m = m2 < M
    mask_n = n2 < N

    a_ptrs = a_ptr + bi.to(tl.int64) * stride_ab + m2 * stride_am + ka * stride_ak
    b_ptrs = b_ptr + bi.to(tl.int64) * stride_bb + kb * stride_bk + n2 * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=mask_m & (ka < k_rem), other=0.0)
        b = tl.load(b_ptrs, mask=(kb < k_rem) & mask_n, other=0.0)
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    c = acc.to(out_base.dtype.element_ty)
    c_ptrs = out_base + bi.to(tl.int64) * stride_cb + m2 * stride_cm + n2 * stride_cn
    tl.store(c_ptrs, c, mask=mask_m & mask_n)


@triton.jit
def _bmm_gemv_fused_kernel(
    a_table, b_table, c_ptr,
    M, K, batch, flat_numel,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bk,
    stride_cb, stride_cm,
    DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """N == 1 path fused over a list of same-shape pairs (pointer tables, one launch)."""
    pid = tl.program_id(0)
    num_mb = tl.cdiv(M, BLOCK_M)
    tiles_per_t = batch * num_mb
    t = pid // tiles_per_t
    tile = pid - t * tiles_per_t
    bi = tile // num_mb
    mi = tile - bi * num_mb

    a_ptr = tl.load(a_table + t).to(tl.pointer_type(DTYPE))
    b_ptr = tl.load(b_table + t).to(tl.pointer_type(DTYPE))
    out_base = c_ptr + t.to(tl.int64) * flat_numel

    offs_m = mi * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    m2 = tl.reshape(offs_m, (BLOCK_M, 1))
    mask_m2 = m2 < M  # rank-2 row mask: keep every &-operand at the same rank

    a_base = a_ptr + bi.to(tl.int64) * stride_ab
    b_base = b_ptr + bi.to(tl.int64) * stride_bb

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        offs_k = k + tl.arange(0, BLOCK_K)
        ka = tl.reshape(offs_k, (1, BLOCK_K))
        a = tl.load(a_base + m2 * stride_am + ka * stride_ak,
                    mask=mask_m2 & tl.reshape(offs_k < K, (1, BLOCK_K)), other=0.0)
        bv = tl.load(b_base + offs_k * stride_bk, mask=offs_k < K, other=0.0)
        acc += tl.sum(a.to(tl.float32) * bv.to(tl.float32), axis=1)  # fp32 products/accumulation

    tl.store(out_base + bi.to(tl.int64) * stride_cb + offs_m * stride_cm,
             acc.to(out_base.dtype.element_ty), mask=mask_m)


@triton.jit
def _bmm_grouped_gemm_kernel(
    a_table, b_table, c_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Grouped persistent GEMM over a list of pairs with *different* shapes.

    One fixed grid of NUM_SM CTAs; each CTA walks the group list on device (tutorial
    grouped-GEMM pattern). Per-group meta row (int32, 13 values):
      B, M, N, K, stride_ab, stride_am, stride_ak,
      stride_bb, stride_bk, stride_bn, stride_cb, stride_cm, stride_cn.
    Tile sizes are constexpr (sized from the max dims across groups); per-group masks
    handle ragged edges, so groups may differ in shape and strides freely."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 13
        B = tl.load(mb + 0)
        M = tl.load(mb + 1)
        N = tl.load(mb + 2)
        K = tl.load(mb + 3)
        stride_ab = tl.load(mb + 4)
        stride_am = tl.load(mb + 5)
        stride_ak = tl.load(mb + 6)
        stride_bb = tl.load(mb + 7)
        stride_bk = tl.load(mb + 8)
        stride_bn = tl.load(mb + 9)
        stride_cb = tl.load(mb + 10)
        stride_cm = tl.load(mb + 11)
        stride_cn = tl.load(mb + 12)

        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_tiles = B * num_pid_m * num_pid_n

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            a_ptr = tl.load(a_table + g).to(tl.pointer_type(DTYPE))
            b_ptr = tl.load(b_table + g).to(tl.pointer_type(DTYPE))
            c_ptr = tl.load(c_table + g).to(tl.pointer_type(DTYPE))

            tile = tile_idx - last_end
            bi = tile // (num_pid_m * num_pid_n)
            tile2 = tile - bi * (num_pid_m * num_pid_n)
            pid_m = tile2 // num_pid_n
            pid_n = tile2 - pid_m * num_pid_n

            m2 = tl.reshape(pid_m * BLOCK_M + tl.arange(0, BLOCK_M), (BLOCK_M, 1))
            n2 = tl.reshape(pid_n * BLOCK_N + tl.arange(0, BLOCK_N), (1, BLOCK_N))
            kb = tl.reshape(tl.arange(0, BLOCK_K), (BLOCK_K, 1))
            ka = tl.reshape(tl.arange(0, BLOCK_K), (1, BLOCK_K))
            mask_m = m2 < M
            mask_n = n2 < N

            a_ptrs = a_ptr + bi.to(tl.int64) * stride_ab + m2 * stride_am + ka * stride_ak
            b_ptrs = b_ptr + bi.to(tl.int64) * stride_bb + kb * stride_bk + n2 * stride_bn

            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for k in range(0, tl.cdiv(K, BLOCK_K)):
                k_rem = K - k * BLOCK_K
                a = tl.load(a_ptrs, mask=mask_m & (ka < k_rem), other=0.0)
                b = tl.load(b_ptrs, mask=(kb < k_rem) & mask_n, other=0.0)
                acc = tl.dot(a, b, acc, input_precision="ieee")
                a_ptrs += BLOCK_K * stride_ak
                b_ptrs += BLOCK_K * stride_bk

            c = acc.to(c_ptr.dtype.element_ty)
            c_ptrs = c_ptr + bi.to(tl.int64) * stride_cb + m2 * stride_cm + n2 * stride_cn
            tl.store(c_ptrs, c, mask=mask_m & mask_n)

            tile_idx += NUM_SM
        last_end += num_tiles


@triton.jit
def _bmm_grouped_gemv_kernel(
    a_table, b_table, c_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """Grouped persistent N == 1 path over a list of pairs with *different* shapes.

    Per-group meta row (int32, 10 values):
      B, M, K, stride_ab, stride_am, stride_ak, stride_bb, stride_bk,
      stride_cb, stride_cm.
    No tl.dot, so M/K may be < 16 (typical OFT block sizes)."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 10
        B = tl.load(mb + 0)
        M = tl.load(mb + 1)
        K = tl.load(mb + 2)
        stride_ab = tl.load(mb + 3)
        stride_am = tl.load(mb + 4)
        stride_ak = tl.load(mb + 5)
        stride_bb = tl.load(mb + 6)
        stride_bk = tl.load(mb + 7)
        stride_cb = tl.load(mb + 8)
        stride_cm = tl.load(mb + 9)

        num_mb = tl.cdiv(M, BLOCK_M)
        num_tiles = B * num_mb

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            a_ptr = tl.load(a_table + g).to(tl.pointer_type(DTYPE))
            b_ptr = tl.load(b_table + g).to(tl.pointer_type(DTYPE))
            c_ptr = tl.load(c_table + g).to(tl.pointer_type(DTYPE))

            tile = tile_idx - last_end
            bi = tile // num_mb
            mi = tile - bi * num_mb

            offs_m = mi * BLOCK_M + tl.arange(0, BLOCK_M)
            mask_m = offs_m < M
            m2 = tl.reshape(offs_m, (BLOCK_M, 1))
            mask_m2 = m2 < M  # rank-2 row mask: keep every &-operand at the same rank

            a_base = a_ptr + bi.to(tl.int64) * stride_ab
            b_base = b_ptr + bi.to(tl.int64) * stride_bb

            acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for k in range(0, K, BLOCK_K):
                offs_k = k + tl.arange(0, BLOCK_K)
                ka = tl.reshape(offs_k, (1, BLOCK_K))
                a = tl.load(a_base + m2 * stride_am + ka * stride_ak,
                            mask=mask_m2 & tl.reshape(offs_k < K, (1, BLOCK_K)), other=0.0)
                bv = tl.load(b_base + offs_k * stride_bk, mask=offs_k < K, other=0.0)
                # fp32 products/accumulation (see AGENTS.md: no fp16/bf16 elementwise math)
                acc += tl.sum(a.to(tl.float32) * bv.to(tl.float32), axis=1)

            tl.store(c_ptr + bi.to(tl.int64) * stride_cb + offs_m * stride_cm,
                     acc.to(c_ptr.dtype.element_ty), mask=mask_m)

            tile_idx += NUM_SM
        last_end += num_tiles


# ----------------------------------------------------------------------------- helpers

def _bmm_ok(a: torch.Tensor, b: torch.Tensor) -> bool:
    """True when the pair can be handled by the Triton kernels."""
    return (
        a.is_cuda and b.is_cuda and a.device == b.device
        and not a.is_complex() and not b.is_complex()
        and a.dtype in _BMM_DTYPES and a.dtype == b.dtype
        and a.dim() == 3 and b.dim() == 3
    )


def _pair_ok(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Shape compatibility check (a is (B, M, K), b must be (B, K, N))."""
    return (
        _bmm_ok(a, b)
        and a.shape[0] == b.shape[0]
        and a.shape[2] == b.shape[1]
        and min(a.shape[0], a.shape[1], a.shape[2], b.shape[2]) > 0
    )


def _gemm_blocks(M: int, N: int, K: int) -> tuple[int, int, int]:
    # tl.dot requires >= 16 per dim; keep tiles small (these matrices are tiny).
    bm = min(32, max(16, triton.next_power_of_2(M)))
    bn = min(32, max(16, triton.next_power_of_2(N)))
    bk = min(32, max(16, triton.next_power_of_2(K)))
    return bm, bn, bk


def _gemv_blocks(M: int, K: int) -> tuple[int, int]:
    bm = min(64, triton.next_power_of_2(M))
    bk = min(64, triton.next_power_of_2(K))
    while bm * bk > 4096:  # keep the fp32 tile within register budget
        bk = max(8, bk // 2)
    return bm, bk


def _launch(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> None:
    B, M, K = a.shape
    N = b.shape[2]
    if N == 1:
        bm, bk = _gemv_blocks(M, K)
        _bmm_gemv_kernel[(B * triton.cdiv(M, bm),)](
            a, b, c, M, K,
            a.stride(0), a.stride(1), a.stride(2),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            BLOCK_M=bm, BLOCK_K=bk, num_warps=4,
        )
    else:
        bm, bn, bk = _gemm_blocks(M, N, K)
        _bmm_gemm_kernel[(B * triton.cdiv(M, bm) * triton.cdiv(N, bn),)](
            a, b, c, M, N, K,
            a.stride(0), a.stride(1), a.stride(2),
            b.stride(0), b.stride(1), b.stride(2),
            c.stride(0), c.stride(1), c.stride(2),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
        )


def _grouped_bmm(
    a_tensors: list[torch.Tensor],
    b_tensors: list[torch.Tensor],
) -> list[torch.Tensor]:
    """One grouped persistent launch per GEMM/GEMV class over pairs that may have
    *different* shapes/strides (same dtype/device). Returns one output per pair."""
    outs: list[torch.Tensor] = [None] * len(a_tensors)
    gemv_idx = [j for j, b in enumerate(b_tensors) if b.shape[2] == 1]
    gemm_idx = [j for j, b in enumerate(b_tensors) if b.shape[2] != 1]

    for idxs, kernel in ((gemv_idx, _bmm_grouped_gemv_kernel),
                         (gemm_idx, _bmm_grouped_gemm_kernel)):
        if not idxs:
            continue
        a_list = [a_tensors[j] for j in idxs]
        b_list = [b_tensors[j] for j in idxs]
        device = a_list[0].device
        dtype = a_list[0].dtype
        n = len(idxs)

        meta_rows: list[list[int]] = []
        for j, (a, b) in zip(idxs, zip(a_list, b_list)):
            B, M, K = a.shape
            N = b.shape[2]
            c = torch.empty((B, M, N), device=device, dtype=dtype)
            outs[j] = c
            if kernel is _bmm_grouped_gemv_kernel:
                # N == 1: meta row = B, M, K, a-strides, b-strides, c-strides (10)
                meta_rows.append([
                    B, M, K,
                    a.stride(0), a.stride(1), a.stride(2),
                    b.stride(0), b.stride(1),
                    c.stride(0), c.stride(1),
                ])
            else:
                # meta row = B, M, N, K, a/b/c strides (13)
                meta_rows.append([
                    B, M, N, K,
                    a.stride(0), a.stride(1), a.stride(2),
                    b.stride(0), b.stride(1), b.stride(2),
                    c.stride(0), c.stride(1), c.stride(2),
                ])

        meta = _get_meta_table(meta_rows, device)
        a_table = _get_x_table([a.data_ptr() for a in a_list], device, dtype)
        b_table = _get_x_table([b.data_ptr() for b in b_list], device, dtype)
        c_table = _get_x_table([outs[j].data_ptr() for j in idxs], device, dtype)

        if kernel is _bmm_grouped_gemv_kernel:
            Ms = [a.shape[1] for a in a_list]
            Ks = [a.shape[2] for a in a_list]
            bm = min(64, triton.next_power_of_2(max(Ms)))
            bk = min(64, triton.next_power_of_2(max(Ks)))
            while bm * bk > 4096:  # keep the fp32 tile within register budget
                bk = max(8, bk // 2)
            kwargs = {"BLOCK_M": bm, "BLOCK_K": bk}
        else:
            Ms = [a.shape[1] for a in a_list]
            Ns = [b.shape[2] for b in b_list]
            Ks = [a.shape[2] for a in a_list]
            bm = min(32, max(16, triton.next_power_of_2(max(Ms))))
            bn = min(32, max(16, triton.next_power_of_2(max(Ns))))
            bk = min(32, max(16, triton.next_power_of_2(max(Ks))))
            kwargs = {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}

        kernel[(num_sms(device),)](
            a_table, b_table, c_table, meta, n,
            NUM_SM=num_sms(device), DTYPE=_BMM_TL_DTYPES[dtype],
            num_warps=4, **kwargs,
        )
    return outs


# ----------------------------------------------------------------------------- public API

def triton_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    ``torch.bmm`` with a fused Triton kernel.

    Falls back to ``torch.bmm`` for CPU / fp64 / complex inputs, non-3-D tensors,
    incompatible or empty shapes. Strided inputs (e.g. ``G.mT``) are consumed as-is.
    """
    if not _pair_ok(a, b):
        return torch.bmm(a, b)

    B, M, K = a.shape
    N = b.shape[2]
    c = torch.empty((B, M, N), device=a.device, dtype=a.dtype)
    _launch(a, b, c)
    return c


def triton_foreach_bmm(
    a_list: list[torch.Tensor],
    b_list: list[torch.Tensor],
) -> list[torch.Tensor]:
    """
    ``torch._foreach_bmm``-style list API (which does not exist in torch).

    Pairs sharing shape/strides/dtype/device are grouped; each group with >1 member is
    multiplied with a single fused kernel launch (device-side pointer tables). When the
    valid pairs span multiple distinct shapes/strides, they instead fuse into one
    grouped persistent launch per (dtype, device) (heterogeneous-shape support; see
    ``fh_grouped``). Groups of one, and pairs Triton cannot handle, fall back to
    ``torch.bmm``.
    """
    if not a_list:
        return []
    if len(a_list) != len(b_list):
        raise RuntimeError(
            f"triton_foreach_bmm: list lengths differ ({len(a_list)} vs {len(b_list)})"
        )

    results: list[torch.Tensor] = [None] * len(a_list)

    # ---- group pairs by (shape, strides, dtype, device) ----------------------
    def key(i: int):
        a, b = a_list[i], b_list[i]
        return (tuple(a.shape), a.stride(), tuple(b.shape), b.stride(),
                a.dtype, a.device)

    groups: dict = {}
    for i, (a, b) in enumerate(zip(a_list, b_list)):
        if not _pair_ok(a, b):
            results[i] = torch.bmm(a, b)  # surfaces shape/device errors like torch
            continue
        groups.setdefault(key(i), []).append(i)

    if len(groups) > 1:
        # ---- heterogeneous shapes: grouped persistent launches ------------------
        # One grouped launch per (dtype, device) bucket over all valid members.
        buckets: dict = {}
        for k, members in groups.items():
            buckets.setdefault((k[-2], k[-1]), []).extend(members)
        for (_, _), members in buckets.items():
            if len(members) == 1:
                i = members[0]
                a, b = a_list[i], b_list[i]
                c = torch.empty((a.shape[0], a.shape[1], b.shape[2]),
                                device=a.device, dtype=a.dtype)
                _launch(a, b, c)
                results[i] = c
                continue
            outs = _grouped_bmm([a_list[i] for i in members],
                                [b_list[i] for i in members])
            for j, i in enumerate(members):
                results[i] = outs[j]
        return results

    for k, members in groups.items():
        i0 = members[0]
        a0, b0 = a_list[i0], b_list[i0]
        B, M, K = a0.shape
        N = b0.shape[2]
        dtype = a0.dtype
        device = a0.device

        if len(members) == 1:
            c = torch.empty((B, M, N), device=device, dtype=dtype)
            _launch(a0, b0, c)
            results[i0] = c
            continue

        # ---- fused multi-pair launch via device pointer tables ---------------
        # One flat output buffer; each pair's result is a contiguous slice at
        # offset t * flat_numel, so only the input pointers need device tables.
        n = len(members)
        flat_numel = B * M * N
        flat_buf = torch.empty(n * flat_numel, device=device, dtype=dtype)
        a_table = _get_x_table([a_list[i].data_ptr() for i in members], device, dtype)
        b_table = _get_x_table([b_list[i].data_ptr() for i in members], device, dtype)
        tl_dtype = _BMM_TL_DTYPES[dtype]

        if N == 1:
            bm, bk = _gemv_blocks(M, K)
            _bmm_gemv_fused_kernel[(n * B * triton.cdiv(M, bm),)](
                a_table, b_table, flat_buf, M, K, B, flat_numel,
                a0.stride(0), a0.stride(1), a0.stride(2),
                b0.stride(0), b0.stride(1),
                M, 1,  # per-member output is contiguous (B, M, 1): stride_cb=M, stride_cm=1
                DTYPE=tl_dtype, BLOCK_M=bm, BLOCK_K=bk, num_warps=4,
            )
        else:
            bm, bn, bk = _gemm_blocks(M, N, K)
            _bmm_gemm_fused_kernel[(n * B * triton.cdiv(M, bm) * triton.cdiv(N, bn),)](
                a_table, b_table, flat_buf, M, N, K, B, flat_numel,
                a0.stride(0), a0.stride(1), a0.stride(2),
                b0.stride(0), b0.stride(1), b0.stride(2),
                M * N, N, 1,  # per-member output is contiguous (B, M, N)
                DTYPE=tl_dtype, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=4,
            )

        for t_i, i in enumerate(members):
            results[i] = flat_buf[t_i * flat_numel:(t_i + 1) * flat_numel].view(B, M, N)

    return results