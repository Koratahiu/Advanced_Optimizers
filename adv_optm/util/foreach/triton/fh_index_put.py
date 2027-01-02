"""Grouped Triton scatter/gather for the OFT G/Q build: packed (batch, n_el)
updates <-> (batch, block, block) blocks at the upper-triangular (rows, cols)
positions -- one persistent launch per dtype bucket instead of one
`index_put_`/advanced-index per tensor. Scatter destinations must be zeroed by
the caller (``torch._foreach_zero_`` on ``torch.empty`` allocations); both
kernels are idempotent (re-running writes identical values), so the autotuner
needs no restore hook. CUDA only."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ... import scaled_optm
from .fh_grouped import _autotune_do_bench, _grouped_configs, _get_meta_table, num_sms
from .fh_norm import _get_x_table

__all__ = ["triton_foreach_index_put_", "triton_foreach_index_gather_"]

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
    torch.float64: tl.float64,
}


@triton.autotune(
    _grouped_configs(), key=["G"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _index_put_grouped_kernel(
    src_table, dst_table, meta, rows_ptr, cols_ptr,
    block_size, G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Grouped persistent scatter; int32 meta: [batch, n_el] per group.
    One tile = one (batch row, k-chunk); the triu rows/cols are shared
    across all groups (same block_size)."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 2
        batch = tl.load(mb + 0)
        n_el = tl.load(mb + 1)

        num_k = tl.cdiv(n_el, BLOCK_K)
        num_tiles = batch * num_k

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            local = tile_idx - last_end
            b = local // num_k
            kc = local - b * num_k

            k_off = kc * BLOCK_K + tl.arange(0, BLOCK_K)
            mask_k = k_off < n_el
            r = tl.load(rows_ptr + k_off, mask=mask_k, other=0).to(tl.int32)
            c = tl.load(cols_ptr + k_off, mask=mask_k, other=0).to(tl.int32)

            src_ptr = tl.load(src_table + g).to(tl.pointer_type(DTYPE))
            dst_ptr = tl.load(dst_table + g).to(tl.pointer_type(DTYPE))
            val = tl.load(src_ptr + b.to(tl.int64) * n_el + k_off, mask=mask_k)
            tl.store(dst_ptr + b.to(tl.int64) * (block_size * block_size)
                     + r.to(tl.int64) * block_size + c, val, mask=mask_k)

            tile_idx += NUM_SM
        last_end += num_tiles


def triton_foreach_index_put_(dsts: list[torch.Tensor], srcs: list[torch.Tensor],
                              block_size: int) -> None:
    """Scatter each packed ``srcs[i]`` (batch, n_el) into the zeroed
    ``dsts[i]`` (batch, block_size, block_size) at (rows, cols), in place.
    ``n_el = block_size * (block_size - 1) // 2``; srcs and dsts must be
    contiguous, pairwise shape-matched, and share one block_size. One
    persistent launch per dtype bucket."""
    assert len(dsts) == len(srcs)
    buckets: dict = {}
    for i, (d, s) in enumerate(zip(dsts, srcs)):
        assert d.dim() == 3 and d.shape[1] == d.shape[2] == block_size, d.shape
        assert s.dim() == 2 and s.shape[0] == d.shape[0] and s.is_contiguous()
        assert s.shape[1] == block_size * (block_size - 1) // 2, s.shape
        assert d.is_contiguous() and s.dtype == d.dtype
        buckets.setdefault(s.dtype, []).append(i)

    for dtype, idxs in buckets.items():
        device = dsts[idxs[0]].device
        rows, cols, _ = scaled_optm.get_cached_structural_tensors(block_size, 1, device)
        src_table = _get_x_table([srcs[i].data_ptr() for i in idxs], device, dtype)
        dst_table = _get_x_table([dsts[i].data_ptr() for i in idxs], device, dtype)
        meta = _get_meta_table(
            [[dsts[i].shape[0], srcs[i].shape[1]] for i in idxs], device)
        BLOCK_K = min(1024, triton.next_power_of_2(max(srcs[i].shape[1] for i in idxs)))
        _index_put_grouped_kernel[(num_sms(device),)](
            src_table, dst_table, meta, rows, cols, block_size, len(idxs),
            NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype], BLOCK_K=BLOCK_K,
        )


@triton.autotune(
    _grouped_configs(), key=["G"], do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _index_gather_grouped_kernel(
    src_table, dst_table, meta, rows_ptr, cols_ptr,
    block_size, G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Grouped persistent gather; int32 meta: [batch, n_el] per group.
    One tile = one (batch row, k-chunk); the triu rows/cols are shared
    across all groups (same block_size)."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        mb = meta + g * 2
        batch = tl.load(mb + 0)
        n_el = tl.load(mb + 1)

        num_k = tl.cdiv(n_el, BLOCK_K)
        num_tiles = batch * num_k

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            local = tile_idx - last_end
            b = local // num_k
            kc = local - b * num_k

            k_off = kc * BLOCK_K + tl.arange(0, BLOCK_K)
            mask_k = k_off < n_el
            r = tl.load(rows_ptr + k_off, mask=mask_k, other=0).to(tl.int32)
            c = tl.load(cols_ptr + k_off, mask=mask_k, other=0).to(tl.int32)

            src_ptr = tl.load(src_table + g).to(tl.pointer_type(DTYPE))
            dst_ptr = tl.load(dst_table + g).to(tl.pointer_type(DTYPE))
            val = tl.load(dst_ptr + b.to(tl.int64) * (block_size * block_size)
                          + r.to(tl.int64) * block_size + c, mask=mask_k)
            tl.store(src_ptr + b.to(tl.int64) * n_el + k_off, val, mask=mask_k)

            tile_idx += NUM_SM
        last_end += num_tiles


def triton_foreach_index_gather_(dsts: list[torch.Tensor], srcs: list[torch.Tensor],
                                 block_size: int) -> None:
    """Gather the upper-triangular (rows, cols) entries of each ``srcs[i]``
    (batch, block_size, block_size) block into the packed ``dsts[i]``
    (batch, n_el), in place -- the inverse of ``triton_foreach_index_put_``.
    ``n_el = block_size * (block_size - 1) // 2``; both sides must be
    contiguous, pairwise shape-matched, and share one block_size. One
    persistent launch per dtype bucket."""
    assert len(dsts) == len(srcs)
    buckets: dict = {}
    for i, (d, s) in enumerate(zip(dsts, srcs)):
        assert d.dim() == 3 and d.shape[1] == d.shape[2] == block_size, d.shape
        assert s.dim() == 2 and s.shape[0] == d.shape[0] and s.is_contiguous()
        assert s.shape[1] == block_size * (block_size - 1) // 2, s.shape
        assert d.is_contiguous() and s.dtype == d.dtype
        buckets.setdefault(s.dtype, []).append(i)

    for dtype, idxs in buckets.items():
        device = dsts[idxs[0]].device
        rows, cols, _ = scaled_optm.get_cached_structural_tensors(block_size, 1, device)
        src_table = _get_x_table([srcs[i].data_ptr() for i in idxs], device, dtype)
        dst_table = _get_x_table([dsts[i].data_ptr() for i in idxs], device, dtype)
        meta = _get_meta_table(
            [[dsts[i].shape[0], srcs[i].shape[1]] for i in idxs], device)
        BLOCK_K = min(1024, triton.next_power_of_2(max(srcs[i].shape[1] for i in idxs)))
        _index_gather_grouped_kernel[(num_sms(device),)](
            src_table, dst_table, meta, rows, cols, block_size, len(idxs),
            NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype], BLOCK_K=BLOCK_K,
        )
