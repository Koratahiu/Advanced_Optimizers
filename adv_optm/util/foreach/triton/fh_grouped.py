"""Grouped persistent Triton helpers: fixed NUM_SM grid, int32 device meta table (keeps last_end/num_tiles int32 -- Triton rejects type-changing loop-carried vars), pointer tables. Single-member buckets use single-tensor kernels."""

from __future__ import annotations

from collections import OrderedDict

import torch
import triton.language as tl

def _acc_dtype(dtype: torch.dtype):
    """Accumulation dtype: fp64 for fp64 inputs, fp32 otherwise (matches torch CUDA)."""
    return tl.float64 if dtype == torch.float64 else tl.float32


def _dim_out_shape(x: torch.Tensor, d: int) -> list[int]:
    """Shape with dim d collapsed to 1 (keepdim output shape)."""
    out = list(x.shape)
    out[d] = 1
    return out


_NUM_SM_CACHE: dict = {}


def num_sms(device) -> int:
    """Physical SM count of device (cached); persistent-kernel grid size."""
    if device not in _NUM_SM_CACHE:
        _NUM_SM_CACHE[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SM_CACHE[device]


# Device metadata-table cache (sizes / strides per group). Same rationale as
# _PTR_TABLE_CACHE in fh_norm: keyed by exact contents, the table stores values rather
# than references, and optimizer shape lists are stable across steps, so a cached table
# is only ever reused for the identical (device, rows) request -- always correct -- and
# the per-call H2D copy disappears in steady-state loops.
_META_TABLE_CACHE: OrderedDict = OrderedDict()
_META_TABLE_CACHE_MAX = 64


def _get_meta_table(rows: list[list[int]], device) -> torch.Tensor:
    """Device int32 [G, S] per-group sizes/strides, cached by contents (int32 keeps last_end/num_tiles int32; torch raises on overflow)."""
    key = (device, tuple(tuple(r) for r in rows))
    tab = _META_TABLE_CACHE.get(key)
    if tab is None:
        tab = torch.tensor(rows, device=device, dtype=torch.int32)
        _META_TABLE_CACHE[key] = tab
        if len(_META_TABLE_CACHE) > _META_TABLE_CACHE_MAX:
            _META_TABLE_CACHE.popitem(last=False)
    else:
        _META_TABLE_CACHE.move_to_end(key)
    return tab