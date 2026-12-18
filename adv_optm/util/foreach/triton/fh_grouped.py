"""Shared helpers for the grouped (heterogeneous-shape) persistent Triton kernels.

The ``triton_foreach_*`` entry points fuse every list -- same-shape or not -- with
grouped persistent launches, modeled on the Triton grouped-GEMM tutorial
(https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html):

  * a fixed number of CTAs (``num_sms(device)``) is launched;
  * per-group sizes / strides live in a device-side int32 metadata table
    (``_get_meta_table``), next to the pointer tables (``_get_x_table``);
  * each CTA walks the group list on device, computes ``num_tiles`` from the loaded
    metadata, and picks up tiles striding by ``NUM_SM`` -- so shapes may differ freely
    between groups while the tile sizes stay ``tl.constexpr`` (chosen from the max
    dimension across the bucket; per-group masks handle ragged edges).

Single-element lists (and single-member buckets) route to the dedicated
single-tensor kernels instead of paying the persistent-scan overhead.

These helpers are internal; the public surface stays the ``triton_foreach_*`` APIs.
"""

from __future__ import annotations

from collections import OrderedDict

import torch

_NUM_SM_CACHE: dict = {}


def num_sms(device) -> int:
    """Physical SM count of ``device`` (cached); the persistent-kernel grid size."""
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
    """Device int32 ``[G, S]`` table of per-group sizes/strides, cached by contents.

    int32 (like the tutorial's g_sizes/g_lds) keeps ``last_end``/``num_tiles`` int32 in
    the persistent-scan kernels -- Triton rejects loop-carried variables whose type
    changes across iterations. torch raises on overflow rather than truncating."""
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