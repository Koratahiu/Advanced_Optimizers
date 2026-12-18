"""Shared grouping helper for the foreach optimizer step functions."""

from __future__ import annotations

from typing import Any

import torch


def group_by_device_dtype(params: list[torch.Tensor], *lists: list[Any] | None) -> dict:
    """
    Groups parallel per-param lists into buckets keyed by (device, dtype),
    mirroring torch._foreach_'s requirement that one list shares a single
    device/dtype.

    ``params`` supplies the keys AND is returned as the first bucket (so the
    caller can unpack ``(g_params, *g_lists)``); every entry of ``*lists``
    must be aligned with ``params`` (or ``None``, treated as an all-None
    list). Buckets preserve parameter order.
    """
    groups: dict[tuple[torch.device, torch.dtype], list[list]] = {}
    for i, p in enumerate(params):
        key = (p.device, p.dtype)
        if key not in groups:
            groups[key] = [[] for _ in range(len(lists) + 1)]
        groups[key][0].append(p)
        for lst, bucket in zip(lists, groups[key][1:]):
            bucket.append(lst[i] if lst is not None else None)
    return groups