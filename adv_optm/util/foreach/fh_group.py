"""Shared grouping helper for the foreach optimizer step functions."""

from __future__ import annotations

from typing import Any

import torch


def group_by_device_dtype(params: list[torch.Tensor], *lists: list[Any] | None) -> dict:
    """Bucket parallel per-param lists by (device, dtype); params is the first bucket, lists aligned with params (None -> all-None). Order preserved."""
    groups: dict[tuple[torch.device, torch.dtype], list[list]] = {}
    for i, p in enumerate(params):
        key = (p.device, p.dtype)
        if key not in groups:
            groups[key] = [[] for _ in range(len(lists) + 1)]
        groups[key][0].append(p)
        for lst, bucket in zip(lists, groups[key][1:]):
            bucket.append(lst[i] if lst is not None else None)
    return groups