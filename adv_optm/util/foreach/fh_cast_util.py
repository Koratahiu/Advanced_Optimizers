"""Shared per-tensor dtype-cast helper for the foreach paths."""

from __future__ import annotations

import torch


def _foreach_cast_to(ts: list[torch.Tensor] | tuple[torch.Tensor, ...], dtypes: list[torch.dtype]) -> list[torch.Tensor] | tuple[torch.Tensor, ...]:
    """Per-tensor dtype cast via one torch._foreach_copy_ launch; dtype-matching tensors returned as-is (like .to()); empty_like preserves strides."""
    idx = [i for i, (t, d) in enumerate(zip(ts, dtypes)) if t.dtype != d]
    if not idx:
        return ts
    bufs = torch._foreach_copy_(
        [torch.empty_like(ts[i], dtype=dtypes[i]) for i in idx],
        [ts[i] for i in idx],
    )
    out = [t for t in ts]
    for i, x in zip(idx, bufs):
        out[i] = x
    return out


def _foreach_upcast_grads_for_precision(
    grads: list[torch.Tensor], group: dict
) -> list[torch.Tensor]:
    """Mirror of state_util.upcast_grad_for_precision for foreach paths."""
    if group.get('state_precision', 'auto') == 'fp32':
        return _foreach_cast_to(grads, [torch.float32] * len(grads))
    return grads
