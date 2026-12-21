"""Shared per-tensor dtype-cast helper for the foreach paths."""

from __future__ import annotations

import torch


def _foreach_cast_to(ts: list[torch.Tensor], dtypes: list[torch.dtype]) -> list[torch.Tensor]:
    """
    Per-tensor dtype cast via a single ``torch._foreach_copy_`` launch,
    mirroring ``[t.to(d) for t, d in zip(ts, dtypes)]``: tensors whose dtype
    already matches are returned as-is (no copy), exactly like ``.to()``.

    Faster than the per-tensor ``.to()`` loop on lists of small tensors
    (measured ~2x for a dozen 256x256-class fp32->bf16 casts: one multi-tensor
    kernel launch instead of one launch per tensor). Destination buffers use
    ``torch.empty_like`` (preserve_format), so a strided source (e.g. an ``mT``
    view) yields a stride-preserving copy -- values are bitwise identical to
    ``.to()`` but the layout of transposed inputs is kept.
    """
    idx = [i for i, (t, d) in enumerate(zip(ts, dtypes)) if t.dtype != d]
    if not idx:
        return list(ts)
    bufs = torch._foreach_copy_(
        [torch.empty_like(ts[i], dtype=dtypes[i]) for i in idx],
        [ts[i] for i in idx],
    )
    out = list(ts)
    for i, x in zip(idx, bufs):
        out[i] = x
    return out


def _foreach_upcast_grads_for_precision(
    grads: list[torch.Tensor], group: dict
) -> list[torch.Tensor]:
    """
    Mirror of ``state_util.upcast_grad_for_precision`` for the foreach paths.
    """
    if group.get('state_precision', 'auto') == 'fp32':
        return _foreach_cast_to(grads, [torch.float32] * len(grads))
    return grads
