"""Fused tensor-beta2 second-moment update: v = beta2 * v + (1 - beta2) * g * g.

One grouped launch, no `scaled` temp (the torch chain materializes
`grad * (1 - beta2)` first). beta2 broadcasts per row (shape (R, 1)) or per
column (shape (1, C)); intermediates round to the storage dtype after each
step, mirroring `mul_` + `addcmul_(grad, grad * (1 - beta2))`. In-place on
`vs` via pointer tables (restore hooks for autotune re-runs)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _RestoreState, _acc_dtype, _autotune_do_bench, _elem_configs, _get_meta_table, num_sms
from .fh_norm import _TL_DTYPE, _get_x_table

__all__ = ["triton_foreach_beta2_update_"]


# In-place via pointer tables: restore `vs` around every config trial.
_BETA2_STATE = _RestoreState()


@triton.autotune(
    _elem_configs(), key=["G", "DTYPE", "CDTYPE", "ROW_BETA", "SCALAR_BETA"],
    pre_hook=_BETA2_STATE.pre, post_hook=_BETA2_STATE.post,
    do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _beta2_grouped_kernel(
    v_table, g_table, b_table, meta,
    G,
    NUM_SM: tl.constexpr,
    DTYPE: tl.constexpr,
    CDTYPE: tl.constexpr,
    ROW_BETA: tl.constexpr,
    SCALAR_BETA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Grouped persistent beta2 update over 2-D tensors. Meta (int32):
    [numel, rows, cols]. beta2 table entries are fp32 pointers."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        numel = tl.load(meta + g * 3)
        rows = tl.load(meta + g * 3 + 1)
        cols = tl.load(meta + g * 3 + 2)
        num_tiles = (numel + BLOCK - 1) // BLOCK

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            v_ptr = tl.load(v_table + g).to(tl.pointer_type(DTYPE))
            g_ptr = tl.load(g_table + g).to(tl.pointer_type(DTYPE))
            b_ptr = tl.load(b_table + g).to(tl.pointer_type(tl.float32))

            off = (tile_idx - last_end).to(tl.int64) * BLOCK
            offs = off + tl.arange(0, BLOCK)
            m = offs < numel

            if SCALAR_BETA:
                # 0-dim beta2 (scalar layers, 1-D params): one element
                # broadcast to the whole tile.
                b = tl.load(b_ptr)
            elif ROW_BETA:
                b = tl.load(b_ptr + offs // cols, mask=m, other=0.0)
            else:
                b = tl.load(b_ptr + offs % cols, mask=m, other=0.0)
            gv = tl.load(g_ptr + offs, mask=m, other=0.0)
            v = tl.load(v_ptr + offs, mask=m, other=0.0)

            # round to storage dtype after each torch step: mul_(beta2),
            # then grad * (1 - beta2), then addcmul (value=1)
            v = (v.to(CDTYPE) * b).to(DTYPE)
            gs = (gv.to(CDTYPE) * (1.0 - b)).to(DTYPE)
            out = (v.to(CDTYPE) + gv.to(CDTYPE) * gs.to(CDTYPE)).to(DTYPE)

            tl.store(v_ptr + offs, out, mask=m)

            tile_idx += NUM_SM
        last_end += num_tiles


def triton_foreach_beta2_update_(
    vs: list[torch.Tensor],
    grads: list[torch.Tensor],
    beta2s: list[torch.Tensor],
) -> None:
    """Fused ``v = beta2 * v + (1 - beta2) * g * g`` for tensor beta2s.

    Lists index-aligned; grads/vs are contiguous and dtype-matched per
    tensor (1-D or 2-D); beta2s are fp32 tensors of shape (R, 1), (1, C),
    or 0-dim (scalar layers / 1-D params). Only the safety fallback
    (CPU / non-contig / dtype mismatch) uses the torch chain: ``mul_`` +
    ``addcmul_(grad, grad * (1 - beta2))``.
    """
    if not vs:
        return
    buckets: dict = {}
    fallback = []
    for j, (v, g, b) in enumerate(zip(vs, grads, beta2s)):
        if (v.dtype != g.dtype or not v.is_cuda or not v.is_contiguous()
                or not g.is_contiguous() or b.dim() not in (0, 2)
                or b.dtype != torch.float32):
            fallback.append(j)
            continue
        buckets.setdefault((v.device, v.dtype), []).append(j)

    for j in fallback:
        vs[j].mul_(beta2s[j])
        vs[j].addcmul_(grads[j], grads[j] * (1.0 - beta2s[j]))

    def _regime(b):
        # (scalar, row_beta): 0-dim / (1, 1) beta2 is a single broadcast
        # element; (R, 1) indexes by row; (1, C) indexes by column.
        if b.dim() == 0 or b.shape == (1, 1):
            return (True, False)
        return (False, b.shape[1] == 1)

    for members in buckets.values():
        device = vs[members[0]].device
        dtype = vs[members[0]].dtype
        for scalar_beta, row_beta in ((True, False), (False, True), (False, False)):
            sub = [j for j in members if _regime(beta2s[j]) == (scalar_beta, row_beta)]
            if not sub:
                continue
            # 1-D tensors enter as rows=1, cols=numel (scalar beta2 only).
            meta = _get_meta_table(
                [[vs[j].numel(),
                  vs[j].shape[0] if vs[j].dim() == 2 else 1,
                  vs[j].shape[-1]] for j in sub], device)
            v_table = _get_x_table([vs[j].data_ptr() for j in sub], device, dtype)
            g_table = _get_x_table([grads[j].data_ptr() for j in sub], device, dtype)
            b_table = _get_x_table([beta2s[j].data_ptr() for j in sub], device,
                                   torch.float32)
            _BETA2_STATE.tensors = [vs[j] for j in sub]
            _beta2_grouped_kernel[(num_sms(device),)](
                v_table, g_table, b_table, meta, len(sub),
                NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype],
                CDTYPE=_acc_dtype(dtype), ROW_BETA=row_beta,
                SCALAR_BETA=scalar_beta,
                enable_fp_fusion=False,
            )
