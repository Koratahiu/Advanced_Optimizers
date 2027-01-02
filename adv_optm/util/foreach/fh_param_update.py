import torch
from torch import Tensor

from typing import Dict, Any

from .. import param_update
from ..scaled_optm import adjust_wds, scale_wd
from .fh_cast_util import _foreach_cast_to
from .triton import triton_foreach_bitwise_and_, triton_foreach_sr_apply_


def _wd_vals_to_tensors(vals: list, device: torch.device) -> list:
    """Homogenize mixed Tensor/float wd lists: floats -> 0-dim fp32 tensors (one batched H2D). All-float / all-Tensor lists returned unchanged."""
    if not any(isinstance(v, Tensor) for v in vals):
        return vals
    if all(isinstance(v, Tensor) for v in vals):
        return vals
    # One batched host->device allocation instead of one torch.tensor() H2D
    # copy per float entry; unbind yields the same 0-dim views.
    float_idx = [i for i, v in enumerate(vals) if not isinstance(v, Tensor)]
    if not float_idx:
        return vals
    out = vals[:]
    buf = torch.tensor([float(vals[i]) for i in float_idx], device=device, dtype=torch.float32)
    for i, x in zip(float_idx, buf.unbind(0)):
        out[i] = x
    return out


def _foreach_stochastic_round_(
    targets: list[torch.Tensor],
    sources: list[torch.Tensor],
    noises: list[torch.Tensor],
) -> None:
    """Batched bf16 stochastic rounding (split-foreach form of
    ``param_update._copy_stochastic_core_``): int32 views of the fp32
    sources, one ``_foreach_add_`` with the noise, mask off the low 16
    mantissa bits, then one ``_foreach_copy_`` back to the bf16 targets.
    Bitwise-identical to the per-param core; the noise tensors are not
    mutated (unlike the core's inplace path)."""
    views = [s.view(torch.int32) for s in sources]
    torch._foreach_add_(views, noises)
    # Mask off the low 16 mantissa bits in one grouped Triton launch
    # (-65536 = FFFF0000; no torch._foreach_bitwise_and_ exists)
    triton_foreach_bitwise_and_(views, -65536)
    torch._foreach_copy_(targets, [v.view(torch.float32) for v in views])

def _apply_weight_decay(
    p_calc: list[torch.Tensor] | tuple[Tensor, ...],
    update_calc: list[torch.Tensor] | tuple[Tensor, ...],
    group: Dict[str, Any],
    scaled_wd: float | Tensor | list[Tensor] | tuple[Tensor, ...] | None,
    scaled_cwd: float | Tensor | list[Tensor] | tuple[Tensor, ...] | None,
    wd_target: Tensor | None = None,
    cwd_target: Tensor | None = None,
    anchors: list[torch.Tensor] | tuple[Tensor, ...] | None = None,
) -> None:
    """Apply standard and/or centered decoupled weight decay independently."""
    cautious = group.get('cautious_wd', False)

    # Normalize targets to lists. A single Tensor is broadcast to all params:
    # wrapping it as a 1-element list would misalign when indexing per param.
    if wd_target is not None and not isinstance(wd_target, (list, tuple)):
        wd_target = [wd_target] * len(p_calc)
    if cwd_target is not None and not isinstance(cwd_target, (list, tuple)):
        cwd_target = [cwd_target] * len(p_calc)

    # Standard Weight Decay (pulls toward zero).
    # Per-tensor wd lists may contain None entries (e.g. vectors excluded by
    # scale_wd); subset to the active entries on local copies.
    if isinstance(scaled_wd, (list, tuple)):
        if not any(v is not None for v in scaled_wd):
            scaled_wd = None
    if scaled_wd is not None:
        wd_p = p_calc
        wd_update = update_calc
        wd_vals = scaled_wd
        wd_target_local = wd_target if wd_target is not None else p_calc
        if isinstance(scaled_wd, (list, tuple)):
            keep = [i for i, v in enumerate(scaled_wd) if v is not None]
            wd_p = [p_calc[i] for i in keep]
            wd_update = [update_calc[i] for i in keep]
            wd_vals = [scaled_wd[i] for i in keep]
            wd_target_local = [wd_target_local[i] for i in keep]
            # Mixed Tensor/float lists crash torch._foreach (homogeneous operand
            # types required); normalize floats to 0-dim tensors.
            wd_vals = _wd_vals_to_tensors(wd_vals, p_calc[0].device)
        # Cautious Weight Decay: only decay if the update pushes in the same direction as the decay
        if cautious:
            # Cautious decoupled weight decay
            masks = torch._foreach_mul(wd_update, wd_p)
            torch._foreach_sign_(masks)
            torch._foreach_add_(masks, 1.0)
            torch._foreach_clamp_max_(masks, 1.0)  # 1.0 for dot>=0, 0.0 for dot<0
            if isinstance(wd_vals, Tensor):
                if wd_vals.dim() == 0:
                    torch._foreach_mul_(masks, wd_vals)
                else:
                    torch._foreach_mul_(masks, [wd_vals])
                torch._foreach_addcmul_(wd_p, wd_target_local, masks, value=-1.0)
            elif isinstance(wd_vals, (list, tuple)):
                torch._foreach_mul_(masks, wd_vals)
                torch._foreach_addcmul_(wd_p, wd_target_local, masks, value=-1.0)
            else:
                torch._foreach_addcmul_(wd_p, wd_target_local, masks, value=-wd_vals)
        else:
            # addcmul mirrors the reference's p.addcmul_(target, wd, value=-1.0)
            # and avoids the full-size scaled_targets intermediate.
            if isinstance(wd_vals, Tensor):
                torch._foreach_addcmul_(wd_p, wd_target_local, [wd_vals], value=-1.0)
            elif isinstance(wd_vals, (list, tuple)):
                if all(isinstance(v, Tensor) for v in wd_vals):
                    torch._foreach_addcmul_(wd_p, wd_target_local, wd_vals, value=-1.0)
                elif len(set(wd_vals)) == 1 and isinstance(wd_vals[0], float):
                    torch._foreach_add_(wd_p, wd_target_local, alpha=-wd_vals[0])
                else:
                    scaled_targets = torch._foreach_mul(wd_target_local, wd_vals)
                    torch._foreach_add_(wd_p, scaled_targets, alpha=-1.0)
            else:
                torch._foreach_add_(wd_p, wd_target_local, alpha=-wd_vals)


    # Centered Weight Decay (pulls toward anchor)
    if isinstance(scaled_cwd, (list, tuple)):
        if not any(v is not None for v in scaled_cwd):
            scaled_cwd = None
    if scaled_cwd is not None and (anchors or cwd_target is not None):
        cwd_p = p_calc
        cwd_update = update_calc
        cwd_vals = scaled_cwd
        if isinstance(scaled_cwd, (list, tuple)):
            keep = [i for i, v in enumerate(scaled_cwd) if v is not None]
            # Params without an anchor (e.g. LoRA/OFT params, exempt from
            # centered wd by _init_anchor) get no centered decay, mirroring the
            # per-parameter 'anchor_data' in state check in the reference path.
            if anchors is not None:
                keep = [i for i in keep if anchors[i] is not None]
            if cwd_target is not None:
                keep = [i for i in keep if cwd_target[i] is not None]
            cwd_p = [p_calc[i] for i in keep]
            cwd_update = [update_calc[i] for i in keep]
            cwd_vals = [scaled_cwd[i] for i in keep]
            if cwd_target is not None:
                cwd_target = [cwd_target[i] for i in keep]
            if anchors is not None:
                anchors = [anchors[i] for i in keep]
            cwd_vals = _wd_vals_to_tensors(cwd_vals, p_calc[0].device)
        if not cwd_p:
            return
        if cwd_target is not None:
            decay_target = cwd_target
        else:
            # Dequantize anchors to the compute dtype
            anchor = _foreach_cast_to(anchors, [t.dtype for t in cwd_p])
            decay_target = torch._foreach_sub(cwd_p, anchor)

        del anchors

        if cautious:
            masks = torch._foreach_mul(cwd_update, decay_target)
            torch._foreach_sign_(masks)
            torch._foreach_add_(masks, 1.0)
            torch._foreach_clamp_max_(masks, 1.0) # Produces 1.0 for >= 0, 0.0 for < 0

            if isinstance(cwd_vals, Tensor):
                if cwd_vals.dim() == 0:
                    torch._foreach_mul_(masks, cwd_vals)
                else:
                    torch._foreach_mul_(masks, [cwd_vals])
                torch._foreach_addcmul_(cwd_p, decay_target, masks, value=-1.0)
            elif isinstance(cwd_vals, (list, tuple)):
                torch._foreach_mul_(masks, cwd_vals)
                torch._foreach_addcmul_(cwd_p, decay_target, masks, value=-1.0)
            else:
                torch._foreach_addcmul_(cwd_p, decay_target, masks, value=-cwd_vals)
        else:
            # addcmul mirrors the reference's p.addcmul_(decay_target, cwd,
            # value=-1.0) and avoids the full-size scaled_targets intermediate
            # (uniform float cwd -> alpha-form add, bitwise-equal to the
            # reference's p.add_(target, alpha=-cwd); non-uniform floats keep
            # the old mul-then-add path)
            if isinstance(cwd_vals, torch.Tensor):
                torch._foreach_addcmul_(cwd_p, decay_target, [cwd_vals], value=-1.0)
            elif isinstance(cwd_vals, (list, tuple)):
                if all(isinstance(v, torch.Tensor) for v in cwd_vals):
                    torch._foreach_addcmul_(cwd_p, decay_target, cwd_vals, value=-1.0)
                elif len(set(cwd_vals)) == 1 and isinstance(cwd_vals[0], float):
                    torch._foreach_add_(cwd_p, decay_target, alpha=-cwd_vals[0])
                else:
                    scaled_targets = torch._foreach_mul(decay_target, cwd_vals)
                    torch._foreach_add_(cwd_p, scaled_targets, alpha=-1.0)
            else:
                torch._foreach_add_(cwd_p, decay_target, alpha=-cwd_vals)

        if cwd_target is None:
            del decay_target


def _multiply_vals_by_scalers(vals: list, scalers) -> list:
    """Multiply a list of float|None by per-tensor scalers in one batched
    ``torch._foreach_mul`` launch. None entries stay None; inputs are not
    mutated."""
    keep = [i for i, v in enumerate(vals) if v is not None]
    out = [None] * len(vals)
    if keep:
        if isinstance(scalers, (list, tuple)):
            sub = torch._foreach_mul([scalers[i] for i in keep], [vals[i] for i in keep])
        else:
            sub = torch._foreach_mul([scalers] * len(keep), [vals[i] for i in keep])
        for j, i in enumerate(keep):
            out[i] = sub[j]
    return out


def _to_list(vals, n: int) -> list | None:
    """Broadcast a scalar wd/cwd/target to a per-param list of length n."""
    if vals is None:
        return None
    if isinstance(vals, (list, tuple)):
        return list(vals)
    return [vals] * n


def _subset_vals(vals, idx: list[int]):
    """Subset a per-param list (or broadcast a scalar) to idx."""
    if vals is None:
        return None
    if isinstance(vals, (list, tuple)):
        return [vals[i] for i in idx]
    return vals


def _sr_fused_eligible(params, update, sr_idx, scaled_wd, scaled_cwd,
                       wd_target, cwd_target, anchors) -> bool:
    """Fused SR kernel requirements: CUDA contiguous bf16 params, bf16/fp32
    contiguous updates, wd/cwd entries float | 0-dim fp32 tensor |
    full-shape fp32 tensor, targets bf16/fp32, anchors fp32/float8."""
    for i in sr_idx:
        if not (params[i].is_cuda and params[i].is_contiguous()):
            return False
        u = update[i]
        if not (u.is_cuda and u.is_contiguous() and u.dtype in (torch.bfloat16, torch.float32)):
            return False
    def _vals_ok(vals):
        if vals is None:
            return True
        for i in sr_idx:
            v = vals[i] if isinstance(vals, (list, tuple)) else vals
            if v is None or isinstance(v, float):
                continue
            if not (isinstance(v, torch.Tensor) and v.is_cuda and v.is_contiguous()
                    and v.dtype == torch.float32
                    and (v.dim() == 0 or v.numel() == params[i].numel())):
                return False
        return True
    if not _vals_ok(scaled_wd) or not _vals_ok(scaled_cwd):
        return False
    def _tgt_ok(vals):
        if vals is None:
            return True
        for i in sr_idx:
            v = vals[i] if isinstance(vals, (list, tuple)) else vals
            if v is None:
                continue
            if not (isinstance(v, torch.Tensor) and v.is_cuda and v.is_contiguous()
                    and v.dtype in (torch.bfloat16, torch.float32)):
                return False
        return True
    if not _tgt_ok(wd_target) or not _tgt_ok(cwd_target):
        return False
    if anchors is not None:
        for i in sr_idx:
            a = anchors[i] if isinstance(anchors, (list, tuple)) else anchors
            if a is None:
                continue
            if not (isinstance(a, torch.Tensor) and a.is_cuda and a.is_contiguous()
                    and a.dtype in (torch.float32, torch.float8_e4m3fn)):
                return False
    return True


def foreach_apply_parameter_update(
    self,
    params: list[torch.Tensor] | tuple[Tensor, ...],
    group: Dict[str, Any],
    update: list[torch.Tensor] | tuple[Tensor, ...],
    lr: float | Tensor,
    wd: float | None = None,
    decoupled: bool = False,
    wd_scaler: float | Tensor | None = None,
    wd_target: Tensor | None = None,
    cwd_target: Tensor | None = None,
    anchors: list[torch.Tensor] | tuple[Tensor, ...] | None = None,
    random_int_tensors: list[Tensor | None] | None = None,
    sr_specs: list[tuple | None] | None = None,
) -> None:
    """Apply decoupled/cautious/centered wd + final update in-place (torch._foreach ops). bf16 SR: fused Triton kernel when eligible, else upcast to fp32, decay/update there, stochastic-round back in one batched foreach pass. SR noise comes from ``sr_specs`` (reserved ``(seed, counter)`` draws, generated in registers by the kernel), else from pre-drawn ``random_int_tensors``, else extracted from the generator here."""
    wd = group["weight_decay"] if wd is None else wd
    cwd = group.get("centered_wd", 0.0)
    scaled_wd_group = group.get("scaled_wd", False)
    decoupled = scaled_wd_group or decoupled

    # Calculate global decay factor for decoupled vs standard
    decay_factor = (lr / self._init_lr) if decoupled else lr

    scaled_wd = (wd * decay_factor) if wd != 0 else None
    scaled_cwd = (cwd * decay_factor) if cwd != 0 else None

    # Per-parameter wd/cwd adjustment and dimension scaling, mirroring
    # apply_parameter_update (adjust_wds + scale_wd). Without this the
    # foreach path decays OFT/vector/matrix params with the raw wd.
    # adjust_wds always applies; scale_wd is gated on the group flag, exactly
    # like the reference path (param_update.apply_parameter_update).
    if scaled_wd is not None or scaled_cwd is not None:
        scaled_wds: list[float | None] = []
        scaled_cwds: list[float | None] = []
        for p in params:
            p_wd, p_cwd = adjust_wds(wd, cwd, p)
            w = p_wd * decay_factor if p_wd != 0 else None
            c = p_cwd * decay_factor if p_cwd != 0 else None
            if w is not None and scaled_wd_group:
                w = scale_wd(w, p, skip_vectors=True)
            if c is not None and scaled_wd_group:
                c = scale_wd(c, p, skip_vectors=False)
            scaled_wds.append(w)
            scaled_cwds.append(c)
        scaled_wd = scaled_wds
        scaled_cwd = scaled_cwds

    if wd_scaler is not None:
        if isinstance(wd_scaler, (list, tuple)):
            if scaled_wd is not None:
                if isinstance(scaled_wd, (list, tuple)):
                    scaled_wd = _multiply_vals_by_scalers(scaled_wd, wd_scaler)
                else:
                    scaled_wd = torch._foreach_mul_(wd_scaler, scaled_wd)
            if scaled_cwd is not None:
                if isinstance(scaled_cwd, (list, tuple)):
                    scaled_cwd = _multiply_vals_by_scalers(scaled_cwd, wd_scaler)
                else:
                    scaled_cwd = torch._foreach_mul_(wd_scaler, scaled_cwd)
        else:
            if scaled_wd is not None:
                if isinstance(scaled_wd, (list, tuple)):
                    scaled_wd = _multiply_vals_by_scalers(scaled_wd, wd_scaler)
                else:
                    scaled_wd = scaled_wd * wd_scaler
            if scaled_cwd is not None:
                if isinstance(scaled_cwd, (list, tuple)):
                    scaled_cwd = _multiply_vals_by_scalers(scaled_cwd, wd_scaler)
                else:
                    scaled_cwd = scaled_cwd * wd_scaler

    # bf16 stochastic rounding: the fused Triton SR kernel folds all decay
    # kinds (standard, cautious, centered, wd_scaler) + update + SR
    # rounding into one grouped launch with no fp32 upcast temps.
    stochastic_rounding = getattr(self, 'stochastic_rounding', False)
    sr_idx = (
        [i for i, p in enumerate(params) if p.dtype == torch.bfloat16]
        if stochastic_rounding else []
    )
    if sr_idx and _sr_fused_eligible(params, update, sr_idx, scaled_wd,
                                     scaled_cwd, wd_target, cwd_target, anchors):
        if sr_specs is not None and all(sr_specs[i] is not None for i in sr_idx):
            triton_foreach_sr_apply_(
                [params[i] for i in sr_idx], [update[i] for i in sr_idx],
                wd=_to_list(scaled_wd, len(sr_idx)),
                decay_targets=_to_list(wd_target, len(sr_idx)),
                cwd=_to_list(scaled_cwd, len(sr_idx)),
                cwd_targets=_to_list(cwd_target, len(sr_idx)),
                anchors=_to_list(anchors, len(sr_idx)),
                cautious=group.get('cautious_wd', False),
                seed=[sr_specs[i][0] for i in sr_idx],
                counters=[sr_specs[i][1] for i in sr_idx],
            )
        elif random_int_tensors is not None:
            noise = [
                random_int_tensors[i] if random_int_tensors[i] is not None
                else param_update._get_random_int_for_sr(params[i])
                for i in sr_idx
            ]
            triton_foreach_sr_apply_(
                [params[i] for i in sr_idx], [update[i] for i in sr_idx], noise,
                wd=_to_list(scaled_wd, len(sr_idx)),
                decay_targets=_to_list(wd_target, len(sr_idx)),
                cwd=_to_list(scaled_cwd, len(sr_idx)),
                cwd_targets=_to_list(cwd_target, len(sr_idx)),
                anchors=_to_list(anchors, len(sr_idx)),
                cautious=group.get('cautious_wd', False),
            )
            del noise
        else:
            # Extract (seed, philox counter) per device from the
            # generator and advance it by the drawn numels: each
            # torch.randint advances the philox counter by
            # ((numel-1)//(stride*4) + 1) (host offset += 4x that;
            # stride = the kernel's grid-stride, see fh_sr_apply).
            from .triton.fh_sr_apply import _philox_stride
            seeds: list[int] = [0] * len(sr_idx)
            counters: list[int] = [0] * len(sr_idx)
            by_device: dict = {}
            for pos, i in enumerate(sr_idx):
                by_device.setdefault(params[i].device, []).append(pos)
            for device, positions in by_device.items():
                gen = param_update.get_generator(device)
                seed_t, offset_t, _ = gen.philox_state(0)
                ctr = int(offset_t.item()) // 4
                for pos in positions:
                    seeds[pos] = int(seed_t.item())
                    counters[pos] = ctr
                    numel = params[sr_idx[pos]].numel()
                    ctr += (numel - 1) // (_philox_stride(numel, device) * 4) + 1
                gen.set_offset(4 * ctr)
            triton_foreach_sr_apply_(
                [params[i] for i in sr_idx], [update[i] for i in sr_idx],
                wd=_to_list(scaled_wd, len(sr_idx)),
                decay_targets=_to_list(wd_target, len(sr_idx)),
                cwd=_to_list(scaled_cwd, len(sr_idx)),
                cwd_targets=_to_list(cwd_target, len(sr_idx)),
                anchors=_to_list(anchors, len(sr_idx)),
                cautious=group.get('cautious_wd', False),
                seed=seeds, counters=counters,
            )
        # non-bf16 params take plain wd + update via _apply_weight_decay
        other_idx = [i for i in range(len(params)) if i not in sr_idx]
        if other_idx:
            if scaled_wd is not None or scaled_cwd is not None:
                _apply_weight_decay(
                    [params[i] for i in other_idx], [update[i] for i in other_idx],
                    group, _subset_vals(scaled_wd, other_idx),
                    _subset_vals(scaled_cwd, other_idx),
                    _subset_vals(wd_target, other_idx),
                    _subset_vals(cwd_target, other_idx),
                    _subset_vals(anchors, other_idx),
                )
            torch._foreach_add_(
                [params[i] for i in other_idx], [update[i] for i in other_idx],
                alpha=-1.0,
            )
    else:
        p_calc = params
        if sr_idx:
            # Upcast the bf16 params AND their bf16 updates to fp32 in
            # foreach copies (foreach needs homogeneous dtypes and the
            # reference applies decay to update_fp32).
            up = _foreach_cast_to([params[i] for i in sr_idx], [torch.float32] * len(sr_idx))
            p_calc = params[:]
            for i, x in zip(sr_idx, up):
                p_calc[i] = x
            update = _foreach_cast_to(
                update,
                [torch.float32 if u.dtype == torch.bfloat16 else u.dtype for u in update],
            )
        if scaled_wd is not None or scaled_cwd is not None:
            _apply_weight_decay(p_calc, update, group, scaled_wd, scaled_cwd, wd_target, cwd_target, anchors)
        # Apply main update
        torch._foreach_add_(p_calc, update, alpha=-1.0)
        if sr_idx:
            noise = [
                random_int_tensors[i] if random_int_tensors is not None and random_int_tensors[i] is not None
                else param_update._get_random_int_for_sr(params[i])
                for i in sr_idx
            ]
            _foreach_stochastic_round_(
                [params[i] for i in sr_idx], [p_calc[i] for i in sr_idx], noise
            )
            del noise

    del update
