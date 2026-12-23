import torch
from torch import Tensor

from typing import Dict, Any

from .. import param_update
from ..scaled_optm import adjust_wds, scale_wd
from .fh_cast_util import _foreach_cast_to
from .triton import triton_foreach_sr_apply_

# A/B switch for the fused SR-apply kernel (debug/parity/memory tooling):
# False forces the upcast path for every bf16 SR bucket.
_FUSE_SR_APPLY = True


def _wd_vals_to_tensors(vals: list, device: torch.device) -> list:
    """
    torch._foreach requires homogeneous operand types. A per-param wd list can
    mix 0-dim Tensors (matrix params, whenever decay_factor is a tensor) with
    Python floats (vector params zeroed by scale_wd), which crashes
    torch._foreach_mul/addcmul_ with a TypeError. Convert float entries to
    0-dim fp32 tensors in that case (0-dim tensors behave like scalars in type
    promotion, so bf16/fp16 params are unaffected; all-float and all-tensor
    lists are returned unchanged to keep the fast paths).
    """
    if not any(isinstance(v, Tensor) for v in vals):
        return vals
    if all(isinstance(v, Tensor) for v in vals):
        return vals
    # One batched host->device allocation instead of one torch.tensor() H2D
    # copy per float entry; unbind yields the same 0-dim views.
    float_idx = [i for i, v in enumerate(vals) if not isinstance(v, Tensor)]
    if not float_idx:
        return vals
    out = list(vals)
    buf = torch.tensor([float(vals[i]) for i in float_idx], device=device, dtype=torch.float32)
    for i, x in zip(float_idx, buf.unbind(0)):
        out[i] = x
    return out


def _wd_active(scaled) -> bool:
    """True when a (possibly per-param) wd/cwd value carries at least one
    non-None entry -- mirrors _apply_weight_decay's all-None -> None check."""
    if scaled is None:
        return False
    if isinstance(scaled, (list, tuple)):
        return any(v is not None for v in scaled)
    return True


def _pick_wd_form(scaled_wd) -> str | None:
    """Standard-wd op form the non-fused path would pick for the FULL non-None
    wd list (mirrors _apply_weight_decay's non-cautious standard branch):
      'alpha'  -- uniform floats: torch._foreach_add_(..., alpha=-v), bitwise
                  the reference's p.add_(target, alpha=-wd);
      'mulsub' -- non-uniform floats (mul-then-add) or Tensor values
                  (addcmul); both are bitwise p - round(w*t);
      None     -- no param carries wd.
    The form is chosen from the FULL list (not a subset) so the fused kernel
    and the non-SR fallback apply the same op the non-fused path would, even
    when a subset's uniformity differs from the full list's."""
    if scaled_wd is None:
        return None
    vals = list(scaled_wd) if isinstance(scaled_wd, (list, tuple)) else [scaled_wd]
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    if any(isinstance(v, Tensor) for v in vals):
        return 'mulsub'
    if len(set(vals)) == 1 and isinstance(vals[0], float):
        return 'alpha'
    return 'mulsub'


def _apply_wd_fixed_form(
    params: list[torch.Tensor],
    scaled_wd,
    wd_form: str,
    wd_target_list: list | None,
    idx: list[int],
) -> None:
    """Standard (non-cautious) weight decay on the subset ``idx``, with the op
    form FIXED by ``wd_form`` (chosen from the full list by ``_pick_wd_form``)
    instead of re-selected per subset like ``_apply_weight_decay`` does -- so
    the fused path's non-SR params stay bitwise-identical to the non-fused
    path even when the subset's uniformity differs from the full list's.
    'mulsub' mirrors _apply_weight_decay's branches exactly: Tensor/mixed
    lists -> addcmul; pure-float non-uniform lists -> mul-then-add (the two
    are bitwise-equal only in fp32 -- bf16/fp16 opmath roundings differ)."""
    wd_list = (
        list(scaled_wd) if isinstance(scaled_wd, (list, tuple)) else [scaled_wd] * len(params)
    )
    keep = [i for i in idx if wd_list[i] is not None]
    if not keep:
        return
    ps = [params[i] for i in keep]
    tgt = [
        wd_target_list[i] if wd_target_list is not None and wd_target_list[i] is not None
        else params[i]
        for i in keep
    ]
    vals = [wd_list[i] for i in keep]
    if wd_form == 'alpha':
        # uniform floats (guaranteed by _pick_wd_form): alpha-add, bitwise ==
        # the non-fused torch._foreach_add_(..., alpha=-v)
        torch._foreach_add_(ps, tgt, alpha=-vals[0])
    elif any(isinstance(v, Tensor) for v in vals):
        # all-Tensor or mixed list: tensorize floats like _wd_vals_to_tensors,
        # then addcmul (bitwise == the non-fused path's addcmul branch; for
        # mixed lists _wd_vals_to_tensors converts the float entries).
        vals = _wd_vals_to_tensors(vals, ps[0].device)
        torch._foreach_addcmul_(ps, tgt, vals, value=-1.0)
    else:
        # Pure-float non-uniform: mul-then-add, bitwise == the non-fused
        # path. (NOT addcmul: in bf16/fp16 the two differ by an opmath
        # rounding -- addcmul contracts value*t1*t2+self differently than
        # round(w*t)-then-subtract; they are bitwise-equal only in fp32,
        # verified by test_wd_fixed_form_matches_nonfused.)
        scaled = torch._foreach_mul(tgt, vals)
        torch._foreach_add_(ps, scaled, alpha=-1.0)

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
    """
    Apply decoupled weight decay (Standard and/or Centered) independently.
    """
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
            # and avoids the full-size scaled_targets intermediate. All-float
            # lists are NOT tensorized: uniform floats use foreach_add_'s
            # alpha -- bitwise-equal to the reference's float-wd
            # p.add_(target, alpha=-wd) (verified all shapes; the old
            # mul-then-add double-rounds and is 1-2 ulp off the reference);
            # non-uniform floats (e.g. geometric-wd per-param scalers) keep
            # the old mul-then-add path.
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
            anchor = _foreach_cast_to(list(anchors), [t.dtype for t in cwd_p])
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
) -> None:
    """
    Applies decoupled weight decay (standard, cautious, centered) and the final
    parameter update to p in-place.
    Using torch._foreach ops.

    Args:
        p: The parameter tensor whose data (p) will be updated.
        group: The parameter group dictionary (must contain "weight_decay").
        update: The pre-calculated update tensor (e.g., scaled gradient or momentum term).
        lr: The current learning rate.
        wd: Optional float value for weight decay, if another value other than group["weight_decay"] is needed.
        decoupled: Whenever to use the true decoupled weight decay.
        random_int_tensors: Optional pre-generated random int tensors for
            stochastic rounding, aligned with `params` (None entries for
            non-bf16 params). Used by the SignSGD foreach path to pre-draw
            SR noise interleaved with the SSO noise draws (RNG order must
            mirror the reference); when absent, noise is drawn per param
            inside copy_stochastic_ instead.
        wd_scaler: A multiplier/tensor to scale the calculated wd/cwd magnitude (e.g. for Fisher Adam WD).

    Note:
        bf16 stochastic rounding (``self.stochastic_rounding``) is applied here:
        bf16 params are upcast to fp32, decayed and updated there, then
        stochastic-rounded back. When ``random_int_tensors`` is provided
        (SignSGD's foreach path), it is used instead of drawing inside
        copy_stochastic_, so the seeded generator is consumed in the same
        per-param order as the non-foreach reference.
        The common case (bf16 params on CUDA, standard non-cautious wd,
        no centered wd) takes a fused Triton path: one grouped kernel applies
        ``p <- bf16(fp32(p) - wd*target - fp32(update))`` with SR in registers
        (no fp32 upcast temporaries), bitwise-identical to the upcast path.
        Centered wd (anchor dequant), cautious wd (update-sign mask),
        ``wd_scaler`` (fisher_wd: full-shape per-element scalers), fp64,
        and non-CUDA/non-contiguous buckets fall back to the upcast path.
    """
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
                    scaled_wd = [s * sc if s is not None else None for s, sc in zip(scaled_wd, wd_scaler)]
                else:
                    scaled_wd = torch._foreach_mul_(wd_scaler, scaled_wd)
            if scaled_cwd is not None:
                if isinstance(scaled_cwd, (list, tuple)):
                    scaled_cwd = [s * sc if s is not None else None for s, sc in zip(scaled_cwd, wd_scaler)]
                else:
                    scaled_cwd = torch._foreach_mul_(wd_scaler, scaled_cwd)
        else:
            if scaled_wd is not None:
                if isinstance(scaled_wd, (list, tuple)):
                    scaled_wd = [s * wd_scaler if s is not None else None for s in scaled_wd]
                else:
                    scaled_wd = scaled_wd * wd_scaler
            if scaled_cwd is not None:
                if isinstance(scaled_cwd, (list, tuple)):
                    scaled_cwd = [s * wd_scaler if s is not None else None for s in scaled_cwd]
                else:
                    scaled_cwd = scaled_cwd * wd_scaler

    # bf16 stochastic rounding: upcast bf16 params to fp32, apply weight decay
    # and the update there, then stochastic-round back (mirrors
    # param_update.apply_parameter_update). The noise may be pre-generated
    # (compiled path) or drawn here (uncompiled path).
    stochastic_rounding = getattr(self, 'stochastic_rounding', False)
    sr_idx: list[int] = []
    p_calc = params
    fused_sr = False
    wd_form: str | None = None
    wd_target_list: list | None = None
    if wd_target is not None:
        wd_target_list = (
            [wd_target] * len(params) if not isinstance(wd_target, (list, tuple))
            else list(wd_target)
        )
    if stochastic_rounding:
        sr_idx = [i for i, p in enumerate(params) if p.dtype == torch.bfloat16]
        if sr_idx:
            # wd_form mirrors _apply_weight_decay's non-cautious standard-wd
            # choice on the FULL non-None list (see _pick_wd_form) so the fused
            # kernel below and the non-SR fallback agree bitwise with the
            # non-fused path.
            wd_form = _pick_wd_form(scaled_wd)
            # Fused fast path: one grouped kernel applies
            #   p <- bf16(fp32(p) - wd*target - fp32(update))
            # with SR in registers, skipping BOTH full-size fp32 upcasts AND
            # the wd temporaries. Bitwise-identical to the upcast path:
            # (-1.0)*update is exact, so the kernel's fp32 subtraction equals
            # _foreach_add_(alpha=-1)'s correctly-rounded result; the wd forms
            # are bitwise mirrors of the foreach wd ops (see _pick_wd_form and
            # triton/fh_sr_apply.py); and the SR core (int32 bit-add +
            # 0xFFFF0000 mask + fp32->bf16 store) is replicated exactly -- the
            # masked value's dropped mantissa bits are zero, so the conversion
            # is exact. Noise is pre-drawn in sr_idx order, matching
            # copy_stochastic_'s per-param generator consumption.
            # NOT fused (fall back to the upcast path): centered wd (needs the
            # anchor dequant), cautious wd (update-sign mask), fp64 targets,
            # and wd_scaler (fisher_wd: FULL-SHAPE per-element scaler tensors
            # multiplied elementwise into the decay target -- not a per-group
            # scalar, so it cannot live in the kernel's wd table).
            fused_sr = (
                _FUSE_SR_APPLY
                and wd_scaler is None
                and not _wd_active(scaled_cwd)
                and not group.get('cautious_wd', False)
                and all(
                    params[i].is_cuda and update[i].is_cuda
                    and params[i].is_contiguous() and update[i].is_contiguous()
                    and update[i].dtype in (torch.bfloat16, torch.float32)
                    for i in sr_idx
                )
                and (wd_target_list is None or all(
                    t is None or (
                        isinstance(t, Tensor) and t.is_cuda and t.is_contiguous()
                        and t.dtype in (torch.bfloat16, torch.float32)
                    )
                    for t in wd_target_list
                ))
            )
            if fused_sr:
                noise = []
                for i in sr_idx:
                    nt = random_int_tensors[i] if random_int_tensors is not None else None
                    noise.append(
                        nt if nt is not None else param_update._get_random_int_for_sr(params[i])
                    )
                # Per-group wd entries for the kernel; None entries become
                # 0.0, which the kernel skips bitwise-identically (like
                # _apply_weight_decay skipping None entries).
                if wd_form is not None:
                    if isinstance(scaled_wd, (list, tuple)):
                        wd_entries = [
                            scaled_wd[i] if scaled_wd[i] is not None else 0.0 for i in sr_idx
                        ]
                    elif scaled_wd is not None:
                        wd_entries = [scaled_wd] * len(sr_idx)
                    else:
                        wd_entries = None  # all-None list -> no decay
                else:
                    wd_entries = None
                triton_foreach_sr_apply_(
                    [params[i] for i in sr_idx], [update[i] for i in sr_idx], noise,
                    wd=wd_entries, wd_form=wd_form,
                    decay_targets=(
                        [wd_target_list[i] for i in sr_idx] if wd_target_list is not None
                        else None
                    ),
                )
                del noise
            else:
                # Upcast the bf16 params AND their bf16 updates to fp32 in foreach
                # copies (foreach needs homogeneous dtypes and the reference
                # applies decay to update_fp32). Only copy the param list when
                # there is something to upcast.
                up = _foreach_cast_to([params[i] for i in sr_idx], [torch.float32] * len(sr_idx))
                p_calc = list(params)
                for i, x in zip(sr_idx, up):
                    p_calc[i] = x
                update = _foreach_cast_to(
                    update,
                    [torch.float32 if u.dtype == torch.bfloat16 else u.dtype for u in update],
                )

    if fused_sr:
        # The bf16 params were applied in-place by the fused kernel (wd +
        # update + SR in registers); the remaining (non-bf16) params take the
        # plain in-place wd + add, with the wd form FIXED by wd_form so they
        # stay bitwise-identical to the non-fused path.
        other_idx = [i for i in range(len(params)) if params[i].dtype != torch.bfloat16]
        if other_idx:
            if wd_form is not None:
                _apply_wd_fixed_form(params, scaled_wd, wd_form, wd_target_list, other_idx)
            torch._foreach_add_(
                [params[i] for i in other_idx], [update[i] for i in other_idx], alpha=-1.0
            )
    else:
        if scaled_wd is not None or scaled_cwd is not None:
            _apply_weight_decay(p_calc, update, group, scaled_wd, scaled_cwd, wd_target, cwd_target, anchors)

        # Apply main update
        torch._foreach_add_(p_calc, update, alpha=-1.0)

        if stochastic_rounding:
            for i in sr_idx:
                noise = random_int_tensors[i] if random_int_tensors is not None else None
                if noise is not None:
                    # Pre-generated noise (compiled path): compile-friendly core.
                    param_update._copy_stochastic_core_(params[i], p_calc[i], noise, inplace=True)
                else:
                    # Draw noise here (uncompiled path).
                    param_update.copy_stochastic_(params[i], p_calc[i], inplace=True)

    del update
