import torch
from torch import Tensor

import math

from .. import scaled_optm
from .fh_cast_util import _foreach_cast_to
from .triton import triton_foreach_bmm, triton_foreach_mv, triton_foreach_norm, triton_foreach_sum

def foreach_scale_update(
    params: list[Tensor] | tuple[Tensor, ...],
    update: list[Tensor] | tuple[Tensor, ...],
    lr: float | Tensor | list | tuple,
    u_state: list[Tensor] | tuple[Tensor, ...] | None = None,
    v_state: list[Tensor] | tuple[Tensor, ...] | None = None,
    target_scale: list | None = None,
) -> list[Tensor, ...]:
    """
    Applies adaptive scaling to the parameter update based on the parameter's
    role (DoRA, OFT, or LoRA/Full Finetuning).

    Args:
        params: The original parameter tensors.
        update: The computed gradient/update tensors to be scaled.
        lr: The learning rate.
        state: The state dict used for spectral normalization.

    Returns:
        The scaled update tensors.
    """
    if not params:
        return list(update)

    # Classify params by role, keeping per-param indices so each group can be
    # processed independently and reassembled in the original order. The
    # reference applies scaling per-parameter; an early return on the first
    # non-empty bucket would mis-scale the others (e.g. spectral normalization
    # skipped for matrices when a DoRA scale vector shares the group).
    vec_idx: list[int] = []
    oft_idx: list[int] = []
    spec_idx: list[int] = []
    for i, p in enumerate(params):
        if p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False):
            vec_idx.append(i)
        elif getattr(p, '_is_oft', False):
            oft_idx.append(i)
        elif u_state is not None and u_state[i] is None:
            # No spectral state for this param
            vec_idx.append(i)
        else:
            spec_idx.append(i)

    results = list(update)

    # lr may be a per-parameter list (e.g. bias-corrected step sizes); subset
    # it to each bucket's indices before use.
    lr_list = lr if isinstance(lr, (list, tuple)) else None

    # DoRA Magnitude Scales (1D) or 1D Bias/Norm layers: L-inf normalization
    if vec_idx:
        vec_lr = [lr_list[i] for i in vec_idx] if lr_list is not None else lr
        vec_out = foreach_max_abs_normalization([update[i] for i in vec_idx], lr=vec_lr)
        for j, i in enumerate(vec_idx):
            results[i] = vec_out[j]

    # OFT Block Parameters: shape (k, C(b,2))
    # Direct spectral normalization on the skew-symmetric blocks.
    if oft_idx:
        oft_lr = [lr_list[i] for i in oft_idx] if lr_list is not None else lr
        oft_out = apply_foreach_spectral_riemannian_oft(
            [params[i] for i in oft_idx],
            [update[i] for i in oft_idx],
            u_state=[u_state[i] for i in oft_idx],
            v_state=[v_state[i] for i in oft_idx],
            lr=oft_lr,
        )
        for j, i in enumerate(oft_idx):
            results[i] = oft_out[j]

    # LoRA Factors or Full Finetuning weights
    # Scales update to maintain consistent spectral norm across different layer sizes and ranks.
    if spec_idx:
        ts = target_scale if isinstance(target_scale, (list, tuple)) else [target_scale] * len(spec_idx)
        spec_out = foreach_spectral_normalization(
            [update[i] for i in spec_idx],
            u_state=[u_state[i] for i in spec_idx],
            v_state=[v_state[i] for i in spec_idx],
            target_scale=[ts[i] for i in spec_idx],
        )
        for j, i in enumerate(spec_idx):
            results[i] = spec_out[j]

    # Return the list directly: every caller either indexes/iterates it or
    # passes it to foreach_apply_parameter_update; a tuple() conversion here
    # was an O(n) round-trip (Muon immediately re-wrapped it in list()).
    return results

@torch.no_grad()
def foreach_max_abs_normalization(update: list[Tensor] | tuple[Tensor, ...], lr: float | Tensor | list | tuple) -> tuple[Tensor, ...]:
    """
    Performs foreach L-infinity (Max Absolute) normalization.
    """
    # ord=float('inf') computes the maximum absolute value
    norm = torch._foreach_norm(update, float('inf'))
    torch._foreach_clamp_min_(norm, 1e-12)
    lr_list = lr if isinstance(lr, (list, tuple)) else None
    # Batched scales when every lr is a python float: the per-tensor `l / nm`
    # loop launches one div kernel per tensor, while the reciprocal chain
    # collapses to 2 launches AND is bitwise identical to the reference's
    # scalar/tensor `lr / norm` (CUDA computes reciprocal(n) * scalar in fp32
    # opmath -- see AGENTS.md; verified bitwise for fp32/fp64/bf16/fp16).
    # TENSOR lr entries must keep the per-tensor loop: tensor/tensor `/` is a
    # true division there (the reference does the same), and rec*mul drifts
    # ~1 ulp -- dangerous on bf16/fp16 paths feeding stochastic rounding.
    if lr_list is not None and all(isinstance(x, float) for x in lr_list):
        torch._foreach_reciprocal_(norm)
        torch._foreach_mul_(norm, list(lr_list))
        torch._foreach_mul_(update, norm)
    elif lr_list is None and isinstance(lr, float):
        torch._foreach_reciprocal_(norm)
        torch._foreach_mul_(norm, [lr] * len(norm))
        torch._foreach_mul_(update, norm)
    elif lr_list is not None:
        torch._foreach_mul_(update, [l / nm for l, nm in zip(lr_list, norm)])
    else:
        torch._foreach_mul_(update, [lr / nm for nm in norm])
    return update

def _foreach_collect_spectral_vars(
    self,
    params: list[Tensor] | tuple[Tensor, ...],
    lr: float | Tensor | list | tuple,
) -> tuple[list[Tensor], list[Tensor]]:
    u_states = []
    v_states = []
    spectral_target = []
    # lr may be a per-parameter list (e.g. bias-corrected step sizes)
    lr_list = lr if isinstance(lr, (list, tuple)) else [lr] * len(params)
    for p, l in zip(params, lr_list):
        state = self.state[p]
        if 'spectral_u' in state:
            u_states.append(state['spectral_u'])
            v_states.append(state['spectral_v'])
        else:
            u_states.append(None)
            v_states.append(None)
        d_out = p.shape[0]
        d_in = p.numel() // d_out
        target_scale = 1 if getattr(p, '_is_lora_A', False) else math.sqrt(d_out / d_in)
        spectral_target.append(l * target_scale)
    return u_states, v_states, spectral_target


@torch.no_grad()
def foreach_spectral_normalization(
    update: list[Tensor] | tuple[Tensor, ...],
    u_state: list[Tensor] | tuple[Tensor, ...],
    v_state: list[Tensor] | tuple[Tensor, ...],
    target_scale: float | list
) -> tuple[Tensor, ...]:
    """Applies Spectral Normalization via a single step of Power Iteration
    using foreach operations for batched tensor processing.
    """
    n = len(update)

    update = _foreach_cast_to(update, [u.dtype for u in u_state])

    d_outs = [u.shape[0] for u in update]
    d_ins = [u.numel() // d_out for u, d_out in zip(update, d_outs)]

    # Power Iteration: Update v (Right Singular Vector)
    # Fused foreach matrix-vector products (no torch._foreach_mv exists; a torch.mv
    # list comprehension would launch one gemv kernel per layer).
    v_raws = triton_foreach_mv(
        [update[i].view(d_outs[i], d_ins[i]).mT for i in range(n)],
        u_state,
    )
    v_norms = torch._foreach_norm(v_raws)

    # Stability mask: mask = (sign(norm - 1e-6) + 1) / 2  (1.0 if >= 1e-6 else 0.0)
    diff_v = torch._foreach_sub(v_norms, 1e-6)
    torch._foreach_sign_(diff_v)
    mask_v = torch._foreach_div_(torch._foreach_add_(diff_v, 1.0), 2.0)

    # In-place normalization: candidate_v = v_raws / clamp_min(v_norms, 1e-8)
    torch._foreach_clamp_min_(v_norms, 1e-8)
    torch._foreach_div_(v_raws, v_norms)

    # In-place state update: v_state += mask_v * (candidate_v - v_state)
    # Reuses v_raws to avoid any intermediate buffer allocations
    torch._foreach_sub_(v_raws, v_state)
    torch._foreach_mul_(v_raws, mask_v)
    torch._foreach_add_(v_state, v_raws)

    u_raws = triton_foreach_mv(
        [update[i].view(d_outs[i], d_ins[i]) for i in range(n)],
        v_state,
    )
    # u_norms is mathematically sigma = ||u_raw||_2 = u^T u_raw
    sigmas = torch._foreach_norm(u_raws)

    # Stability mask for u
    diff_u = torch._foreach_sub(sigmas, 1e-6)
    torch._foreach_sign_(diff_u)
    mask_u = torch._foreach_div_(torch._foreach_add_(diff_u, 1.0), 2.0)

    # In-place normalization: candidate_u = u_raws / clamp_min(sigmas, 1e-8)
    # Note: cloning sigmas is unnecessary because epsilons >> 1e-8 in step 4
    torch._foreach_clamp_min_(sigmas, 1e-8)
    torch._foreach_div_(u_raws, sigmas)

    # In-place state update: u_state += mask_u * (candidate_u - u_state)
    torch._foreach_sub_(u_raws, u_state)
    torch._foreach_mul_(u_raws, mask_u)
    torch._foreach_add_(u_state, u_raws)

    # Batched Spectral Scaling via Foreach Ops
    # Per-tensor epsilons as a float scalar list: one fused multi-tensor
    # kernel with no host->device copy (the previous torch.tensor(...,
    # device=...) buffer cost an H2D copy every step).
    eps_list = [1.0 / (math.sqrt(d_out) + math.sqrt(d_in)) for d_out, d_in in zip(d_outs, d_ins)]

    # Replaces python loop with 3 fused multi-tensor kernels:
    # scale = (lr * target_scale) / max(sigma, eps)
    torch._foreach_maximum_(sigmas, eps_list)
    torch._foreach_reciprocal_(sigmas)
    torch._foreach_mul_(sigmas, target_scale)

    # Apply scaling in-place to all update tensors
    torch._foreach_mul_(update, sigmas)
    return update

@torch.no_grad()
def apply_foreach_spectral_riemannian_oft(
    params: list[Tensor] | tuple[Tensor, ...],
    update: list[Tensor] | tuple[Tensor, ...],
    u_state: list[Tensor] | tuple[Tensor, ...],
    v_state: list[Tensor] | tuple[Tensor, ...],
    lr: float | list | tuple,
) -> tuple[Tensor, ...]:
    """
    Applies Spectral Normalization directly on the skew-symmetric gradient
    using foreach operations for batched tensor processing.
    Groups params by block_size so each group can use full foreach ops.
    """
    from collections import defaultdict

    n = len(update)

    # Group params by block_size (different OFT layers can have different blocks)
    groups = defaultdict(list)  # n_el -> list of indices
    for i, p in enumerate(params):
        groups[p.shape[-1]].append(i)

    results = [None] * n

    for n_el in groups:
        indices = groups[n_el]
        block_size = int((1 + math.sqrt(1 + 8 * n_el)) / 2)
        g_params = [params[i] for i in indices]
        g_updates = [update[i] for i in indices]
        device, dtype = g_params[0].device, g_params[0].dtype
        g_n = len(indices)

        # Construct skew-symmetric G matrices
        G_list = []
        update_flat_list = []
        orig_shapes = []
        for p, upd in zip(g_params, g_updates):
            orig_shapes.append(p.shape)
            upd_flat = upd.view(-1, n_el)
            update_flat_list.append(upd_flat)
            batch_size = upd_flat.shape[0]
            rows, cols, batch_idx = scaled_optm.get_cached_structural_tensors(block_size, batch_size, device)
            G = torch.zeros(batch_size, block_size, block_size, device=device, dtype=dtype)
            G.index_put_((batch_idx, rows, cols), upd_flat)
            G = G - G.transpose(-2, -1)
            G_list.append(G)

        # Index into u/v states for this group only
        g_u_state = [u_state[i] for i in indices]
        g_v_state = [v_state[i] for i in indices]

        # Unsqueeze u/v to 3D for bmm: (batch, block, 1)
        u_3d = [u.unsqueeze(-1) for u in g_u_state]
        v_3d = [v.unsqueeze(-1) for v in g_v_state]

        # Power Iteration - Update v (Right Singular Vector)
        v_raws = triton_foreach_bmm(G_list, u_3d)
        v_norms = triton_foreach_norm(v_raws, dim=1, keepdim=True)

        # Stability mask: mask = (sign(norm - 1e-6) + 1) / 2
        diff_v = torch._foreach_sub(v_norms, 1e-6)
        torch._foreach_sign_(diff_v)
        mask_v = torch._foreach_div_(torch._foreach_add_(diff_v, 1.0), 2.0)

        # In-place normalization: candidate_v = v_raws / clamp_min(v_norms, 1e-8)
        torch._foreach_clamp_min_(v_norms, 1e-8)
        v_raws = torch._foreach_div(v_raws, v_norms)

        # In-place state update: v_state += mask_v * (candidate_v - v_state)
        diff_v2 = torch._foreach_sub(v_raws, v_3d)
        scaled_v = torch._foreach_mul(diff_v2, mask_v)
        v_3d = torch._foreach_add(v_3d, scaled_v)
        # Write back into the optimizer state tensors in-place so the
        # power-iteration vectors persist across steps. Rebinding the local
        # list would discard the update (the state lists are rebuilt from
        # self.state[p] on every step).
        for idx, i in enumerate(indices):
            v_state[i].copy_(v_3d[idx].squeeze(-1))

        # Power Iteration - Update u (Left Singular Vector)
        u_raws_pre = triton_foreach_bmm(G_list, v_3d)
        sigmas = triton_foreach_norm(u_raws_pre, dim=1, keepdim=True)

        # Stability mask for u
        diff_u = torch._foreach_sub(sigmas, 1e-6)
        torch._foreach_sign_(diff_u)
        mask_u = torch._foreach_div_(torch._foreach_add_(diff_u, 1.0), 2.0)

        # Save pre-normalization u_raws for sigma computation
        u_raws_for_sigma = torch._foreach_clone(u_raws_pre)

        # In-place normalization: candidate_u = u_raws / clamp_min(sigmas, 1e-8)
        torch._foreach_clamp_min_(sigmas, 1e-8)
        u_raws_pre = torch._foreach_div(u_raws_pre, sigmas)

        # In-place state update: u_state += mask_u * (candidate_u - u_state)
        diff_u2 = torch._foreach_sub(u_raws_pre, u_3d)
        scaled_u = torch._foreach_mul(diff_u2, mask_u)
        u_3d = torch._foreach_add(u_3d, scaled_u)

        # Compute sigma (spectral norm) for each block BEFORE squeezing
        # sigma = sum(next_u * u_raw_pre, dim=1) -> shape (batch_size, 1)
        sigma_list = triton_foreach_sum(torch._foreach_mul(u_3d, u_raws_for_sigma), dim=1)

        # Squeeze back to 2D and write into the state tensors in-place
        for idx, i in enumerate(indices):
            u_state[i].copy_(u_3d[idx].squeeze(-1))
            v_state[i].copy_(v_3d[idx].squeeze(-1))

        # Scale updates using foreach operations
        # Per-param scale factors (different OFT layers can have different scales)
        per_param_scale_factors = [getattr(p, '_oft_scale_factor', 1.0) for p in g_params]
        if isinstance(lr, (list, tuple)):
            g_lrs = [lr[i] for i in indices]
            target_scales = [0.5 * sf * l for sf, l in zip(per_param_scale_factors, g_lrs)]
        else:
            target_scales = [0.5 * sf * lr for sf in per_param_scale_factors]
        spectral_eps = 1.0 / (2.0 * math.sqrt(block_size))

        # Apply clamp and scaling block-wise via fused foreach ops:
        # scale = lr * target_scale / max(sigma, eps)
        # Float scalar lists keep this fused with no host->device copies (the
        # previous torch.tensor(..., device=...) buffers cost an H2D copy per
        # group per step).
        torch._foreach_maximum_(sigma_list, [spectral_eps] * g_n)
        torch._foreach_reciprocal_(sigma_list)
        torch._foreach_mul_(sigma_list, target_scales)

        # Apply scaling in-place to all flat updates
        # sigma_list[i] has shape (batch_size, 1); update_flat_list[i] has shape (batch_size, n_el)
        scaled_updates = torch._foreach_mul(update_flat_list, sigma_list)

        # Reshape back to original shapes and place in results
        for idx, (i, su) in enumerate(zip(indices, scaled_updates)):
            results[i] = su.reshape(orig_shapes[idx])

    return results