"""Foreach (batched) Kourkoutas-β: layer-wise dynamic beta2 for the foreach path.

Mirrors ``util.KourkoutasHelper`` semantics (per-layer pooled gradient-norm EMA,
dynamic beta2 from the PREVIOUS step's accumulator, state_dict-visible r_ema)
but accumulates gradient squared-norms with ``triton_foreach_sum(square=True)``
in the grads' input dtype -- no full-precision batched copy of the grads, only
the small per-layer reduction outputs are cast to fp32. Dynamic beta2 feeds
ONLY the second-moment EMA; bias correction always uses the static
``betas[1]`` (as in the reference paths).
"""

from __future__ import annotations

import torch

from .fh_cast_util import _foreach_cast_to
from .triton import triton_foreach_beta2_update_, triton_foreach_sum


def _layer_shape(p: torch.Tensor) -> tuple:
    if getattr(p, '_is_oft', False) or getattr(p, '_is_lora_A', False):
        return (p.shape[0], 1)
    if getattr(p, '_is_lora_B', False):
        return (1, p.shape[1])
    return ()


class ForeachKourkoutasHelper:
    """Batched counterpart of ``KourkoutasHelper`` for ``foreach=True`` steps."""

    def __init__(self, optimizer):
        if not hasattr(optimizer, 'param_groups'):
            raise TypeError("optimizer must be a valid torch.optim.Optimizer instance.")
        self.optimizer = optimizer
        self.layer_state = {}
        self.layer_info = {}
        self._current_step_prepared = -1
        # Raw beta2 list from the last prepare_step; the mean is computed
        # lazily on read so prepare_step itself stays sync-free.
        self._last_beta2_log = []
        self._build_layer_info_if_needed()

    def _build_layer_info_if_needed(self):
        if not hasattr(self.optimizer, 'layer_key_fn') or self.optimizer.layer_key_fn is None:
            self.optimizer.layer_key_fn = lambda p: \
                (id(p),) if (
                    getattr(p, '_is_oft', False) or
                    getattr(p, '_is_lora_A', False) or
                    getattr(p, '_is_lora_B', False) or
                    getattr(p, '_is_dora_scale', False)
                ) else tuple(p.shape)
        for group in self.optimizer.param_groups:
            if not group.get('kourkoutas_beta', False) and not group.get('adam_kourkoutas_beta', False):
                continue
            for p in group['params']:
                # Capture the 'adam_' prefix now: Muon/AdaMuon _init_state
                # flips group['adam_kourkoutas_beta'] to False for muon params.
                layer_key = self.optimizer.layer_key_fn(p)
                if layer_key not in self.layer_info:
                    self.layer_info[layer_key] = {
                        'params': [], 'group_ref': group,
                        'prefix': 'adam_' if group.get('adam_kourkoutas_beta', False) else '',
                    }
                self.layer_info[layer_key]['params'].append(p)

    def _get_or_init_layer_state(self, layer_key, layer_params, device):
        if layer_key not in self.layer_state:
            self.layer_state[layer_key] = {
                'sum_sq_accumulator': torch.zeros(_layer_shape(layer_params[0]),
                                                  device=device, dtype=torch.float32)
            }
        # r_ema lives in optimizer.state (state_dict-visible) and is shared by
        # all params of the layer, mirroring KourkoutasHelper's sync logic.
        representative = layer_params[0]
        external = self.optimizer.state[representative].get('kourkoutas_r_ema')
        internal = self.layer_state[layer_key].get('kourkoutas_r_ema')
        if external is not None and (internal is None or internal is not external):
            self.layer_state[layer_key]['kourkoutas_r_ema'] = external
            for p in layer_params:
                self.optimizer.state[p]['kourkoutas_r_ema'] = external
            return external
        if internal is None:
            new_ema = torch.zeros(_layer_shape(representative), device=device,
                                  dtype=torch.float32)
            self.layer_state[layer_key]['kourkoutas_r_ema'] = new_ema
            for p in layer_params:
                self.optimizer.state[p]['kourkoutas_r_ema'] = new_ema
            return new_ema
        for p in layer_params:
            if 'kourkoutas_r_ema' not in self.optimizer.state[p]:
                self.optimizer.state[p]['kourkoutas_r_ema'] = internal
        return internal

    def prepare_step(self, current_step: int, device):
        """Dynamic beta2 from the completed accumulator of the previous step."""
        master_defaults = self.optimizer.defaults
        beta2_log = []
        # layer_info was built once from the enabled groups; do not re-check
        # the group flag here (Muon/AdaMuon _init_state flips
        # 'adam_kourkoutas_beta' to False for muon params).
        for layer_key, info in self.layer_info.items():
            group = info['group_ref']
            r_ema = self._get_or_init_layer_state(layer_key, info['params'], device)
            accumulator = self.layer_state[layer_key]['sum_sq_accumulator']
            pooled_grad_norm = torch.sqrt(accumulator)

            prefix = info.get('prefix', '')
            ema_alpha = group.get(f'{prefix}ema_alpha', master_defaults[f'{prefix}ema_alpha'])
            beta2_max = group.get(f'{prefix}betas', master_defaults[f'{prefix}betas'])[1]
            beta2_min = group.get(f'{prefix}beta2_min', master_defaults[f'{prefix}beta2_min'])
            tiny_spike = group.get(f'{prefix}tiny_spike', master_defaults[f'{prefix}tiny_spike'])
            k_warmup_steps = group.get(f'{prefix}k_warmup_steps', master_defaults[f'{prefix}k_warmup_steps'])

            r_ema.mul_(ema_alpha).add_(pooled_grad_norm, alpha=1.0 - ema_alpha)
            raw = pooled_grad_norm / (r_ema + tiny_spike)
            sun = raw / (1.0 + raw)
            beta2_target = beta2_max - (beta2_max - beta2_min) * sun
            weight = min(1.0, current_step / k_warmup_steps) if k_warmup_steps > 0 else 1.0
            beta2 = (1.0 - weight) * beta2_max + weight * beta2_target

            # Always store beta2 as a tensor (0-dim for scalar layers,
            # row/col-shaped for OFT/LoRA); foreach_beta2_update handles
            # 0-dim tensor scalars, so no .item() sync is needed.
            self.layer_state[layer_key]['dynamic_beta2'] = beta2
            accumulator.zero_()
            beta2_log.append(beta2)
        self._last_beta2_log = beta2_log

    @property
    def last_beta2_stats(self):
        """Mean dynamic beta2 across layers; syncs only when read."""
        if not self._last_beta2_log:
            return {}
        means = [b.mean().item() if isinstance(b, torch.Tensor) else float(b)
                 for b in self._last_beta2_log]
        return {'mean': sum(means) / len(means)}

    def maybe_prepare_step(self, current_step: int, device):
        if self._current_step_prepared < current_step:
            self.prepare_step(current_step, device)
        self._current_step_prepared = current_step

    def get_beta2(self, p: torch.Tensor, group: dict):
        layer_key = self.optimizer.layer_key_fn(p)
        beta2_default = group.get('betas', group.get('adam_betas'))[1] \
            if group.get('betas', group.get('adam_betas')) else 0.999
        return self.layer_state.get(layer_key, {}).get('dynamic_beta2', beta2_default)

    def accumulate(self, params: list[torch.Tensor], grads: list[torch.Tensor]) -> None:
        """Batched squared-norm accumulation for the next step's prepare_step.

        Grad squares are reduced in the input dtype (triton_foreach_sum,
        square=True); only the per-param reduction outputs are cast to fp32
        and folded into the layer accumulator. Mirrors
        ``KourkoutasHelper.accumulate_gradient_sq_norm`` (force=True branch:
        the reference's use_current_step hook has no foreach counterpart).
        """
        by_layer: dict = {}
        for p, g in zip(params, grads):
            layer_key = self.optimizer.layer_key_fn(p)
            if layer_key in self.layer_info and layer_key in self.layer_state:
                by_layer.setdefault(layer_key, []).append((p, g))
        for layer_key, members in by_layer.items():
            p0 = members[0][0]
            if getattr(p0, '_is_oft', False) or getattr(p0, '_is_lora_A', False):
                dim, keepdim = 1, True
            elif getattr(p0, '_is_lora_B', False):
                dim, keepdim = 0, True
            else:
                dim, keepdim = -1, False
            partials = triton_foreach_sum([g for _, g in members], dim=dim,
                                          keepdim=keepdim, square=True)
            cast = _foreach_cast_to(partials, [torch.float32] * len(partials))
            # dim=-1 partials are per-row sums; the scalar accumulator needs
            # the total over all rows and params, row/col partials fold over
            # the param axis only.
            folded = torch.stack(cast).sum() if not keepdim else torch.stack(cast).sum(0)
            self.layer_state[layer_key]['sum_sq_accumulator'].add_(folded)


def foreach_beta2_update(exp_avg_sqs, grads, beta2s) -> None:
    """``v = beta2 * v + (1 - beta2) * g^2`` with per-param beta2 (float or tensor).

    Float beta2s (the unmapped-layer fallback) use the batched
    ``_foreach_addcmul_`` form. Tensor beta2s (0-dim scalars from
    prepare_step, or OFT / LoRA row/col shapes) go through the fused
    triton kernel in all cases (scalar / row / col regimes); only the
    CPU / non-contig safety fallback uses the torch chain. Keeping beta2
    as a tensor avoids the ``.item()`` sync in prepare_step.
    """
    float_idx = [i for i, b in enumerate(beta2s) if not isinstance(b, torch.Tensor)]
    tensor_idx = [i for i, b in enumerate(beta2s) if isinstance(b, torch.Tensor)]
    if float_idx:
        torch._foreach_mul_([exp_avg_sqs[i] for i in float_idx],
                            [beta2s[i] for i in float_idx])
        torch._foreach_addcmul_(
            [exp_avg_sqs[i] for i in float_idx],
            [grads[i] for i in float_idx], [grads[i] for i in float_idx],
            scalars=[1.0 - beta2s[i] for i in float_idx])
    if tensor_idx:
        triton_foreach_beta2_update_(
            [exp_avg_sqs[i] for i in tensor_idx],
            [grads[i] for i in tensor_idx],
            [beta2s[i] for i in tensor_idx])
