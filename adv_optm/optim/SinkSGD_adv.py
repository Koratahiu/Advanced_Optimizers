import torch

import math

from ..util import param_update
from ..util.factorization_util import _get_effective_shape, _reconstruct_state, _factorize_state
from ..util.OrthoGrad import _orthogonalize_gradient
from ..util.scaled_optm import scale_update, is_spectral, init_spectral_norm
from ..util.centered_decay import _init_anchor, dequantize_anchor
from ..util.state_util import init_state_tensor, get_state, set_state, upcast_grad_for_precision
from ..util.sinkhorn import apply_sr_sinkhorn, get_sinkhorn_wd_scaler, apply_oft_sinkhorn, apply_spectral_oft_sinkhorn
from ..util.signed_util import get_signsgd_wd_target

from .foreach import foreach_sinksgd

class SinkSGD_adv(torch.optim.Optimizer):
    """
    Implements an advanced Stochastic Gradient Descent (SGD) with Sinkhorn Iterative Normalization (SinkSGD) algorithm.
    This is an advanced version of SinkSGD with optional features like
    low-rank factorization of optimizer states (SMMF), OrthoGrad, etc.

    Args:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float): learning rate (default: 1e-3)
        momentum (float): momentum factor (default: 0)
        weight_decay (float): weight decay (L2 penalty or decoupled) (default: 0).
        nesterov (bool): enables Nesterov momentum. Only applicable when momentum
            is non-zero. (default: False)
        nesterov_coef (float, optional): Nesterov coefficient (default: None).
        cautious_wd (bool): Enables Cautious Weight Decay. If True, weight decay is
            applied only to parameter coordinates where the sign of the parameter
            and the sign of the optimizer update align (default: False).
        scaled_wd (bool): Enables scale-invariant, dimension-scaled weight decay. If True, weight decay is scaled by the relative learning rate and parameter dimension. (default: False).
        vector_reshape (bool): whether to reshape 1D vectors into 2D
            matrices to apply low-rank compression (default: True).
        stochastic_rounding (bool): whether to use stochastic
            rounding for BF16 parameter updates (default: True).
        sinkhorn_iterations (int): Number of Sinkhorn iterations for normalization. (default: 5)
        orthogonal_sinkhorn (bool): Whether to use orthogonal Sinkhorn normalization. (default: False)
        oft_mode (bool): Enables OFT-specific skew-symmetric Sinkhorn normalization. If True, uses skew-symmetric Sinkhorn for OFT parameters instead of standard SR-Sinkhorn. (default: False)
        normed_momentum (bool): whether to compute the first moment on the normalized gradient. (default: False)
        snr_cond (bool): whether to apply SNR conditioning. (default: False).
        geometric_wd (bool): Enables geometric weight decay. (default: False).
        orthogonal_gradient (bool): whether to use OrthoGrad. (default: False)
        centered_wd (float): Centered Weight Decay coefficient. Instead of decaying weights
            toward zero, they are decayed toward their initial values (anchors). This
            can be used together with standard weight decay. (default: 0.0)
        centered_wd_mode (str): The quantization format used to store the anchor
            weights to save VRAM. Options include:
            'full', 'float8', 'int8', 'int4'. (default: 'float8')
        spectral_normalization (bool): Enable explicit spectral normalization using power iteration. (default: False)
        nnmf_factor (bool): whether to use factorization or disable it. (default: False)
        state_precision (str): Precision method for states. Options: 'auto'
            (parameter precision), 'fp32', 'factored' (SMMF low-rank FP32), 'bf16_sr',
            'int8_sr'. (default: 'auto')
        compiled_optimizer (bool): Compiles the core step function using torch.compile
            for faster execution. (default: False)
        mutate_grads (bool): Foreach-only opt-in (no effect when foreach=False).
            When True, the foreach step mutates p.grad in place, reusing the
            grad buffers as update scratch instead of allocating full-size
            temporary update tensors -- lowers peak memory. Do not read p.grad
            after optimizer.step() when enabled. Plain-nesterov (momentum>0)
            configs still allocate the update temp. (default: False)
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        # Sinkhorn Iterative Normalization
        sinkhorn_iterations: int = 5,
        orthogonal_sinkhorn: bool = False,
        # OFT-specific Sinkhorn (symmetric)
        oft_mode: bool = False,
        # Normalization then Momentum
        normed_momentum: bool = False,
        # SNR Precondition (requires normed_momentum)
        snr_cond: bool = False,
        # Nesterov Momentum
        nesterov: bool = False,
        nesterov_coef: float | None = None,
        # weight decay features
        geometric_wd: bool = False,
        cautious_wd: bool = False,
        scaled_wd: bool = False,
        # Stochastic Rounding for BF16
        stochastic_rounding: bool = True,
        # OrthoGrad
        orthogonal_gradient: str = 'disabled', # 'flattened', 'iterative', 'per_row'
        # Spectral Normed Optimizer
        spectral_normalization: bool = False,
        # Centered WD
        centered_wd: float = 0.0,
        centered_wd_mode: str = 'float8',
        # States precision
        state_precision: str = "auto",
        # SMMF factorization
        nnmf_factor: bool = False,
        vector_reshape: bool = False,
        # torch.compile
        compiled_optimizer: bool = False,
        # Foreach / multi-tensor
        foreach: bool = False,
        mutate_grads: bool = False,
    ):
        if not (lr >= 0.0):
            raise ValueError(f"Learning-rate should be >= 0.0. Got {lr}")
        if not (momentum >= 0.0):
            raise ValueError(f"Momentum should be >= 0.0. Got {momentum}")
        if not (weight_decay >= 0.0):
            raise ValueError(f"Weight-decay should be >= 0.0. Got {weight_decay}")
        if snr_cond and not normed_momentum and not momentum > 0:
            raise NotImplementedError(f"snr_cond is intended to be used with normed_momentum.")

        # Foreach mode only supports a subset of features (designed for small matrices)
        if foreach:
            _foreach_unsupported = []
            if state_precision not in ("auto", "fp32"):
                _foreach_unsupported.append(f"state_precision='{state_precision}'")
            if nnmf_factor or state_precision == "factored":
                _foreach_unsupported.append("nnmf_factor / factored state")
            if vector_reshape:
                _foreach_unsupported.append("vector_reshape")
            if centered_wd != 0.0 and centered_wd_mode not in ('full', 'float8'):
                _foreach_unsupported.append(f"centered_wd (mode='{centered_wd_mode}')")
            if compiled_optimizer:
                _foreach_unsupported.append("compiled_optimizer")
            if _foreach_unsupported:
                raise ValueError(
                    f"foreach=True does not support the following features: {', '.join(_foreach_unsupported)}. "
                    "Foreach is intended for small-matrix training and does not implement "
                    "memory-saving or advanced features."
                )

        state_precision = state_precision.lower()
        valid_precisions = {"auto", "fp32", "factored", "bf16_sr", "fp16", "int8_sr"}
        if state_precision not in valid_precisions:
            raise ValueError(f"state_precision must be one of {valid_precisions}. Got {state_precision}")

        if nnmf_factor:
            state_precision = "factored"

        defaults = {
            "lr": lr, "momentum": momentum,
            "weight_decay": weight_decay, "nesterov": nesterov, "nesterov_coef": nesterov_coef, "normed_momentum": normed_momentum, "snr_cond": snr_cond,
            "geometric_wd": geometric_wd, "cautious_wd": cautious_wd, "scaled_wd": scaled_wd,
            "orthogonal_gradient": orthogonal_gradient, 
            "compiled_optimizer": compiled_optimizer,
            "sinkhorn_iterations": sinkhorn_iterations,
            "orthogonal_sinkhorn": orthogonal_sinkhorn, "oft_mode": oft_mode,
            "spectral_normalization": spectral_normalization,
            "centered_wd": centered_wd, "centered_wd_mode": centered_wd_mode,
            "state_precision": state_precision,
            "nnmf_factor": nnmf_factor, "vector_reshape": vector_reshape,
            "foreach": foreach,
            "mutate_grads": mutate_grads,
        }
        self.stochastic_rounding = stochastic_rounding
        self._init_lr = lr if lr > 0 else 1
        super().__init__(params, defaults)

        if self.stochastic_rounding:
            devices = {p.device for group in self.param_groups for p in group['params'] if p.dtype == torch.bfloat16}
            for device in devices:
                param_update.set_seed(device)

        self.init_step()

        # Initialize compiled function (by parameter shape)
        self._compiled_step_fns = {}

    def load_state_dict(self, state_dict: dict) -> None:
        """
        Overrides default load_state_dict to implement a workaround for PyTorch's
        automatic dtype casting. It ensures factorized states remain float32 for
        stability, preserves integer/float8 quantized anchor states, and forces
        standard states onto the parameter's current dtype/device.
        """
        super().load_state_dict(state_dict)
        param_update.post_process_loaded_state(self)
        self.init_step()

    @property
    def supports_fused_back_pass(self):
        """Returns whether the optimizer supports fused backward pass."""
        return True

    @property
    def supports_memory_efficient_fp16(self):
        """Returns whether the optimizer supports memory-efficient FP16."""
        return True

    @property
    def supports_flat_params(self):
        """Returns whether the optimizer supports flat parameters."""
        return False

    def init_step(self):
        """Initializes optimizer state for all parameters across all parameter groups."""
        for group in self.param_groups:
            for i, p in enumerate(group['params']):
                self.__init_state(p, group)

    @torch.no_grad()
    def __init_state(self, p, group):
        state = self.state[p]
        # State Initialization
        if 'step' not in state:
            state['step'] = 0

            req_precision = group['state_precision']
            is_vector = len(p.shape) == 1 and not group['vector_reshape']

            state['factored'] = req_precision == 'factored' and not is_vector

            actual_precision = 'auto' if req_precision == 'factored' else req_precision
            group['actual_state_precision'] = actual_precision

            dtype = torch.float32 if (state['factored'] or req_precision == 'factored') else p.dtype
            device = p.device

            if group['momentum'] != 0:
                if state['factored']:
                    state['effective_shape'] = _get_effective_shape(p.numel())
                    d1, d2 = state['effective_shape']

                    state['mu_b_nmf'] = torch.zeros(d1, device=device, dtype=torch.float32)
                    state['mv_b_nmf'] = torch.zeros(d2, device=device, dtype=torch.float32)
                    packed_d2 = (d2 + 7) // 8
                    state['sign'] = torch.zeros((d1, packed_d2), dtype=torch.uint8, device=device)
                    state['shifter'] = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=device, dtype=torch.uint8)
                else: 
                    if group['momentum'] != 0:
                        init_state_tensor(state, 'momentum_buffer', p.shape, actual_precision, p.device, dtype)

            if group.get('spectral_normalization', False) and is_spectral(p):
                init_spectral_norm(state, p)

            _init_anchor(p, state, group)

    @torch.no_grad()
    def step_parameter(self, p: torch.Tensor, group: dict, i: int | None = None):
        """Performs a single optimization step on a single parameter."""
        if p.grad is None:
            return

        grad = p.grad
        state = self.state[p]
        self.__init_state(p, group)

        step_size = group['lr']

        random_int_tensor = None
        random_int_state_tensor = None

        if group.get('compiled_optimizer', False):
            step_size = torch.as_tensor(step_size)
            if p.dtype == torch.bfloat16 and self.stochastic_rounding:
                random_int_tensor = param_update._get_random_int_for_sr(p)
                random_int_state_tensor = random_int_tensor
            if group['actual_state_precision'] == 'bf16_sr' and random_int_state_tensor is None:
                random_int_state_tensor = param_update._get_random_int_for_sr(p)
            elif group['actual_state_precision'] == 'int8_sr':
                random_int_state_tensor = param_update._get_random_int_for_8bit_sr(p)
            # Cache compiled function per-shape
            cache_key = (p.shape, state.get('factored', False))
            if cache_key not in self._compiled_step_fns:
                self._compiled_step_fns[cache_key] = torch.compile(
                    self._step_parameter,
                    fullgraph=True,
                    dynamic=False
                )
            step_param_fn = self._compiled_step_fns[cache_key]
        else:
            step_param_fn = self._step_parameter

        step_param_fn(p, grad, state, group, step_size, random_int_tensor, random_int_state_tensor)

        state['step'] += 1

    def _step_parameter(self, p, grad, state, group, step_size, random_int_tensor, random_int_state_tensor):
        grad = upcast_grad_for_precision(grad, state, group['state_precision'])
        is_vector = grad.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)
        sinkhorn_iterations = group['sinkhorn_iterations']
        orthogonal_sinkhorn = group['orthogonal_sinkhorn']

        momentum = group['momentum']
        normed_mt = group.get('normed_momentum', False)
        nesterov = group['nesterov']
        nesterov_coef = group.get('nesterov_coef', None)
        snr_cond = group.get('snr_cond', False)
        oft_sym = group.get('oft_mode', False)

        vt_row = None
        vt_col = None
        denom = None

        wd_scaler = None
        wd_target = None
        cwd_target = None

        grad = _orthogonalize_gradient(p, grad, group["orthogonal_gradient"])

        if normed_mt:
            # Sinkhorn iterative normalization
            if not is_vector:
                if not oft_sym:
                    grad = apply_sr_sinkhorn(grad, iters=sinkhorn_iterations, p=p, ortho_project=orthogonal_sinkhorn)
                else:
                    grad = apply_oft_sinkhorn(grad, iters=sinkhorn_iterations, p=p, ortho_project=orthogonal_sinkhorn)
            else:
                # For vectors, apply sign operation
                grad = grad.sign_()

        if state['factored']:
            d1, d2 = state['effective_shape']
            grad_reshaped = grad.view(d1, d2)

            if momentum != 0:
                buf = _reconstruct_state((state['mu_b_nmf'], state['mv_b_nmf'], state['sign'], d2), signed=True, shifter=state['shifter'])

                if snr_cond:
                    if not is_vector:
                        buf_2d_sq = buf.view(grad.shape[0], -1).square()
                        vt_row = (1 - buf_2d_sq.mean(dim=-1)).clamp_min_(1e-30)
                        vt_col = (1 - buf_2d_sq.mean(dim=-2)).clamp_min_(1e-30)
                        del buf_2d_sq
                    else:
                        denom = (1.0 - buf.square()).clamp_min_(1e-30).sqrt_().view_as(p)

                if nesterov and normed_mt:
                    # Scale the normalized gradient using empirical buffer magnitude (SNR recovery)
                    normed_grad = buf.abs().mul_(grad_reshaped)

                buf.lerp_(grad_reshaped, 1 - momentum)

                if nesterov:
                    nv_coef = momentum if nesterov_coef is None else nesterov_coef
                    if normed_mt:
                        update = normed_grad.lerp_(buf, nv_coef)
                    else:
                        update = grad_reshaped.lerp(buf, nv_coef)
                else:
                    update = buf.clone()

                # Factorize updated buffer
                for key, val in zip(('mu_b_nmf', 'mv_b_nmf', 'sign'), _factorize_state(buf, signed=True, shifter=state['shifter'])):
                    state[key].copy_(val)

            else:
                update = grad_reshaped.clone()

            update = update.view(p.shape)

        else:  # Standard logic for non-factored tensors
            actual_precision = group['actual_state_precision']

            if momentum != 0:
                buf = get_state(state, 'momentum_buffer', actual_precision)

                if snr_cond:
                    if not is_vector:
                        buf_2d_sq = buf.view(grad.shape[0], -1).square()
                        vt_row = (1 - buf_2d_sq.mean(dim=-1)).clamp_min_(1e-30)
                        vt_col = (1 - buf_2d_sq.mean(dim=-2)).clamp_min_(1e-30)
                        del buf_2d_sq
                    else:
                        denom = (1.0 - buf.square()).clamp_min_(1e-30).sqrt_()

                if nesterov and normed_mt:
                    # Scale the normalized gradient using empirical buffer magnitude (SNR recovery)
                    normed_grad = buf.abs().mul_(grad)

                buf.lerp_(grad, 1 - momentum)

                set_state(state, 'momentum_buffer', buf, actual_precision, random_int_state_tensor)

                if nesterov:
                    nv_coef = momentum if nesterov_coef is None else nesterov_coef
                    if normed_mt:
                        update = normed_grad.lerp_(buf, nv_coef)
                    else:
                        update = grad.lerp(buf, nv_coef)
                else:
                    update = buf.clone()
            else:
                update = grad.clone()

            del random_int_state_tensor

        if snr_cond:
            if not is_vector:
                # Align with Sinkhorn: Alternate row/col preconditioning
                update_2d = update.view(update.shape[0], -1)
                update_2d.mul_(vt_row.rsqrt().unsqueeze(1))
                update_2d.mul_(vt_col.rsqrt().unsqueeze(0))
                update = update_2d.atan_().view_as(p)
            else:
                update.atan2_(denom)

        if not group.get('normed_momentum', False):
            # Sinkhorn iterative normalization
            if not is_vector:
                if not oft_sym:
                    update = apply_sr_sinkhorn(update, iters=sinkhorn_iterations, p=p, ortho_project=orthogonal_sinkhorn)
                else:
                    if group.get('spectral_normalization', False):
                        update = apply_spectral_oft_sinkhorn(p, update, iters=sinkhorn_iterations, lr=step_size, state=state, ortho_project=orthogonal_sinkhorn)
                    else:
                        update = apply_oft_sinkhorn(update, iters=sinkhorn_iterations, p=p, ortho_project=orthogonal_sinkhorn)
            else:
                # For vectors, apply sign operation
                update = update.sign_()

        if group.get('geometric_wd', False):
            if group["weight_decay"] > 0:
                if not is_vector:
                    wd_scaler = get_sinkhorn_wd_scaler(p, row_denom=vt_row, col_denom=vt_col)
                else:
                    wd_target = get_signsgd_wd_target(p, denom=denom)
            if is_vector and group.get('centered_wd', 0.0) > 0 and 'anchor_data' in state:
                anchor = dequantize_anchor(p, state, group, p.dtype)
                cwd_target = get_signsgd_wd_target(p.sub(anchor), denom=denom)
                del anchor

        update_scaling = step_size

        # If spectral normalization was already applied natively in the OFT sinkhorn, skip the scaling block
        spectral_sinkhorn_applied = oft_sym and not normed_mt and group.get('spectral_normalization', False)

        if group.get('spectral_normalization', False) and not spectral_sinkhorn_applied:
            update = scale_update(p, update, update_scaling, state=state)
        elif not spectral_sinkhorn_applied:
            if snr_cond:
                update_scaling = update_scaling * (4/math.pi)
            update.mul_(update_scaling)

        param_update.apply_parameter_update(self, p, group, update, step_size, random_int_tensor=random_int_tensor, wd_scaler=wd_scaler, wd_target=wd_target, cwd_target=cwd_target)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get('foreach', False):
                foreach_sinksgd.foreach_step(self, group)
            else:
                for i, p in enumerate(group['params']):
                    self.step_parameter(p, group, i)

        return loss