import torch

from typing import Tuple, Optional

from .foreach import foreach_lion
from ..util import param_update
from ..util.OrthoGrad import _orthogonalize_gradient
from ..util.factorization_util import _get_effective_shape, _reconstruct_state, _factorize_state, _pack_bools, _unpack_bools
from ..util.lion_k import _get_lion_k_update
from ..util.scaled_optm import scale_update, is_spectral, init_spectral_norm
from ..util.centered_decay import _init_anchor
from ..util.signed_util import apply_stochastic_sign_
from ..util.state_util import init_state_tensor, get_state, set_state, upcast_grad_for_precision


class Lion_adv(torch.optim.Optimizer):
    """
    Implements the SMMF technique for Lion algorithm.

    This optimizer combines the Lion update rule with the memory-saving low-rank
    compression (SMMF) technique from https://arxiv.org/abs/2412.08894.

    Args:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups.
        lr (float, optional): learning rate (default: 1e-4).
        betas (Tuple[float, float], optional): coefficients for computing
            running averages of the update (default: (0.9, 0.99)).
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0.0).
        cautious_wd (bool): Enables Cautious Weight Decay. If True, weight decay is
            applied only to parameter coordinates where the sign of the parameter
            and the sign of the optimizer update align (default: False).
        scaled_wd (bool): Enables scale-invariant, dimension-scaled weight decay. If True, weight decay is scaled by the relative learning rate and parameter dimension. (default: False).
        vector_reshape (bool, optional): whether to reshape 1D vectors into 2D
            matrices to apply low-rank compression (default: True).
        stochastic_rounding (bool, optional): whether to use stochastic
            rounding for BF16 parameter updates (default: True).
        orthogonal_gradient (bool): whether to orthogonalize the gradient (default: False).
        kappa_p (float, optional): The p-value for the Lp-norm in Lion-K (domain [1.0, 2.0]).
            - 1.0: Standard Lion (sign update).
            - 2.0: Spherical Lion (normalized L2 update).
            - values between 1.0 and 2.0 interpolate behavior.
            (default: 1.0).
        auto_kappa_p (bool, optional): If True, automatically determines kappa_p based on
            parameter dimensionality. Sets p=2.0 for 4D tensors (Conv2D) (Biases/Norms) to
            use Spherical updates, and p=1.0 for others (Linear/Embeddings) to use Sign
            updates. Overrides explicit kappa_p value. (default: False).
        stochastic_sign (bool): whether to use the Stochastic Sign operator. (default: False)
        centered_wd (float): Centered Weight Decay coefficient. Instead of decaying weights
            toward zero, they are decayed toward their initial values (anchors). This
            can be used together with standard weight decay. (default: 0.0)
        centered_wd_mode (str): The quantization format used to store the anchor
            weights to save VRAM. Options include:
            'full': Stores anchors in the original parameter's precision.
            'float8': Uses torch.float8_e4m3fn for a balance of precision and memory.
            'int8': Uses 8-bit block-wise quantization (block size 128).
            'int4': Uses 4-bit block-wise quantization (block size 32).
        state_precision (str): Precision method for states. Options: 'auto'
            (parameter precision), 'fp32', 'factored' (SMMF low-rank FP32), 'bf16_sr'
            (with stochastic rounding), 'int8_sr'. (default: 'auto')
        nnmf_factor (bool): whether to use the factorization or use the
            uncompressed optimizer. (default: True)
        spectral_normalization (bool): Enable explicit spectral normalization using power iteration. (default: False)
        compiled_optimizer (bool): Compiles the core step function using torch.compile
            for faster execution. (default: False)
        foreach (bool): If True, uses foreach/multi-tensor operations (torch._foreach_*
            + fused Triton kernels) for the step. Only a subset of features is
            supported (state_precision 'auto'/'fp32', centered_wd mode 'full'/'float8').
            (default: False)
        mutate_grads (bool): Foreach-only opt-in; Lion_adv IGNORES it (the update
            needs both the raw grads and the previous momentum buffer, so the
            temporary update tensor is unavoidable). Accepted for API parity
            with the other optimizers. (default: False)
    """

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.99),
        # Decoupled/cautious weight decay
        weight_decay: float = 0.0,
        cautious_wd: bool = False,
        scaled_wd: bool = False,
        # Stochastic Rounding for BF16
        stochastic_rounding: bool = True,
        # OrthoGrad
        orthogonal_gradient: str = 'disabled', # 'flattened', 'iterative', 'per_row'
        # Lion-k
        kappa_p: float = 1.0,
        auto_kappa_p: bool = False,
        # Stochastic Sign Operator
        stochastic_sign: bool = False,
        # Centered WD
        centered_wd: float = 0.0,
        centered_wd_mode: str = 'float8',
        # Spectral Normed Optimizer
        spectral_normalization: bool = False,
        # States precision
        state_precision: str = "auto", # 'fp32', 'factored', 'bf16_sr', 'int8_sr'.
        # SMMF factorization
        nnmf_factor: bool = False,
        vector_reshape: bool = False,
        # torch.compile
        compiled_optimizer: bool = False,
        # Foreach/multi-tensor step (torch._foreach_* + fused Triton kernels)
        foreach: bool = False,
        mutate_grads: bool = False,
    ):
        if not lr > 0.0:
            raise ValueError(f"Learning rate must be > 0.0, but got {lr}")
        if not all(0.0 <= beta <= 1.0 for beta in betas):
            raise ValueError(f"Betas should be in [0.0, 1.0], but got {betas}")
        if not weight_decay >= 0.0:
            raise ValueError(f"Weight decay must be >= 0.0, but got {weight_decay}")

        state_precision = state_precision.lower()
        valid_precisions = {"auto", "fp32", "factored", "bf16_sr", "int8_sr"}
        if state_precision not in valid_precisions:
            raise ValueError(f"state_precision must be one of {valid_precisions}. Got {state_precision}")

        # Legacy backwards compatibility support for `nnmf_factor=True`
        if nnmf_factor:
            state_precision = "factored"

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

        defaults = dict(
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            cautious_wd=cautious_wd,
            scaled_wd=scaled_wd,
            vector_reshape=vector_reshape,
            orthogonal_gradient=orthogonal_gradient,
            kappa_p=kappa_p,
            auto_kappa_p=auto_kappa_p,
            stochastic_sign=stochastic_sign,
            spectral_normalization=spectral_normalization,
            nnmf_factor=nnmf_factor,
            state_precision=state_precision,
            centered_wd= centered_wd,
            centered_wd_mode= centered_wd_mode,
            compiled_optimizer=compiled_optimizer,
            foreach=foreach,
            mutate_grads=mutate_grads,
        )
        self.stochastic_rounding = stochastic_rounding
        self._init_lr = lr if lr > 0 else 1
        super().__init__(params, defaults)

        self.init_step()

        if self.stochastic_rounding:
            # For deterministic stochastic rounding, we need to seed the generator
            # for each device used by the parameters.
            devices = {p.device for group in self.param_groups for p in group['params'] if p.dtype == torch.bfloat16}
            for device in devices:
                param_update.set_seed(device)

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
    def supports_fused_back_pass(self) -> bool:
        """Returns whether the optimizer supports fused backward pass."""
        return True

    @property
    def supports_memory_efficient_fp16(self) -> bool:
        """Returns whether the optimizer supports memory-efficient FP16."""
        return True

    @property
    def supports_flat_params(self) -> bool:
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

            if state['factored']:
                state['effective_shape'] = _get_effective_shape(p.numel())
                d1, d2 = state['effective_shape']
                state['mu_m_nmf'] = torch.zeros(d1, device=device, dtype=torch.float32)
                state['mv_m_nmf'] = torch.zeros(d2, device=device, dtype=torch.float32)
                packed_d2 = (d2 + 7) // 8
                state['sign'] = torch.zeros((d1, packed_d2), dtype=torch.uint8, device=device)
                state['shifter'] = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=device, dtype=torch.uint8)
            else: # Fallback to standard Lion
                init_state_tensor(state, 'exp_avg', p.shape, actual_precision, p.device, dtype)

            if group.get('spectral_normalization', False) and is_spectral(p):
                init_spectral_norm(state, p)

            _init_anchor(p, state, group)

    @torch.no_grad()
    def step_parameter(self, p: torch.Tensor, group: dict, i: Optional[int] = None):
        """Performs a single optimization step on a single parameter."""
        if p.grad is None:
            return

        grad = p.grad
        state = self.state[p]
        self.__init_state(p, group)

        state['step'] += 1
        lr = group["lr"]

        random_int_tensor = None
        random_int_state_tensor = None
        random_noise_tensor = None

        if group.get('compiled_optimizer', False):
            if p.dtype == torch.bfloat16 and self.stochastic_rounding:
                # Pre-generate random tensor for stochastic rounding if needed.
                random_int_tensor = param_update._get_random_int_for_sr(p)
                random_int_state_tensor = random_int_tensor
            if group['actual_state_precision'] == 'bf16_sr' and random_int_state_tensor is None:
                random_int_state_tensor = param_update._get_random_int_for_sr(p)
            elif group['actual_state_precision'] == 'int8_sr':
                random_int_state_tensor = param_update._get_random_int_for_8bit_sr(p)
            if group.get('stochastic_sign', False):
                random_noise_tensor = param_update._get_random_noise_for_sso(p)
            lr = torch.as_tensor(lr)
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

        step_param_fn(p, grad, state, group, lr, random_int_tensor, random_int_state_tensor, random_noise_tensor)

    def _step_parameter(self, p, grad, state, group, lr, random_int_tensor, random_int_state_tensor, random_noise_tensor):
        grad = upcast_grad_for_precision(grad, state, group['state_precision'])
        is_vector = p.ndim < 2 or getattr(p, '_is_dora_scale', False) or getattr(p, 'is_vector', False)

        grad = _orthogonalize_gradient(p, grad, group["orthogonal_gradient"])

        # Lion-K Logic
        kappa_p = group.get("kappa_p", 1.0)
        if group.get("auto_kappa_p", False):
            # Apply p=2.0 (Spherical) for 4D (Conv2D)
            # Apply p=1.0 (Sign) for everything else (Linear/Embeddings)
            if p.ndim >= 4:
                kappa_p = 2.0
            else:
                kappa_p = 1.0

        beta1, beta2 = group["betas"]

        if state['factored']:
            # Factored Path
            d1, d2 = state['effective_shape']
            grad_reshaped = grad.view(d1, d2)

            # Reconstruct momentum m_{t-1}
            exp_avg = _reconstruct_state((state['mu_m_nmf'], state['mv_m_nmf'], state['sign'], d2), signed=True, shifter=state['shifter'])

            # Compute update term c_t
            update = torch.lerp(grad_reshaped, exp_avg, beta1)

            # Standard Lion momentum update
            # m_t = beta2 * m_{t-1} + (1-beta2) * g_t
            exp_avg.lerp_(grad_reshaped, 1 - beta2)

            # Compress new momentum m_t and store factors
            state['mu_m_nmf'], state['mv_m_nmf'], state['sign'] = _factorize_state(exp_avg, signed=True, shifter=state['shifter'])
            del exp_avg

            update = update.view(p.shape)

            if group.get('stochastic_sign', False):
                update = apply_stochastic_sign_(update, noise=random_noise_tensor, is_vector=is_vector)
            else:
                update = _get_lion_k_update(update, kappa_p)

        else:
            # Fallback to standard Lion logic
            actual_precision = group['actual_state_precision']

            exp_avg = get_state(state, 'exp_avg', actual_precision)

            # Compute update term
            update = torch.lerp(grad, exp_avg, beta1)

            # Standard Lion momentum update
            exp_avg.lerp_(grad, 1 - beta2)

            set_state(state, 'exp_avg', exp_avg, actual_precision, random_int_state_tensor)
            del random_int_state_tensor

            if group.get('stochastic_sign', False):
                update = apply_stochastic_sign_(update, noise=random_noise_tensor, is_vector=is_vector)
            else:
                update = _get_lion_k_update(update, kappa_p)

        if group.get('spectral_normalization', False):
            update = scale_update(p, update, lr, state=state)
        else:
            update.mul_(lr)

        param_update.apply_parameter_update(self, p, group, update, lr, random_int_tensor=random_int_tensor)

    @torch.no_grad()
    def step(self, closure: Optional[callable] = None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group.get('foreach', False):
                foreach_lion.foreach_step(self, group)
            else:
                for i, p in enumerate(group["params"]):
                    if p.grad is not None:
                        self.step_parameter(p, group, i)

        return loss
