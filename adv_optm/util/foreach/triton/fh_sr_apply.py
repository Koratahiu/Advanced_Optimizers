"""Full fused bf16 SR apply: standard + centered wd (cautious, wd_scaler,
wd/cwd targets, anchor dequant) + update + stochastic rounding in one
grouped launch, no fp32 upcast temps. Bitwise vs the split-foreach path
(_apply_weight_decay on fp32 upcasts + _foreach_stochastic_round_).

Noise is either pre-drawn int32 tensors (``noise``) or generated
in-kernel from the torch CUDA generator's philox state (``seed`` +
per-tensor ``counters``), replicating torch's grid-stride philox
kernel (DistributionTemplates.h): with stride = 256 * grid.x
(grid.x = min(ceil(numel/256), SMs * max_threads_per_mp // 256)),
element i of tensor j is
``philox(seed, counter=counters[j] + i // (stride*4),
subsequence=i % stride)[(i // stride) % 4] & 0xFFFF``, so no
int32 noise tensors (2x bf16 param bytes) need materializing.

Wd/cwd op forms (from the FULL list, like the old _pick_wd_form):
mode 1: uniform floats -> alpha form (tl.math.fma, bitwise ==
torch._foreach_add_(alpha=-w)); mode 2: non-uniform floats / 0-dim
tensors -> mul-sub (p - w*t, fp fusion off); mode 3: full-shape
tensors (wd_scaler) -> elementwise mul-sub. Cautious wd always uses
mul-sub (masks*wd then addcmul == mul-sub in fp32)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .fh_grouped import _RestoreState, _autotune_do_bench, _elem_configs, _get_meta_table, num_sms
from .fh_norm import _get_x_table

__all__ = ["triton_foreach_sr_apply_"]

_TL_DTYPE = {
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}

# In-place via pointer tables (targets): restore targets around every config
# trial with _RestoreState hooks (set before each launch).
_SR_APPLY_STATE = _RestoreState()


@triton.autotune(
    _elem_configs(), key=["G", "DTYPE", "W_MODE", "C_MODE", "CAUTIOUS",
                          "HAS_X", "HAS_CX", "HAS_ANCHOR", "HAS_NOISE"],
    pre_hook=_SR_APPLY_STATE.pre, post_hook=_SR_APPLY_STATE.post,
    do_bench=_autotune_do_bench,
    cache_results=True,
)
@triton.jit
def _sr_apply_grouped_kernel(
    t_table, u_table, n_table, ctr_table, stride_table, meta,
    w_table, we_table, x_table,
    cw_table, cwe_table, cx_table, a_table,
    SEED,
    G,
    NUM_SM: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
    W_MODE: tl.constexpr,   # 0 none; 1 alpha; 2 scalar mul-sub; 3 elem mul-sub
    C_MODE: tl.constexpr,   # same, for centered wd
    CAUTIOUS: tl.constexpr,
    HAS_X: tl.constexpr,    # standard decay target from x_table (else = p)
    HAS_CX: tl.constexpr,   # centered decay target from cx_table (else p - anchor)
    HAS_ANCHOR: tl.constexpr,
    HAS_NOISE: tl.constexpr,  # pre-drawn noise table (else in-kernel philox draw)
    XDTYPE: tl.constexpr,
    CXDTYPE: tl.constexpr,
    ADTYPE: tl.constexpr,
):
    """Grouped persistent SR apply over heterogeneous shapes. Meta (int32):
    numel. Standard wd then centered wd, then update, then SR rounding --
    mirroring _apply_weight_decay's order."""
    tile_idx = tl.program_id(0)
    last_end = 0
    for g in range(G):
        numel = tl.load(meta + g)
        num_tiles = (numel + BLOCK - 1) // BLOCK

        while tile_idx >= last_end and tile_idx < last_end + num_tiles:
            t_ptr = tl.load(t_table + g).to(tl.pointer_type(tl.bfloat16))
            u_ptr = tl.load(u_table + g).to(tl.pointer_type(DTYPE))

            # int64 pointer-offset product (meta stays int32 -- see fh_grouped)
            off = (tile_idx - last_end).to(tl.int64) * BLOCK
            offs = off + tl.arange(0, BLOCK)
            m = offs < numel

            t = tl.load(t_ptr + offs, mask=m, other=0.0).to(tl.float32)
            u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)

            if W_MODE != 0:
                if CAUTIOUS:
                    # sign(u*t) + 1 clamped to 1: 1 if product >= 0 else 0
                    wmask = tl.where(u * t >= 0.0, 1.0, 0.0)
                if HAS_X:
                    x_ptr = tl.load(x_table + g).to(tl.pointer_type(XDTYPE))
                    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
                else:
                    x = t  # decay target defaults to p (original, pre-decay)
                if W_MODE == 1 and not CAUTIOUS:
                    # fma == _foreach_add_(p, target, alpha=-w)
                    t = tl.math.fma(-tl.load(w_table + g), x, t)
                else:
                    if W_MODE == 3:
                        we_ptr = tl.load(we_table + g).to(tl.pointer_type(tl.float32))
                        w = tl.load(we_ptr + offs, mask=m, other=0.0)
                    else:
                        w = tl.load(w_table + g)
                    if CAUTIOUS:
                        w = w * wmask
                    # mul-sub (fp fusion off at launch): matches the
                    # non-fused mul-then-add / addcmul paths in fp32; a bf16
                    # decay target rounds the product to bf16 first
                    # (_foreach_mul on a bf16 tensor)
                    if HAS_X and XDTYPE == tl.bfloat16:
                        t = t - (w * x).to(tl.bfloat16).to(tl.float32)
                    else:
                        t = t - w * x

            if C_MODE != 0:
                if HAS_CX:
                    cx_ptr = tl.load(cx_table + g).to(tl.pointer_type(CXDTYPE))
                    d = tl.load(cx_ptr + offs, mask=m, other=0.0).to(tl.float32)
                else:
                    # decay target = post-standard-wd p - dequantized anchor
                    a_ptr = tl.load(a_table + g).to(tl.pointer_type(ADTYPE))
                    d = t - tl.load(a_ptr + offs, mask=m, other=0.0).to(tl.float32)
                if CAUTIOUS:
                    cmask = tl.where(u * d >= 0.0, 1.0, 0.0)
                if C_MODE == 1 and not CAUTIOUS:
                    t = tl.math.fma(-tl.load(cw_table + g), d, t)
                else:
                    if C_MODE == 3:
                        cwe_ptr = tl.load(cwe_table + g).to(tl.pointer_type(tl.float32))
                        cw = tl.load(cwe_ptr + offs, mask=m, other=0.0)
                    else:
                        cw = tl.load(cw_table + g)
                    if CAUTIOUS:
                        cw = cw * cmask
                    if HAS_CX and CXDTYPE == tl.bfloat16:
                        t = t - (cw * d).to(tl.bfloat16).to(tl.float32)
                    else:
                        t = t - cw * d

            # update: t - u == _foreach_add_(alpha=-1) bitwise in fp32
            t = t - u
            bits = t.to(tl.int32, bitcast=True)
            if HAS_NOISE:
                n_ptr = tl.load(n_table + g).to(tl.pointer_type(tl.int32))
                noise = tl.load(n_ptr + offs, mask=m, other=0)
            else:
                # torch.randint(0, 65536, generator=...) philox draw
                # (grid-stride, unroll 4; see module docstring):
                # counter = base + i // (stride*4), subsequence = i % stride,
                # lane = (i // stride) % 4. Base counter = generator
                # offset // 4 (see fh_param_update).
                stride = tl.load(stride_table + g).to(tl.int32)
                ctr = tl.load(ctr_table + g).to(tl.int32) + (offs // (stride * 4)).to(tl.int32)
                r0, r1, r2, r3 = tl.philox(
                    SEED, ctr + tl.zeros((BLOCK,), tl.int32),
                    tl.zeros((BLOCK,), tl.int32), (offs % stride).to(tl.int32),
                    tl.zeros((BLOCK,), tl.int32),
                )
                lane = ((offs // stride) % 4).to(tl.int32)
                noise = tl.where(
                    lane == 0, r0,
                    tl.where(lane == 1, r1, tl.where(lane == 2, r2, r3)),
                )
                noise = (noise & 0xFFFF).to(tl.int32)
            res = (noise + bits) & (-65536)  # mask off the low 16 mantissa bits
            out = res.to(tl.float32, bitcast=True).to(tl.bfloat16)
            tl.store(t_ptr + offs, out, mask=m)

            tile_idx += NUM_SM
        last_end += num_tiles


_DEVICE_PROPS: dict = {}


def _philox_stride(numel: int, device: torch.device) -> int:
    """Grid-stride of torch's philox distribution kernel for a draw of
    ``numel`` elements (DistributionTemplates.h ``calc_execution_policy``):
    block_size 256, grid capped at SMs * (max_threads_per_mp // 256)."""
    props = _DEVICE_PROPS.get(device)
    if props is None:
        props = torch.cuda.get_device_properties(device)
        _DEVICE_PROPS[device] = props
    grid = min((numel + 255) // 256,
               props.multi_processor_count * (props.max_threads_per_multi_processor // 256))
    return 256 * grid


def _build_scalar_table(vals: list, device: torch.device) -> torch.Tensor:
    """fp32 1-D CUDA scalar table; floats tensorized in one batched H2D."""
    if all(isinstance(v, float) for v in vals):
        return torch.tensor(vals, dtype=torch.float32, device=device)
    views: list = [None] * len(vals)
    float_idx: list[int] = []
    for i, v in enumerate(vals):
        if isinstance(v, torch.Tensor):
            views[i] = v
        else:
            float_idx.append(i)
    if float_idx:
        buf = torch.tensor([vals[i] for i in float_idx], dtype=torch.float32, device=device)
        for k, i in enumerate(float_idx):
            views[i] = buf[k]
    return torch.stack(views)


def _wd_mode(vals: list) -> int:
    """Mode from a full wd/cwd list: 0 none; 1 uniform floats (alpha);
    2 scalar (non-uniform floats / 0-dim tensors); 3 full-shape tensors."""
    active = [v for v in vals if v is not None]
    if not active:
        return 0
    if any(isinstance(v, torch.Tensor) and v.dim() > 0 for v in active):
        return 3
    if all(isinstance(v, torch.Tensor) for v in active):
        return 2
    if len(set(active)) == 1 and isinstance(active[0], float):
        return 1
    return 2


def triton_foreach_sr_apply_(
    targets: list[torch.Tensor],
    sources: list[torch.Tensor],
    noise: list[torch.Tensor] | None = None,
    wd: list | None = None,
    decay_targets: list | None = None,
    cwd: list | None = None,
    cwd_targets: list | None = None,
    anchors: list | None = None,
    cautious: bool = False,
    seed: list[int] | None = None,
    counters: list[int] | None = None,
) -> None:
    """Full fused bf16 SR apply (see module docstring).

    Noise: either pre-drawn int32 CUDA contiguous ``noise`` tensors
    (shape == target shape), or in-kernel philox draws from
    ``seed`` (per-tensor seed list) + ``counters`` (per-tensor philox
    counter, i.e. the generator offset // 4 at that param's draw).
    Exactly one of the two modes must be given.
    wd/cwd: float, 0-dim fp32 CUDA tensor, or full-shape fp32 CUDA
    contiguous tensor (numel == target numel); None entries skip decay.
    decay_targets / cwd_targets: bf16/fp32 CUDA contiguous or None
    (standard target defaults to p; centered target defaults to
    p - anchor). anchors: fp32 / float8_e4m3fn CUDA contiguous or None;
    centered decay requires cwd_targets or anchors per tensor."""
    if not targets:
        return
    n = len(targets)
    has_noise = noise is not None
    assert has_noise != (seed is not None and counters is not None), (
        "triton_foreach_sr_apply_: give either noise or seed+counters"
    )
    if not has_noise:
        assert len(seed) == n and len(counters) == n, (
            "triton_foreach_sr_apply_: seed/counters must align with targets"
        )

    def _check_vals(vals, name):
        if vals is None:
            return
        assert len(vals) == n, f"triton_foreach_sr_apply_: {name} must align with targets"
        for j, v in enumerate(vals):
            if v is None or isinstance(v, float):
                continue
            assert (
                isinstance(v, torch.Tensor) and v.is_cuda and v.is_contiguous()
                and v.dtype == torch.float32
                and (v.dim() == 0 or v.numel() == targets[j].numel())
            ), f"triton_foreach_sr_apply_: {name} entries must be float, 0-dim fp32, or full-shape fp32 CUDA"

    _check_vals(wd, "wd")
    _check_vals(cwd, "cwd")
    for name, vals in (("decay_targets", decay_targets), ("cwd_targets", cwd_targets)):
        if vals is not None:
            assert len(vals) == n, f"triton_foreach_sr_apply_: {name} must align with targets"
            for t in vals:
                if t is None:
                    continue
                assert (
                    isinstance(t, torch.Tensor) and t.is_cuda and t.is_contiguous()
                    and t.dtype in (torch.bfloat16, torch.float32)
                ), f"triton_foreach_sr_apply_: {name} must be bf16/fp32 CUDA contiguous or None"
    if anchors is not None:
        assert len(anchors) == n, "triton_foreach_sr_apply_: anchors must align with targets"
        for a in anchors:
            if a is None:
                continue
            assert (
                isinstance(a, torch.Tensor) and a.is_cuda and a.is_contiguous()
                and a.dtype in (torch.float32, torch.float8_e4m3fn)
            ), "triton_foreach_sr_apply_: anchors must be fp32/float8_e4m3fn CUDA contiguous or None"
        # Triton has no fp8 on pre-Blackwell archs (e.g. Ampere): dequantize
        # float8 anchors to fp32 in one batched foreach copy (the split
        # path does the same via _foreach_cast_to).
        if any(isinstance(a, torch.Tensor) and a.dtype == torch.float8_e4m3fn
               for a in anchors):
            from ..fh_cast_util import _foreach_cast_to
            idx = [j for j, a in enumerate(anchors) if a is not None]
            cast = _foreach_cast_to(
                [anchors[j] for j in idx], [torch.float32] * len(idx))
            anchors = [anchors[j] for j in range(n)]
            for k, j in enumerate(idx):
                anchors[j] = cast[k]

    w_mode = _wd_mode(wd) if wd is not None else 0
    c_mode = _wd_mode(cwd) if cwd is not None else 0

    def _present(vals, j):
        return vals is not None and vals[j] is not None

    def _xkey(j):
        if not _present(wd, j):
            return None
        dt = decay_targets[j] if decay_targets is not None else None
        return dt.dtype if dt is not None else None

    def _cxkey(j):
        if not _present(cwd, j):
            return None
        if cwd_targets is not None and cwd_targets[j] is not None:
            return ("t", cwd_targets[j].dtype)
        if anchors is not None and anchors[j] is not None:
            return ("a", anchors[j].dtype)
        return None  # cwd without target/anchor: skipped (mirrors _apply_weight_decay)

    buckets: dict = {}
    for j, (t, u) in enumerate(zip(targets, sources)):
        assert t.is_cuda and t.is_contiguous() and t.dtype == torch.bfloat16, (
            "triton_foreach_sr_apply_: targets must be bf16 CUDA contiguous"
        )
        assert u.is_cuda and u.is_contiguous() and u.dtype in (torch.bfloat16, torch.float32), (
            "triton_foreach_sr_apply_: sources must be bf16/fp32 CUDA contiguous"
        )
        if has_noise:
            nz = noise[j]
            assert nz.is_cuda and nz.is_contiguous() and nz.dtype == torch.int32, (
                "triton_foreach_sr_apply_: noise must be int32 CUDA contiguous"
            )
            assert nz.numel() == t.numel(), (
                "triton_foreach_sr_apply_: noise shape must match target shape"
            )
        cx = _cxkey(j)
        buckets.setdefault(
            (t.device, u.dtype, _present(wd, j), _present(cwd, j),
             _xkey(j), cx[0] if cx else None, cx[1] if cx else None),
            [],
        ).append(j)

    for members in buckets.values():
        device = targets[members[0]].device
        dtype = sources[members[0]].dtype
        has_w = _present(wd, members[0])
        # centered decay needs a target or anchor (mirrors _apply_weight_decay:
        # cwd without anchors/cwd_target is skipped entirely)
        has_c = _present(cwd, members[0]) and _cxkey(members[0]) is not None
        has_x = _xkey(members[0]) is not None
        cx = _cxkey(members[0])
        has_cx = cx is not None and cx[0] == "t"
        has_anchor = cx is not None and cx[0] == "a"
        # effective modes: absent tensors take no decay in this bucket
        bm_w = w_mode if has_w else 0
        bm_c = c_mode if has_c else 0
        meta = _get_meta_table([[targets[j].numel()] for j in members], device)
        t_table = _get_x_table([targets[j].data_ptr() for j in members], device, torch.bfloat16)
        u_table = _get_x_table([sources[j].data_ptr() for j in members], device, dtype)
        if has_noise:
            n_table = _get_x_table([noise[j].data_ptr() for j in members], device, torch.int32)
            ctr_table = meta  # dead branches
            stride_table = meta
        else:
            n_table = meta  # dead branches
            ctr_table = torch.tensor(
                [counters[j] for j in members], dtype=torch.int32, device=device
            )
            stride_table = torch.tensor(
                [_philox_stride(targets[j].numel(), device) for j in members],
                dtype=torch.int32, device=device,
            )

        def _scalar_table(vals, present):
            if not present or bm_mode(vals) not in (1, 2):
                return meta  # scalar modes only; elem mode uses we_table
            return _build_scalar_table(
                [0.0 if vals[j] is None else vals[j] for j in members], device
            )

        def _elem_table(vals, present, mode):
            if mode != 3 or not present:
                return meta
            return _get_x_table(
                [(vals[j] if vals[j] is not None else targets[j]).data_ptr()
                 for j in members],
                device, torch.float32,
            )

        def bm_mode(vals):
            return _wd_mode([vals[j] for j in members]) if vals is not None else 0

        w_table = _scalar_table(wd, has_w) if wd is not None else meta
        we_table = _elem_table(wd, has_w, bm_w) if wd is not None else meta
        cw_table = _scalar_table(cwd, has_c) if cwd is not None else meta
        cwe_table = _elem_table(cwd, has_c, bm_c) if cwd is not None else meta
        if has_x:
            x_table = _get_x_table(
                [decay_targets[j].data_ptr() for j in members], device, _xkey(members[0])
            )
        else:
            x_table = t_table  # target = p (dead branch; table never loaded)
        if has_cx:
            cx_table = _get_x_table(
                [cwd_targets[j].data_ptr() for j in members], device, cx[1]
            )
        else:
            cx_table = meta  # dead branch
        if has_anchor:
            a_table = _get_x_table(
                [anchors[j].data_ptr() for j in members], device, cx[1]
            )
        else:
            a_table = meta  # dead branch

        _SR_APPLY_STATE.tensors = [targets[j] for j in members]
        _sr_apply_grouped_kernel[(num_sms(device),)](
            t_table, u_table, n_table, ctr_table, stride_table, meta,
            w_table, we_table, x_table, cw_table, cwe_table, cx_table, a_table,
            seed[members[0]] if not has_noise else 0,
            len(members),
            NUM_SM=num_sms(device), DTYPE=_TL_DTYPE[dtype],
            W_MODE=bm_w, C_MODE=bm_c, CAUTIOUS=cautious,
            HAS_X=has_x, HAS_CX=has_cx, HAS_ANCHOR=has_anchor,
            HAS_NOISE=has_noise,
            XDTYPE=_TL_DTYPE[_xkey(members[0])] if has_x else _TL_DTYPE[torch.float32],
            CXDTYPE=_TL_DTYPE[cx[1]] if cx else _TL_DTYPE[torch.float32],
            ADTYPE=_TL_DTYPE[cx[1]] if cx else _TL_DTYPE[torch.float32],
            enable_fp_fusion=False,
        )
