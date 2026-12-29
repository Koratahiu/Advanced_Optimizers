"""Grouped persistent Triton helpers: fixed NUM_SM grid, int32 device meta table (keeps last_end/num_tiles int32 -- Triton rejects type-changing loop-carried vars), pointer tables. Single-member buckets use single-tensor kernels.

Shared ``@triton.autotune`` config sets / prune helpers / in-place restore hooks
(see ``fh_autotune`` usage in every kernel module). Autotune picks BLOCK,
num_warps and num_stages per (shape, dtype, constexpr) key on the first call;
cached configs then make later calls launch-bound only. Configs are pruned
with ``early_config_prune`` so oversized tiles are never benchmarked.

All decorators pass ``cache_results=True`` so best configs persist to the
Triton disk cache (``TRITON_CACHE_DIR``) across processes. Stock Triton 3.9
crashes writing the cache when the tuning key holds a ``tl.dtype`` object
(e.g. ``ACC``/``DTYPE`` constexprs): its ``json.dumps({"key": tuning_key})``
raises ``TypeError: Object of type dtype is not JSON serializable``. The
patched ``check_disk_cache`` below stringifies the key -- the stored ``key``
field is informational only (lookup uses the in-memory tuple) -- so every
kernel reuses cached timings on future runs."""

from __future__ import annotations

import builtins
import hashlib
import json
from collections import OrderedDict

import torch
import triton
import triton.language as tl
from triton.compiler.compiler import make_backend
from triton.runtime.autotuner import (
    Autotuner, get_cache_invalidating_env_vars, triton_key,
)
from triton.runtime.cache import get_cache_manager
from triton.runtime.driver import driver

def _acc_dtype(dtype: torch.dtype):
    """Accumulation dtype: fp64 for fp64 inputs, fp32 otherwise (matches torch CUDA)."""
    return tl.float64 if dtype == torch.float64 else tl.float32


def _dim_out_shape(x: torch.Tensor, d: int) -> list[int]:
    """Shape with dim d collapsed to 1 (keepdim output shape)."""
    out = list(x.shape)
    out[d] = 1
    return out


_NUM_SM_CACHE: dict = {}


def num_sms(device) -> int:
    """Physical SM count of device (cached); persistent-kernel grid size."""
    if device not in _NUM_SM_CACHE:
        _NUM_SM_CACHE[device] = torch.cuda.get_device_properties(device).multi_processor_count
    return _NUM_SM_CACHE[device]


# Device metadata-table cache (sizes / strides per group). Same rationale as
# _PTR_TABLE_CACHE in fh_norm: keyed by exact contents, the table stores values rather
# than references, and optimizer shape lists are stable across steps, so a cached table
# is only ever reused for the identical (device, rows) request -- always correct -- and
# the per-call H2D copy disappears in steady-state loops.
_META_TABLE_CACHE: OrderedDict = OrderedDict()
_META_TABLE_CACHE_MAX = 64


# ---------------------------------------------------------------------------
# Disk-cache patch: stock Triton's check_disk_cache json.dumps()s the tuning
# key verbatim, which crashes on tl.dtype key entries (ACC/DTYPE constexprs).
# Stringify the key for the JSON payload only; the lookup key stays the tuple.
# ---------------------------------------------------------------------------
def _check_disk_cache(self, tuning_key, configs, bench_fn):
    # We can't serialize prehooks, so just give up and run the benchmarks.
    if not tuning_key or any(cfg.pre_hook for cfg in configs):
        bench_fn()
        return False

    fn = self.fn
    while not hasattr(fn, "cache_key"):
        fn = fn.fn

    env_vars = get_cache_invalidating_env_vars()
    cache_key = [
        triton_key(),
        make_backend(driver.active.get_current_target()).hash(),
        fn.cache_key,
        str(sorted(env_vars.items())),
        str(tuning_key),
    ] + [str(c) for c in configs]
    cache_key = hashlib.sha256("-".join(cache_key).encode("utf-8")).hexdigest()
    cache = get_cache_manager(cache_key)
    file_name = f"{fn.__name__[:150]}.autotune.json"
    path = cache.get_file(file_name)
    if path:
        with open(path, "r") as cached_configs:
            timings = json.load(cached_configs)["configs_timings"]
            timings = {triton.Config(**config): timing for config, timing in timings}
            self.cache[tuning_key] = builtins.min(timings, key=timings.get)
            self.configs_timings = timings
        return True

    bench_fn()
    cache.put(
        json.dumps({
            "key": [str(k) for k in tuning_key],
            "configs_timings": [
                (config.__dict__, timings)
                for config, timings in self.configs_timings.items()
                if not config.pre_hook
            ],
        }), file_name, binary=False)
    return False


if getattr(Autotuner, "_adv_optm_patched", False) is not True:
    Autotuner.check_disk_cache = _check_disk_cache
    Autotuner._adv_optm_patched = True


# ---------------------------------------------------------------------------
# Shared autotune config sets (all kernels use @triton.autotune; autotuned
# params must NOT be passed explicitly at launch -- Triton raises on conflicts)
# ---------------------------------------------------------------------------

# do_bench with moderate warmup/rep: first-call tuning cost stays ~0.1s/kernel/key.
def _autotune_do_bench(fn, quantiles):
    import triton.testing
    return triton.testing.do_bench(fn, warmup=10, rep=30, quantiles=quantiles)


def _elem_configs():
    """Elementwise grouped kernels (adam_scale / sr_apply / ns_prep): BLOCK x warps."""
    return [
        triton.Config({"BLOCK": b}, num_warps=w, num_stages=1)
        for b in (256, 512, 1024, 2048, 4096)
        for w in (2, 4, 8)
    ]


def _row_configs():
    """Row reduction kernels (sum/norm/mean/prodsum): BLOCK x warps x stages."""
    return [
        triton.Config({"BLOCK": b}, num_warps=w, num_stages=s)
        for b in (32, 64, 128, 256, 512, 1024, 2048, 4096)
        for w in (1, 2, 4, 8)
        for s in (1, 2)
    ]


def _col_configs():
    """Col (strided-axis) reduction kernels: BLOCK_I x warps x stages."""
    return [
        triton.Config({"BLOCK_I": b}, num_warps=w, num_stages=s)
        for b in (32, 64, 128, 256, 512, 1024, 2048, 4096)
        for w in (1, 2, 4, 8)
        for s in (1, 2)
    ]


def _dot_configs():
    """Single-program dot: BLOCK x warps x stages."""
    return [
        triton.Config({"BLOCK": b}, num_warps=w, num_stages=s)
        for b in (32, 64, 128, 256, 512, 1024, 2048, 4096)
        for w in (1, 2, 4, 8)
        for s in (1, 2)
    ]


def _gemm_configs():
    """GEMM kernels (bmm / baddbmm): BLOCK_M x BLOCK_N x BLOCK_K x warps x stages."""
    cfgs = []
    for bm, bn, bk in (
        (16, 16, 16), (32, 32, 32), (32, 32, 64), (32, 64, 32),
        (64, 32, 32), (64, 64, 32), (64, 64, 64), (128, 64, 32),
        (64, 128, 32), (128, 128, 32), (128, 128, 64), (32, 128, 32),
        (128, 32, 32), (16, 32, 32), (32, 16, 32),
    ):
        for w in (4, 8):
            for s in (2, 3, 4):
                cfgs.append(triton.Config(
                    {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
                    num_warps=w, num_stages=s))
    return cfgs


def _gemv_configs():
    """GEMV kernels (mv / bmm N==1): BLOCK_M x BLOCK_K x warps x stages."""
    return [
        triton.Config({"BLOCK_M": bm, "BLOCK_K": bk}, num_warps=w, num_stages=s)
        for bm in (16, 32, 64, 128)
        for bk in (8, 16, 32, 64, 128)
        for w in (2, 4, 8)
        for s in (1, 2, 3)
    ]


def _grouped_configs():
    """Grouped persistent kernels: BLOCK/BLOCK_* stay Python-computed from max
    dims (one config per G would otherwise mis-fit other buckets); autotune
    only num_warps/num_stages, keyed on G + constexprs."""
    return [
        triton.Config({}, num_warps=w, num_stages=s)
        for w in (2, 4, 8)
        for s in (1, 2, 3)
    ]


def _warps_configs():
    """Kernels whose block sizes are shape-derived (oft_sinkhorn): warps x stages only."""
    return [
        triton.Config({}, num_warps=w, num_stages=s)
        for w in (1, 2, 4, 8)
        for s in (1, 2, 3)
    ]


def _prune_row(configs, nargs, **kwargs):
    """Keep BLOCK within 2x the row length (cap 4096); drop warps that exceed the block."""
    dim = nargs["dim_size"]
    cap = min(4096, max(1024, triton.next_power_of_2(dim) * 2))
    return [c for c in configs
            if c.kwargs.get("BLOCK", 0) <= cap
            and c.num_warps * 32 <= max(c.kwargs.get("BLOCK", 0), 32)]


def _prune_col(configs, nargs, **kwargs):
    """Keep BLOCK_I within 2x the inner size (cap 4096)."""
    inner = nargs["inner_size"]
    cap = min(4096, max(1024, triton.next_power_of_2(inner) * 2))
    return [c for c in configs
            if c.kwargs.get("BLOCK_I", 0) <= cap
            and c.num_warps * 32 <= max(c.kwargs.get("BLOCK_I", 0), 32)]


def _prune_dot(configs, nargs, **kwargs):
    n = nargs["n"]
    cap = min(4096, max(1024, triton.next_power_of_2(n) * 2))
    return [c for c in configs
            if c.kwargs.get("BLOCK", 0) <= cap
            and c.num_warps * 32 <= max(c.kwargs.get("BLOCK", 0), 32)]


def _prune_gemm(configs, nargs, **kwargs):
    """Keep tiles within 2x the (M, N, K) extents; drop oversized register tiles."""
    m_cap = min(128, max(32, triton.next_power_of_2(nargs["M"]) * 2))
    n_cap = min(128, max(32, triton.next_power_of_2(nargs["N"]) * 2))
    k_cap = min(64, max(32, triton.next_power_of_2(nargs["K"]) * 2))
    return [c for c in configs
            if c.kwargs["BLOCK_M"] <= m_cap and c.kwargs["BLOCK_N"] <= n_cap
            and c.kwargs["BLOCK_K"] <= k_cap
            and c.kwargs["BLOCK_M"] * c.kwargs["BLOCK_N"] <= 128 * 128]


def _prune_gemv(configs, nargs, **kwargs):
    """Keep tiles within 2x the (M, K) extents; cap the fp32 tile at 16384 elems."""
    m_cap = min(128, max(32, triton.next_power_of_2(nargs["M"]) * 2))
    k_cap = min(128, max(32, triton.next_power_of_2(nargs["K"]) * 2))
    return [c for c in configs
            if c.kwargs["BLOCK_M"] <= m_cap and c.kwargs["BLOCK_K"] <= k_cap
            and c.kwargs["BLOCK_M"] * c.kwargs["BLOCK_K"] <= 16384]


class _RestoreState:
    """Snapshot/restore hook pair for in-place kernels whose tensors sit behind
    pointer tables (adam_scale / sr_apply / fused atan2): the autotuner
    re-runs the kernel during benchmarking, which would compound in-place
    updates. Set ``.tensors`` before each launch; pre/post hooks clone and
    restore them around every config trial (see triton.autotune hooks)."""

    def __init__(self):
        self.tensors: list = []
        self._snap: list = []

    def pre(self, kwargs, reset_only=False):
        if not reset_only:
            self._snap = [t.clone() for t in self.tensors]

    def post(self, kwargs, exception):
        for t, s in zip(self.tensors, self._snap):
            t.copy_(s)
        self._snap = []


def _get_meta_table(rows: list[list[int]], device) -> torch.Tensor:
    """Device int32 [G, S] per-group sizes/strides, cached by contents (int32 keeps last_end/num_tiles int32; torch raises on overflow)."""
    key = (device, tuple(tuple(r) for r in rows))
    tab = _META_TABLE_CACHE.get(key)
    if tab is None:
        tab = torch.tensor(rows, device=device, dtype=torch.int32)
        _META_TABLE_CACHE[key] = tab
        if len(_META_TABLE_CACHE) > _META_TABLE_CACHE_MAX:
            _META_TABLE_CACHE.popitem(last=False)
    else:
        _META_TABLE_CACHE.move_to_end(key)
    return tab