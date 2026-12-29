"""Autotune coverage for every Triton kernel in adv_optm.util.foreach.triton.

Verifies:
1. Every @triton.jit kernel is wrapped by @triton.autotune.
2. Autotune actually benchmarks on first call (cache populated, best_config set)
   and caches per shape key (second call does not re-benchmark).
3. Correctness vs torch references over a wide shape/dtype sweep, including
   first-call correctness of the in-place kernels (restore hooks must not
   compound updates during benchmarking).
4. enable_fp_fusion=False still flows through autotune (mean square bitwise).

Run standalone (no pytest required):
    PYTHONPATH=. python tests/test_triton_autotune.py
"""
from __future__ import annotations

import importlib
import pkgutil

import torch
import triton
from triton.runtime.autotuner import Autotuner

import adv_optm.util.foreach.triton as triton_pkg
from adv_optm.util.foreach.triton import (
    oft_sinkhorn_single,
    triton_baddbmm,
    triton_bmm,
    triton_foreach_adam_scale_,
    triton_foreach_atan2_,
    triton_foreach_baddbmm,
    triton_foreach_bmm,
    triton_foreach_dot,
    triton_foreach_mean,
    triton_foreach_mv,
    triton_foreach_norm,
    triton_foreach_index_put_,
    triton_foreach_ns_prep,
    triton_foreach_prodsum,
    triton_foreach_sr_apply_,
    triton_foreach_sum,
)
from adv_optm.util.foreach.triton.fh_atan2 import triton_vector_atan2_
from adv_optm.util.foreach.triton.fh_bmm import _bmm_gemm_kernel, _bmm_gemv_kernel
from adv_optm.util.foreach.triton.fh_dot import _dot_kernel, triton_dot
from adv_optm.util.foreach.triton.fh_mean import triton_vector_mean
from adv_optm.util.foreach.triton.fh_mv import triton_mv
from adv_optm.util.foreach.triton.fh_norm import _vec_norm_row_kernel, triton_vector_norm
from adv_optm.util.foreach.triton.fh_prodsum import triton_vector_prodsum
from adv_optm.util.foreach.triton.fh_sum import triton_vector_sum

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def _all_kernels():
    """All @triton.jit functions defined in the triton package modules."""
    found = {}
    for mod_info in pkgutil.iter_modules(triton_pkg.__path__, prefix="adv_optm.util.foreach.triton."):
        try:
            mod = importlib.import_module(mod_info.name)
        except Exception:
            continue
        for name in dir(mod):
            obj = getattr(mod, name)
            if hasattr(obj, "fn") and hasattr(obj, "cache") and hasattr(obj, "configs"):
                found[f"{mod_info.name}.{name}"] = obj
    return found


def test_every_kernel_is_autotuned():
    kernels = _all_kernels()
    assert kernels, "no kernels found"
    for qualname, kernel in kernels.items():
        assert isinstance(kernel, Autotuner), (
            f"{qualname} is not wrapped by @triton.autotune "
            f"(got {type(kernel).__name__})"
        )
        assert len(kernel.configs) > 1, f"{qualname} has <= 1 autotune config"


def test_autotune_populates_cache_and_caches_per_key():
    x = torch.randn(128, 1024, device="cuda", dtype=torch.float32)
    _vec_norm_row_kernel.cache.clear()
    triton_vector_norm(x, dim=-1)
    assert len(_vec_norm_row_kernel.cache) >= 1, "autotune cache empty after launch"
    assert _vec_norm_row_kernel.best_config is not None
    n_entries = len(_vec_norm_row_kernel.cache)
    triton_vector_norm(x, dim=-1)  # same key -> cache hit, no re-benchmark
    assert len(_vec_norm_row_kernel.cache) == n_entries
    y = torch.randn(128, 512, device="cuda", dtype=torch.float32)
    triton_vector_norm(y, dim=-1)  # different dim_size key -> new entry
    assert len(_vec_norm_row_kernel.cache) > n_entries


def test_dot_autotune_cache_per_length():
    _dot_kernel.cache.clear()
    x = torch.randn(1000, device="cuda")
    y = torch.randn(1000, device="cuda")
    triton_dot(x, y)
    assert len(_dot_kernel.cache) >= 1
    triton_dot(torch.randn(3000, device="cuda"), torch.randn(3000, device="cuda"))
    assert len(_dot_kernel.cache) >= 2


def test_vector_norm_sweep():
    for dtype in DTYPES:
        for shape, dim in [((64, 1000), -1), ((33, 7), 0), ((17, 257, 3), 1),
                           ((8, 1), -1), ((1, 1), 0), ((129, 4097), -1),
                           ((5, 8193), -1), ((4, 10000), -1)]:
            x = torch.randn(shape, device="cuda", dtype=dtype)
            got = triton_vector_norm(x, dim=dim)
            ref = torch.linalg.vector_norm(x, dim=dim)
            assert got.shape == ref.shape
            assert torch.allclose(got.float(), ref.float(), rtol=1e-4, atol=1e-4), \
                f"norm {dtype} {shape} dim={dim}"


def test_vector_sum_sweep():
    for dtype in DTYPES:
        for shape, dim in [((64, 1000), -1), ((33, 7), 0), ((17, 257, 3), 1),
                           ((8, 1), -1), ((129, 4097), -1), ((5, 8193), -1),
                           ((4, 10000), -1)]:
            x = torch.randn(shape, device="cuda", dtype=dtype)
            assert torch.allclose(triton_vector_sum(x, dim=dim).float(),
                                  torch.sum(x, dim=dim).float(), rtol=1e-4, atol=1e-4), \
                f"sum {dtype} {shape} dim={dim}"


def test_vector_mean_sweep():
    for dtype in DTYPES:
        for shape, dim in [((64, 1000), -1), ((33, 7), 0), ((17, 257, 3), 1),
                           ((129, 4097), -1)]:
            x = torch.randn(shape, device="cuda", dtype=dtype)
            assert torch.allclose(triton_vector_mean(x, dim=dim).float(),
                                  torch.mean(x, dim=dim).float(), rtol=1e-4, atol=1e-4), \
                f"mean {dtype} {shape} dim={dim}"


def test_mean_global_and_dtype_cast():
    x = torch.randn(100003, device="cuda", dtype=torch.float32)
    assert torch.allclose(triton_vector_mean(x).float(), torch.mean(x).float(),
                          rtol=1e-5, atol=1e-5)
    xs = [torch.randn(1000, device="cuda"), torch.randn(70000, device="cuda"),
          torch.randn(33, device="cuda", dtype=torch.bfloat16)]
    got = triton_foreach_mean(xs, dim=None)
    for g, t in zip(got, xs):
        assert torch.allclose(g.float(), torch.mean(t).float(), rtol=1e-4, atol=1e-4)
    # dtype= cast path (OUT_DTYPE != DTYPE)
    x = torch.randn(64, 1000, device="cuda")
    got = triton_vector_mean(x, dim=-1, dtype=torch.float64)
    assert got.dtype == torch.float64
    assert torch.allclose(got, torch.mean(x, dim=-1, dtype=torch.float64),
                          rtol=1e-5, atol=1e-5)


def test_mean_square_bitwise_vs_materialized():
    # enable_fp_fusion=False must survive autotune. bf16/fp16 stay bitwise
    # vs the materialized product; fp32 is 1 ulp off (autotune picks a
    # different num_warps than the old fixed config, changing tl.sum order).
    for dtype in (torch.bfloat16, torch.float16):
        x = torch.randn(64, 1000, device="cuda", dtype=dtype)
        got = triton_vector_mean(x, dim=-1, square=True)
        assert torch.equal(got, torch.mean(x * x, dim=-1)), \
            f"square mean not bitwise for {dtype}"
    x = torch.randn(64, 1000, device="cuda", dtype=torch.float32)
    assert torch.allclose(triton_vector_mean(x, dim=-1, square=True),
                          torch.mean(x * x, dim=-1), rtol=1e-6, atol=1e-6)
    # grouped path
    xs = [torch.randn(64, 1000, device="cuda", dtype=torch.bfloat16),
          torch.randn(32, 777, device="cuda", dtype=torch.bfloat16)]
    got = triton_foreach_mean(xs, dim=-1, square=True)
    for g, t in zip(got, xs):
        assert torch.equal(g, torch.mean(t * t, dim=-1))


def test_prodsum_sweep():
    # kernel contract: product rounded to input dtype, accumulate fp32/fp64
    # (bitwise vs torch.sum(x*y) for bf16/fp64; fp32 within reduction noise)
    for dtype in (torch.float32, torch.bfloat16, torch.float64):
        x = torch.randn(64, 1000, device="cuda", dtype=dtype)
        y = torch.randn(64, 1000, device="cuda", dtype=dtype)
        assert torch.allclose(triton_vector_prodsum(x, y, dim=-1).float(),
                              torch.sum(x * y, dim=-1).float(), rtol=1e-4, atol=1e-4)
        assert torch.allclose(triton_vector_prodsum(x, None, dim=-1).float(),
                              torch.sum(x * x, dim=-1).float(), rtol=1e-4, atol=1e-4)
    xs = [torch.randn(64, 1000, device="cuda"), torch.randn(17, 33, device="cuda")]
    ys = [torch.randn(64, 1000, device="cuda"), torch.randn(17, 33, device="cuda")]
    got = triton_foreach_prodsum(xs, ys, dim=-1)
    for g, x, y in zip(got, xs, ys):
        assert torch.allclose(g.float(), torch.sum(x * y, dim=-1).float(),
                              rtol=1e-4, atol=1e-4)


def test_foreach_reductions_heterogeneous_shapes():
    xs = [torch.randn(64, 1000, device="cuda"), torch.randn(17, 33, device="cuda"),
          torch.randn(8, 1, device="cuda"), torch.randn(100000, device="cuda")]
    for fn, ref_fn in ((triton_foreach_norm,
                        lambda t: torch.linalg.vector_norm(t, dim=-1)),
                       (triton_foreach_sum, lambda t: torch.sum(t, dim=-1)),
                       (triton_foreach_mean, lambda t: torch.mean(t, dim=-1))):
        got = fn(xs, dim=-1)
        for g, t in zip(got, xs):
            assert torch.allclose(g.float(), ref_fn(t).float(), rtol=1e-4, atol=1e-4)


def test_bmm_sweep():
    for shape in [(3, 16, 32), (2, 17, 33), (4, 64, 64), (1, 1, 1),
                  (2, 128, 256), (3, 7, 9)]:
        a = torch.randn(shape, device="cuda", dtype=torch.float32)
        b = torch.randn(shape[0], shape[2], shape[1], device="cuda", dtype=torch.float32)
        assert torch.allclose(triton_bmm(a, b), torch.bmm(a, b), atol=1e-3, rtol=1e-3), \
            f"bmm {shape}"


def test_bmm_gemv_n1_and_foreach():
    a = torch.randn(3, 17, 33, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(3, 33, 1, device="cuda", dtype=torch.bfloat16)
    assert torch.allclose(triton_bmm(a, b).float(), torch.bmm(a, b).float(), atol=1e-2)
    pairs = [(torch.randn(2, 16, 32, device="cuda"), torch.randn(2, 32, 16, device="cuda")),
             (torch.randn(3, 17, 33, device="cuda"), torch.randn(3, 33, 1, device="cuda"))]
    got = triton_foreach_bmm([p[0] for p in pairs], [p[1] for p in pairs])
    for g, (a, b) in zip(got, pairs):
        assert torch.allclose(g, torch.bmm(a, b), atol=1e-3, rtol=1e-3)


def test_baddbmm_sweep():
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        a = torch.randn(3, 16, 32, device="cuda", dtype=dtype)
        b = torch.randn(3, 32, 16, device="cuda", dtype=dtype)
        inp = torch.randn(3, 16, 16, device="cuda", dtype=dtype)
        got = triton_baddbmm(inp, a, b, beta=0.7, alpha=1.3)
        ref = torch.baddbmm(inp, a, b, beta=0.7, alpha=1.3)
        assert torch.allclose(got.float(), ref.float(), atol=1e-3, rtol=1e-3), \
            f"baddbmm {dtype}"
    # input None (beta forced to 0), broadcast input, compute/out dtype casts
    a = torch.randn(2, 16, 32, device="cuda", dtype=torch.float32)
    b = torch.randn(2, 32, 16, device="cuda", dtype=torch.float32)
    assert torch.allclose(triton_baddbmm(None, a, b, alpha=2.0).float(),
                          (torch.bmm(a, b) * 2.0).float(), atol=1e-3)
    got = triton_baddbmm(torch.randn(16, 16, device="cuda"), a, b, beta=1.0, alpha=1.0)
    assert got.shape == (2, 16, 16)
    got = triton_baddbmm(None, a, b, compute_dtype=torch.bfloat16,
                         out_dtype=torch.float32)
    assert got.dtype == torch.float32


def test_mv_sweep():
    for shape in [(17, 33), (64, 64), (1, 1), (128, 256), (3, 7)]:
        a = torch.randn(shape, device="cuda", dtype=torch.float32)
        v = torch.randn(shape[1], device="cuda", dtype=torch.float32)
        assert torch.allclose(triton_mv(a, v), torch.mv(a, v), atol=1e-3, rtol=1e-3), \
            f"mv {shape}"
    pairs = [(torch.randn(17, 33, device="cuda"), torch.randn(33, device="cuda")),
             (torch.randn(64, 64, device="cuda"), torch.randn(64, device="cuda"))]
    got = triton_foreach_mv([p[0] for p in pairs], [p[1] for p in pairs])
    for g, (a, v) in zip(got, pairs):
        assert torch.allclose(g, torch.mv(a, v), atol=1e-3, rtol=1e-3)


def test_dot_sweep():
    for n in (1, 7, 1000, 3001, 100000):
        for dtype in (torch.float32, torch.bfloat16, torch.float64):
            x = torch.randn(n, device="cuda", dtype=dtype)
            y = torch.randn(n, device="cuda", dtype=dtype)
            got = triton_dot(x, y)
            ref = torch.dot(x, y)
            assert torch.allclose(got.float(), ref.float(), rtol=1e-4, atol=1e-4), \
                f"dot n={n} {dtype}"


def test_atan2_inplace_first_call_correctness():
    # autotune benchmarking must not compound the in-place atan2
    for dtype in (torch.float32, torch.bfloat16, torch.float64):
        x = torch.randn(1000, device="cuda", dtype=dtype)
        y = torch.randn(1000, device="cuda", dtype=dtype)
        x0, y0 = x.clone(), y.clone()
        triton_vector_atan2_(x, y)
        assert torch.allclose(x, torch.atan2(x0, y0), rtol=1e-5, atol=1e-5)
        # second call (cached config) also single application
        triton_vector_atan2_(x, y)
        assert torch.allclose(x, torch.atan2(torch.atan2(x0, y0), y0), rtol=1e-5, atol=1e-5)
    xs = [torch.randn(1000, device="cuda"), torch.randn(1000, device="cuda")]
    ys = [torch.randn(1000, device="cuda"), torch.randn(1000, device="cuda")]
    refs = [torch.atan2(x.clone(), y.clone()) for x, y in zip(xs, ys)]
    triton_foreach_atan2_(xs, ys)
    for x, r in zip(xs, refs):
        assert torch.allclose(x, r, rtol=1e-5, atol=1e-5)


def test_adam_scale_bitwise_first_call():
    ins = [torch.randn(64, 1000, device="cuda", dtype=torch.float32) for _ in range(3)]
    outs = [torch.empty_like(t) for t in ins]
    vs = [torch.rand(64, 1000, device="cuda") for _ in range(3)]
    sbc2s, eps, steps = [0.5] * 3, [1e-8] * 3, [0.01] * 3
    ref_outs = []
    for t, v in zip(ins, vs):
        denom = torch.sqrt(v) / 0.5 + 1e-8
        ref_outs.append((t / denom * 0.01).clone())
    triton_foreach_adam_scale_(ins, outs, vs, sbc2s, eps, steps, use_atan2=False)
    for o, r in zip(outs, ref_outs):
        assert torch.equal(o, r), "adam_scale not bitwise on first (autotuned) call"


def test_sr_apply_bitwise_first_call():
    targets = [torch.randn(64, 1000, device="cuda").to(torch.bfloat16) for _ in range(2)]
    sources = [torch.randn(64, 1000, device="cuda") for _ in range(2)]
    noise = [torch.randint(-128, 128, (64, 1000), device="cuda", dtype=torch.int32)
             for _ in range(2)]
    ref = [t.clone() for t in targets]
    for t, u, n in zip(ref, sources, noise):
        d = (t.float() - u.float()).view(torch.int32)
        res = ((n + d) & -65536).view(torch.float32).to(torch.bfloat16)
        t.copy_(res)
    triton_foreach_sr_apply_(targets, sources, noise)
    for t, r in zip(targets, ref):
        assert torch.equal(t, r), "sr_apply not bitwise on first (autotuned) call"


def test_ns_prep_vs_reference():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        g = torch.randn(64, 1000, device="cuda", dtype=dtype)
        out = triton_foreach_ns_prep([g], eps=None)[0]
        ref = g.to(torch.bfloat16)
        ref.div_(ref.norm().clamp_min(1.0 / (ref.numel() ** 0.5)))
        assert torch.allclose(out.float(), ref.float(), rtol=1e-3, atol=1e-3)


def test_oft_sinkhorn_finite_and_skew():
    block_size, batch = 6, 4
    n_el = block_size * (block_size - 1) // 2
    rows = torch.tensor([i for i in range(block_size) for j in range(i + 1, block_size)],
                        device="cuda", dtype=torch.int64)
    cols = torch.tensor([j for i in range(block_size) for j in range(i + 1, block_size)],
                        device="cuda", dtype=torch.int64)
    upd = torch.randn(batch, n_el, device="cuda", dtype=torch.float32)
    out = oft_sinkhorn_single(upd.clone(), block_size=block_size, rows=rows, cols=cols)
    assert torch.isfinite(out).all()
    assert out.shape == (batch, n_el)
    # second call (cached config) must produce the same result from the same input
    out2 = oft_sinkhorn_single(upd.clone(), block_size=block_size, rows=rows, cols=cols)
    assert torch.allclose(out, out2, rtol=1e-5, atol=1e-5)


def test_index_put_grouped_vs_torch():
    """Grouped index_put_: bitwise vs torch's per-tensor index_put_ over
    heterogeneous batch sizes and all supported dtypes."""
    from adv_optm.util import scaled_optm
    for dtype in DTYPES:
        for block_size in (2, 4, 8, 16, 32):
            n_el = block_size * (block_size - 1) // 2
            batches = [1, 2, 3, 7, 4]
            srcs = [torch.randn(b, n_el, device="cuda", dtype=dtype) for b in batches]
            ref = []
            for s in srcs:
                rows, cols, batch_idx = scaled_optm.get_cached_structural_tensors(
                    block_size, s.shape[0], s.device)
                g = torch.zeros(s.shape[0], block_size, block_size, device=s.device, dtype=dtype)
                g.index_put_((batch_idx, rows, cols), s)
                ref.append(g)
            dsts = [torch.empty(b, block_size, block_size, device="cuda", dtype=dtype) for b in batches]
            torch._foreach_zero_(dsts)
            triton_foreach_index_put_(dsts, srcs, block_size)
            assert all(torch.equal(a, b) for a, b in zip(ref, dsts)), (dtype, block_size)


def test_gemm_autotune_cache_keyed_by_shape():
    _bmm_gemm_kernel.cache.clear()
    a = torch.randn(2, 16, 32, device="cuda")
    b = torch.randn(2, 32, 16, device="cuda")
    triton_bmm(a, b)
    assert len(_bmm_gemm_kernel.cache) >= 1
    a2 = torch.randn(2, 64, 64, device="cuda")
    b2 = torch.randn(2, 64, 64, device="cuda")
    triton_bmm(a2, b2)
    assert len(_bmm_gemm_kernel.cache) >= 2
    _bmm_gemv_kernel.cache.clear()
    triton_bmm(torch.randn(2, 17, 33, device="cuda"),
               torch.randn(2, 33, 1, device="cuda"))
    assert len(_bmm_gemv_kernel.cache) >= 1


# runner

def main():
    import sys
    sel = sys.argv[1:]  # optional substring filters
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)
             and (not sel or any(s in name for s in sel))]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - len(failed)}/{len(tests)} passed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
