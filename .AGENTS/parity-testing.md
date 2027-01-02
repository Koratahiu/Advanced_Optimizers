# Parity-testing lessons

Read when writing/running parity or regression tests (`tests/`), or debugging foreach-vs-reference divergence.

- Build ONE input set and clone per mode (or re-seed before each run); reusing an already-stepped param list corrupts comparisons.
- Reset `param_update.set_seed(p.device)` with the CONCRETE device (`cuda:0`, not `device('cuda')`) BEFORE each optimizer construction — ctors draw spectral init from that generator.
- Assert params actually change (silent no-op = a state buffer read but never updated), and check state buffers, not just params.
- Tolerances: fp32 parity noise is ~1e-7, so use rtol≈1e-4 for semantic regressions (2e-2 hides ~5% helper bugs); always pair rtol with atol (near-zero elements break rtol alone); reductions use `atol ≈ 1e-5 * Σ|x·y|`. Pinned bitwise contracts: adam_scale, sr_apply, bf16/fp16 square-mean; everything else at tolerance. Known pre-existing drifts: AdamW fp32 `rtol=0` (use `rtol=1e-6, atol=1e-6`), Muon fp32-epilogue NS (`MUON_ATOL=2e-3`).
- Confirm each regression test FAILS on the pre-fix code (`git stash push -- <fix file>`).
- Debug misreads: clone spy buffers AFTER the kernel call (before = stale `empty_like`); ADOPT's first step is a warmup no-op (use ≥2 steps); `maxdiff` alone misjudges parity — compute `((a-b).abs() - (atol + rtol*b.abs())).max()`; `@triton.jit` can't be defined in a stdin heredoc.
- `torch._foreach_div_` with a float list is NOT bitwise-equal to single-tensor `.div_(float)`; move per-param tensor clip scalars to the grads' device before list use.