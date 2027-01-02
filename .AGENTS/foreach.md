# foreach optimizer lessons

Read when touching `adv_optm/optim/foreach/`, any `fh_*` helper, or foreach-vs-compiled interactions.

## Optimizer rules

- foreach and `compiled_optimizer` are mutually exclusive: pointer-table builds aren't dynamo-traceable and `custom_op` can't express list-mutating in-place ops. Don't re-add compiled foreach.
- Per-tensor `.to()`/scalar-list ops are launch-bound (~13µs/tensor): batch via `_foreach_cast_to` (`fh_cast_util.py`; `_foreach_copy_` only hits the fast path when src/dst strides match — `empty_like` keeps them) or reciprocal/mul chains. Subset per-param lr lists per bucket before foreach ops.
- `state_precision='fp32'`: upcast grads via `_foreach_upcast_grads_for_precision`; order matters (Muon upcasts BEFORE `approx_mars`, Adopt keeps `__init_vt` on raw grads).
- Spectral: `foreach_spectral_normalization` expects `target_scale` with lr already folded in; mixed groups route stateless params (1-D/dora) to max-abs — never index `state['spectral_u']` directly. Always assign `update = scale_update(...)` (some helpers return new tensors).
- `centered_wd`: `_apply_weight_decay` skips the centered branch entirely unless `anchors=` is passed; only `full`/`float8` anchor modes are cast-dequantizable, and `centered_wd_mode` must be a ctor kwarg (torch merges `defaults` into groups, bypassing per-group guards).
- wd/cwd applies: Tensor lists → `_foreach_addcmul_(value=-1.0)`; uniform float lists → `_foreach_add_(alpha=-v)`; non-uniform floats → mul-then-add. Float wd lists are deliberately not tensorized (no per-step H2D); `_wd_vals_to_tensors` returns pure-float lists unchanged.
- SR (bf16): upcast params AND updates to fp32 before decay/update, pre-draw noise per param in param order before bucketing, then round back. `mutate_grads` (ctor/group, default True) controls grad reuse — grads are user-visible state after `step()`; plain-nesterov paths must keep the separate clone.
- Stochastic paths (SignSGD/SSO/SinkSGD): mirror the reference's per-param RNG draw sequence — count AND order (update noise, then wd/cwd targets); validate with multi-step parity, never single-step.
- Kourkoutas-β: build the helper BEFORE `init_step()` from the ctor kwarg (the flag is reset during `init_step()`, so post-hoc scans see False); `dynamic_beta2` is always a tensor; `triton_foreach_sum(dim=-1)` returns per-row sums, fold with `.sum()`.

## Launch-count cleanup

- *Trap:* the OFT Sinkhorn *scatter* was fused (`triton_foreach_index_put_`) but the gather-back (`_gather_oft_blocks`) still ran one advanced-index + copy per tensor — 16 tensors = ~970us vs ~117us fused. *Fix:* `triton_foreach_index_gather_` (fh_index_put.py) mirrors the scatter kernel (same rows/cols + int32 meta tables); bitwise-identical, 8-11x. *Rule:* when fusing one side of a scatter/gather pair, fuse the other side too — the grouped-kernel machinery (pointer tables + meta + rows/cols) transfers directly.
- *Trap:* removing the SR *pre-draw* is not just deleting `torch.randint`: the reference draws SR noise per-param interleaved with SSO noise, so the reservation must keep that order. *Fix:* `reserve_sr_draw`/`reserve_draws` reserve `(seed, counter)` host-side (philox advance only) and the fused SR kernel draws in registers. *Rule:* batch reservations with `extract_philox_draws` (one generator read per device) ONLY when nothing else consumes the generator between draws — `foreach_muon` interleaves `_init_state` (spectral power-iteration draws) with the SR reservation in the same loop, so it must stay per-param; lion/signsgd interleave SSO+SR and keep the per-param path.
- *Trap:* `state_steps.append(torch.tensor(state['step']))` built a 0-dim CPU tensor per param per step that only fed `int(s)` — pure host alloc. Keep plain ints.