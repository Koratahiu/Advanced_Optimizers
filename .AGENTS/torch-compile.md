# torch.compile lessons

Read when touching compiled optimizer paths (`compiled_optimizer`) or recompile/inductor behavior.

- Keep 0-d tensor scalars for per-step-varying / scheduler-mutable values: `dynamic=False` bakes float args as literals with value guards, so any per-step-changing scalar recompiles (`tensorify_python_scalars` only covers SymFloats under dynamic shapes).
- Validate recompile stability with inputs that ACTUALLY vary between steps and count `unique_graphs` / `TORCH_LOGS=recompiles` — never a fixed-input smoke test.
- Compiled vs eager bf16 flips ~20% of elements (inductor keeps fp32 intermediates): validate fp32 state + SR noise bitwise, bf16 params by flip tolerance.