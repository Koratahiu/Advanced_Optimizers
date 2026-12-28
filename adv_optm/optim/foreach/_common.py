"""Shared foreach feature guard for the *_adv wrappers."""

from __future__ import annotations


def check_foreach(foreach, *, state_precision, nnmf_factor, vector_reshape,
                  centered_wd, centered_wd_mode, compiled_optimizer,
                  extra=(), adam_state_precision=None):
    """Raise if foreach=True with an unsupported feature. `extra` = (cond, name) pairs, in message order."""
    if not foreach:
        return
    u = []
    if state_precision not in ("auto", "fp32"):
        u.append(f"state_precision='{state_precision}'")
    u += [name for cond, name in extra if cond]
    if nnmf_factor or state_precision == "factored":
        u.append("nnmf_factor / factored state")
    if vector_reshape:
        u.append("vector_reshape")
    if adam_state_precision is not None and adam_state_precision not in ("auto", "fp32"):
        # SR/quantized adam state draws noise inside the per-param helper, interleaved
        # with param SR draws; the foreach path pre-draws SR noise batched.
        u.append(f"adam_state_precision='{adam_state_precision}'")
    if centered_wd != 0.0 and centered_wd_mode not in ("full", "float8"):
        u.append(f"centered_wd (mode='{centered_wd_mode}')")
    if compiled_optimizer:
        u.append("compiled_optimizer")
    if u:
        raise ValueError(
            f"foreach=True does not support the following features: {', '.join(u)}. "
            "Foreach is intended for small-matrix training and does not implement "
            "memory-saving or advanced features."
        )
