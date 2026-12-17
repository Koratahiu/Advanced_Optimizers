# AGENTS.md

## Lessons Learned

*Trap:* Merging `main` into `foreach` (or vice versa) silently leaves `adv_optm/optim/foreach/*` and `adv_optm/util/foreach/fh_*` stale, breaking imports (e.g. `fh_param_update.py` imported `scale_wd` that only existed on `main`). *Cause:* the `foreach` branch maintains parallel foreach implementations of every optimizer/util; they are not shared code. *Rule:* when merging from/to `foreach`, port every `adv_optm/optim/*.py` and `adv_optm/util/*.py` change into the matching foreach path (or add it to the `foreach=True` unsupported-feature guard in the optimizer's `__init__`), then grep for new util symbols used by foreach files.

*Trap:* `python3 -c "import torch"` fails; no venv in this repo has torch. *Cause:* test envs live elsewhere / not installed. *Rule:* verify changes with `python3 -m py_compile <files>` plus static checks; don't assume runtime tests are possible.