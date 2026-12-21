"""decode_speed rev 6: ONE explicit import-path bootstrap for every decode_speed entry point (ds_check, ds_launch).

The queues run `python -I` (no PYTHONPATH, no script dir on sys.path). Each decode_speed module that imports stage
code (bc_mlx, bc_core, sm_core, sm_mlx, sm_parity, sm_memguard, sand_models, think_core, think_steer, smm, ...) relies on
this bootstrap, ROOT-relative (ROOT = the repo holding scripts/decode_speed), with the working directory as a fallback
(the queues run from the repo root). Directories are APPENDED, so a stage script's own sys.path.insert(0, HERE) keeps
precedence; this directory is inserted first. `IMPORTS` lists every non-stdlib module any decode_speed step imports
(checked against the source by test_ds_entrypoints)."""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SUBDIRS = ("scripts/sand_models", "scripts/branch_compare", "scripts/think", "scripts/think_followups",
           "scripts/qwen35_gdn", "scripts/syco", "scripts/sand_math500", "scripts/sand_math500_models",
           "scripts/nudge_lp", "scripts/sand_coupled", "src")       # rev 22.1 (audit M2): + sand_coupled
IMPORTS = ("numpy", "mlx.core", "mlx_vlm.generate.ar", "mlx_vlm.models.gemma4.language", "mlx_vlm.models.qwen3.language",
           "mlx_vlm.models.qwen3_5.language", "q35_mlx", "bc_core", "bc_mlx", "sm_core", "sm_mlx", "sm_parity", "sm_memguard",
           "sand_models", "think_core", "think_steer", "ds_paged", "ds_q35_plan", "ds_sdpa_path", "ds_speedups",
           "ds_kv8", "bc_step0", "sm_q35", "ds_sandpp", "ds_paged_q", "mlx_vlm.models.base",   # rev 22.4: + qpaged
           "mlx_vlm.models.cache", "ds_eff", "ds_paged_llama", "smath", "smath_core",     # rev 22.5: phase 3
           "ds_a1size", "ds_paged_tiled",                                                 # rev 22.7 / 22.12
           "smath_mlx")
OPTIONAL = {"smm": "scripts/sand_math500_models",
            # rev 22 (speed block B): SAND++ (imported read-only once its stage is installed) and nudge_lp
            "sc_main": "scripts/sand_coupled", "sc_core": "scripts/sand_coupled", "sc_mlx": "scripts/sand_coupled",
            "nl_mlx": "scripts/nudge_lp"}     # present only once sand_math500_models is applied


def bootstrap(root: str = None) -> list:
    """Put the decode_speed dir first and the stage dirs (ROOT, then cwd) on sys.path; returns what was added."""
    added = []
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
        added.append(HERE)
    for r in dict.fromkeys([root or ROOT, ROOT, os.getcwd()]):
        for d in SUBDIRS:
            p = os.path.join(r, d)
            if os.path.isdir(p) and p not in sys.path:
                sys.path.append(p)
                added.append(p)
    return added


def dry_imports(stage: str = None) -> dict:
    """Import every module the decode_speed steps use (no model, no GPU work). smm only if its stage is installed or
    asked for (--stage sand_math500_models). Raises on the first missing module."""
    import importlib
    bootstrap()
    done = []
    for m in IMPORTS:
        importlib.import_module(m)
        done.append(m)
    for m, d in OPTIONAL.items():
        if (m == "smm" and stage == "sand_math500_models") or os.path.isdir(os.path.join(ROOT, d)):
            importlib.import_module(m)
            done.append(m)
    return dict(imported=done)
