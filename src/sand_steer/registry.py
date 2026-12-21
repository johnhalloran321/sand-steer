"""Model registry of the package.

Every per-model fact (sampling per mode, stop ids, layer count, decoder memory profile) is read from the vendored
research registry ``sand_models/sm_core.py`` (``MODELS``); this module only names the supported models, lets the CLI
override the checkpoint repo, and registers the one model the WSP drivers' own registry
(``think/think_steer.py`` ``MODEL_SAMPLING``) lacks (Qwen3-0.6B, with sm_core's values).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# The decoder profiles (max_rows / admit_rows / kv_budget / kv_fail_token_rows) and thinking-on row counts that decoded
# the paper's stored sand_models rows (every outputs/sand_models/<model>/gsm8k/gens/*.meta.json, runs[].decoder), and
# the memory-guard lines of that code (sm_core rev 31; the research registry returned to them in rev 32.3). The vendored
# sm_core.py is the rev 32.1 copy, whose MiniCPM5-1B profile (32 / 32 / 150,000 / 200,000) was never used for a paper
# row; patch_research_registries applies these values in-process.
PAPER_DECODER = {
    "qwen3-1.7b": dict(main=dict(max_rows=48, admit_rows=24, kv_budget=40000, kv_fail_token_rows=52000)),
    "qwen3-0.6b": dict(main=dict(max_rows=64, admit_rows=32, kv_budget=42000, kv_fail_token_rows=56000)),
    "minicpm5-1b": dict(main=dict(max_rows=8, admit_rows=8, kv_budget=60000, kv_fail_token_rows=80000),
                        retry=dict(max_rows=4, admit_rows=4, kv_budget=40000, kv_fail_token_rows=60000), on_rows=8),
}
PAPER_GUARD = dict(SOFT_GIB=9.5, HARD_GIB=10.5)


@dataclass(frozen=True)
class ModelInfo:
    name: str                      # registry name used by every research stage
    repo: str                      # default checkpoint (HF / mlx-community repo id)
    family: str                    # "qwen3" | "llama"
    n_layers: int
    paper_rows: str                # where the paper reports it
    wsp_tested: bool               # Table 3 WSP methods were run on this model
    jlens: bool                    # a pinned pre-fitted J-lens exists (sand-jlens)
    sand_layers: Optional[List[int]] = None   # SAND nudge grid override (None = sm_core's depth-scaled grid)
    notes: str = ""


MODELS: Dict[str, ModelInfo] = {
    "qwen3-1.7b": ModelInfo(
        "qwen3-1.7b", "mlx-community/Qwen3-1.7B-bf16", "qwen3", 28, "Tables 3-6, MATH-500", True, True,
        # paper: the nudge is selected among layers 11, 15, 19 x {0.2, 0.4, raw} (qset_nudge; paper Sec. 4,
        # "The nudge alone is not enough"); sm_core's default grid would add layer 7
        sand_layers=[11, 15, 19]),
    "qwen3-0.6b": ModelInfo(
        "qwen3-0.6b", "mlx-community/Qwen3-0.6B-bf16", "qwen3", 28, "Table sandsix (SAND)", False, False),
    "minicpm5-1b": ModelInfo(
        "minicpm5-1b", "openbmb/MiniCPM5-1B", "llama", 24, "Table sandmc (SAND), MATH-500 (Table mathmc)", False, False),
}
DEFAULT_MODEL = "qwen3-1.7b"


def get(name: str) -> ModelInfo:
    if name not in MODELS:
        raise SystemExit(f"unknown model {name!r}; supported: {', '.join(sorted(MODELS))}")
    return MODELS[name]


def patch_research_registries(name: str, repo: Optional[str] = None) -> None:
    """In-process: make the vendored registries agree with this package's choice of checkpoint, and register Qwen3-0.6B
    with the WSP drivers (sm_core's values). Requires `sand_steer._research.activate()` first."""
    info = get(name)
    import sm_core as SC          # noqa: F401  (vendored)
    import think_steer as TS      # vendored
    m = SC.MODELS[name]
    apply_paper_profiles(SC)
    if repo and repo != m["repo"]:
        m["repo"] = repo
        if name in TS.MODEL_SAMPLING:
            TS.MODEL_SAMPLING[name]["repo"] = repo
    if info.sand_layers is not None:
        m["layers"] = list(info.sand_layers)
    if name == SC.REF_MODEL:
        # sand_models treats Qwen3-1.7B as its reference model (refcheck / preflight only; sand_models.py main()):
        # the paper's 1.7B SAND rows came from qset_nudge (nudge fit + selection) + branch_compare (full decode).
        # This package runs 1.7B through the SAME sand_models protocol as the other models (hard-set v_hard fit,
        # nudge grid on layers 11/15/19 x {raw, 0.2, 0.4}, gate nudge / SAND picks) -- README "SAND on Qwen3-1.7B".
        SC.REF_MODEL = "__sand_steer_none__"
    if name not in TS.MODEL_SAMPLING:
        smp = m["sampling"]
        TS.MODEL_SAMPLING[name] = dict(
            family=m["family"], repo=m["repo"], verified=True, extra_stop_ids=list(m["extra_stop_ids"]), steer=True,
            off=TS._s(smp["off"]["temperature"], smp["off"]["top_p"], smp["off"]["top_k"]),
            on=TS._s(smp["on"]["temperature"], smp["on"]["top_p"], smp["on"]["top_k"]))


def apply_paper_profiles(SC) -> None:
    """Set the paper runs' decoder profiles / on_rows (PAPER_DECODER) and guard lines (PAPER_GUARD) on the vendored
    sm_core module (idempotent)."""
    for name, d in PAPER_DECODER.items():
        m = SC.MODELS[name]
        for prof in ("main", "retry"):
            if prof in d:
                m["decoder"][prof] = dict(d[prof])
        if "on_rows" in d:
            m["on_rows"] = int(d["on_rows"])
    for k, v in PAPER_GUARD.items():
        setattr(SC, k, v)
