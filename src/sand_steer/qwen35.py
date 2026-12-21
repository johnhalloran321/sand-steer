"""Qwen3.5-0.8B support: the loop-fix stage (`sand-loopfix`) and the Qwen3.5 paged KV engine's checks
(`sand-paged35`).

Both run the vendored research drivers unchanged (``_research/scripts/loopfix_08b/loopfix.py``,
``_research/scripts/sand_models/sm_loopfix.py``, ``_research/scripts/decode_speed/ds_check_q35paged_r3.py``), one
step per process, with cwd = the work directory. :func:`prepare` makes the in-process adjustments a packaged run
needs; each is listed there. Nothing here imports MLX or loads a model at import time.

The released weight edit (Hugging Face ``RikiyaT/Qwen3.5-0.8B-weight-space-programming``, Apache-2.0) is never
shipped: ``sand-loopfix --step onboard`` range-reads its two edited tensors at a pinned revision, verifies their
sha256 and stores them as an overlay in the work directory.
"""
from __future__ import annotations

import os
from typing import List, Optional

MODEL = "qwen3.5-0.8b"                           # the only model of this module (research registry name)
VARIANT = "qwen3.5-0.8b-loopfix"                 # MODEL + the released edit as an in-memory overlay
VARIANTS = (VARIANT, "qwen3.5-0.8b-loopfix-c8k")
BASE_MLX_REPO = "mlx-community/Qwen3.5-0.8B-bf16"
EDIT_REPO = "RikiyaT/Qwen3.5-0.8B-weight-space-programming"

# sand-loopfix --step: the route of the stage, in order (script/run_loopfix_08b.sh). GPU = loads the model. The paper's
# rows are onboard .. lean_report, decoded with --engine paged35; the nudge steps are runs in progress.
LOOPFIX_ROUTE = (
    ("onboard", "CPU+net", "fetch and verify the released edit's two tensors -> pick.json + pick/overlay.npz (needs the "
                "base checkpoint in the local Hugging Face cache: hf download mlx-community/Qwen3.5-0.8B-bf16)"),
    ("gpu_check", "GPU", "overlay parity on the real model, decode speed / memory, the f2 leg"),
    ("off", "GPU", "thinking-off drafts on test: base and edited (off.json)"),
    ("memfit", "GPU", "memory check of the chosen --decoder-profile (fit35 / fit_f2) before the long run"),
    ("lean", "GPU", "edited thinking-on on test (cap 32,768) + base thinking-on on a 48-question subset"),
    ("lean_report", "CPU", "SAND derived from the stored rows -> lean.json / lean.md"),
    ("nudge_fit", "GPU", "our own thinking nudge on the edited model: hard set + v_hard (fit split)"),
    ("nudge_val", "GPU", "nudge grid on val"),
    ("nudge_select", "CPU", "gate pick from the val grid"),
    ("nudge_test", "GPU", "the picked nudge once on test"),
    ("nudge_report", "CPU", "nudge_report.json / .md"),
)
# further driver steps (kept, not part of the reported route): the LP reproduction and helpers
LOOPFIX_OTHER = ("key", "pick_ok", "verify", "sand_report", "probe", "traces", "capture", "lp", "select", "gate",
                 "register", "report", "smoke")
LOOPFIX_STEPS = tuple(s for s, _, _ in LOOPFIX_ROUTE) + LOOPFIX_OTHER
LOOPFIX_ENGINES = ("padded", "paged35")
LOOPFIX_PROFILES = ("main", "retry", "fit35", "fit_f2")
SAND_STEPS = ("preflight", "gpu_check", "smoke", "step0", "fit", "val", "select", "test", "report")

PAGED35_STEPS = (
    ("kernel35", "the D 256 / G 4 paged attention kernel vs the MLX reference -> kernel35.json"),
    ("engine35", "padded vs paged35 on the SAND engine, legs a-h -> engine35_<model>_<dtype>.json"),
    ("engine35_summary", "the gate file from that run -> engine35.json"),
    ("parity", "a stage's engine, prompts and cap without and with paged35 (optional)"),
    ("mem", "memory legs at the decoder profile -> q35paged_mem_<model>.json (optional)"),
)

# The base 0.8B decoder profile the research checks ran with (research sm_core rev 32.3). The vendored sm_core.py is
# the rev 32.1 copy (154,000 / 192,000 and 120,000 / 160,000); see registry.PAPER_DECODER for the same pattern.
BASE_DECODER = dict(main=dict(max_rows=32, admit_rows=4, kv_budget=124000, kv_fail_token_rows=156000),
                    retry=dict(max_rows=16, admit_rows=2, kv_budget=96000, kv_fail_token_rows=120000))
GATE_GIB = 10.0                                  # research sm_core rev 32.3 run gate (gpu_check --gc-max-gib)


def prepare(research_yield: bool = False, require_watchdog: bool = False) -> None:
    """Called in the driver process (cwd = the work directory) before a vendored driver's main():

    * the vendored tree goes on sys.path (``_research.activate``);
    * ``DS_ROOT`` = cwd, so the paged-engine drivers write under the work directory (they chdir to it), and
      ``DS_GATE_LOG`` = <cwd>/logs/stage_gate.log;
    * ``sm_loopfix.ROOT`` = cwd: the variant's pick is read from <cwd>/outputs/loopfix_08b/..., where ``onboard``
      wrote it (in the research repository cwd and the code root were the same directory);
    * the base model's decoder profile and the guard lines are set to the values the research runs used
      (BASE_DECODER, registry.PAPER_GUARD);
    * research-only plumbing is OFF unless asked for: ``LF_NO_YIELD=1`` disables the between-chunk yield to a
      ``logs/gpu_hold`` file or a demo-video job (``research_yield=True`` keeps it: the step then exits 75 and
      resumes when re-run), and the paged-engine checks do not demand an external memory-watchdog process
      (``require_watchdog=True`` restores that start-up check).
    """
    from . import _research, registry
    _research.activate()
    cwd = os.getcwd()
    os.environ["DS_ROOT"] = cwd
    os.environ.setdefault("DS_GATE_LOG", os.path.join(cwd, "logs", "stage_gate.log"))
    if research_yield:
        os.environ.pop("LF_NO_YIELD", None)
    else:
        os.environ["LF_NO_YIELD"] = "1"
    import sm_core as SC                         # vendored
    for prof, d in BASE_DECODER.items():
        SC.MODELS[MODEL]["decoder"][prof] = dict(d)
    for k, v in registry.PAPER_GUARD.items():
        setattr(SC, k, v)
    import sm_loopfix as LX                      # vendored
    LX.ROOT = cwd
    if not require_watchdog:
        import ds_check_q35paged as D2           # vendored
        D2.watchdog_running = lambda ps_text=None: True


def _pop_flag(argv: List[str], flag: str) -> bool:
    if flag in argv:
        argv.remove(flag)
        return True
    return False


def loopfix_step(argv: Optional[List[str]] = None) -> int:
    """`python -m sand_steer._exec sand_steer.qwen35:loopfix_step --step <step> ...` (loopfix.py's own arguments)."""
    argv = list(argv or [])
    prepare(research_yield=_pop_flag(argv, "--research-yield"))
    import loopfix                               # vendored
    return int(loopfix.main(argv) or 0)


def sand_step(argv: Optional[List[str]] = None) -> int:
    """The full sand_models pipeline on the edited variant (sm_loopfix.py's arguments: --model <variant> --step s)."""
    argv = list(argv or [])
    prepare(research_yield=_pop_flag(argv, "--research-yield"))
    if "--gc-max-gib" not in argv:               # the research run gate; the vendored (earlier) parser defaults to 11.0
        argv += ["--gc-max-gib", str(GATE_GIB)]
    import sm_loopfix                            # vendored
    return int(sm_loopfix.main(argv) or 0)


def paged35_step(argv: Optional[List[str]] = None) -> int:
    """The paged35 GPU checks (ds_check_q35paged_r3.py's arguments: --step kernel35 | engine35 | ...)."""
    argv = list(argv or [])
    wd = _pop_flag(argv, "--require-watchdog")
    prepare(require_watchdog=wd)
    if not wd:
        print("PAGED35_NOTE the external memory-watchdog check is off (--require-watchdog restores it); the driver's "
              "\"watchdog running\" line below does not mean one is running", flush=True)
    import ds_check_q35paged_r3 as D3            # vendored
    return int(D3.main(argv) or 0)


def paged35_status(argv: Optional[List[str]] = None) -> int:
    """Print whether the paged35 pass files in <out> hold for the current code (what `--engine paged35` checks)."""
    argv = list(argv or [])
    out = argv[argv.index("--out") + 1] if "--out" in argv else os.path.join("outputs", "decode_speed")
    prepare()
    import ds_paged_q35_r3 as R3                 # vendored
    R3.install()
    why = R3.PQ.global_why(out)
    fp = R3.PQ.fingerprint()
    print(f"PAGED35_STATUS {'ok' if why is None else 'not ready'} out={out} fingerprint={fp.get('code')}"
          + ("" if why is None else f" why: {why}"), flush=True)
    return 0 if why is None else 1
