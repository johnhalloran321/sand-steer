"""Qwen3.5-0.8B support: the loop-fix stage (`sand-loopfix`), the loop-vector stage on the edited model
(`sand-loopvec`) and the Qwen3.5 paged KV engine's checks (`sand-paged35`).

Both run the vendored research drivers unchanged (``_research/scripts/loopfix_08b/loopfix.py``,
``_research/scripts/sand_models/sm_loopfix.py``, ``_research/scripts/decode_speed/ds_check_q35paged_r3.py``), one
step per process, with cwd = the work directory. :func:`prepare` makes the in-process adjustments a packaged run
needs; each is listed there. `sand-loopvec` runs ``_research/scripts/loopvec_08b/loopvec.py`` the same way, prepared by
:func:`loopvec_prepare`. Nothing here imports MLX or loads a model at import time.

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


# sand-loopvec --step: the loop-vector stage (research stage loopvec_08b), in order. GPU = loads the model. It reads the
# stored rows of loopfix_08b (the GSM8K nudge), math500_08b (16k edited thinking-on rows, drafts) and m08_32k (the 32k
# edited thinking-on rows) from the work directory; it never adds rows to their stores.
LOOPVEC_ROUTE = (
    ("key", "CPU", "LOOPVEC_KEY <code> <dcode> <check key> <settings hash>"),
    ("plan", "CPU", "splits re-derived == splits.json, stop ids, the source rows, detector counts, plans, GPU-h"),
    ("gpu_check", "GPU", "engine host cost, parity of the hooks on MATH-train probes, memfit of the pinned plan"),
    ("smoke", "GPU", "every step at smoke sizes on --smoke-out-root"),
    ("fit_sample", "GPU", "edited thinking-on samples per fit question at 32,768, cut after the first loop fire"),
    ("fit_vec", "GPU", "prefill-only captures of the hard set's windows -> per-layer loop vectors"),
    ("val_grid", "GPU", "val: edited-on + the grid -> the selected config (strictly above edited-on, else none)"),
    ("test", "GPU", "headline213: forced close at the first fire + the selected config"),
    ("report", "CPU", "report_headline213_loopvec.{json,md}"),
)
LOOPVEC_STEPS = tuple(s for s, _, _ in LOOPVEC_ROUTE)
# the prerequisite stages, run by `sand-loopvec --stage S --step X` on the same stack (driver module, its steps are
# validated by the driver). Route (README "sand-loopvec"): loopfix (onboard, then the GSM8K nudge steps and
# memfit_plan of this revision) -> math500_08b (math_eon and the drafts) -> m08_32k (cont) -> loopvec.
LOOPVEC_STAGES = {"loopvec": "loopvec", "loopfix": "loopfix", "math500_08b": "m08", "m08_32k": "m32"}
LOOPVEC_IDS_REL = os.path.join("data", "think", "math500", "ids_seed0.json")
# the id file's rule text, byte for byte as the research repository's scripts/sand_math500/ids_seed0.json holds it
# (its sha1 is pinned in smm_core.IDS_FILE_SHA1)
_IDS_RULE = ("scripts/think/tasks.py make_splits(fit_pool=MATH train, test_pool=MATH-500, n_fit=50, n_val=0, "
             "n_test=300, seed=0): test = sorted MATH-500 unique_ids permuted by numpy default_rng(seed + 1), first "
             "300; probe = sorted MATH-train ids (minus any whose problem text matches a MATH-500 problem) permuted by "
             "default_rng(seed), first 50")


def loopvec_ids(work: str) -> str:
    """The MATH-500 id file math500_08b reads (test300 / probe50), built from the work directory's data (sand-data) by
    sand_math500's rule and checked against its pinned sha1; written once to <work>/data/think/math500/."""
    import hashlib
    import json
    from . import paths
    import smath_core as SMC                     # vendored
    import smm_core as K                         # vendored
    import tasks as T                            # vendored
    out = os.path.join(work, LOOPVEC_IDS_REL)
    if not os.path.exists(out):
        p5, pt = os.path.join(work, paths.MATH500_TEST), os.path.join(work, paths.MATH_TRAIN)
        for p in (p5, pt):
            if not os.path.exists(p):
                raise SystemExit(f"LOOPVEC_FAIL {os.path.relpath(p, work)} missing in the work directory: run sand-data")
        ids = SMC.make_ids(T.load_items(K.TASK, pt, "fitval"), T.load_items(K.TASK, p5, "test"), 300, 50, 0)
        if not ids["ok"]:
            raise SystemExit("LOOPVEC_FAIL MATH-500 ids: probe / test overlap")
        by = {}
        with open(p5) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    by[str(r["unique_id"])] = r

        def bal(q):
            return dict(sorted(SMC.balance(by, q).items()))
        d = dict(rule=_IDS_RULE, seed=0, data_sha1=dict(math500=K.DATA_SHA1["math500"],
                                                       math_train=K.DATA_SHA1["math_train"]),
                 test300=ids["test"], probe50=ids["probe"], balance=dict(full=bal(list(by)), sub=bal(ids["test"])))
        b = json.dumps(d, indent=1).encode()
        if hashlib.sha1(b).hexdigest() != K.IDS_FILE_SHA1:
            raise SystemExit("LOOPVEC_FAIL the MATH-500 ids built from the work directory's data differ from the "
                             "pinned ids file (data or split rule differs from the paper's)")
        tmp = out + ".tmp"
        with open(tmp, "wb") as f:
            f.write(b)
        os.replace(tmp, out)
    return out


def loopvec_prepare(research_yield: bool = False) -> None:
    """Called in the driver process (cwd = the work directory) before loopvec.py's main():

    * the vendored tree goes on sys.path with the loop-vector stage and its stack in front
      (``_research.activate_loopvec``);
    * the stage drivers' code roots (``LV_REPO``, ``M32_REPO``, ``M08_REPO``, ``SMM_REPO``, ``SMATH_REPO``,
      ``SANDM_REPO``, ``Q35_REPO``) = the vendored tree; ``DS_ROOT`` = cwd and ``DS_GATE_LOG`` = <cwd>/logs/stage_gate.log, as for sand-loopfix;
    * math500_08b's ``--ids-file`` default = <cwd>/data/think/math500/ids_seed0.json, built by :func:`loopvec_ids`
      (the research default was a file in the code tree);
    * ``sm_loopfix.ROOT`` = cwd: the edit's pick is read from <cwd>/outputs/loopfix_08b/... (``sand-loopfix --step
      onboard``);
    * ``LF_NO_YIELD=1`` unless ``research_yield`` (as for sand-loopfix).
    """
    from . import _research
    _research.activate_loopvec()
    cwd = os.getcwd()
    for k in ("LV_REPO", "M32_REPO", "M08_REPO", "SMM_REPO", "SMATH_REPO", "SANDM_REPO", "Q35_REPO"):
        os.environ[k] = _research.ROOT
    os.environ["DS_ROOT"] = cwd
    os.environ.setdefault("DS_GATE_LOG", os.path.join(cwd, "logs", "stage_gate.log"))
    if research_yield:
        os.environ.pop("LF_NO_YIELD", None)
    else:
        os.environ["LF_NO_YIELD"] = "1"
    ids = loopvec_ids(cwd)
    import m08                                   # vendored (math500_08b; its bytes are sha256-pinned, so not edited)
    if not getattr(m08.parser, "_sand_ids", False):
        base = m08.parser

        def parser():
            ap = base()
            ap.set_defaults(ids_file=ids)
            return ap
        parser._sand_ids = True
        m08.parser = parser
    import sm_loopfix as LX                      # vendored (stack copy)
    LX.ROOT = cwd
    _research.check_loopvec_modules()


def loopvec_step(argv: Optional[List[str]] = None) -> int:
    """`python -m sand_steer._exec sand_steer.qwen35:loopvec_step [--stage S] --step <step> ...` (the stage driver's
    own arguments; S in LOOPVEC_STAGES, default loopvec)."""
    import importlib
    from . import _research
    argv = list(argv or [])
    stage = "loopvec"
    if "--stage" in argv:
        i = argv.index("--stage")
        stage = argv[i + 1]
        del argv[i:i + 2]
    if stage not in LOOPVEC_STAGES:
        raise SystemExit(f"LOOPVEC_FAIL unknown stage {stage!r} (one of {', '.join(LOOPVEC_STAGES)})")
    loopvec_prepare(research_yield=_pop_flag(argv, "--research-yield"))
    drv = importlib.import_module(LOOPVEC_STAGES[stage])     # vendored (stage dir or the loopvec stack)
    _research.check_loopvec_modules()
    rc = int(drv.main(argv) or 0)
    _research.check_loopvec_modules()
    return rc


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
