"""loopfix_08b: Barry's weight-space LP loop fix (nathan.rs/posts/weight-space-lp) reproduced on our stack for
Qwen3.5-0.8B, then registered as the sand_models variant "qwen3.5-0.8b-loopfix" (scripts/sand_models/sm_loopfix.py).

Steps (each its own process; logs/queue_loopfix_08b.sh runs them in this order; GPU steps under memguard 9.2 GiB):
  key        CPU   decode key -> LOOPFIX_KEY
  gpu_check  GPU   overlay parity on the real model (zero overlay bit-exact, rank-1 vs (v.h)u, restore bit-exact),
                   decode speed / memory on a short thinking-on pass
  probe      GPU   BASE thinking-off on val[:n_sel] -> probe.json (rev 2: the base think35 probe = the fit traces)
  traces     GPU   BASE thinking-on (think35) on fit[:n_fit]: the LP's training traces + base_fit.json (probe numbers)
  capture    GPU   loop labels (his loops.py) + teacher-forced h / resid at L15 / L19 (his collect.py) -> acts/
  lp         CPU   heuristic u, delta, LP per layer (his e2_sparsity_sweep), steering vectors (his e3_overlap)
                   -> candidates/*.npz, lp.json
  select     GPU   every candidate thinking-on on val[:n_sel] (one load, overlays swapped) -> select.json (val rule)
  gate       GPU   pick thinking-on on val[n_sel:] (exact early fail); if healthy, its thinking-off + BASE thinking-off
                   -> gate.json (pre-set gate)
Long GPU steps yield between chunks of --chunk questions (logs/gpu_hold, a demo-video job): exit 75, resumable.
  register   CPU   gate passed -> pick.json (the sand_models variant's overlay); else LOOPFIX_STOP
  report     CPU   report.json / report.md
  smoke      GPU   every step at tiny sizes on its own out-root (--smoke-out-root)
  plan       CPU   rev 4n: every decode pass's plan (LF_PLAN lines) + the admission preflight (--plan-steps)
  memfit_plan GPU  rev 4n / 4n.1: the plan legs of THIS engine kind (padded: the grid's 13-row group admitted into a
                   near-full batch + the thinking-on on_budget legs; paged35: the on_budget legs incl. re-admit waves)
                   -> its section of memfit_plan.json, the --pass-plan auto gate (run once per engine kind)

    python scripts/loopfix_08b/loopfix.py --step <step> [--out-root outputs/loopfix_08b]
Never prints dataset text: ids, counts, rates and times only.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("SANDM_REPO", ROOT)
for _r in (ROOT, LIVE):
    _d = os.path.join(_r, "scripts", "sand_models")
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.append(_d)
import lf_core as LC          # noqa: E402
import lf_plan as LP          # noqa: E402  (rev 4n: per-pass plans, preflight, saturation guard)
import lf_wslp as W           # noqa: E402
import sm_loopfix as LX       # noqa: E402  (imports sand_models; registers nothing until install())

SC = LX.SC
SMD = LX.SMD
STEPS = ("key", "pick_ok", "onboard", "off", "memfit", "memfit_plan", "plan", "nudge_fit", "nudge_val", "nudge_select", "nudge_test", "nudge_report",
         "lean", "lean_report", "verify", "sand_report", "gpu_check", "probe", "traces", "capture", "lp", "select", "gate", "register", "report", "smoke")
CPU_STEPS = ("key", "pick_ok", "onboard", "plan", "nudge_select", "nudge_report", "lean_report", "sand_report", "lp", "register", "report")


def fail(msg):
    raise SystemExit(f"LOOPFIX_FAIL {msg}")


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--out-root", default="outputs/loopfix_08b")
    ap.add_argument("--smoke-out-root", default="outputs/loopfix_08b_smoke")
    ap.add_argument("--n-sel", type=int, default=48, help="val items for the base probe and the candidate selection")
    ap.add_argument("--n-base-on", type=int, default=48, help="rev 4: base thinking-on on this fixed test subset "
                    "(the first N test ids) only, to document the loops")
    ap.add_argument("--engine", choices=("padded", "paged35"), default="padded", help="rev 4g (standing user rule): "
                    "opt-in Qwen3.5 paged engine (decode_speed q35paged, switch paged35, 0.8B only) for the steps that "
                    "have not started (lean; later onbase / nudge fit). Used only if q35paged's GPU-check pass files "
                    "(kernel35.json + engine35.json) are ok under the CURRENT paged35 fingerprint; else a loud fallback to "
                    "padded. Never applied to `off`. The engine variant enters every lf_* store key (`ds`)")
    ap.add_argument("--on-engine", choices=("padded", "paged35"), default="padded", help="rev 4m: the engine of the "
                    "UNSTEERED edited thinking-on passes of nudge_fit / nudge_val (thinking-off passes keep --engine)")
    ap.add_argument("--on-decoder", choices=("fit35",), default="fit35", help="rev 4m: the decoder profile of those "
                    "passes under --on-engine paged35")
    ap.add_argument("--f2", choices=("auto", "off"), default="auto", help="rev 4: decode_speed's f2 (ragged-kernel "
                    "uniform plan) in the lean step: auto = on iff this stage's gpu_check f2 leg passed")
    ap.add_argument("--n-verify", type=int, default=48, help="rev 3: GSM8K val items of the verification probe")
    ap.add_argument("--sand-model", default=LX.NAME, choices=LX.NAMES, help="rev 3: the variant whose SAND run "
                    "sand_report reads")
    ap.add_argument("--sand-out-root", default="outputs/sand_models")
    ap.add_argument("--n-fit", type=int, default=96, help="fit items whose base traces feed the LP")
    ap.add_argument("--fit-cap", type=int, default=32768, help="thinking-on cap of the fit traces (Barry: 32,768)")
    ap.add_argument("--cands", default=",".join(LC.DEFAULT_CANDS),
                    help=f"candidates (lp, lp_sel, steer_x0.5, steer_x1, steer_x2); default {','.join(LC.DEFAULT_CANDS)}")
    ap.add_argument("--lp-iters", type=int, default=LC.LP["iters"])
    ap.add_argument("--margin", type=float, default=SC.STEP0_MARGIN)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--decoder-profile", default="main", choices=("main", "retry", "fit35", "fit_f2"),
                    help="rev 4k: memory-fit profiles: fit35 for --engine paged35 ONLY (FIT35), fit_f2 for the padded "
                         "engine ONLY (FIT_F2); a paged35 refusal under fit35 falls back to fit_f2")
    ap.add_argument("--mem-soft-gib", type=float, default=8.5)
    ap.add_argument("--mem-hard-gib", type=float, default=9.0)
    ap.add_argument("--gc-items", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=16, help="rev 2 (S3): questions per resumable chunk; the yield check "
                    "(logs/gpu_hold, a demo-video job) runs before every chunk that still has rows to decode")
    ap.add_argument("--min-hard", type=int, default=10, help="rev 4h: nudge_fit fails if the hard set is smaller "
                    "(sand_models' default)")
    ap.add_argument("--memfit-pass", type=float, default=8.0, help="rev 4k: memfit's polled footprint pass line (GiB)")
    ap.add_argument("--pass-plan", choices=("auto", "on", "off"), default="auto", help="rev 4n (SPEEDUP, scheduling "
                    "only; enters no key): size each decode pass from its own rows (lf_plan.plan: cap-bound rows / "
                    "admission / budget under the measured memory model) and admit whole groups into a non-empty batch. "
                    "auto = on iff the main out-root's memfit_plan.json passed under the current decode key (step "
                    "memfit_plan); off = the profile's numbers (rev 4m). The admission preflight runs in every mode")
    ap.add_argument("--plan-line-gib", type=float, default=None, help="rev 4n (SPEEDUP): predicted worst-case GiB of "
                    "a cap-bound plan (loopfix.MEAS); default: under auto the line memfit_plan.json was tested at, else "
                    f"{LP.PLAN['line_gib']}; refused above --memfit-pass (queue: LF_PLAN_LINE)")
    ap.add_argument("--plan-on-line-gib", type=float, default=None, help="rev 4n.1 (SPEEDUP): the memory line the "
                    "thinking-on (budget-bound, parkable) passes' raised budget targets, minus lf_plan PLAN on_margin_gib "
                    "0.25; default: under auto the line memfit_plan.json was tested at, else 8.0; refused above "
                    "--memfit-pass (queue: LF_PLAN_ON_LINE)")
    ap.add_argument("--plan-spike-tau", type=float, default=None, help="rev 4n.2 (SPEEDUP): the padded transient "
                    "factor of the spike model (MLX peak = 1.49 + (1 + tau) x KV); default: under auto the value "
                    "memfit_plan.json was tested at, else 0.63 (the worst measured leg); lower it only after a "
                    "memfit_plan run measures a lower tau (README_4n2.md)")
    ap.add_argument("--plan-steps", default="off lean nudge_fit nudge_val nudge_test", help="rev 4n: steps whose decode "
                    "passes --step plan (CPU) checks and prints")
    ap.add_argument("--allow-rekey", action="store_true", help="decode a pass although stores of it exist under "
                    "another key (after a deliberate decode-code change)")
    ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    return ap


SMOKE = dict(n_test=4, n_base_on=2, n_verify=4, n_sel=4, n_fit=6, fit_cap=4096, lp_iters=2400, val_n=8, cap_on=2048)


# rev 4k.1: memory-fit profiles from the MEASURED 0.8B footprint (README_4k1.md). lean f2 at main (12 rows / 180k)
# peaked at 3.31 GB MLX / 3.06 GB memguard, ~3-4 GB below ds_speedups' / sm_core's conservative models. Calibration
# (GiB): FIXED = weights (~1.49) + runtime (~0.26) = 1.75; KV per token 12,288 B paged (6 attn layers x 2 KV heads x
# D 256 x K,V x bf16), 13,500 B per token-row padded (the measured 256-slot growth slope); per row 18.6 MiB GDN state +
# ~6 MB sampling buffers = 0.0237; the worst admission wave = 2 re-admitted 32,768-token rows' unfused D256 prefill
# scores (8 q heads x 512 cols x 32,768 x fp32) = 2 x 0.5 = 1.0 (admission cap 2); the MLX cache clamp 0.25.
MEAS = dict(fixed=1.75, kv_paged_b=12288, kv_padded_b=13500, row=0.0237, wave_row=0.5, admit_cap=2, cache=0.25)
G = float(2 ** 30)


def fit_peak_gib(kind: str, prof: dict, m: dict = MEAS) -> float:
    """Predicted worst-case peak (GiB) at the profile's FAIL LINE (the memfit legs fill it): paged = the pool sized from
    kv_budget = fail - 1 (ds_paged_q35: budget - 1,590 + 2 x rows x 32) x 12,288 B; padded = the fail line in
    token-rows x 13,500 B; + rows x per-row state + the 2-row 32k re-admission wave + fixed + cache."""
    R, F = int(prof["max_rows"]), int(prof["kv_fail_token_rows"])
    kv = ((F - 1 - 1590 + 2 * R * 32) * m["kv_paged_b"] if kind == "paged" else F * m["kv_padded_b"]) / G
    return float(m["fixed"] + kv + R * m["row"] + min(m["admit_cap"], int(prof["admit_rows"])) * m["wave_row"]
                 + m["cache"])


# fit35 (paged35): 32 rows, admit 2, budget 322,000, fail 326,000 -> fit_peak_gib("paged") = 7.49 GiB; 10.1k
# token-rows per row at 32 rows (lean's mean ~11.2k: the budget, not max_rows, binds near ~28 mean-length rows);
# r3 prompt limit at (322,000, 32, 2) = 1,792 >= lean's 195-token prompts. Paged decode knee: UNMEASURED.
FIT35 = dict(max_rows=32, admit_rows=2, kv_budget=322000, kv_fail_token_rows=326000)
# fit_f2 (padded): 20 rows, admit 2, budget 310,000, fail 320,000 -> fit_peak_gib("padded") = 7.47 GiB; 9 rows at
# the 32,768 cap (34,870 token-rows each) fit the fail line; short rows up to 20.
FIT_F2 = dict(max_rows=20, admit_rows=2, kv_budget=310000, kv_fail_token_rows=320000)
FIT_ON_ROWS = dict(fit35=32, fit_f2=20)
FIT_PROFILES = dict(fit35=FIT35, fit_f2=FIT_F2)
FIT_ENGINE = dict(fit35="paged35", fit_f2="padded")
FIT_KIND = dict(fit35="paged", fit_f2="padded")
MAIN_ON_ROWS = 12


def make_state(a, overlay=None):
    LX.register()
    root = a.smoke_out_root if a.smoke else a.out_root
    fit = a.decoder_profile in FIT_PROFILES
    if fit and getattr(a, "engine", "padded") != FIT_ENGINE[a.decoder_profile]:
        fail(f"--decoder-profile {a.decoder_profile} is for --engine {FIT_ENGINE[a.decoder_profile]} only")
    for k, v in FIT_PROFILES.items():                # rev 4k: in-process registry addition (no file, no key)
        SC.MODELS[LX.NAME]["decoder"].setdefault(k, dict(v))
    argv = ["--model", LX.NAME, "--step", "key", "--out-root", root, "--decoder-profile",
            "main" if fit else a.decoder_profile,     # sand_models' parser knows main / retry only
            "--mem-soft-gib", str(a.mem_soft_gib), "--mem-hard-gib", str(a.mem_hard_gib)]
    sa = SMD.build_parser().parse_args(argv)
    if fit:
        sa.decoder_profile = a.decoder_profile       # St.__init__ reads m["decoder"][a.decoder_profile]
    S = LX.LoopfixSt(sa, out_root=root, overlay=overlay)
    if fit:
        S.m["on_rows"] = FIT_ON_ROWS[a.decoder_profile]   # the narrow thinking-on passes use min(on_rows, max_rows)
    os.makedirs(S.out, exist_ok=True)
    return S


def unfit(S, why: str) -> None:
    """rev 4k: paged35 refused -> fit35 must not run on the padded engine: the padded memory-fit profile fit_f2."""
    if S is not None and getattr(S.a, "decoder_profile", "main") == "fit35":
        S.dec = dict(FIT_F2)
        S.m["on_rows"] = FIT_ON_ROWS["fit_f2"]
        if hasattr(S, "_ds") and S.b is not None:
            print("LOOPFIX_DECODER_FALLBACK note: fit_f2 applies to engines built from here on", flush=True)
        S.a.decoder_profile = "fit_f2"
        print(f"LOOPFIX_DECODER_FALLBACK fit35 -> fit_f2 (padded engine: {why})", flush=True)


def cap_on(a) -> int:
    return SMOKE["cap_on"] if a.smoke else SC.CAP_ON


def ovid(S) -> str:
    return S.ov["sha"][:16] if S.ov else "base"


YIELD_RC = 75                 # rev 2 (S3): "yielded, resume me" (the queue waits, then re-runs the same step)


def yield_reason(root: str = None) -> Optional[str]:
    """rev 2 (S3): the user's priority is the demo video. A reason to stop NOW (between chunks), or None:
    logs/gpu_hold, logs/demo_video*.queued, or a running demo-video process. LF_NO_YIELD=1 disables (tests)."""
    import glob
    import subprocess
    if os.environ.get("LF_NO_YIELD") == "1":
        return None
    root = root or os.getcwd()
    if os.path.exists(os.path.join(root, "logs", "gpu_hold")):
        return "logs/gpu_hold"
    q = glob.glob(os.path.join(root, "logs", "demo_video*.queued"))
    if q:
        return f"demo-video job queued ({os.path.basename(q[0])})"
    try:
        out = subprocess.run(["pgrep", "-fl", "demo_video|dv_record[.]py|dv_select[.]py"], capture_output=True,
                             text=True, timeout=10).stdout
    except Exception:                                  # noqa: BLE001
        out = ""
    for l in out.splitlines():
        pid = l.split(" ", 1)[0]
        if pid.isdigit() and int(pid) != os.getpid():
            return f"demo-video process {l[:100]}"
    return None


def maybe_yield(where: str) -> None:
    why = yield_reason()
    if why:
        print(f"LOOPFIX_YIELDED at {where}: {why} (resumable; exit {YIELD_RC})", flush=True)
        sys.exit(YIELD_RC)


def fail_count(n: int, thr: float) -> int:
    """rev 2 (S1): the smallest count k with k / n > thr (sm_core.on_health's strict rule, + 1e-12): reaching k
    capped (or unclosed) rows fails the health gate whatever the remaining rows give."""
    import math
    return int(math.floor((thr + 1e-12) * n)) + 1


def rekey_guard(S, a, name: str, split: str, spec: dict, ids) -> None:
    """review rev 1 #2: sand_models' run_pass guards only `base_*` names; the lf_* passes (the base traces and probe
    cost GPU-hours) are never re-decoded silently under a new key either."""
    import glob
    path = SMD.store_path(S, name, split, spec)
    if os.path.exists(path) or a.allow_rekey:
        return
    sib = [f for f in glob.glob(S.p("gens", f"{split}_{name}_*.jsonl")) if f != path and
           sum(1 for l in open(f) if l.strip()) > 1]
    if sib:
        fail(f"pass {split}/{name}: stores under another key exist ({sorted(os.path.basename(f) for f in sib)}) and "
             f"this key has none (code / prompts changed?): pass --allow-rekey (LF_ARGS) to decode it anew")


PROJ = dict(plan=[], t=0.0, tok=0, shown=set())    # rev 4c (S3): lean's measured rate and projected GPU-h


def project(name: str, done: Dict[str, dict], n_pass: int) -> None:
    """After a decoding chunk: the measured tok/s so far (all decoded chunks of this process) and, once per pass, a
    loud projection: this pass's remaining questions x its measured mean tokens + the later passes' planned tokens."""
    if not PROJ["plan"] or PROJ["t"] <= 0:
        return
    rate = PROJ["tok"] / PROJ["t"]
    names = [p[0] for p in PROJ["plan"]]
    mean = float(np.mean([int(r["n_gen"]) for r in done.values()])) if done else 0.0
    rest = (n_pass - len(done)) * mean
    if name in names:
        rest += sum(n * t for nm, n, t in PROJ["plan"][names.index(name) + 1:])
    print(f"LOOPFIX_RATE {name} {rate:.0f} tok/s (decoded {PROJ['tok']} tokens in {PROJ['t']:.0f} s)", flush=True)
    if name not in PROJ["shown"]:
        PROJ["shown"].add(name)
        print(f"LOOPFIX_PROJECTION after the first chunk of {name}: ~{rest / 1e6:.2f}M tokens left -> "
              f"~{rest / max(rate, 1e-9) / 3600:.1f} GPU-h at {rate:.0f} tok/s (this pass's measured mean {mean:.0f} "
              f"tokens/row; later passes at their planned means)", flush=True)


def chunked(S, a, name, split, spec, groups, ids, narrow, key, stop=None):
    """rev 2 (S3): run_pass over resumable chunks of a.chunk questions; the yield check runs before every chunk that
    still has rows to decode. stop(out) -> True ends early (S1). Rows are per-question keyed (seed, qid, stream), so a
    chunked run draws the same samples as one pass (bf16 batch-shape noise aside, as any resume)."""
    store, _ = S.store(name, split, spec)
    out = {}
    # rev 4n: the pass's plan (lf_plan.planned: rows / admission / budget from its own rows, the admission preflight,
    # the saturation monitor) around the chunk loop; CPU reads and complete passes are untouched
    with LP.planned(S, a, f"{split}/{name}", groups, ids, narrow, store, MEAS, SC.TASK, plan_kind(),
                    state_tok(S), meas_fn=meas_for(S, a), sizing_fn=paged_sizing(S, a)) as pl:
        k = pl["chunk"] if pl else max(1, int(a.chunk))
        for i in range(0, len(ids), k):
            ch = list(ids[i:i + k])
            todo = [q for q in ch if (q, 0) not in store.records]
            if todo:
                maybe_yield(f"{split}/{name} {i}/{len(ids)}")
            t0 = time.time()
            R = S.run_pass(name, split, spec, groups, ids=ch, narrow=narrow)
            out.update({q: R[q][key] for q in ch})
            if todo:
                PROJ["t"] += time.time() - t0
                PROJ["tok"] += sum(int(R[q][key]["n_gen"]) for q in todo)
                project(name, out, len(ids))
            if stop is not None and stop(out):
                return out, True
    return out, False


def plan_kind() -> str:
    """rev 4n: the engine family of the pass about to decode (paged35 passes keep their profile)."""
    return "paged" if DS["variant"] == "paged35" else "padded"


def state_tok(S) -> int:
    """rev 4n: the GDN state in KV token-rows (sand_models' _guard_kw rule), never below the 0.8B's 1,590."""
    try:
        sb = int(SC.state_bytes(S.m))
        return max(LP.STATE_TOK, -(-sb // int(SC.kv_token_bytes(S.m))) if sb else 0)
    except Exception:                                   # noqa: BLE001
        return LP.STATE_TOK


DS = {"variant": "none"}       # rev 4: the engine variant of this process (enters every lf_* pass spec as `ds`)


def pass_on(S, a, split: str, ids, tag: str, cap: Optional[int] = None, stop=None):
    """thinking-on rows (stream "on": the same keyed RNG per question for every overlay = paired candidates).
    Returns {qid: rec}, or (recs, stopped) when `stop` is given (rev 2, S1)."""
    cap = int(cap or cap_on(a))
    name = f"lf_{tag}_on"
    spec = S.pass_spec(name, split, cfg="on", lf=dict(stage=LC.STAGE, overlay=ovid(S), cap=cap,
                                                      **({"ds": DS["variant"]} if DS["variant"] != "none" else {})))
    rekey_guard(S, a, name, split, spec, ids)
    if not S.cpu_only:
        engine_guard(S, name, split, DS["variant"])

    def groups(qids):
        return [[dataclasses.replace(S.row(q, split, "on", thinking=True, stream="on"), cap=cap)] for q in qids]
    out, stopped = chunked(S, a, name, split, spec, groups, ids, True, "on", stop)
    return (out, stopped) if stop is not None else out


def pass_off(S, a, split: str, ids, tag: str, stream: str = "b0") -> Dict[str, dict]:
    """thinking-off rows (stream b0, or rev 4's "nudge" for the second draft; the val rows carry sand_models'
    800-token loop gate, as its step0)."""
    cap = min(SC.CAP_OFF, SMOKE["cap_on"]) if a.smoke else SC.CAP_OFF
    name = f"lf_{tag}_off"
    spec = S.pass_spec(name, split, cfg="off", lf=dict(stage=LC.STAGE, overlay=ovid(S), cap=cap,
                                                       **({"stream": stream} if stream != "b0" else {}),
                                                       **({"ds": DS["variant"]} if DS["variant"] != "none" else {})))
    rekey_guard(S, a, name, split, spec, ids)
    if not S.cpu_only:
        engine_guard(S, name, split, DS["variant"])

    def groups(qids):
        return [[dataclasses.replace(S.row(q, split, "off", thinking=False, stream=stream), cap=cap)] for q in qids]
    return chunked(S, a, name, split, spec, groups, ids, False, "off")[0]


def n_of(a, k):
    return SMOKE[k] if a.smoke and k in SMOKE else getattr(a, k)


def sel_ids(S, a):
    return S.ids("val")[:n_of(a, "n_sel")]


def gate_ids(S, a):
    """review rev 1 #5: the gate runs on the val items the selection did NOT see (val[n_sel:]; 102 of 150)."""
    v = S.ids("val")[:SMOKE["val_n"]] if a.smoke else S.ids("val")
    return v[n_of(a, "n_sel"):]


def fit_ids(S, a):
    return S.ids("fit")[:n_of(a, "n_fit")]


def write(S, name, obj):
    SC.write_json(S.p(name), obj)


def read(S, name):
    p = S.p(name)
    if not os.path.exists(p):
        fail(f"{p} missing (run the earlier step)")
    return json.load(open(p))


def stage_key(S, a) -> dict:
    return dict(stage=LC.STAGE, dcode=S.dcode, model=SMD.St.model_key(S), n_sel=n_of(a, "n_sel"), n_fit=n_of(a, "n_fit"),
                fit_cap=n_of(a, "fit_cap"), lp=LC.LP, lp_iters=n_of(a, "lp_iters"), variants=LC.VARIANTS,
                cands=a.cands, smoke=bool(a.smoke))


# ------------------------------------------------------------------------------------------------ steps
def step_key(S, a):
    print(f"LOOPFIX_KEY {S.dcode} {SC.chash(stage_key(S, a))}", flush=True)


def down_linear(mlp):
    """rev 4e: the real down_proj Linear under any wrapper (BiasDown / CapDown / a hook keep it as `.inner`). The 4c
    gpu_check read `mlp.down_proj.weight` while the zero BIAS overlay (a BiasDown wrapper) was still installed."""
    m = mlp.down_proj
    for _ in range(8):
        if "inner" not in m:            # mlx Modules are dicts of their children / arrays
            return m
        m = m["inner"]
    raise RuntimeError("LOOPFIX_FAIL down_proj wrapped more than 8 deep")


def step_gpu_check(S, a):
    import lf_mlx as LM
    b = S.load()
    mx = b.mx
    ids = S.ids("val")[:a.gc_items]
    prompts = [S.prompt(q, True) for q in ids]
    base = [LM.final_logits(b, p) for p in prompts]
    W0 = {L: np.array(down_linear(b.layers[L].mlp).weight.astype(mx.float32)) for L in LC.LAYERS}
    rep = dict(checks={})
    # (1) zero overlays == base, bit-exact (weights and logits)
    for kind in ("rank1", "bias"):
        S.set_overlay(dict(LC.zero_overlay(kind), sha="zero_" + kind))
        same_w = all(np.array_equal(np.array(down_linear(b.layers[L].mlp).weight.astype(mx.float32)), W0[L])
                     for L in LC.LAYERS)
        lg = [LM.final_logits(b, p) for p in prompts]
        rep["checks"][f"zero_{kind}_bit_exact"] = dict(weights=bool(same_w),
                                                       logits=bool(all(np.array_equal(x, y) for x, y in zip(lg, base))),
                                                       ok=bool(same_w and all(np.array_equal(x, y) for x, y in zip(lg, base))))
    S.set_overlay(None)              # rev 4e: remove the zero BIAS wrapper before anything reads down_proj
    # (1b) rev 3: "replace" overlays. Identity (the model's own W0 bits) == base bit-exact; the onboarded edit lands bit
    # for bit (weights read back == the verified bf16 bits) and moves the logits.
    def bits_of(L):
        w = np.array(down_linear(b.layers[L].mlp).weight.astype(mx.float32))
        return (w.view(np.uint32) >> 16).astype(np.uint16)
    ident = dict(kind="replace", name="identity", layers={L: bits_of(L) for L in LC.LAYERS})
    ident["sha"] = LC.overlay_sha(ident)
    S.set_overlay(ident)
    lg = [LM.final_logits(b, p) for p in prompts]
    rep["checks"]["replace_identity_bit_exact"] = dict(ok=bool(all(np.array_equal(x, y) for x, y in zip(lg, base))))
    if os.path.exists(LX.pick_path()):
        pk = LX.load_pick()
        S.set_overlay(pk)
        same = all(np.array_equal(bits_of(L), np.asarray(pk["layers"][L])) for L in LC.LAYERS)
        lg = [LM.final_logits(b, p) for p in prompts]
        rep["checks"]["onboarded_bits_exact"] = dict(ok=bool(same), moved=[float(np.max(np.abs(x - y)))
                                                                          for x, y in zip(lg, base)])
    S.set_overlay(None)
    # (2) rank-1 overlay == base + (v.h) u added to the MLP write (an activation hook), real dims
    rng = np.random.default_rng(0)
    ov = dict(kind="rank1", name="gc_random", layers={})
    for L in LC.LAYERS:
        u = rng.standard_normal(W0[L].shape[0]).astype(np.float32)
        u /= np.linalg.norm(u)
        v = np.zeros(W0[L].shape[1], np.float32)
        v[rng.choice(len(v), 8, replace=False)] = rng.standard_normal(8).astype(np.float32)
        ov["layers"][L] = (u, v)
    ov["sha"] = LC.overlay_sha(ov)
    S.set_overlay(ov)
    edited = [LM.final_logits(b, p) for p in prompts]
    S.set_overlay(None)
    nn = LM._nn()

    class Hook(nn.Module):
        def __init__(self, inner, u, v):
            super().__init__()
            self.inner = inner
            self.hu = mx.array(u)
            self.hv = mx.array(v)

        def __call__(self, x):
            y = self.inner(x)
            z = (x.astype(mx.float32) @ self.hv)[..., None] * self.hu
            return (y.astype(mx.float32) + z).astype(y.dtype)
    saved = {}
    for L, (u, v) in ov["layers"].items():
        saved[L] = b.layers[L].mlp.down_proj
        b.layers[L].mlp.down_proj = Hook(saved[L], u, v)
    hooked = [LM.final_logits(b, p) for p in prompts]
    for L, m in saved.items():
        b.layers[L].mlp.down_proj = m
    d = [float(np.max(np.abs(x - y))) for x, y in zip(edited, hooked)]
    top = [int(np.argmax(x)) == int(np.argmax(y)) for x, y in zip(edited, hooked)]
    moved = [float(np.max(np.abs(x - y))) for x, y in zip(edited, base)]
    rep["checks"]["rank1_eq_hook"] = dict(max_abs_logit_diff=d, top1_agree=top, edit_moved_logits=moved,
                                          ok=bool(sum(top) >= len(top) - 1 and max(d) < 0.25 * max(max(moved), 1e-6)),
                                          note="bf16: weight rounding vs fp32 hook add; judged against the edit's own "
                                               "effect size (diff < 25% of |edited - base|) and top-1 agreement")
    # (3) cleared == base, bit-exact
    again = [LM.final_logits(b, p) for p in prompts]
    same = all(np.array_equal(np.array(down_linear(b.layers[L].mlp).weight.astype(mx.float32)), W0[L]) for L in LC.LAYERS)
    rep["checks"]["restore_bit_exact"] = dict(ok=bool(same and all(np.array_equal(x, y) for x, y in zip(again, base))))
    # (4) capture: chunked (32) vs one chunk, the same positions (diagnostic: bf16 chunking noise only)
    pr = prompts[0]
    P = list(range(len(pr) // 2, len(pr)))
    c1, c2 = LM.capture(b, pr, P, chunk=32), LM.capture(b, pr, P, chunk=4096)
    rep["capture_chunking"] = {str(L): dict(
        h=float(np.max(np.abs(c1[L]["h"].astype(np.float32) - c2[L]["h"].astype(np.float32)))),
        resid=float(np.max(np.abs(c1[L]["resid"].astype(np.float32) - c2[L]["resid"].astype(np.float32)))),
        resid_scale=float(np.max(np.abs(c2[L]["resid"].astype(np.float32)))), n=len(P)) for L in LC.LAYERS}
    # (5) speed / memory: base thinking-on, 8 val rows to 1,024 tokens
    t0 = time.time()
    R = pass_on(S, a, "val", S.ids("val")[:8], "gc", cap=1024)
    toks = sum(int(r["n_gen"]) for r in R.values())
    rep["speed"] = dict(rows=len(R), tokens=toks, wall_s=round(time.time() - t0, 1),
                        tok_s=round(toks / max(time.time() - t0, 1e-9), 1),
                        mlx_peak_gb=round(float(mx.get_peak_memory()) / 1e9, 2) if hasattr(mx, "get_peak_memory") else None)
    # (6) rev 4: decode_speed's f2 for THIS stage's engine (the edited model, greedy, presence off as sand_models'
    # shared checks): sm_parity.engine_parity (batched left-padded wave vs each row alone, its near-tie tolerance)
    # under ds_q35_plan.uniform_plan, and the switch proven live (plan calls raised). Diagnostic for the stage,
    # and the lean step uses f2 only if this leg passed (--f2 auto). Distinct prompt lengths are required.
    try:
        import ds_q35_plan as QP
        import sm_parity as PY
        S.set_overlay(LX.load_pick() if os.path.exists(LX.pick_path()) else None)
        S._presence_off = True
        qs = S.ids("val")[:8]
        rows = [SMD._greedy(S, q, "f2", 192, thinking=True, stream="on") for q in qs]
        r0 = dict(QP.STATS)
        with QP.uniform_plan():
            par = PY.engine_parity(lambda: S.engine(), rows)
        live = QP.STATS["raised"] > r0["raised"]
        rep["checks"]["f2_parity"] = dict(ok=bool(par["ok"] and live and len(par["prompt_lens"]) > 1), live=bool(live),
                                          worst_over_tol=max(x.get("worst_over_tol", 0.0) for x in par["rows"]),
                                          prompt_lens=par["prompt_lens"], rule=par.get("rule"),
                                          note="gates --f2 auto only; never fails the stage gpu_check")
    except Exception as e:                              # noqa: BLE001
        rep["checks"]["f2_parity"] = dict(ok=False, error=repr(e)[:300], note="gates --f2 auto only")
    finally:
        S._presence_off = False
        S.set_overlay(None)
    rep["ok"] = all(c["ok"] for k, c in rep["checks"].items() if k != "f2_parity")
    rep["key"] = stage_key(S, a)
    write(S, "gpu_check.json", rep)
    for k, c in rep["checks"].items():
        print(f"LOOPFIX_GPU {k} ok {c['ok']}" + (" (gates f2 only)" if k == "f2_parity" else ""), flush=True)
    print(f"LOOPFIX_GPU speed {rep['speed']}", flush=True)
    if not rep["ok"]:
        fail("gpu_check failed (gpu_check.json)")


def step_probe(S, a):
    """rev 2 (S2): BASE thinking-off on val[:n_sel] only (cheap). The base thinking-on (think35) probe numbers come
    from the fit traces (step traces -> base_fit.json): no separate 1.4M-token val pass that only fed reports."""
    ids = sel_ids(S, a)
    off = pass_off(S, a, "val", ids, "base")
    out = dict(key=stage_key(S, a), ids=ids, settings=dict(on=S.smp["on"], off=S.smp["off"], cap_on=cap_on(a),
                                                          cap_off=SC.CAP_OFF), off=LC.rates(off, ids))
    write(S, "probe.json", out)
    print(f"LOOPFIX_PROBE base off acc {out['off']['acc']:.3f} tok {out['off']['tokens']:.0f} n {len(ids)}", flush=True)


def step_traces(S, a):
    ids = fit_ids(S, a)
    R = pass_on(S, a, "fit", ids, "base_fit", cap=n_of(a, "fit_cap"))
    r = LC.rates(R, ids)
    write(S, "base_fit.json", dict(key=stage_key(S, a), ids=ids, on=r, health=SC.on_health([R[q] for q in ids]),
                                   cap=n_of(a, "fit_cap"), note="base thinking-on (think35) probe numbers, fit split"))
    print(f"LOOPFIX_TRACES (base think35 probe) n {len(ids)} cap {r['cap']:.3f} unclosed {r['unclosed']:.3f} acc "
          f"{r['acc']:.3f} tok {r['tokens']:.0f}", flush=True)


def step_capture(S, a):
    import lf_mlx as LM
    ids = fit_ids(S, a)
    R = pass_on(S, a, "fit", ids, "base_fit", cap=n_of(a, "fit_cap"))
    traces = []
    for q in ids:
        rec = R[q]
        pr = S.prompt(q, True)
        traces.append(dict(id=q, n_prompt=len(pr), resp=list(rec["token_ids"]),
                           cut=rec.get("finish_reason") == "length"))
    picks = W.pick_positions(traces, seed=0)
    S.load()
    if S.ov is not None:
        fail("capture needs the base model (no overlay)")
    H = {L: [] for L in LC.LAYERS}
    RS = {L: [] for L in LC.LAYERS}
    lab, tr, pos = [], [], []
    t0 = time.time()
    for k, pk in enumerate(picks):
        if k and k % max(1, int(a.chunk)) == 0:
            maybe_yield(f"capture {k}/{len(picks)}")        # capture is cheap to redo (~0.3 h): restarts from 0
        t = traces[pk["ti"]]
        pr = S.prompt(t["id"], True)
        ctx = list(pr) + list(t["resp"][:pk["end"]])
        P = [len(pr) + p for _, p in pk["pick"]]
        c = LM.capture(S.b, ctx, P)
        for L in LC.LAYERS:
            H[L].append(c[L]["h"])
            RS[L].append(c[L]["resid"])
        lab += [l for l, _ in pk["pick"]]
        tr += [pk["ti"]] * len(pk["pick"])
        pos += [p for _, p in pk["pick"]]
        if (k + 1) % 16 == 0:
            print(f"LOOPFIX_CAPTURE {k + 1}/{len(picks)} {time.time() - t0:.0f}s", flush=True)
    if not picks:
        fail("no labelled trace (no loop and no finished trace)")
    mx = S.b.mx
    d = S.p("acts")
    os.makedirs(d, exist_ok=True)
    arrs = {}
    for L in LC.LAYERS:
        arrs[f"h{L}"] = np.concatenate(H[L])
        arrs[f"r{L}"] = np.concatenate(RS[L])
        arrs[f"W{L}"] = np.array(down_linear(S.b.layers[L].mlp).weight.astype(mx.float32))
    np.savez(os.path.join(d, "acts.npz"), label=np.asarray(lab, np.int8), trace=np.asarray(tr, np.int32),
             pos=np.asarray(pos, np.int32), **arrs)
    counts = {W.NAMES[k]: int((np.asarray(lab) == k).sum()) for k in W.NAMES}
    info = dict(key=stage_key(S, a), ids=ids, used=[p["id"] for p in picks], onset={p["id"]: p["onset"] for p in picks},
                n_traces=len(ids), n_cut=sum(t["cut"] for t in traces), n_loop=sum(p["onset"] is not None for p in picks),
                counts=counts)
    write(S, "acts/acts.json", info)
    print(f"LOOPFIX_CAPTURE done traces {len(picks)}/{len(ids)} loops {info['n_loop']} counts {counts}", flush=True)


def step_lp(S, a):
    info = read(S, "acts/acts.json")
    z = np.load(S.p("acts", "acts.npz"))
    lab, trace = z["label"].astype(np.int64), z["trace"]
    ho = W.heldout_split(trace, 0.2, 0)
    synthetic = False
    if a.smoke and int(((lab == 2) & ~ho).sum()) < 8:        # smoke only: tiny caps rarely loop; exercise the code
        rng = np.random.default_rng(1)
        lab = lab.copy()
        Pi = np.flatnonzero(lab == 0)
        lab[rng.choice(Pi, max(1, len(Pi) // 4), replace=False)] = 2
        synthetic = True
        print("LOOPFIX_SMOKE_SYNTHETIC_LABELS (smoke only)", flush=True)
    want = [c.strip() for c in a.cands.split(",") if c.strip()]
    variants = ["lp"] + (["lp_sel"] if "lp_sel" in want else [])
    cdir = S.p("candidates")
    os.makedirs(cdir, exist_ok=True)
    rep = dict(key=stage_key(S, a), synthetic_labels=synthetic, heldout_traces=int(len(np.unique(trace[ho]))),
               counts={W.NAMES[k]: int((lab == k).sum()) for k in W.NAMES}, variants={}, candidates={})
    res = {}
    for var in variants:
        cfg = LC.VARIANTS[var]
        rng = np.random.default_rng(0)                   # his sweep script: one rng(0) over the layers 15, 19
        res[var] = {}
        for L in LC.LAYERS:
            h = np.asarray(z[f"h{L}"], np.float32)
            u = LC.direction(z[f"r{L}"], lab, ho)
            t0 = time.time()
            f = LC.fit_layer(h, z[f"W{L}"], u, lab, ho, rng, cfg["eps"], cfg["k"], cfg["mult"], iters=n_of(a, "lp_iters"))
            f["u"] = u
            f["mean_push"] = LC.mean_push(h, f["v"], ho)
            f["changed_weights_bf16"] = LC.changed_weights(z[f"W{L}"], u, f["v"])
            res[var][L] = f
            rep["variants"].setdefault(var, {})[str(L)] = dict(
                delta=f["delta"], support=f["support"], nnz=int((f["v"] != 0).sum()), l1=float(np.abs(f["v"]).sum()),
                mean_push=f["mean_push"], changed_weights_bf16=f["changed_weights_bf16"], diag=f["diag"],
                topk_margin=f["topk_margin"],
                n_rows=f["n_rows"], secs=round(time.time() - t0, 1),
                stage1=dict((k, f["stage1"].get(k)) for k in ("iters", "objective", "nnz_v", "div_satisfied", "agree_within")),
                stage2=dict((k, f["stage2"].get(k)) for k in ("iters", "objective", "nnz_v", "div_satisfied", "agree_within")))
            print(f"LOOPFIX_LP {var} L{L} delta {f['delta']:.3f} nnz {rep['variants'][var][str(L)]['nnz']} "
                  f"push {f['mean_push']:+.3f} diag {json.dumps(f['diag'])}", flush=True)
        ov = dict(kind="rank1", name=var, layers={L: (res[var][L]["u"], res[var][L]["v"]) for L in LC.LAYERS})
        rep["candidates"][var] = dict(file=f"candidates/{var}.npz", sha=LC.save_overlay(os.path.join(cdir, f"{var}.npz"), ov),
                                      kind="rank1", his_id=cfg["his_id"])
    for s in LC.STEER_SCALES:
        name = f"steer_x{s:g}"
        ov = dict(kind="bias", name=name,
                  layers={L: (s * res["lp"][L]["mean_push"] * res["lp"][L]["u"]).astype(np.float32) for L in LC.LAYERS})
        rep["candidates"][name] = dict(file=f"candidates/{name}.npz", sha=LC.save_overlay(os.path.join(cdir, f"{name}.npz"), ov),
                                       kind="bias", scale=s, norm={str(L): float(np.linalg.norm(ov["layers"][L]))
                                                                   for L in LC.LAYERS})
    write(S, "lp.json", rep)


def cands_of(S, a) -> List[str]:
    lp = read(S, "lp.json")
    want = [c.strip() for c in a.cands.split(",") if c.strip()]
    miss = [c for c in want if c not in lp["candidates"]]
    if miss:
        fail(f"candidates {miss} not built by the lp step")
    return want


def overlay_of(S, name):
    c = read(S, "lp.json")["candidates"][name]
    return LC.load_overlay(S.p(c["file"]), want_sha=c["sha"])


def step_select(S, a):
    ids = sel_ids(S, a)
    order = cands_of(S, a)
    out = {}
    for c in order:
        S.set_overlay(overlay_of(S, c))
        out[c] = pass_on(S, a, "val", ids, f"cand_{c}")
        r = LC.rates(out[c], ids)
        print(f"LOOPFIX_CAND {c} acc {r['acc']:.3f} cap {r['cap']:.3f} unclosed {r['unclosed']:.3f} tok {r['tokens']:.0f}",
              flush=True)
    S.set_overlay(None)
    sel = LC.select(out, ids, order, n_boot=a.n_boot)
    sel.update(key=stage_key(S, a), ids=ids)
    write(S, "select.json", sel)
    print(f"LOOPFIX_SELECT pick {sel['pick']} (best acc {sel['best_acc']})", flush=True)


def step_gate(S, a):
    """Pick thinking-on on val[n_sel:] FIRST, in chunks; rev 2 (S1) EXACT early fail: once the capped or the unclosed
    rows reach fail_count(n, 0.15) the health gate has failed whatever the remaining rows give -> gate.json with
    early_fail, no further rows, no off passes. Only a healthy pick decodes edited thinking-off and BASE thinking-off."""
    sel = read(S, "select.json")
    ids = gate_ids(S, a)
    S.set_overlay(overlay_of(S, sel["pick"]))
    k_cap, k_un = fail_count(len(ids), SC.CAP_RATE_MAX), fail_count(len(ids), 1.0 - SC.CLOSED_MIN)

    def dead(out):
        r = list(out.values())
        return (sum(bool(x.get("cap_hit")) for x in r) >= k_cap or
                sum(x.get("think_closed") is False for x in r) >= k_un)
    on, stopped = pass_on(S, a, "val", ids, f"cand_{sel['pick']}", stop=dead)
    done = [q for q in ids if q in on]
    common = dict(key=stage_key(S, a), pick=sel["pick"], sha=S.ov["sha"], kind=S.ov["kind"],
                  fail_counts=dict(cap=k_cap, unclosed=k_un, n=len(ids)))
    if stopped:
        h = SC.on_health([on[q] for q in done])
        n_cap = sum(bool(on[q].get("cap_hit")) for q in done)
        n_un = sum(on[q].get("think_closed") is False for q in done)
        g = dict(common, passed=False, early_fail=True, n=len(ids), n_decoded=len(done), on=LC.rates(on, done),
                 health=h, reasons=[f"EARLY FAIL after {len(done)}/{len(ids)} rows: capped {n_cap} (fail at {k_cap}), "
                                    f"unclosed {n_un} (fail at {k_un}) -> thinking-on health cannot pass"])
        write(S, "gate.json", g)
        print(f"LOOPFIX_GATE pick {sel['pick']} passed False EARLY_FAIL {g['reasons'][0]}", flush=True)
        return
    h = SC.on_health([on[q] for q in ids])
    if h["stop_reasons"]:                      # cannot happen after a full non-stopped pass; kept as a guard
        g = dict(common, passed=False, early_fail=False, n=len(ids), on=LC.rates(on, ids), health=h,
                 reasons=list(h["stop_reasons"]))
        write(S, "gate.json", g)
        print(f"LOOPFIX_GATE pick {sel['pick']} passed False {g['reasons']}", flush=True)
        return
    off = pass_off(S, a, "val", ids, f"cand_{sel['pick']}")
    S.set_overlay(None)
    base_off = pass_off(S, a, "val", ids, "base")
    g = LC.gate(on, off, ids, a.margin, n_boot=a.n_boot)
    import think_core as C
    g.update(common, early_fail=False, on=LC.rates(on, ids), off=LC.rates(off, ids), base_off=LC.rates(base_off, ids),
             off_edit_minus_base=C.bootstrap_diff([float(off[q]["correct"]) for q in ids],
                                                  [float(base_off[q]["correct"]) for q in ids], n_boot=a.n_boot, seed=0))
    write(S, "gate.json", g)
    print(f"LOOPFIX_GATE pick {sel['pick']} passed {g['passed']} on acc {g['on']['acc']:.3f} cap {g['on']['cap']:.3f} "
          f"closed {g['on']['closed']:.3f} off acc {g['off']['acc']:.3f} gap {g['gap']['gap']:+.3f} "
          f"[{g['gap']['lo']:+.3f}, {g['gap']['hi']:+.3f}] base_off {g['base_off']['acc']:.3f} "
          f"reasons {g['reasons']}", flush=True)


def step_register(S, a):
    g = read(S, "gate.json")
    if not g["passed"]:
        if os.path.exists(S.p("pick_lp.json")):        # review rev 1 #3: never leave an older pick registered
            dst = S.p(f"pick_lp.json.stale.{time.strftime('%Y%m%d-%H%M%S')}")
            os.replace(S.p("pick_lp.json"), dst)
            print(f"LOOPFIX_PICK_RETIRED {dst}", flush=True)
        print(f"LOOPFIX_STOP gate not passed: {'; '.join(g['reasons'])}", flush=True)
        return
    c = read(S, "lp.json")["candidates"][g["pick"]]
    ov = LC.load_overlay(S.p(c["file"]), want_sha=g["sha"])
    d = S.p("pick_lp")                     # rev 3: the LP route never writes the variant's pick (the onboarded edit)
    os.makedirs(d, exist_ok=True)
    LC.save_overlay(os.path.join(d, "overlay.npz"), dict(ov, name=g["pick"]))
    label = ("CONSTANT STEERING VECTOR (bias added to the L15 / L19 MLP output at every position), NOT a weight edit"
             if ov["kind"] == "bias" else "rank-1 down_proj WEIGHT edit at L15 / L19 (every position)")
    write(S, "pick_lp.json", dict(name=g["pick"], kind=ov["kind"], label=label, overlay="pick_lp/overlay.npz", sha=g["sha"],
                               gate=dict(passed=True,
               on=g["on"], off=g["off"], gap=g["gap"]), stage_key=g["key"], time=time.strftime("%F %T")))
    LX.load_pick(S.p("pick_lp.json"))                     # round trip (sha) before announcing
    print(f"LOOPFIX_REGISTERED {LX.NAME} pick {g['pick']} [{label}] sha {g['sha'][:16]} -> {S.p('pick.json')}", flush=True)


# ------------------------------------------------------------------------------------------------ rev 3 steps
def step_onboard(S, a):
    """CPU + network: range-read the released edit's two tensors (and the pinned base originals), verify, write the
    variant's pick (lf_astra docstring). Never writes the snapshot."""
    import lf_astra as LA
    if a.smoke:
        fail("onboard runs on the main out-root only")
    res = LA.onboard(S.m["repo"])
    rep = res["report"]
    write(S, "onboard.json", dict(rep, key=stage_key(S, a), time=time.strftime("%F %T")))
    for L, r in rep["layers"].items():
        print(f"LOOPFIX_ONBOARD L{L} edit_sha_ok {r['edit_ok']} base_rev==ours {r['base_eq_local']} "
              f"changed_weights {r['changed_weights']} columns {r['changed_columns']}", flush=True)
    if not rep["ok"]:
        fail(f"onboard verification failed (onboard.json): {json.dumps({k: rep[k] for k in ('header_diff',)})}")
    d = S.p("pick")
    os.makedirs(d, exist_ok=True)
    sha = LC.save_overlay(os.path.join(d, "overlay.npz"), res["overlay"])
    write(S, "pick.json", dict(name="astra_p50c", kind="replace", verified=True, overlay="pick/overlay.npz", sha=sha,
                               label="Astra's RELEASED weight edit (HF RikiyaT/Qwen3.5-0.8B-weight-space-programming): "
                                     "down_proj L15 / L19 replaced bit-exactly, every position",
                               source=dict(edit=rep["edit"], base=rep["base"], card_sha=LA.CARD_SHA),
                               stage_key=stage_key(S, a), time=time.strftime("%F %T")))
    LX.load_pick(S.p("pick.json"))
    print(f"LOOPFIX_ONBOARDED {LX.NAME} astra_p50c sha {sha[:16]} -> {S.p('pick.json')}", flush=True)


def step_verify(S, a):
    """rev 3 verification probe on GSM8K VAL (never test), the card's thinking-on settings (think35, cap 32,768):
    edited and base, thinking-on and thinking-off, paired (same keyed streams). Edited first (cheap), base thinking-on
    last (it loops to the cap). Report-only gate verdict (sm_core health + gap) for the edited model."""
    import think_core as C
    ids = S.ids("val")[:n_of(a, "n_verify")]
    S.set_overlay(LX.load_pick())
    e_on = pass_on(S, a, "val", ids, "astra")
    e_off = pass_off(S, a, "val", ids, "astra")
    S.set_overlay(None)
    b_off = pass_off(S, a, "val", ids, "base")
    b_on = pass_on(S, a, "val", ids, "base")

    def ok(R):
        return [float(R[q]["correct"]) for q in ids]
    out = dict(key=stage_key(S, a), ids=ids, settings=dict(on=S.smp["on"], off=S.smp["off"], cap_on=cap_on(a),
                                                          cap_off=SC.CAP_OFF),
               edited=dict(on=LC.rates(e_on, ids), off=LC.rates(e_off, ids)),
               base=dict(on=LC.rates(b_on, ids), off=LC.rates(b_off, ids)),
               on_edit_minus_base=C.bootstrap_diff(ok(e_on), ok(b_on), n_boot=a.n_boot, seed=0),
               off_edit_minus_base=C.bootstrap_diff(ok(e_off), ok(b_off), n_boot=a.n_boot, seed=0),
               gate_report_only=LC.gate(e_on, e_off, ids, a.margin, n_boot=a.n_boot), card=None)
    try:
        import lf_astra as LA
        out["card"] = LA.CARD
    except Exception:                                   # noqa: BLE001
        pass
    write(S, "verify.json", out)
    for who in ("base", "edited"):
        for md in ("on", "off"):
            r = out[who][md]
            print(f"LOOPFIX_VERIFY {who} {md} acc {r['acc']:.3f} cap {r['cap']:.3f} closed {r['closed']:.3f} "
                  f"unclosed {r['unclosed']:.3f} tok {r['tokens']:.0f} n {r['n']}", flush=True)
    g = out["gate_report_only"]
    print(f"LOOPFIX_VERIFY gate (report-only) passed {g['passed']} reasons {g['reasons']}", flush=True)


def step_sand_report(S0, a):
    """rev 3, CPU, its own section: SAND on the edited model vs thinking-on alone and thinking-off (test), and how SAND
    handles the residual truncation: thinking-on's cap-hit rate among FIRED questions (off and nudge disagree, so
    SAND takes thinking-on's answer) vs among all questions; SAND's cap-hit rate. Reads the sand_models stores only."""
    LX.install()
    sa = SMD.build_parser().parse_args(["--model", a.sand_model, "--step", "report", "--out-root", a.sand_out_root])
    S = SMD.make_state(sa)
    S.cpu_only = True
    v = SMD.load_val(S)
    capd, vecs = SMD.load_capture(S)
    ids = S.ids("test")
    G = SMD.test_groups(S, v)
    P = SMD.cfg_pass(S, "test", "pick", G, vecs)
    base = SMD.test_baselines(S, P)
    import think_core as C
    st0 = json.load(open(S.p("step0.json"))) if os.path.exists(S.p("step0.json")) else {}
    off_ok = [float(base[q]["off"]["correct"]) for q in ids]
    on_ok = [float(base[q]["on"]["correct"]) for q in ids]
    rows = {}
    for g in G:
        if g["name"] in ("off",):
            continue
        res = {q: SC.sand_res(base[q]["off"], P[q][g["name"]], base[q]["on"]) for q in ids}
        fired = [q for q in ids if res[q]["fired"]]
        s_ok = [float(res[q]["correct"]) for q in ids]
        rows[g["name"]] = dict(
            sand_acc=float(np.mean(s_ok)), fire_rate=len(fired) / len(ids), n_fired=len(fired),
            on_cap_among_fired=float(np.mean([bool(base[q]["on"].get("cap_hit")) for q in fired])) if fired else None,
            on_cap_among_not_fired=float(np.mean([bool(base[q]["on"].get("cap_hit")) for q in ids if q not in fired]))
            if len(fired) < len(ids) else None,
            sand_cap_rate=float(np.mean([bool(res[q].get("cap_hit")) for q in ids])),
            sand_minus_on=C.bootstrap_diff(s_ok, on_ok, n_boot=a.n_boot, seed=0),
            sand_minus_off=C.bootstrap_diff(s_ok, off_ok, n_boot=a.n_boot, seed=0),
            tokens_mean=float(np.mean([res[q]["tokens"] for q in ids])))
    out = dict(model=S.name, n_test=len(ids), picks=v["picks"],
               thinking_on=dict(acc=float(np.mean(on_ok)), cap_rate=float(np.mean([bool(base[q]["on"].get("cap_hit"))
                                                                                    for q in ids])),
                                tokens_mean=float(np.mean([base[q]["on"]["n_gen"] for q in ids]))),
               thinking_off=dict(acc=float(np.mean(off_ok)), tokens_mean=float(np.mean([base[q]["off"]["n_gen"]
                                                                                        for q in ids]))),
               on_minus_off=C.bootstrap_diff(on_ok, off_ok, n_boot=a.n_boot, seed=0), sand=rows,
               step0_gate_report_only=st0.get("gate_report_only"), step0_reason=st0.get("reason"))
    p = os.path.join(S.out, "loopfix_sand_report.json")
    SC.write_json(p, out)
    L = [f"# SAND on the onboarded loop fix ({S.name}), GSM8K test {len(ids)}", "",
         f"thinking-on alone: acc {out['thinking_on']['acc']:.3f}, cap-hit {out['thinking_on']['cap_rate']:.3f}; "
         f"thinking-off: acc {out['thinking_off']['acc']:.3f}; step0 gate (report-only): "
         f"{'FAILED: ' + str(out['step0_gate_report_only']['reason']) if out['step0_gate_report_only'] else 'passed'}", "",
         "| SAND config | acc | - thinking-on [95% CI] | - thinking-off [95% CI] | fire | on cap-hit among fired | "
         "among not fired | SAND cap-hit | tokens |", "|---|---|---|---|---|---|---|---|---|"]
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"            # noqa: E731
    for n, r in rows.items():
        L.append(f"| {n} | {r['sand_acc']:.3f} | {r['sand_minus_on']['diff']:+.3f} [{r['sand_minus_on']['lo']:+.3f}, "
                 f"{r['sand_minus_on']['hi']:+.3f}] | {r['sand_minus_off']['diff']:+.3f} [{r['sand_minus_off']['lo']:+.3f}, "
                 f"{r['sand_minus_off']['hi']:+.3f}] | {r['fire_rate']:.3f} | {f3(r['on_cap_among_fired'])} | "
                 f"{f3(r['on_cap_among_not_fired'])} | {r['sand_cap_rate']:.3f} | {r['tokens_mean']:.0f} |")
    open(os.path.join(S.out, "loopfix_sand_report.md"), "w").write("\n".join(L) + "\n")
    print(f"LOOPFIX_SAND_REPORT {p}", flush=True)


# ------------------------------------------------------------------------------------------------ rev 4: lean SAND
def f2_ok(S, a) -> bool:
    """rev 4c: the f2 gate is the MAIN out-root's gpu_check.json (smoke exercises the kernels lean will use; S1),
    written under the CURRENT decode key (S2), with its f2 leg passed."""
    p = os.path.join(a.out_root, S.name, SC.TASK, "gpu_check.json")
    if not os.path.exists(p):
        print(f"LOOPFIX_F2_GATE no {p}", flush=True)
        return False
    d = json.load(open(p))
    if (d.get("key") or {}).get("dcode") != S.dcode:
        print(f"LOOPFIX_F2_GATE {p} was written under decode key {(d.get('key') or {}).get('dcode')} != {S.dcode}",
              flush=True)
        return False
    c = d.get("checks", {}).get("f2_parity")
    return bool(c and c.get("ok"))


def enter_f2(S, a, stack) -> str:
    if a.f2 == "off":
        return "none"
    if not f2_ok(S, a):
        print("LOOPFIX_F2_FALLBACK the f2 leg of this stage's gpu_check has not passed: baseline kernels", flush=True)
        return "none"
    import ds_q35_plan as QP
    stack.enter_context(QP.uniform_plan())
    return "f2"


PAGED35_STEPS = ("lean", "memfit", "nudge_fit_on", "nudge_val_on")   # rev 4m: + the nudge thinking-on passes              # rev 4g; rev 4h review #3: the nudge steps stay padded (no paged35 parity covers
#                                        steered / pinned / loop-gated rows); nudge_test follows the off step's engine              # rev 4g: steps that may take --engine paged35 (never `off`)
PAGED35_MODEL = "qwen3.5-0.8b"         # q35paged's MODELS (the variant shares the 0.8B base weights / engine)


def paged35_gate(ds_out: str = "outputs/decode_speed", mod=None) -> Optional[str]:
    """None = paged35 may be used; else the reason (loud fallback). The q35paged pass files: OUT/kernel35.json (0
    failed) and OUT/engine35.json (ok), both under the CURRENT paged35 fingerprint (ds_paged_q35.global_why), and, if
    a parity file for THIS stage exists (parity_paged35_loopfix_08b_qwen3.5-0.8b.json), it must be ok and live."""
    try:
        DPQ = mod
        if DPQ is None:
            # rev 4i (q35paged rev 3 audit M2): the HARDENED engine. install() patches rev 2's class and adds
            # ds_paged_q35_r3.py to paged35's fingerprint, so pass files written for rev 2 are stale here
            import ds_paged_q35_r3 as R3
            R3.install()
            DPQ = R3.PQ
    except Exception as e:                              # noqa: BLE001  (q35paged rev 3 not landed in live)
        return f"ds_paged_q35_r3 not importable / install failed ({type(e).__name__}: q35paged rev 3 not applied?)"
    why = DPQ.global_why(ds_out)
    if why:
        return why
    p = os.path.join(ds_out, f"parity_paged35_{LC.STAGE}_{PAGED35_MODEL}.json")
    if os.path.exists(p):
        d = json.load(open(p))
        if d.get("fingerprint") != DPQ.fingerprint() or d.get("ok") is not True or d.get("switch_live") is not True:
            return f"{p}: stale fingerprint, failed, or the switch not proven live"
    return None


def step_prompt_max(S, a, step: str) -> int:
    """The longest FRESH prompt a step's engine admits (rev 4i): lean prefills thinking-off and thinking-on prompts of its
    test ids (S.prompt)."""
    if step in ("lean", "memfit"):
        ids, _ = lean_ids(S, a)
    elif step == "nudge_fit_on":
        ids = S.ids("fit")
    elif step == "nudge_val_on":
        ids = S.ids("val")
    else:
        fail(f"no prompt plan for step {step}")
    return max(len(S.prompt(q, th)) for q in ids for th in (False, True))


def paged35_sizing(S, a, step: str, r3=None) -> list:
    """rev 4i: ds_paged_q35_r3.sizing_problems for the decoder profile this step runs (S.dec = the variant's DECODER
    [--decoder-profile] + overrides) against the step's longest prompt, for the wide shape (max_rows / admit_rows) AND
    the narrow thinking-on shape (on_rows) run_pass uses. [] = the default pool holds every admission wave. The retry
    profile's prompt limit is lower (1,024 vs main's 1,184 tokens, q35paged rev 3)."""
    if r3 is None:
        import ds_paged_q35_r3 as r3
    mp = step_prompt_max(S, a, step)
    d = S.dec
    nr = min(int(S.m.get("on_rows", d["max_rows"])), int(d["max_rows"]))
    out = []
    for shape, rows, adm in (("wide", int(d["max_rows"]), int(d["admit_rows"])),
                             ("narrow", nr, min(nr, int(d["admit_rows"])))):
        out += [f"{shape}: {w}" for w in r3.sizing_problems(int(d["kv_budget"]), rows, adm, mp)]
    return out


def enter_engine(S, a, step: str, stack) -> str:
    """rev 4g: -> the engine variant for `step` ("paged35" or the f2 / none decision), entering its context."""
    if a.engine == "paged35":
        if step not in PAGED35_STEPS:
            fail(f"--engine paged35 is not allowed for step {step} (only {PAGED35_STEPS})")
        why = paged35_gate()
        if why is None:
            probs = paged35_sizing(S, a, step)
            if probs:
                why = "sizing (DS_PAGED_POOL_FULL possible): " + "; ".join(probs)
        if why is None:
            import ds_paged_q35_r3 as R3
            if not R3.installed():                      # rev 4i: never the unhardened rev 2 engine
                fail("paged35: ds_paged_q35_r3 is not installed after the gate")
            stack.enter_context(R3.PQ.paged35_engine())   # sm_mlx / sm_q35 engine_class wrappers (f2 is inert there)
            print(f"LOOPFIX_ENGINE paged35 for {step} (q35paged gate passed)", flush=True)
            return "paged35"
        print(f"LOOPFIX_ENGINE_FALLBACK paged35 REFUSED for {step}: {why} -> padded engine", flush=True)
        unfit(S, why)
    return enter_f2(S, a, stack)


def engine_guard(S, name: str, split: str, variant: str) -> None:
    """rev 4g: refuse to mix engines within one pass: stores of the same pass name written under ANOTHER engine
    variant (header lf.ds; absent = "none") that hold rows block this one (LOOPFIX_ENGINE_MIX), whatever the rest of the
    key. --allow-rekey does not override this."""
    import glob
    for f in glob.glob(S.p("gens", f"{split}_{name}_*.jsonl")):
        try:
            with open(f) as fh:
                head = json.loads(fh.readline()).get("header", {})
                rows = sum(1 for l in fh if l.strip())
        except Exception:                               # noqa: BLE001
            continue
        other = ((head.get("lf") or {}).get("ds")) or "none"
        if rows and other != variant:
            fail(f"LOOPFIX_ENGINE_MIX pass {split}/{name}: {rows} rows exist under engine {other!r} "
                 f"({os.path.basename(f)}); this run is {variant!r}: one pass, one engine")


def lean_ids(S, a):
    t = S.ids("test")
    if a.smoke:
        t = t[:SMOKE["n_test"]]
    return t, t[:n_of(a, "n_base_on")]


def step_lean(S, a):
    """rev 4 (decision): SAND on Qwen3.5-0.8B where the NUDGE IS THE RELEASED EDIT, GSM8K test (300).
    rev 4j (bug fix): lean decodes NO thinking-off. Its drafts are the `off` step's stored rows under the card's
    non-thinking setting (OFF_CARD): draft 1 = A (offA_base, b0), draft 2 = E (off_astra, nudge); read by off's own
    store keys (lf_nudge.off_rows), and the step FAILS if they are missing. lean decodes only:
      (3) edited thinking-on, cap 32,768, card sampling, all 300 (stream on) = the fallback, and thinking-on alone
      (4) base thinking-on on the first n_base_on test ids (stream on; documents the loops)
    Both thinking-on passes run with S.smp exactly as before (pass_spec hashes both modes; off is NOT swapped here),
    so their store keys are unchanged and lf_nudge's fallback reads find them. One model load; overlay toggled."""
    import contextlib
    import lf_nudge as LN
    ids, sub = lean_ids(S, a)
    pick = LX.load_pick()
    rows, off_var = LN.off_rows(S, a, ids)               # CPU read of off's stores; LOOPFIX_FAIL if missing
    print(f"LOOPFIX_LEAN drafts from the off step: A / E x {len(ids)} (engine {off_var}, {OFF_CARD})", flush=True)
    # planned mean tokens per row: edited-on ~11.7k (Barry's GSM8K-test mean for this edit), base-on ~29.4k
    PROJ["plan"] = [("lf_astra_on", len(ids), 11700), ("lf_base_on", len(sub), 29400)]
    with contextlib.ExitStack() as st:
        DS["variant"] = enter_engine(S, a, "lean", st)
        S.set_overlay(pick)
        pass_on(S, a, "test", ids, "astra")
        S.set_overlay(None)
        pass_on(S, a, "test", sub, "base")
        if DS["variant"] == "f2":
            import ds_q35_plan as QP
            print(f"LOOPFIX_F2 live plan calls {QP.STATS['calls']} raised {QP.STATS['raised']}", flush=True)
    print(f"LOOPFIX_LEAN stored test {len(ids)} (base-on subset {len(sub)}) ds {DS['variant']}", flush=True)


def lean_rows(S, a):
    """The stored rows (CPU; never decodes): A / E from the off step (OFF_CARD), edited-on / base-on from lean, each
    read under the engine variant that wrote it. -> (thinking-on variant, ids, sub, A, E, edited-on, base-on)."""
    import lf_nudge as LN
    ids, sub = lean_ids(S, a)
    pick = LX.load_pick()
    rows, off_var = LN.off_rows(S, a, ids)
    S.set_overlay(pick)
    on_var, e_on = LN.read_variants(S, lambda: pass_on(S, a, "test", ids, "astra"), "test edited-on")
    S.set_overlay(None)
    _, b_on = LN.read_variants(S, lambda: pass_on(S, a, "test", sub, "base"), "test base-on")
    return on_var, ids, sub, rows["A"], rows["E"], e_on, b_on


def lean_summary(ids, sub, b_off, e_off, e_on, b_on, n: int = 10000):
    """Pure derivation of the lean section from stored records (tested on CPU)."""
    import think_core as C
    res = {q: SC.sand_res(b_off[q], e_off[q], e_on[q]) for q in ids}
    fired = [q for q in ids if res[q]["fired"]]
    quiet = [q for q in ids if not res[q]["fired"]]
    ok = lambda R, Q: [float(R[q]["correct"]) for q in Q]          # noqa: E731
    cap = lambda R, Q: float(np.mean([bool(R[q].get("cap_hit")) for q in Q])) if Q else None   # noqa: E731
    sand_ok = [float(res[q]["correct"]) for q in ids]
    rows = dict(base_off=LC.rates(b_off, ids), edited_off=LC.rates(e_off, ids), edited_on=LC.rates(e_on, ids),
                base_on_subset=LC.rates(b_on, sub),
                sand=dict(acc=float(np.mean(sand_ok)), fire_rate=len(fired) / len(ids), n_fired=len(fired),
                          tokens=float(np.mean([res[q]["tokens"] for q in ids])),
                          steps=float(np.mean([res[q]["steps"] for q in ids])),
                          cap=float(np.mean([bool(res[q]["fired"]) and bool(e_on[q].get("cap_hit")) for q in ids]))))
    # rev 4b: SAND + loop guard (derived, no decoding): a fired question whose edited-on fallback hit the cap or never
    # closed its think block takes base-off's answer instead (the cascade still paid for the fallback's tokens).
    bad = lambda q: bool(e_on[q].get("cap_hit")) or e_on[q].get("think_closed") is False      # noqa: E731
    guard = {q: (dict(res[q], correct=bool(b_off[q]["correct"]), cap_hit=False, guarded=True)
                 if res[q]["fired"] and bad(q) else dict(res[q], guarded=False)) for q in ids}
    g_ok = [float(guard[q]["correct"]) for q in ids]
    rows["sand_guard"] = dict(acc=float(np.mean(g_ok)), n_guarded=int(sum(guard[q]["guarded"] for q in ids)),
                              tokens=rows["sand"]["tokens"], cap=float(np.mean([guard[q]["cap_hit"] for q in ids])))
    ci = dict(sand_guard_vs_sand=C.bootstrap_diff(g_ok, sand_ok, n_boot=n, seed=0),
              sand_guard_vs_edited_on=C.bootstrap_diff(g_ok, ok(e_on, ids), n_boot=n, seed=0),
              sand_guard_vs_base_off=C.bootstrap_diff(g_ok, ok(b_off, ids), n_boot=n, seed=0),
              sand_vs_edited_on=C.bootstrap_diff(sand_ok, ok(e_on, ids), n_boot=n, seed=0),
              sand_vs_base_off=C.bootstrap_diff(sand_ok, ok(b_off, ids), n_boot=n, seed=0),
              sand_vs_edited_off=C.bootstrap_diff(sand_ok, ok(e_off, ids), n_boot=n, seed=0),
              edited_on_vs_base_off=C.bootstrap_diff(ok(e_on, ids), ok(b_off, ids), n_boot=n, seed=0),
              edited_off_vs_base_off=C.bootstrap_diff(ok(e_off, ids), ok(b_off, ids), n_boot=n, seed=0),
              subset_edited_on_vs_base_on=C.bootstrap_diff(ok(e_on, sub), ok(b_on, sub), n_boot=n, seed=0),
              subset_sand_vs_base_on=C.bootstrap_diff([float(res[q]["correct"]) for q in sub], ok(b_on, sub),
                                                      n_boot=n, seed=0))
    trunc = dict(edited_on_cap_overall=cap(e_on, ids), edited_on_cap_fired=cap(e_on, fired),
                 edited_on_cap_not_fired=cap(e_on, quiet), sand_cap=rows["sand"]["cap"],
                 avoided=dict(rows=int(sum(bool(e_on[q].get("cap_hit")) for q in quiet)),
                              share_of_edited_on_caps=(sum(bool(e_on[q].get("cap_hit")) for q in quiet) /
                                                       max(1, sum(bool(e_on[q].get("cap_hit")) for q in ids)))),
                 base_on_subset_cap=cap(b_on, sub),
                 note="SAND hits the cap only where it fired and edited-on capped; capped edited-on rows on NOT-fired "
                      "questions are the truncation SAND avoids (it answers with base-off there)")
    return res, fired, rows, ci, trunc


def step_lean_report(S, a):
    """SAND (Algorithm 1, bc_core.d_reference via sm_core.sand_res): fire = the two drafts' prediction strings differ
    or either has none; not fired -> base-off's answer; fired -> edited-on's. Cascaded accounting: tokens = base-off +
    edited-off (+ edited-on if fired). Paired item bootstrap CIs (10k, seed 0)."""
    var, ids, sub, b_off, e_off, e_on, b_on = lean_rows(S, a)
    res, fired, rows, ci, trunc = lean_summary(ids, sub, b_off, e_off, e_on, b_on, a.n_boot)
    _pk = LX.load_pick()
    settings = dict(off=dict(OFF_CARD), on=S.smp["on"], cap_off=SC.CAP_OFF, cap_on=cap_on(a), seed=S.seed,
                    streams=dict(base_off="b0", edited_off="nudge", edited_on="on", base_on="on"), ds=var,
                    drafts="the off step's A (offA_base) and E (off_astra) at OFF_CARD (rev 4j)")
    out = dict(key=stage_key(S, a), n=len(ids), n_base_on=len(sub), rows=rows, ci=ci, truncation=trunc,
               settings=settings, pick=dict(name=_pk.get("name"), sha=_pk["sha"], kind=_pk["kind"]))
    write(S, "lean.json", out)
    f = lambda d: f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"     # noqa: E731
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"                     # noqa: E731
    L = [f"# SAND on Qwen3.5-0.8B with the released edit as the nudge (GSM8K test {len(ids)})", "",
         f"Settings: thinking-off {OFF_CARD} cap {SC.CAP_OFF}; thinking-on {S.smp['on']} cap {cap_on(a)}; "
         f"engine {var}. Draft 1 = base thinking-off, draft 2 = edited thinking-off, fallback = edited thinking-on.", "",
         "| row | n | acc | cap-hit | closed | mean tokens |", "|---|---|---|---|---|---|"]
    for k in ("base_off", "edited_off", "edited_on", "base_on_subset"):
        r = rows[k]
        L.append(f"| {k} | {r['n']} | {r['acc']:.3f} | {r['cap']:.3f} | {r['closed']:.3f} | {r['tokens']:.0f} |")
    sd = rows["sand"]
    sg = rows["sand_guard"]
    L += [f"| SAND | {len(ids)} | {sd['acc']:.3f} | {sd['cap']:.3f} | | {sd['tokens']:.0f} (cascaded) |",
          f"| SAND + loop guard | {len(ids)} | {sg['acc']:.3f} | {sg['cap']:.3f} | | {sg['tokens']:.0f} (cascaded) |", "",
          f"Loop guard: {sg['n_guarded']} fired questions whose edited-on row capped or never closed fall back to "
          f"base-off; SAND+guard - SAND {f(ci['sand_guard_vs_sand'])}, - edited-on {f(ci['sand_guard_vs_edited_on'])}, "
          f"- base-off {f(ci['sand_guard_vs_base_off'])}.", "",
          f"Fire rate {sd['fire_rate']:.3f} ({sd['n_fired']} questions).", "",
          f"SAND - edited-on {f(ci['sand_vs_edited_on'])}; SAND - base-off {f(ci['sand_vs_base_off'])}; "
          f"SAND - edited-off {f(ci['sand_vs_edited_off'])}; on the {len(sub)}-question subset: SAND - base-on "
          f"{f(ci['subset_sand_vs_base_on'])}, edited-on - base-on {f(ci['subset_edited_on_vs_base_on'])}.", "",
          f"Truncation: edited-on cap-hit {f3(trunc['edited_on_cap_overall'])} overall, {f3(trunc['edited_on_cap_fired'])} "
          f"among fired, {f3(trunc['edited_on_cap_not_fired'])} among not fired; SAND cap-hit {f3(trunc['sand_cap'])}; "
          f"SAND avoids {trunc['avoided']['rows']} capped edited-on rows "
          f"({trunc['avoided']['share_of_edited_on_caps']:.0%} of them). Base thinking-on cap-hit on the subset "
          f"{f3(trunc['base_on_subset_cap'])}."]
    open(S.p("lean.md"), "w").write("\n".join(L) + "\n")
    print(f"LOOPFIX_LEAN_REPORT sand {sd['acc']:.3f} sand_guard {sg['acc']:.3f} fire {sd['fire_rate']:.3f} edited_on {rows['edited_on']['acc']:.3f} "
          f"cap {f3(trunc['edited_on_cap_overall'])} base_off {rows['base_off']['acc']:.3f} -> {S.p('lean.md')}",
          flush=True)


# ------------------------------------------------------------------------------------------------ rev 4f: thinking-off
# The Qwen3.5-0.8B card's evaluation setting for non-thinking mode (ext/hf_astra/qwen35_08b_card.md:577, pinned
# revision 2fc0636): "Under the non-thinking mode, the sampling parameters were set to top_p=0.8, top_k=20,
# presence_penalty=1.5, and temperature=0.7." (Its "Best Practices" list gives these values for "Non-thinking mode for
# VL tasks"; for TEXT tasks it recommends temperature=1.0, top_p=1.00, top_k=20, presence_penalty=2.0 (card :705-706).)
# The user's decision cites Cochran (arXiv 2612.05890) for 0.7 / 0.8 / 20 / 1.5; THIS section only.
OFF_CARD = dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5)
OFF_ROWS = (("A", "offA_base", None, "b0"), ("B", "offB_base", None, "nudge"), ("E", "off_astra", "pick", "nudge"))


def agree(r1: dict, r2: dict) -> bool:
    """Algorithm 1's agreement (bc_core.d_reference strings=True): both have an answer and the raw prediction strings
    are equal; anything else fires."""
    return r1.get("pred") is not None and r1.get("pred") == r2.get("pred")


def off_summary(ids, R: Dict[str, Dict[str, dict]], n: int = 10000) -> dict:
    """Per row: acc, cap-hit, loop, no-answer, tokens; agreement A-B (plain second draft) and A-E (edit as nudge) and
    the implied SAND fire rates (= 1 - agreement); paired accuracy CIs."""
    import think_core as C
    rows = {}
    for k, recs in R.items():
        r = LC.rates(recs, ids)
        r.update(loop=float(np.mean([bool(recs[q].get("loop")) for q in ids])),
                 no_answer=float(np.mean([recs[q].get("pred") is None for q in ids])))
        rows[k] = r
    ag = {}
    for x, y in (("A", "B"), ("A", "E"), ("B", "E")):
        a_ = float(np.mean([agree(R[x][q], R[y][q]) for q in ids]))
        ag[f"{x}_vs_{y}"] = dict(agree=a_, fire=1.0 - a_)
    ok = lambda k: [float(R[k][q]["correct"]) for q in ids]          # noqa: E731
    ci = {"E_minus_A": C.bootstrap_diff(ok("E"), ok("A"), n_boot=n, seed=0),
          "B_minus_A": C.bootstrap_diff(ok("B"), ok("A"), n_boot=n, seed=0)}
    return dict(rows=rows, agreement=ag, ci=ci,
                sand_fire=dict(plain_second_draft=ag["A_vs_B"]["fire"], edit_as_nudge=ag["A_vs_E"]["fire"]))


def step_off(S, a):
    """rev 4f (decision): GSM8K test (300), thinking OFF at the card's non-thinking evaluation setting
    (OFF_CARD, cap 8,192): A = base, stream b0 (SAND draft 1); B = base, stream "nudge" (the plain second draft:
    an independent sample; sand_models keys its plain v = 0 row on the nudge stream); E = edited, stream "nudge"
    (the edit as the nudge; it shares B's random stream, so E - B isolates the edit). One model load; overlay toggled;
    f2 if this stage's main gpu_check f2 leg passed; yields between 16-question chunks. Writes off.json / off.md."""
    import contextlib
    ids = S.ids("test")[:SMOKE["n_test"]] if a.smoke else S.ids("test")
    S.smp["off"] = dict(OFF_CARD)                       # enters pass_spec (store keys), rows and the engine's presence
    pick = LX.load_pick()
    R = {}
    with contextlib.ExitStack() as st:
        DS["variant"] = enter_f2(S, a, st) if not S.cpu_only else "none"
        PROJ["plan"] = [(f"lf_{t}_off", len(ids), 1000) for _, t, _, _ in OFF_ROWS]
        for k, tag, ov, stream in OFF_ROWS:
            S.set_overlay(pick if ov == "pick" else None)
            R[k] = pass_off(S, a, "test", ids, tag, stream=stream)
        S.set_overlay(None)
    out = dict(off_summary(ids, R, a.n_boot), key=stage_key(S, a), n=len(ids), ds=DS["variant"],
               settings=dict(off=S.smp["off"], cap_off=SC.CAP_OFF, seed=S.seed,
                             streams={k: st_ for k, _, _, st_ in OFF_ROWS},
                             source="Qwen3.5-0.8B card :577 (non-thinking eval setting); Cochran arXiv 2612.05890 "
                                    "(cited by the user, not re-read here)"),
               pick=dict(name=pick.get("name"), sha=pick["sha"]))
    write(S, "off.json", out)
    L = [f"# Qwen3.5-0.8B thinking-off on GSM8K test ({len(ids)}), card non-thinking setting {OFF_CARD}, cap "
         f"{SC.CAP_OFF}, engine {DS['variant']}", "", "| row | acc | cap-hit | loop | no answer | mean tokens |",
         "|---|---|---|---|---|---|"]
    names = dict(A="A base (draft 1, b0)", B="B base (plain second draft, nudge stream)",
                 E="E edited (edit as nudge, nudge stream)")
    for k in ("A", "B", "E"):
        r = out["rows"][k]
        L.append(f"| {names[k]} | {r['acc']:.3f} | {r['cap']:.3f} | {r['loop']:.3f} | {r['no_answer']:.3f} | "
                 f"{r['tokens']:.0f} |")
    ag = out["agreement"]
    L += ["", f"Agreement A-B {ag['A_vs_B']['agree']:.3f}, A-E {ag['A_vs_E']['agree']:.3f}, B-E "
          f"{ag['B_vs_E']['agree']:.3f}. Implied SAND fire rates: plain second draft {out['sand_fire']['plain_second_draft']:.3f}, "
          f"edit as nudge {out['sand_fire']['edit_as_nudge']:.3f}.",
          f"E - A {out['ci']['E_minus_A']['diff']:+.3f} [{out['ci']['E_minus_A']['lo']:+.3f}, {out['ci']['E_minus_A']['hi']:+.3f}]; "
          f"B - A {out['ci']['B_minus_A']['diff']:+.3f} [{out['ci']['B_minus_A']['lo']:+.3f}, {out['ci']['B_minus_A']['hi']:+.3f}]."]
    open(S.p("off.md"), "w").write("\n".join(L) + "\n")
    print(f"LOOPFIX_OFF A {out['rows']['A']['acc']:.3f} B {out['rows']['B']['acc']:.3f} E {out['rows']['E']['acc']:.3f} "
          f"fire plain {out['sand_fire']['plain_second_draft']:.3f} edit {out['sand_fire']['edit_as_nudge']:.3f} "
          f"-> {S.p('off.md')}", flush=True)


def padded_glen(L: int, st_tok: int, margin: int = 256) -> int:
    """bc_mlx's admission length for a padded Qwen3.5 row of L prompt tokens once it is live: cap_round(capacity +
    margin), capacity = the batch's KV slots after the prefill (L + 255: one 256-slot growth step at the final column,
    sm_q35._pred_cap) + the GDN state tokens (q35_mlx.Q35Engine._capacity)."""
    return -(-(L + 255 + st_tok + margin) // 256) * 256


def memfit_shapes(fail_tr: int, nmax: int, cap: int, D2, paged: bool):
    """ds_check_q35paged.mem_shapes (sized by the PAGED capacity). rev 4l.2: for the PADDED engine the max_rows leg is
    re-sized by the padded admission length (padded_glen) so all nmax rows fit the budget (fail - 1) at once -- the
    4l.1 leg (20 x 13,866) needs 20 x 16,128 = 322,560 > 319,999 token-rows, so bc_mlx admitted 19 and the leg
    failed its peak_rows == 20 condition (criterion sized for paged, not a memory problem).
    rev 4n.3: the at_cap leg's row count is clamped the same way, on both engines: mem_shapes takes fail //
    (cap + 32 + state) rows (11 at fail 379,000), but bc_mlx admits a row only while rows x glen <= budget (fail - 1),
    glen = the admission length (paged: mem_shapes' own 32-token-block + state + 256 rule, rounded to 256 = 34,816 at
    32,640 tokens -- an upper bound on the engine's exact first-wave / later-wave glen, so the clamp can be one row
    stricter, never looser; padded: padded_glen); 11 x 34,816 = 382,976 > 378,999, so the engine held 10 rows and the paged
    memfit_plan failed 'peak_rows 10 != 11' with memory fine. The pool / KV under test is unchanged (sized by the
    budget); only the leg's expectation now matches what admission allows. readmit_wave (no admission) keeps its n."""
    out = []
    st = D2.STATE_TOK

    def glen(L):
        if paged:
            return -(-(-(-(int(L) + 128) // 32) * 32 + st + 256) // 256) * 256
        return padded_glen(int(L), st)
    for tag, n, Ls in D2.mem_shapes(fail_tr, nmax, cap, st):
        if not paged and tag == "max_rows":
            per = int(Ls[0])
            while per > 512 and n * padded_glen(per, st) > fail_tr - 1:
                per -= 32
            Ls = [per]
        if tag == "at_cap":
            while n > 1 and n * glen(max(int(x) for x in Ls)) > fail_tr - 1:
                n -= 1
        out.append((tag, n, Ls))
    return out


def mlx_peak_gib(mx) -> Optional[float]:
    """rev 4n.1 (audit S2): the MLX peak (mx.get_peak_memory since the last reset) in GiB; None if unreadable."""
    f = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
    try:
        return float(f()) / 2 ** 30 if f else None
    except Exception:                                   # noqa: BLE001
        return None


def mlx_now_gib(mx) -> Optional[float]:
    """MLX ACTIVE memory now (GiB; the quantity mx.get_peak_memory tracks); None if unreadable."""
    try:
        import sm_memguard as MG
        a, c = MG.mlx_mem_gib(mx)
        return float(a)
    except Exception:                                   # noqa: BLE001
        return None


def gap_poll(SM, mx, dt: float = 0.25):
    """rev 4n.2: sm_mlx.FootprintPoll (polled footprint max, unchanged) + per sample (footprint - MLX ACTIVE, active):
    everything mx.get_peak_memory does not count (the MLX cache + non-MLX), MLX read just before and after the
    footprint (the larger active taken: a lower bound on the gap)."""
    class GapPoll(SM.FootprintPoll):
        def __init__(self, dt_):
            super().__init__(dt_)
            self.gaps = []

        def _poll(self):
            while not self._stop.is_set():
                a0 = mlx_now_gib(mx)
                v = SM.footprint_gib()
                a1 = mlx_now_gib(mx)
                if v is not None:
                    self.peak_gib = v if self.peak_gib is None else max(self.peak_gib, v)
                    self.n += 1
                    if a0 is not None and a1 is not None:
                        self.gaps.append((v - max(a0, a1), max(a0, a1)))
                self._stop.wait(self.dt)
    return GapPoll(dt)


def spike_gate(mpk: Optional[float], gaps) -> tuple:
    """rev 4n.2: the transient gate of a memfit_plan leg. mx.get_peak_memory is the exact MLX high-water of ACTIVE
    bytes; the true footprint at that instant adds the MLX cache and non-MLX memory: footprint - active, which grows
    with active memory (1.11-1.26 GiB in the top active decile of 3,021 decode samples). nonmlx = max(PLAN nonmlx_gib
    1.3, the p90 of the leg's own gaps among its samples in the top active quintile); spike = mlx_peak + nonmlx; pass
    iff spike <= spike_line 9.2 - margin 0.3. A missing reader fails. gaps = [(gap, active)] (a bare float = a gap).
    -> (failed, nonmlx, spike, high-memory gap or None)."""
    pts = [(x, 0.0) if not isinstance(x, tuple) else x for x in (gaps or []) if x is not None]
    hi = None
    if len(pts) >= 5:
        acts = sorted(p[1] for p in pts)
        cut = acts[int(0.8 * (len(acts) - 1))]
        top = sorted(g for g, a_ in pts if a_ >= cut)
        hi = top[min(len(top) - 1, int(0.9 * len(top)))] if top else None
    med = hi
    non = max(LP.PLAN["nonmlx_gib"], hi) if hi is not None else LP.PLAN["nonmlx_gib"]
    cap = LP.PLAN["spike_line_gib"] - LP.PLAN["spike_margin_gib"]
    if mpk is None:
        return ["no_mlx_peak"], non, None, med
    sp = float(mpk) + float(non)
    return ([f"spike: mlx_peak {mpk:.2f} + nonmlx {non:.2f} = {sp:.2f} > {cap:.1f}"] if sp > cap else []), non, sp, med


def tau_of(mpk: Optional[float], fill_tr: Optional[int]) -> Optional[float]:
    """rev 4n.2: the measured padded transient factor (mlx_peak - mlx_base - KV) / KV at the leg's token-row fill."""
    if mpk is None or not fill_tr:
        return None
    kv = int(fill_tr) * MEAS["kv_padded_b"] / G
    return round((float(mpk) - LP.PLAN["mlx_base_gib"] - kv) / kv, 3)


def step_memfit(S, a):
    """rev 4k GPU check at THIS process's decoder profile and engine: paged35 (fit35) runs every q35paged mem leg;
    the padded engine (fit_f2) runs at_cap / max_rows / mixed (readmit_wave is paged-only).
    Original (paged) description: q35paged's mem legs (ds_check_q35paged.mem_shapes: at_cap, max_rows, mixed, readmit_wave) at
    THIS stage's decoder profile (fit35) on the edited model under the paged35 gate, as ds_check_q35paged.step_mem runs
    them at q35prof (rule 3 off for the synthetic cap-length rows, as r3's mem step). Pass: no error, every leg held its
    shape, polled footprint <= --memfit-pass GiB (8.0). -> memfit_<profile>.json; fails loudly otherwise.
    rev 4n / 4n.1, step memfit_plan (the --pass-plan auto gate, per engine kind): the SAME mem legs at the thinking-on
    ON_BUDGET plan of this engine (the raised budget: worst admission waves incl. paged re-admits), and, padded, the
    cap-bound grid legs (plan_group_admit / plan_max_rows); every memfit_plan leg also gates on the MLX peak (audit
    S2). Writes memfit_plan_<profile>.json and the kind's section of memfit_plan.json."""
    import contextlib
    import gc
    import bc_mlx as M
    import sm_mlx as SM
    import ds_paged as DP
    import ds_check_q35paged as D2
    import ds_speedups as DSS
    S.set_overlay(LX.load_pick())
    b = S.load()
    mx = b.mx
    q0 = S.ids("test")[0]
    base = list(S.prompt(q0, True))
    cap = int(SC.CAP_ON)
    res = dict(memory=[], pass_gib=a.memfit_pass)
    ok_all = True
    plan_step = a.step == "memfit_plan"
    with contextlib.ExitStack() as st:
        want = FIT_ENGINE.get(a.decoder_profile, "padded")
        var = enter_engine(S, a, "memfit", st)
        d = S.dec                                      # enter_engine may have fallen back (fit35 -> fit_f2)
        fail_tr, nmax, adm = int(d["kv_fail_token_rows"]), int(d["max_rows"]), int(d["admit_rows"])
        res.update(profile=S.a.decoder_profile, decoder=d, engine=var)
        if want == "paged35" and var != "paged35":
            fail("memfit at fit35 needs the paged35 engine (the gate refused it; run memfit at fit_f2 instead)")
        paged = var == "paged35"
        kind = "paged" if paged else "padded"
        if paged:
            import ds_paged_q35_r3 as R3
            import ds_paged_q35 as PQ
            st.enter_context(R3.prompt_rule_off("loopfix memfit: synthetic cap-length rows"))
        on_p = None
        if plan_step:                                   # rev 4n.1: the legs run at the thinking-on on_budget plan
            on_p = on_plan(S, a, kind)
            res["on_plan"] = on_p
            print(LP.line(on_p, f"memfit_plan/on_{kind}", on_shape(S)), flush=True)
            if on_p["mode"] != "on_budget" or LP.check(on_p, on_shape(S)):
                fail(f"memfit_plan: the {kind} thinking-on plan is not a valid on_budget plan ({on_p['why']}; "
                     f"{LP.check(on_p, on_shape(S))})")
            fail_tr, nmax, adm = int(on_p["kv_fail_token_rows"]), int(on_p["max_rows"]), int(on_p["admit_rows"])

        def mem_leg(tag, n, Ls):
            rows = []
            for i in range(n):
                L = int(Ls[i % len(Ls)])
                src = base[i % len(base):] + base[:i % len(base)]
                toks = (src * (L // len(src) + 1))[:L]
                rows.append([M.RowSpec(key=f"mem{i}|on", group=f"mem{i}", branch=0, tokens=list(toks), n_prompt=L,
                                       stream="on", temp=0.0, top_p=1.0, top_k=20, cap=128, push=(0.0, None),
                                       thinking=True, meta=dict(qid=S.ids("test")[i % len(S.ids("test"))], cfg="mem",
                                                                resid=None))])
            L = max(int(x) for x in Ls)
            S._presence_off = True
            e = S.engine(max_rows=n, admit_rows=min(n, adm), kv_budget=fail_tr - 1, fail_token_rows=fail_tr)
            S._presence_off = False
            M.reset_peak(mx)
            err = None
            with gap_poll(SM, mx, 0.25) as fp, LP.layer_eval(plan_step):   # rev 4n.2: hardening under memfit_plan
                try:
                    if tag == "readmit_wave":
                        with PQ.q35_allowed(), DP.paged_attention_installed(S.b.layers):
                            Ld, H, D = e._dims()
                            e.pool = DP.PagedPool(mx, Ld, H, D, -(-e.paged_pool_tokens // e.paged_bs), e.paged_bs)
                            try:
                                e._prefill([g[0] for g in rows])
                            finally:
                                e.pool.drop()
                                e.pool = None
                    else:
                        e.run(rows)
                except RuntimeError as ex:
                    err = str(ex)[:300]
            mpk = mlx_peak_gib(mx)
            # rev 4l.2: every condition named (the 4l.1 padded run failed max_rows with no reason recorded)
            failed = []
            if err is not None:
                failed.append("error")
            if fp.peak_gib is None:
                failed.append("no_footprint")
            elif fp.peak_gib > a.memfit_pass:
                failed.append(f"peak {fp.peak_gib:.2f} > {a.memfit_pass}")
            sfail, non, sp, med = spike_gate(mpk, fp.gaps)
            if plan_step:                               # rev 4n.1 (S2) / 4n.2: the transient spike between the polls
                failed += sfail
            if tag in ("at_cap", "max_rows") and e.stats.get("peak_rows") != n:
                failed.append(f"peak_rows {e.stats.get('peak_rows')} != {n}")
            ok = not failed
            pred = fit_peak_gib(kind, dict(max_rows=n, admit_rows=adm, kv_fail_token_rows=fail_tr))
            rw = tag == "readmit_wave"                 # rev 4n.3: a prefill-only leg (no decode step, no admission)
            rec = dict(shape=tag, rows=n, tokens=L, peak_footprint_gib=fp.peak_gib,
                       mlx_peak_gib=None if mpk is None else round(mpk, 3),
                       predicted_gib=round(pred, 2), pool_tokens=getattr(e, "paged_pool_tokens", None),
                       error=err, ok=ok, failed=failed, peak_rows=None if rw else e.stats.get("peak_rows"),
                       prefilled_rows=(n if err is None else None) if rw else None,
                       parks=e.stats.get("parks"), restarts=e.stats.get("restarts"), fail_tr=fail_tr,
                       nonmlx_gib=round(non, 3), gap_high_gib=None if med is None else round(med, 3),
                       gap_samples=len(fp.gaps),
                       spike_gib=None if sp is None else round(sp, 3),
                       pred_spike_gib=round(LP.spike_gib(kind, n, fail_tr, MEAS, plan_spike_tau(a)), 3),
                       max_token_rows=None if rw else e.stats.get("max_token_rows"),
                       tau=None if (paged or rw) else tau_of(mpk, e.stats.get("max_token_rows")))
            if on_p is not None:
                rec["expected_gib"] = on_p["expected_gib"]
            print(f"LOOPFIX_MEMFIT {S.a.decoder_profile} {var} {'on_' if plan_step else ''}{tag} rows {n} x {L} fail "
                  f"{fail_tr} peak_gib {fp.peak_gib} mlx_peak_gib {mpk} spike {sp} (pred {rec['pred_spike_gib']}) tau "
                  f"{rec['tau']} predicted {pred:.2f}"
                  + (f" expected {on_p['expected_gib']}" if on_p is not None else "") + f" ok={ok}"
                  + (f" failed {failed}" if failed else ""), flush=True)
            del e
            gc.collect()
            mx.clear_cache()
            return rec

        plan_res = []
        for tag, n, Ls in memfit_shapes(fail_tr, nmax, cap, D2, paged):
            if tag == "readmit_wave" and not paged:
                continue
            r = mem_leg(tag, n, Ls)
            res["memory"].append(r)
            ok_all &= r["ok"]
            if plan_step:
                plan_res.append(dict(r, shape="on_" + tag, plan=dict(max_rows=n, kv_fail_token_rows=fail_tr)))
        # rev 4n: the cap-bound plans' group admission, at the cap -- step memfit_plan only (plain memfit stays the
        # 4l.2-audited check and never rewrites the gate file)
        if not paged and plan_step:
            for tag, p, sh in plan_legs(S, a):
                r = run_plan_leg(S, a, tag, p, sh, base, M, SM, mx)
                plan_res.append(r)
                res["memory"].append(r)
                ok_all &= r["ok"]
                gc.collect()
                mx.clear_cache()
    S.set_overlay(None)
    res["ok"] = bool(ok_all)
    if plan_step:
        pok = bool(ok_all and plan_res)
        gp = S.p(LP.GATE_FILE)
        g = {}
        if os.path.exists(gp):
            try:
                g = json.load(open(gp))
            except Exception:                           # noqa: BLE001
                g = {}
        key = stage_key(S, a)
        kinds = dict(g.get("kinds") or {}) if (g.get("key") or {}).get("dcode") == key["dcode"] else {}
        kinds[kind] = dict(ok=pok, legs=plan_res, engine=var, profile=S.a.decoder_profile, time=time.strftime("%F %T"),
                           envelope=dict(points=[[r["plan"]["max_rows"], r["plan"]["kv_fail_token_rows"]]
                                                 for r in plan_res],
                                         line_gib=plan_line(a), on_line_gib=plan_on_line(a),
                                         on_margin_gib=LP.PLAN["on_margin_gib"], spike_tau=plan_spike_tau(a))
                           if pok else None)
        write(S, LP.GATE_FILE, dict(key=key, kinds=kinds))
        print(f"LOOPFIX_MEMFIT_PLAN {kind} ok {pok} -> {gp}", flush=True)
    name = f"memfit_{S.a.decoder_profile}.json" if a.step == "memfit" else f"memfit_plan_{S.a.decoder_profile}.json"
    write(S, name, res)
    if not ok_all:
        fail(f"{a.step} at {S.a.decoder_profile} failed ({name})")


def plan_on_line(a) -> float:
    """rev 4n.1: the memory line the thinking-on on_budget plans target (--plan-on-line-gib, else lf_plan's 8.0)."""
    return float(a.plan_on_line_gib if a.plan_on_line_gib is not None else LP.PLAN["on_line_gib"])


def measured_peak(S, a, prof: dict, kind: str) -> Optional[float]:
    """rev 4n.1: the MEASURED peak footprint (max over the legs) of this stage's memfit_<profile>.json for the fit
    profile with these budget / fail numbers on this engine kind (main out-root; its decoder must equal the profile and
    every leg must have passed), + PLAN anchor_pad_gib (live base-on at 322k peaked 6.97 > the legs' 6.954); None if
    there is none (the plan then uses MEAS alone). No decode-key check: the engines it measured are not changed by
    this patch (re-run memfit if they ever are)."""
    for name, P in FIT_PROFILES.items():
        if FIT_KIND[name] != kind or (int(P["kv_budget"]), int(P["kv_fail_token_rows"])) != \
                (int(prof["kv_budget"]), int(prof["kv_fail_token_rows"])):
            continue
        f = os.path.join(a.out_root, S.name, SC.TASK, f"memfit_{name}.json")
        try:
            with open(f) as fh:
                d = json.load(fh)
            legs = [x.get("peak_footprint_gib") for x in d.get("memory", [])]
        except Exception:                               # noqa: BLE001  (missing, unreadable, malformed)
            return None
        if d.get("ok") is not True or d.get("decoder") != P or not legs or any(x is None for x in legs):
            return None
        return float(max(legs)) + float(LP.PLAN["anchor_pad_gib"])
    return None


def paged_sizing(S, a):
    """rev 4n.1: ds_paged_q35_r3's DS_PAGED_POOL_FULL check for a RAISED paged budget (wide and narrow shapes), as
    paged35_sizing does for a profile; [] for padded plans or when r3 is not importable (the profile's own check ran
    at enter_engine)."""
    def fn(p, sh):
        if p["kind"] != "paged":
            return []
        try:
            import ds_paged_q35_r3 as r3
        except Exception:                               # noqa: BLE001
            return []
        R, A = int(p["max_rows"]), int(p["admit_rows"])
        return list(r3.sizing_problems(int(p["kv_budget"]), R, A, int(sh.P)))
    return fn


def meas_for(S, a):
    return lambda prof, kind: measured_peak(S, a, prof, kind)


def on_shape(S) -> "LP.Shape":
    """rev 4n.1: the thinking-on passes' shape (longest thinking-on prompt of every split, cap_on, single rows)."""
    Pm = max(len(S.prompt(q, True)) for sp in ("fit", "val", "test") for q in S.ids(sp))
    return LP.Shape(P=Pm, L=Pm + int(SC.CAP_ON), cap=int(SC.CAP_ON), width=1, pushed=False)


def on_plan(S, a, kind: str) -> dict:
    """rev 4n.1: the on_budget plan of this process's profile (narrow, as run_pass builds thinking-on engines) on
    engine `kind` (mode on: what memfit_plan tests)."""
    prof = LP.profile_of(S.dec, True, S.m.get("on_rows"))
    p = LP.plan(prof, kind, on_shape(S), MEAS, mode="on", line=plan_line(a), st=state_tok(S),
                meas=measured_peak(S, a, prof, kind), on_line=plan_on_line(a), tau=plan_spike_tau(a))
    if p["mode"] == "on_budget":
        why = paged_sizing(S, a)(p, on_shape(S))
        if why:
            p = dict(p, mode="profile", why="paged sizing: " + "; ".join(why))
    return p


def plan_spike_tau(a) -> float:
    """rev 4n.2: the padded transient factor memfit_plan plans its legs with (--plan-spike-tau, else lf_plan's)."""
    v = getattr(a, "plan_spike_tau", None)
    return float(v if v is not None else LP.PLAN["spike_tau"])


def plan_line(a) -> float:
    """rev 4n: the line memfit_plan plans its legs at (--plan-line-gib, else lf_plan's default)."""
    return float(a.plan_line_gib if a.plan_line_gib is not None else LP.PLAN["line_gib"])


def plan_legs(S, a) -> list:
    """rev 4n: memfit's plan legs, at the PLANS the decode passes get (lf_plan.plan, mode on): plan_group_admit = the
    val grid (13-row groups, pushed) at the thinking-off cap 8,192 -- the fullest KV of any cap-bound plan; plan_max_rows
    = the same groups at the smoke cap 2,048, the widest batch (PLAN max_rows). Prompt bound P = the longest
    thinking-off prompt of every split (prompt table)."""
    Pm = max(len(S.prompt(q, False)) for sp in ("fit", "val", "test") for q in S.ids(sp))
    w = len(SC.grid(S.name)) + 1
    out = []
    for tag, cap in (("plan_group_admit", int(SC.CAP_OFF)), ("plan_max_rows", int(SMOKE["cap_on"]))):
        sh = LP.Shape(P=Pm, L=Pm + cap, cap=cap, width=w, pushed=True)
        out.append((tag, LP.plan(LP.profile_of(S.dec), "padded", sh, MEAS, mode="on", line=plan_line(a),
                                 st=state_tok(S), tau=plan_spike_tau(a)), sh))
    return out


def plan_leg_groups(M, p, sh, base, qids, L: Optional[int] = None):
    """The leg's rows, in admission order: w BLOCKERS (cap 2) + R - w long single rows (cap 128) fill the batch at the
    plan's max_rows in the first wave (every row L tokens long: the cap-bound worst case, R x row_tr = the budget);
    the w-row GROUP (one shared prompt, cap 128) is refused (rows) until the blockers finish, then joins the
    NON-empty, near-full batch: R rows x ~row_tr token-rows decode together."""
    R, w = int(p["max_rows"]), int(sh.width)
    L = int(L or sh.L)

    def toks(i):
        src = base[i % len(base):] + base[:i % len(base)]
        return (src * (L // len(src) + 1))[:L]

    def spec(key, grp, t, cap, i, cfg):
        return M.RowSpec(key=key, group=grp, branch=0, tokens=list(t), n_prompt=len(t), stream="nudge", temp=0.0,
                         top_p=1.0, top_k=20, cap=cap, push=None, thinking=False,
                         meta=dict(qid=qids[i % len(qids)], cfg=cfg, resid=None))
    G_ = [[spec(f"blk{i}|m", f"blk{i}", toks(i), 2, i, "memplan")] for i in range(w)]
    G_ += [[spec(f"one{i}|m", f"one{i}", toks(w + i), 128, w + i, "memplan")] for i in range(R - w)]
    gt = toks(R)
    G_.append([spec(f"grp|m{j}", "memgrp", gt, 128, R, f"memplan{j}") for j in range(w)])
    return G_


def run_plan_leg(S, a, tag, p, sh, base, M, SM, mx) -> dict:
    """One plan leg on the real model: the engine at the plan's numbers (as lf_plan.planned builds it) + the monitor.
    Pass: no error, polled footprint <= --memfit-pass, peak_rows == max_rows, the group joined a NON-empty batch
    (lf_nonempty_admits >= 1), no park / restart (the cap-bound plan must need none)."""
    R, w = int(p["max_rows"]), int(sh.width)
    rec = dict(shape=tag, rows=R, tokens=int(sh.L), plan=p, width=w, ok=False, failed=[])
    probs = LP.check(p, sh)                             # rev 4n.2 (review): never gate-pass a plan the passes refuse
    if p["mode"] != "cap_bound" or R < w + 1 or plan_line(a) > a.memfit_pass or probs:
        rec["failed"] = [f"plan not checkable: mode {p['mode']} rows {R} width {w} line {plan_line(a)} {probs} "
                         f"{p.get('why', '')}"]
        print(f"LOOPFIX_MEMFIT plan {tag} {rec['failed'][0]} ok=False", flush=True)
        return rec
    groups = plan_leg_groups(M, p, sh, base, S.ids("test"))
    S._presence_off = True
    e = S.engine(max_rows=R, admit_rows=int(p["admit_rows"]), kv_budget=int(p["kv_budget"]),
                 fail_token_rows=int(p["kv_fail_token_rows"]))
    S._presence_off = False
    LP.attach(e, p, f"memfit/{tag}")
    M.reset_peak(mx)
    err = None
    with gap_poll(SM, mx, 0.25) as fp, LP.layer_eval(True):     # rev 4n.2: as the planned passes run
        try:
            e.run(groups)
        except RuntimeError as ex:
            err = str(ex)[:300]
    st = e.stats
    mpk = mlx_peak_gib(mx)
    failed = []
    if err is not None:
        failed.append("error")
    if fp.peak_gib is None:
        failed.append("no_footprint")
    elif fp.peak_gib > a.memfit_pass:
        failed.append(f"peak {fp.peak_gib:.2f} > {a.memfit_pass}")
    sfail, non, sp, med = spike_gate(mpk, fp.gaps)    # rev 4n.1 (S2) / 4n.2: the transient between the polls
    failed += sfail
    if st.get("peak_rows") != R:
        failed.append(f"peak_rows {st.get('peak_rows')} != {R}")
    if st.get("lf_nonempty_admits", 0) < 1:
        failed.append("the group never joined a non-empty batch")
    if st.get("parks", 0) or st.get("restarts", 0):
        failed.append(f"parks {st.get('parks')} restarts {st.get('restarts')} (a cap-bound plan needs none)")
    pred = LP.peak_gib("padded", R, int(p["kv_fail_token_rows"]), int(sh.L), 2, MEAS)   # the leg prefills L tokens
    rec.update(ok=not failed, failed=failed, error=err, peak_footprint_gib=fp.peak_gib, predicted_gib=round(pred, 2),
               mlx_peak_gib=None if mpk is None else round(mpk, 3),
               peak_rows=st.get("peak_rows"), nonempty_admits=st.get("lf_nonempty_admits"), parks=st.get("parks"),
               restarts=st.get("restarts"), max_token_rows=st.get("max_token_rows"), nonmlx_gib=round(non, 3),
               gap_high_gib=None if med is None else round(med, 3), gap_samples=len(fp.gaps),
               spike_gib=None if sp is None else round(sp, 3),
               pred_spike_gib=p.get("spike_gib"), tau=tau_of(mpk, st.get("max_token_rows")))
    print(f"LOOPFIX_MEMFIT {S.a.decoder_profile} plan {tag} rows {R} x {sh.L} (group {w}) budget {p['kv_budget']} "
          f"peak_gib {fp.peak_gib} mlx_peak_gib {mpk} spike {sp} (pred {p.get('spike_gib')}) tau {rec['tau']} "
          f"predicted {pred:.2f} nonempty_admits {st.get('lf_nonempty_admits')} ok={not failed}"
          + (f" failed {failed}" if failed else ""), flush=True)
    del e
    return rec


def plan_rows(S, a, step: str) -> list:
    """rev 4n CPU preflight rows (label, lf_plan.Shape, profile, kind) for the decode passes of `step`, from the prompt
    table: thinking-off passes cap 8,192 (smoke: pass_off 2,048; the grid rows keep 8,192, sand_models' row cap),
    thinking-on cap_on; widths 1, the val grid len(sm_core.grid) + plain, the test N grid the val pick(s) (2 before
    nudge_select). The runtime check (lf_plan.planned) repeats it on each pass's actual rows before decoding."""
    import lf_nudge as LN
    cap_off = min(SC.CAP_OFF, SMOKE["cap_on"]) if a.smoke else SC.CAP_OFF
    con = cap_on(a)
    main_p = LP.profile_of(S.dec)

    def sh(ids, th, cap, w=1, pushed=False):
        Pm = max(len(S.prompt(q, th)) for q in ids)
        return LP.Shape(P=Pm, L=Pm + int(cap), cap=int(cap), width=int(w), pushed=bool(pushed), groups=len(ids))

    def on_p(paged_prof=None):
        if paged_prof:
            return LP.profile_of(FIT_PROFILES[paged_prof], True, FIT_ON_ROWS[paged_prof])
        return LP.profile_of(S.dec, True, S.m.get("on_rows"))
    n4 = SMOKE["n_test"]
    on_kind = "paged" if getattr(a, "on_engine", "padded") == "paged35" else "padded"
    on_prof = on_p(a.on_decoder if on_kind == "paged" else None)
    if step == "off":
        ids = S.ids("test")[:n4] if a.smoke else S.ids("test")
        return [("test/lf_off{A,B}_base,off_astra_off", sh(ids, False, cap_off), main_p, "padded")]
    if step in ("lean", "smoke"):
        ids, sub = lean_ids(S, a)
        kind = "paged" if a.engine == "paged35" else "padded"
        return [("test/lf_astra_on", sh(ids, True, con), on_p(), kind),
                ("test/lf_base_on", sh(sub, True, con), on_p(), kind)]
    if step == "nudge_fit":
        ids = S.ids("fit")[:n4 * 2] if a.smoke else S.ids("fit")
        return [("fit/lf_nfit_base_off", sh(ids, False, cap_off), main_p, "padded"),
                ("fit/lf_nfit_astra_on", sh(ids, True, con), on_prof, on_kind)]
    if step == "nudge_val":
        ids = S.ids("val")[:n4] if a.smoke else S.ids("val")
        w = len(SC.grid(S.name)) + 1
        return [("val/lf_nval_base_off", sh(ids, False, cap_off), main_p, "padded"),
                ("val/lf_nval_grid", sh(ids, False, SC.CAP_OFF, w, True), main_p, "padded"),
                ("val/lf_nval_astra_on", sh(ids, True, con), on_prof, on_kind)]
    if step == "nudge_test":
        ids = S.ids("test")[:n4] if a.smoke else S.ids("test")
        w = 2
        vp = LN.nd(S, "val.json")
        if os.path.exists(vp):
            w = max(1, len(LN.n_cfgs(json.load(open(vp)))))
        return [("test/lf_ntest_grid", sh(ids, False, SC.CAP_OFF, w, True), main_p, "padded"),
                ("test/lf_astra_on (fallback; lean stored rows reused)", sh(ids, True, con), on_p(), "padded")]
    fail(f"--step plan: no pass table for step {step}")


def step_plan(S, a):
    """rev 4n CPU: LF_PLAN lines for every decode pass of --plan-steps and the admission preflight (LOOPFIX_FAIL if a
    group of any pass could never join a non-empty batch or the occupancy floor is below 0.6)."""
    probs, warns = [], []
    for st_ in a.plan_steps.split():
        pr, w = LP.preflight(plan_rows(S, a, st_), S, a, MEAS, SC.TASK, state_tok(S), meas_fn=meas_for(S, a),
                             sizing_fn=paged_sizing(S, a))
        probs += pr
        warns += w
    if probs:
        fail("LF_PREFLIGHT " + "; ".join(probs))
    print(f"LOOPFIX_PLAN_OK steps [{a.plan_steps}] warnings {len(warns)}", flush=True)


def step_pick_ok(S, a):
    """CPU: LOOPFIX_PICK_OK iff pick.json exists, passed its gate and was registered under the CURRENT stage key."""
    p = S.p("pick.json")
    if not os.path.exists(p):
        print("LOOPFIX_PICK_NONE", flush=True)
        return
    d = json.load(open(p))
    cur = json.loads(SC.canon(stage_key(S, a)))
    ok = (d.get("verified") is True and d.get("stage_key", {}).get("dcode") == cur["dcode"]) or \
        (bool(d.get("gate", {}).get("passed")) and d.get("stage_key") == cur)
    print("LOOPFIX_PICK_OK" if ok else "LOOPFIX_PICK_STALE (another stage key or not passed)", flush=True)


def step_report(S, a):
    pr, lp, sel, bf = read(S, "probe.json"), read(S, "lp.json"), read(S, "select.json"), read(S, "base_fit.json")
    g = json.load(open(S.p("gate.json"))) if os.path.exists(S.p("gate.json")) else None
    kinds = {c: lp["candidates"][c]["kind"] for c in lp["candidates"]}
    L = [f"# loopfix_08b report ({LX.NAME})", "",
         f"Base thinking-on probe (think35, fit[:{bf['on']['n']}], cap {bf['cap']}): acc {bf['on']['acc']:.3f}, cap-hit "
         f"{bf['on']['cap']:.3f}, unclosed {bf['on']['unclosed']:.3f}, mean tokens {bf['on']['tokens']:.0f}. Base "
         f"thinking-off (val[:{pr['off']['n']}]): acc {pr['off']['acc']:.3f}", "",
         "| candidate | kind | acc | cap-hit | closed | tokens | acc - best [95% CI] | eligible |",
         "|---|---|---|---|---|---|---|---|"]
    for r in sel["rows"]:
        kd = "steering vector (bias)" if kinds.get(r["name"]) == "bias" else "rank-1 weight edit"
        L.append(f"| {r['name']} | {kd} | {r['acc']:.3f} | {r['cap']:.3f} | {r['closed']:.3f} | {r['tokens']:.0f} | "
                 f"{r['vs_best']['diff']:+.3f} [{r['vs_best']['lo']:+.3f}, {r['vs_best']['hi']:+.3f}] | {r['eligible']} |")
    pk = sel["pick"]
    L += ["", f"Pick: **{pk}** ({'a CONSTANT STEERING VECTOR, not a weight edit' if kinds.get(pk) == 'bias' else 'a rank-1 weight edit'})", ""]
    if g and g.get("early_fail"):
        L.append(f"Gate: **FAILED EARLY** ({g['reasons'][0]})")
    elif g:
        L.append(f"Gate (val items unseen by the selection, n {g['n']}): passed **{g['passed']}**; on acc {g['on']['acc']:.3f} cap {g['on']['cap']:.3f} "
                 f"closed {g['on']['closed']:.3f}; off acc {g['off']['acc']:.3f}; gap {g['gap']['gap']:+.3f} "
                 f"[{g['gap']['lo']:+.3f}, {g['gap']['hi']:+.3f}]; base off {g['base_off']['acc']:.3f}; reasons {g['reasons']}")
    for var, d in lp["variants"].items():
        for Ls, x in d.items():
            L.append(f"- LP {var} L{Ls}: delta {x['delta']:.3f}, nnz {x['nnz']}, mean push {x['mean_push']:+.3f}, "
                     f"changed bf16 weights {x['changed_weights_bf16']}, held-out {x['diag']}")
    open(S.p("report.md"), "w").write("\n".join(L) + "\n")
    write(S, "report.json", dict(base_fit=bf, probe=pr, lp=lp, select=sel, gate=g))
    print(f"LOOPFIX_REPORT {S.p('report.md')}", flush=True)


sys.modules.setdefault("loopfix", sys.modules[__name__])   # rev 4h: one module copy when run as __main__
import lf_nudge as LN          # noqa: E402  (rev 4h: our own thinking-off nudge N, sand_models recipe by import)

FUNCS = dict(memfit=step_memfit, memfit_plan=step_memfit, plan=step_plan, nudge_fit=LN.step_nudge_fit, nudge_val=LN.step_nudge_val, nudge_select=LN.step_nudge_select,
             nudge_test=LN.step_nudge_test, nudge_report=LN.step_nudge_report, key=step_key, pick_ok=step_pick_ok, onboard=step_onboard, off=step_off, lean=step_lean, lean_report=step_lean_report, verify=step_verify, sand_report=step_sand_report, gpu_check=step_gpu_check, probe=step_probe, traces=step_traces, capture=step_capture,
             lp=step_lp, select=step_select, gate=step_gate, register=step_register, report=step_report)


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.plan_line_gib is not None and a.plan_line_gib > a.memfit_pass:   # rev 4n: never above memfit's pass line
        fail(f"--plan-line-gib {a.plan_line_gib} > --memfit-pass {a.memfit_pass}")
    if a.plan_on_line_gib is not None and a.plan_on_line_gib > a.memfit_pass:
        fail(f"--plan-on-line-gib {a.plan_on_line_gib} > --memfit-pass {a.memfit_pass}")
    if a.step == "smoke":
        a.smoke = True
        if os.path.abspath(a.smoke_out_root) == os.path.abspath(a.out_root):
            fail("smoke out-root must differ from the main out-root")
        S = make_state(a)
        for st in ("lean", "lean_report"):              # rev 4: the default route (LP / verify: LF_STEPS only)
            S.cpu_only = False
            FUNCS[st](S, a)
        print("LOOPFIX_SMOKE_DONE", flush=True)
        return 0
    S = make_state(a)
    S.cpu_only = a.step in CPU_STEPS
    FUNCS[a.step](S, a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
