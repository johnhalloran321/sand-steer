"""sand_math500 core (stage sand_math500): model-free pieces of the MATH-500 TRANSFER test of SAND (steerable
activation nudge decoding; code name "d2s" in scripts/branch_compare) on Qwen3-1.7B (bf16, MLX). No MLX, no model.

PURE TRANSFER (user decision 2026-12-06): no fitting and no selection on MATH. The nudge is the FROZEN GSM8K
checkpoint exactly as used for the GSM8K SAND rows (branch_compare d_full, header `vec` 1578e4c397f304ec): qset_nudge's
v_hard at decoder layer 11 (`qset_vectors.npz["hard_L11"]`), alpha 1 (raw), added ONCE at the output of layer 11 on the
answer-start column (the last prompt token). Not re-normalised on MATH.

Per test question: ONE shared-prefill pass decodes thinking-off #1 (stream b0), the plain second thinking-off sample
(v = 0, stream nudge, DART-style draft) and the nudged thinking-off row (stream nudge, so plain and nudge differ only by
the nudge); ONE separate thinking-on pass (stream on) covers all questions. Derived on CPU: SAND (d2s with the nudge
draft), DART-style d2s (plain draft), thinking-off alone, thinking-on alone; a value-equivalence variant (d2e-style:
the two drafts agree iff the MATH checker says their boxed answers are equivalent) is reported next to the primary
string rule (raw boxed strings equal, as on GSM8K).

Grading (primary): Hendrycks MATH `is_equiv` (vendored, MIT; hendrycks_math_equivalence.py) on the last \\boxed{}
content; a cap hit is wrong. Secondary (sensitivity, same rows): scripts/think/tasks.py's math500 scorer (the record's
own `correct`, the project's audited scorer).
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("SMATH_REPO", ROOT)       # tests run from the patch tree: the live repo holds the rest
for _r in (ROOT, LIVE):
    for _p in ("scripts/branch_compare", "scripts/think", "src"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bc_core as B                       # noqa: E402
import think_core as C                    # noqa: E402
import tasks as T                         # noqa: E402
import hendrycks_math_equivalence as HM   # noqa: E402

STAGE = "sand_math500"
VERSION = 1
TASK = "math500"                           # tasks.py scorer (secondary grade) and prompt suffix convention
MODEL = "qwen3-1.7b"

# ---- data (README "Data"; pinned revisions, verified from the HF API 2026-12-06)
MATH500_REPO, MATH500_REV = "HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
MATHTR_REPO, MATHTR_REV = "EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3"
MATH_CONFIGS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                "prealgebra", "precalculus")      # = scripts/think/build_data.py MATH_CONFIGS (sorted config order)
DATA_SHA1 = dict(math500="1aa0694a523af50f8214ad55a280cb3d9be7ab92",       # data/think/math500/test.jsonl
                 math_train="29576623da20af887756bb69c79ac545175a51b0")    # data/think/math/train.jsonl
DATA_ROWS = dict(math500=500, math_train=7500)
N_SUBJECTS = 7
MATH500_FIELDS = ("problem", "solution", "answer", "subject", "level", "unique_id")
SPLIT_SEED = 0                             # the GSM8K pair's split seed (outputs/think_steer/qwen3-1.7b/gsm8k)
N_TEST_DEFAULT = 300                       # GSM8K step-0 CI design (tasks.n_for_ci); 500 = full benchmark (opt-in)
N_PROBE = 50
IDS_FILE = os.path.join(HERE, "ids_seed0.json")

# ---- the frozen GSM8K checkpoint (README "Nudge"; sha = bc_core / sand_models vec_sha arithmetic)
GSM8K_DIR = "outputs/branch_compare/qwen3-1.7b/gsm8k"
QSET_DIR = "outputs/qset_nudge/qwen3-1.7b/gsm8k"
PAIR_DIR = "outputs/think_steer/qwen3-1.7b/gsm8k"
NUDGE = dict(key="hard_L11", layer=11, alpha=1.0, vec_sha="1578e4c397f304ec", gsm8k_row="d|d2s|on8192",
             npz_sha256="01097bbfe26e0934a1178653714f1f2c418dde6e2d001d6feca5504baf87ca3c")

# ---- decoding (the GSM8K pair's settings; README)
SEED = 123                                 # the pair's gen_seed (= the d_full header seed)
CAP_OFF = 8192                             # thinking-off cap = the GSM8K pair's caps_off maximum ([4096, 8192])
CAP_ON_DEFAULT = 8192                      # thinking-on cap (GSM8K's); 16384 is an OPT-IN SETTING (run key)
CAPS_ON = (8192, 16384)
LOOP = dict(min_repeats=4, n=20, window=4096)    # the GSM8K pair's loop rule (config.json "loop")
SUFFIX = T.DEFAULT_PROMPT_SUFFIX           # = the GSM8K pair's prompt_suffix (checked at load)
SAMPLING = dict(off=dict(temperature=0.7, top_p=0.8, top_k=20), on=dict(temperature=0.6, top_p=0.95, top_k=20))
STOP_IDS = [151643, 151645]
EXTRA_STOP_IDS = [151645, 151643]
IDS = {"<|im_end|>": 151645, "<|endoftext|>": 151643, "<think>": 151667, "</think>": 151668}
REPO = "mlx-community/Qwen3-1.7B-bf16"
OFF_SUFFIX = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
ON_SUFFIX = "<|im_start|>assistant\n"
N_LAYERS, HIDDEN, KV_HEADS, HEAD_DIM, VOCAB = 28, 2048, 8, 128, 151936
WEIGHTS_BYTES = 3441185437
# rev 4 (rev 3 gpu_check, 2026-12-07: the 48-row growth probe at 51,200 allocated token-rows measured a FOOTPRINT peak
# of 10.548 GiB > 10.5): re-sized with the calibrated footprint model below to <= ~9.9 GiB. SPEEDUP knobs only: never in
# a store / run key (bf16 batch-shape noise only, AGENTS.md "Numerics"); gpu_check's key holds them, so the checks
# (incl. the GSM8K seeding parity) re-run at the new shape.
DECODER = dict(main=dict(max_rows=32, admit_rows=16, kv_budget=34000, kv_fail_token_rows=44000),     # pred 9.64 GiB
               retry=dict(max_rows=24, admit_rows=12, kv_budget=24000, kv_fail_token_rows=34000))    # pred 8.50 GiB
ON_ROWS = 16                               # the separate thinking-on pass: narrow, length-sorted batches

# ---- health probe (50 MATH-train problems; never used for any selection). rev 3 (audit must-fix 1): the GSM8K stage's
# PRE-REGISTERED step-0 health thresholds, unchanged (sand_models sm_core CAP_RATE_MAX = 0.15, CLOSED_MIN = 0.85); no
# MATH data of any split sets them. GSM8K has no separate thinking-off cap number, so its one cap-rate bound (0.15) is
# also applied to thinking-off. A HOLD is the user's decision (SMATH_PROBE_ACK=1, logged and recorded; or cap 16384).
PROBE_CAP_MAX = 0.15                       # thinking-on cap-hit rate at the cap (GSM8K CAP_RATE_MAX)
PROBE_CLOSED_MIN = 0.85                    # thinking-on think-closed rate (GSM8K CLOSED_MIN)
PROBE_OFF_CAP_MAX = 0.15                   # thinking-off cap-hit rate at CAP_OFF (GSM8K's cap-rate bound, reused)

MAX_GIB = 10.5                              # the project's fail line (gpu_check gate, memguard)
TARGET_GIB = 9.9                            # rev 4: predicted footprint target (headroom under MAX_GIB)
# rev 4 footprint model, calibrated on the rev 3 gpu_check (GiB): footprint = weights + KV(allocated token-rows) +
# FP_C + FP_ROW * rows. Probe A: 5 rows, 40,960 token-rows -> 9.079; probe B: 48 rows, 51,200 -> 10.548. With weights
# 3.205 GiB and KV 114,688 B = 1.0681e-4 GiB per token-row: residuals A 1.499, B 1.874 -> FP_ROW = 0.375 / 43 =
# 0.00872, FP_C = 1.455. (Footprint - MLX peak was 0.92 GiB in B, 1.36 in A; the model absorbs both.)
FP_C, FP_ROW = 1.455, 0.00872
MLX_FLOOR_GIB = 0.7
STORED_K_SHORT, STORED_MIN_SHORT = 16, 0.75    # nudge_lp rev 7's audited stored-row criterion (sand_models refcheck)
STORED_K_LONG, STORED_MIN_LONG = 64, 0.375


class SMathFail(SystemExit):
    pass


def fail(msg: str):
    raise SMathFail(f"SMATH_FAIL {msg}")


# ------------------------------------------------------------------------------------------------- grading
def grade(pred: Optional[str], gold: str) -> bool:
    """PRIMARY: Hendrycks MATH is_equiv(pred, gold) on the boxed content (None -> wrong; is_equiv(None, None) would
    print a warning and return True, so None is handled here)."""
    if pred is None or gold is None:
        return False
    return bool(HM.is_equiv(str(pred), str(gold)))


def regrade(rec: dict, gold: str) -> dict:
    """A stored record with `correct` = the PRIMARY grade (cap hit / loop-gated -> wrong, as bc_core.make_record);
    the stored tasks.py grade is kept as `correct_tasks`."""
    ok = grade(rec.get("pred"), gold) and not bool(rec.get("cap_hit"))
    return dict(rec, correct=bool(ok), correct_tasks=bool(rec["correct"]))


def agree_string(a: dict, b: dict) -> bool:
    """d2s (PRIMARY, as GSM8K): the raw boxed strings are equal (None never agrees)."""
    return a.get("pred") is not None and a.get("pred") == b.get("pred")


def agree_equiv(a: dict, b: dict) -> bool:
    """d2e-style value equivalence: the MATH checker says the two boxed answers are equivalent."""
    return a.get("pred") is not None and b.get("pred") is not None and grade(a["pred"], b["pred"])


# ------------------------------------------------------------------------------------------------- derivation
def sand_res(off: dict, draft: dict, on: dict, rule: str = "string") -> dict:
    """SAND from three FULL records (bc_core.d_reference semantics): drafts agree -> off's answer, else thinking-on's.
    rule "string" == bc_core.d_reference(strings=True) (tested); "equiv" = value equivalence. Accounting per the
    CASCADE (sand_models): tokens = off + draft (+ on if fired); steps = max(off, draft) (+ on if fired); the parallel
    accounting (on cut at max(off, draft) on agreement) is kept as tokens_par / steps_par."""
    if rule == "string":
        r = B.d_reference(off, draft, on, strings=True)
    elif rule == "equiv":
        ag = agree_equiv(off, draft)
        t_ = max(int(off["n_gen"]), int(draft["n_gen"]))
        on_t = int(on["n_gen"]) if not ag else min(int(on["n_gen"]), t_)
        src = off if ag else on
        r = dict(correct=bool(src["correct"]), tokens=int(off["n_gen"]) + int(draft["n_gen"]) + on_t, fired=not ag,
                 loop=bool(src.get("loop")), cap_hit=bool(src.get("cap_hit")))
    else:
        fail(f"unknown agreement rule {rule}")
    t = max(int(off["n_gen"]), int(draft["n_gen"]))
    lo = int(on["n_gen"])
    r["tokens_par"] = r["tokens"]
    r["steps_par"] = t if not r["fired"] else max(t, lo)
    r["tokens"] = int(off["n_gen"]) + int(draft["n_gen"]) + (lo if r["fired"] else 0)
    r["steps"] = t + (lo if r["fired"] else 0)
    return r


def single_res(rec: dict) -> dict:
    return dict(correct=bool(rec["correct"]), tokens=int(rec["n_gen"]), steps=int(rec["n_gen"]), fired=False,
                loop=bool(rec.get("loop")), cap_hit=bool(rec.get("cap_hit")))


def on_at(rec: dict, cap: int) -> dict:
    """A thinking-on record seen at `cap` (bc_core.cap_rec; a no-op at the generated cap)."""
    return B.cap_rec(rec, cap, LOOP)


def table_row(name: str, ids: Sequence[str], res: Dict[str, dict], off_ok: Dict[str, float], n_boot: int = 10000,
              **extra) -> dict:
    r = B.option_row(name, ids, res, off_ok, n_boot=n_boot, **extra)
    r["steps"] = B.tok_stats([float(res[i].get("steps", res[i]["tokens"])) for i in ids])
    if all("tokens_par" in res[i] for i in ids):
        r["tokens_par"] = B.tok_stats([float(res[i]["tokens_par"]) for i in ids])
        r["steps_par"] = B.tok_stats([float(res[i]["steps_par"]) for i in ids])
    return r


def paired(name: str, ids: Sequence[str], a: Dict[str, float], b: Dict[str, float], n_boot: int = 10000) -> dict:
    """Paired item bootstrap of acc(a) - acc(b) (seed 0), e.g. SAND(nudge) vs SAND(plain)."""
    ci = C.bootstrap_diff(np.asarray([a[i] for i in ids], float), np.asarray([b[i] for i in ids], float),
                          n_boot=n_boot, seed=0)
    return dict(name=name, diff=float(ci["diff"]), lo=ci["lo"], hi=ci["hi"],
                gains=int(sum(a[i] > b[i] for i in ids)), losses=int(sum(a[i] < b[i] for i in ids)), n=len(ids))


# ------------------------------------------------------------------------------------------------- probe
def probe_health(off_recs: Sequence[dict], on_recs: Sequence[dict], cap_max: float = None, closed_min: float = None,
                 off_cap_max: float = None) -> dict:
    """Health of the 50-problem MATH-train probe (no selection; no test question): thinking-on cap-hit and think-closed
    rates at the cap, thinking-off cap rate and length distribution. stop_reasons non-empty -> the queue HOLDS."""
    cm = PROBE_CAP_MAX if cap_max is None else float(cap_max)
    cl = PROBE_CLOSED_MIN if closed_min is None else float(closed_min)
    oc = PROBE_OFF_CAP_MAX if off_cap_max is None else float(off_cap_max)
    on_cap = float(np.mean([bool(r.get("cap_hit")) for r in on_recs])) if on_recs else 0.0
    closed = float(np.mean([r.get("think_closed") is True for r in on_recs])) if on_recs else 0.0
    off_cap = float(np.mean([bool(r.get("cap_hit")) for r in off_recs])) if off_recs else 0.0
    n_off = np.asarray([int(r["n_gen"]) for r in off_recs] or [0], float)
    n_on = np.asarray([int(r["n_gen"]) for r in on_recs] or [0], float)
    why = []
    if on_cap > cm + 1e-12:
        why.append(f"thinking-on cap rate {on_cap:.3f} > {cm}")
    if closed < cl - 1e-12:
        why.append(f"think-closed rate {closed:.3f} < {cl}")
    if off_cap > oc + 1e-12:
        why.append(f"thinking-off cap rate {off_cap:.3f} > {oc} at cap {CAP_OFF}")
    q = lambda x: dict(mean=float(x.mean()), median=float(np.median(x)), p90=float(np.percentile(x, 90)),  # noqa: E731
                       p95=float(np.percentile(x, 95)), max=float(x.max()))
    return dict(on_cap=on_cap, on_think_closed=closed, off_cap=off_cap, off_tokens=q(n_off), on_tokens=q(n_on),
                n=len(on_recs), thresholds=dict(cap_max=cm, closed_min=cl, off_cap_max=oc), stop_reasons=why,
                ok=not why)


# ------------------------------------------------------------------------------------------------- splits
def make_ids(train_items: Sequence[dict], test_items: Sequence[dict], n_test: int, n_probe: Optional[int] = None,
             seed: int = SPLIT_SEED) -> dict:
    """The GSM8K rule (tasks.make_splits): test = sorted MATH-500 ids permuted by default_rng(seed + 1), first n_test;
    probe = the MATH-train pool minus problem-text matches of MATH-500 (tasks._qkey), sorted, default_rng(seed), first
    n_probe. Plus the disjointness checks (ids and normalised problem text)."""
    n_probe = N_PROBE if n_probe is None else int(n_probe)
    s = T.make_splits(train_items, test_items, n_probe, 0, n_test, seed)
    tq = {T._qkey(it["question"]) for it in test_items}
    trq = {it["id"]: T._qkey(it["question"]) for it in train_items}
    probe, test = list(s["fit"]), list(s["test"])
    overlap_ids = sorted(set(probe) & set(test))
    overlap_text = [q for q in probe if trq[q] in tq]
    return dict(seed=seed, test=test, probe=probe, n_test=len(test), n_probe=len(probe),
                n_dropped_test_overlap=s["n_dropped_test_overlap"], disjoint_ids=not overlap_ids,
                disjoint_text=not overlap_text, ok=not overlap_ids and not overlap_text)


def balance(rows_by_id: Dict[str, dict], ids: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for i in ids:
        k = f"{rows_by_id[i]['subject']}|{int(rows_by_id[i]['level'])}"
        out[k] = out.get(k, 0) + 1
    return out


# ------------------------------------------------------------------------------------------------- GPU-check verdicts
def first_diff(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if int(a[i]) != int(b[i]):
            return i
    return n


def stored_verdict(got: Dict[str, Sequence[int]], stored: Dict[str, Sequence[int]], keys: Sequence[str],
                   k_short: int = None, k_long: int = None, min_short: float = None, min_long: float = None) -> dict:
    """sand_models.sm_core.stored_verdict (audited): first k_short tokens identical in >= min_short of rows AND first
    k_long in >= min_long."""
    ks = STORED_K_SHORT if k_short is None else k_short
    kl = STORED_K_LONG if k_long is None else k_long
    ms = STORED_MIN_SHORT if min_short is None else min_short
    ml = STORED_MIN_LONG if min_long is None else min_long
    s = [list(got[q])[:ks] == list(stored[q])[:ks] for q in keys]
    l_ = [list(got[q])[:kl] == list(stored[q])[:kl] for q in keys]
    fd = [first_diff(got[q], stored[q]) for q in keys]
    fs, fl = float(np.mean(s)), float(np.mean(l_))
    return dict(n=len(keys), k_short=ks, k_long=kl, first_short_identical=fs, first_long_identical=fl,
                median_first_diff=float(np.median(fd)), first_diff=fd, ok=bool(fs >= ms - 1e-12 and fl >= ml - 1e-12))


def restart_verdict(got, solo, ref, log, greedy: bool, prefix_ref=None) -> dict:
    """sand_models.sm_core.restart_verdict (audited rev 6), unchanged."""
    at, pre = {}, {}
    for d in log:
        at[d["key"]] = max(at.get(d["key"], 0), int(d["at"]))
        pre.setdefault(d["key"], []).append(list(d["gen"]))
    rk = sorted(at)
    ex = [list(got[k]) == list(solo[k]) for k in rk]
    exact_fd = [first_diff(got[k], solo[k]) for k in rk]
    pr = got if prefix_ref is None else prefix_ref
    pfx = [all(list(pr[k])[:len(g)] == g for g in pre[k]) for k in rk]
    keys = sorted(got)
    par = stored_verdict({k: list(got[k])[at.get(k, 0):] for k in keys}, {k: list(ref[k])[at.get(k, 0):] for k in keys},
                         keys)
    restarted_exact = float(np.mean(ex)) if rk else None
    prefix_exact = float(np.mean(pfx)) if rk else None
    ok = bool(rk) and restarted_exact == 1.0 and (prefix_exact == 1.0 or not greedy) and par["ok"]
    return dict(restarted=len(rk), restarted_exact_vs_alone=restarted_exact, restarted_first_diff_vs_alone=exact_fd,
                restart_points=[at[k] for k in rk], prefix_exact=prefix_exact, after_restart_vs_batched=par, ok=ok)


# ------------------------------------------------------------------------------------------------- memory
def kv_token_bytes() -> int:
    return int(N_LAYERS * 2 * KV_HEADS * HEAD_DIM * 2)


def memory_estimate(dec: dict) -> dict:
    """rev 4: predicted FOOTPRINT (GiB) at the decoder's absolute fail line (the engine never allocates past it, single
    rows excepted): the calibrated model above. ok = <= TARGET_GIB. Also the legacy MLX-peak formula (GB) for reference."""
    gib = 2 ** 30
    kv = kv_token_bytes()
    w = WEIGHTS_BYTES / gib
    kvg = dec["kv_fail_token_rows"] * kv / gib
    fp = w + kvg + FP_C + FP_ROW * dec["max_rows"]
    legacy = (WEIGHTS_BYTES + dec["kv_fail_token_rows"] * kv + dec["max_rows"] * VOCAB * 4 * 6) / 1e9 + 0.7
    return dict(weights_gib=round(w, 3), fail_line_kv_gib=round(kvg, 3), fixed_gib=FP_C,
                per_row_gib=FP_ROW, total_gib=round(fp, 2), legacy_mlx_total_gb=round(legacy, 2),
                model="weights + KV(fail line) + 1.455 + 0.00872 * rows (GiB; rev 3 gpu_check calibration)",
                ok=fp <= TARGET_GIB + 1e-9)


# ------------------------------------------------------------------------------------------------- report helpers
def vec_sha(v) -> str:
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(np.asarray(v, np.float32)).tobytes()).hexdigest()[:16]


def f3(x, nd=3):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


HDR = ("| row | n | acc | diff vs off [95% CI] | gains / losses | mean tok | mean steps | fire | loop / cap | note |\n"
       "|---|---|---|---|---|---|---|---|---|---|")


def row_md(r: dict, note: str = "") -> str:
    ci = "" if r.get("lo") is None else f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    st = r.get("steps", {}).get("mean")
    fire = r.get("fire_show", f3(r.get("trigger_rate")))
    return (f"| {r['name']} | {r['n']} | {r['acc']:.3f} | {ci} | {r.get('gains', '')} / {r.get('losses', '')} | "
            f"{r['tokens']['mean']:.0f} | {'' if st is None else f'{st:.0f}'} | {fire} | "
            f"{r['loop_rate']:.3f} / {r['cap_rate']:.3f} | {note or r.get('note', '')} |")


def canon(obj) -> str:
    return B.canon(obj)


def chash(obj, n: int = 12) -> str:
    return B.chash(obj, n)


def write_json(path: str, obj) -> None:
    B.write_json(path, obj)


def ci_half_width(n: int) -> float:
    return T.half_width_for_n(n, 0.5)
