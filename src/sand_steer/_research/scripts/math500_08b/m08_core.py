"""math500_08b core (stage math500_08b): model-free pieces of the MATH-500 run of Qwen3.5-0.8B (loopfix_08b's model,
its Astra edit and its frozen GSM8K nudge) and of the GSM8K "v_hard at trace start" row. No MLX, no model.

Everything that defines a setting is IMPORTED from the stage that owns it (README "Settings, with sources"):
  * MATH-500 caps, ids, levels, grader, data pins: sand_math500_models (smm_core) and sand_math500 (smath_core);
  * thinking-off card, the edit, the frozen nudge, the SAND derivation, the plan / memory model: loopfix_08b
    (loopfix.py, lf_nudge.py, lf_plan.py), read-only.
New here: the test300 pin (all levels decoded; levels 1-4 = the headline, the other models' id set), the frozen-nudge
check, the "v_hard at trace start" config, the loop-guard derivation generalised to any draft 2, the cap-bound PAGED
plan for pushed (unparkable) thinking-on rows, and the GPU-h estimate.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("M08_REPO", ROOT)           # tests run from the patch tree: the live repo holds the rest
for _k in ("SMM_REPO", "SANDM_REPO", "SMATH_REPO"):
    os.environ.setdefault(_k, LIVE)
for _r in (ROOT, LIVE):
    for _p in ("scripts/sand_math500_models", "scripts/sand_math500", "scripts/sand_models", "scripts/loopfix_08b",
               "scripts/branch_compare", "scripts/think", "scripts/qwen35_gdn", "scripts/decode_speed", "src"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import smm_core as K          # noqa: E402  sand_math500_models core (caps, ids, levels, derive)
import smath_core as MC       # noqa: E402  sand_math500 core (grader, sand_res, LOOP, SUFFIX)

STAGE = "math500_08b"
VERSION = 1
NAME = "qwen3.5-0.8b-loopfix"                     # loopfix_08b's variant (sm_loopfix.NAME): its model key and dcode
LF_OUT = "outputs/loopfix_08b"
LF_TASK = "gsm8k"

# ---- MATH-500 (README "Settings, with sources"; every value imported, none re-typed)
CAP_OFF = K.CAP_OFF_DEFAULT                       # 8192  (smm_core.py:57 = smath_core.CAP_OFF, smath_core.py:72)
CAP_ON = K.CAP_ON_DEFAULT                         # 16384 (smm_core.py:56; smath_core.py:73-74 CAPS_ON opt-in)
LEVELS_HEAD = tuple(K.LEVELS)                     # (1, 2, 3, 4)  smm_core.py:85
N_HEAD = K.N_IDS                                  # 213           smm_core.py:86
TEST300_SHA1 = "c2d80e31e25f7eb298dbd625dd7c4c23f39a6bf0"   # sha1("\n".join(ids_seed0.json test300)): NEW pin
N_TEST = MC.N_TEST_DEFAULT                        # 300           smath_core.py:59
LEVEL_COUNTS_300 = {1: 23, 2: 56, 3: 64, 4: 70, 5: 87}      # of test300 (README); 23+56+64+70 = 213
GSM_CAP_ON = 32768                                # loopfix_08b thinking-on cap (sm_loopfix CAPS["on"]; Barry's)

# ---- the frozen GSM8K nudge (loopfix_08b nudge_select's val pick; nudge_test / nudge_report ran it on test)
NUDGE_PICK = "n|L13|s0.4"

SMOKE = dict(items=4, cap_off=2048, cap_on=2048)  # loopfix.SMOKE's cap_on 2,048 (loopfix.py:130); own out-root


class M08Fail(SystemExit):
    pass


def fail(msg: str):
    raise M08Fail(f"M08_FAIL {msg}")


def file_sha256(p: str) -> str:
    return K.file_sha256(p)


def ids_sha1(ids: Sequence[str]) -> str:
    return K.ids_sha1(ids)


# ------------------------------------------------------------------------------------------------ ids
def math_ids(ids_file: str, math500: str) -> dict:
    """test300 (all levels, test300 order), the level-1-4 headline subset (smm_core.level_ids: the other models' 213
    ids, pinned sha) and level_of. Refuses any unpinned file."""
    if K.file_sha1(ids_file) != K.IDS_FILE_SHA1:
        fail(f"{ids_file} differs from the pinned ids_seed0.json")
    if K.file_sha1(math500) != K.DATA_SHA1["math500"]:
        fail(f"{math500} is not the pinned MATH-500 file")
    ids = json.load(open(ids_file))
    t300 = list(ids["test300"])
    if len(t300) != N_TEST or ids_sha1(t300) != TEST300_SHA1:
        fail(f"test300: {len(t300)} ids / sha {ids_sha1(t300)} != the pinned {N_TEST} / {TEST300_SHA1}")
    level_of = K.read_levels(math500)
    head = K.level_ids(t300, level_of)
    if len(head) != N_HEAD or ids_sha1(head) != K.IDS_L14_SHA1:
        fail(f"level 1-4 ids: {len(head)} / sha {ids_sha1(head)} != the pinned {N_HEAD} / {K.IDS_L14_SHA1}")
    cnt = {lv: sum(int(level_of[q]) == lv for q in t300) for lv in (1, 2, 3, 4, 5)}
    if cnt != LEVEL_COUNTS_300:
        fail(f"test300 level counts {cnt} != {LEVEL_COUNTS_300}")
    return dict(test300=t300, head=head, level_of={q: int(level_of[q]) for q in t300}, probe=list(ids["probe50"]))


# ------------------------------------------------------------------------------------------------ the frozen nudge
def _count_records(path: str) -> int:
    return K._count_records(path)


def freeze_nudge(lf_task_dir: str) -> dict:
    """loopfix_08b's FROZEN GSM8K nudge (no refit, no reselection): nudge/val.json picks.nudge (== NUDGE_PICK), its grid
    cfg (layer, alpha, vec_sha), vectors.npz v_hard_L<layer> (sha == cfg == capture.json), alpha == sm_core.resid_alpha
    of the capture norms, val.json selected on THIS capture, nudge/sand3.json written (n 300), and a complete GSM8K test
    N store (gens/test_lf_ntest_grid_*.jsonl, 300 questions) whose header grid holds the SAME cfg.
    -> dict(cfg, vec, info). Read-only."""
    import sm_core as SMC
    nd = os.path.join(lf_task_dir, "nudge")
    paths = {k: os.path.join(nd, f) for k, f in (("val", "val.json"), ("capture", "capture.json"),
                                                 ("vectors", "vectors.npz"), ("sand3", "sand3.json"))}
    for k, p in paths.items():
        if not os.path.exists(p):
            fail(f"{p} missing: loopfix_08b's nudge steps (through nudge_report) must have finished")
    val, cap = json.load(open(paths["val"])), json.load(open(paths["capture"]))
    picks = val.get("picks") or {}
    name = picks.get("nudge")
    if name != NUDGE_PICK:
        fail(f"loopfix_08b's GSM8K nudge pick is {name!r}, not the frozen {NUDGE_PICK!r}: never re-picked here")
    if (val.get("key") or {}).get("capture") != SMC.chash(cap["key"]):
        fail(f"{paths['val']} was selected on another capture")
    cfgs = [g for g in val.get("grid", []) if g.get("name") == name]
    if len(cfgs) != 1 or cfgs[0].get("arm") != "nudge":
        fail(f"val.json grid has no unique nudge cfg {name}")
    cfg = dict(cfgs[0])
    L = int(cfg["layer"])
    z = np.load(paths["vectors"])
    if f"v_hard_L{L}" not in z.files:
        fail(f"{paths['vectors']} lacks v_hard_L{L}")
    v = np.asarray(z[f"v_hard_L{L}"], np.float32)
    if SMC.vec_sha(v) != cfg["vec_sha"] or (cap.get("v_sha") or {}).get(str(L)) != cfg["vec_sha"]:
        fail(f"v_hard_L{L} sha {SMC.vec_sha(v)} / capture {cap.get('v_sha', {}).get(str(L))} != cfg {cfg['vec_sha']}")
    al = SMC.resid_alpha(cfg["strength"], cap["v_norm"][str(L)], cap["mean_h_off_norm"][str(L)])
    if abs(float(al) - float(cfg["alpha"])) > 1e-12:
        fail(f"cfg alpha {cfg['alpha']} != sm_core.resid_alpha {al}")
    s3 = json.load(open(paths["sand3"]))
    if int(s3.get("n", 0)) != 300 or (s3.get("picks") or {}).get("nudge") != name:
        fail(f"{paths['sand3']}: n {s3.get('n')} / picks {s3.get('picks')} (nudge_report on test 300 expected)")
    stores = []
    for sp in sorted(glob.glob(os.path.join(lf_task_dir, "gens", "test_lf_ntest_grid_*.jsonl"))):
        with open(sp) as f:
            try:
                h = json.loads(f.readline()).get("header") or {}
            except json.JSONDecodeError:
                continue
        if h.get("split") == "test" and not h.get("smoke") and any(g == cfg for g in (h.get("grid") or [])) and \
                _count_records(sp) >= 300:
            stores.append(os.path.basename(sp))
    if not stores:
        fail("no complete GSM8K test N store (gens/test_lf_ntest_grid_*.jsonl, 300 questions) holds the frozen cfg")
    info = dict(lf_task_dir=lf_task_dir, val_sha256=file_sha256(paths["val"]),
                capture_sha256=file_sha256(paths["capture"]), vectors_sha256=file_sha256(paths["vectors"]),
                sand3_sha256=file_sha256(paths["sand3"]), gsm8k_test_store=stores[-1], sand_pick=picks.get("sand"),
                rule="loopfix_08b nudge_select: rule-0 nudge pick (val); SAND pick none (sand3.md)")
    return dict(cfg=cfg, vec=v, info=info)


def vstart_cfg(cfg: dict) -> dict:
    """Row 6: the SAME vector / layer / alpha as the frozen N cfg, added once at the output of decoder layer `layer`
    on the LAST PROMPT COLUMN of the thinking-ON prompt (push_k == 0, the engine's "final" column = the column whose
    logits give the first generated token, here the first thinking token, since the Qwen3.5 thinking-on prompt ends
    with "<think>\\n"). Exploratory (README)."""
    out = dict(cfg)
    out.update(name=f"vstart|{cfg['name']}", arm="vstart", position="first generated token (last prompt column)")
    return out


def vstart_row(S, q: str, split: str, cfg: dict, thinking: bool):
    """The row of row 6 (thinking on: stream "on", paired with base thinking-on's stream "on") and, with thinking OFF,
    exactly sand_models.cfg_row(S, q, split, cfg) -- the row loopfix_08b's N ran with (tested equal)."""
    if thinking:
        return S.row(q, split, vstart_cfg(cfg)["name"], thinking=True, stream="on",
                     resid=(int(cfg["layer"]), float(cfg["alpha"])))
    return S.row(q, split, cfg["name"], stream="nudge", resid=(int(cfg["layer"]), float(cfg["alpha"])))


# ------------------------------------------------------------------------------------------------ derivation
def regrade(R: Dict[str, dict], gold: Dict[str, str], ids: Sequence[str]) -> Dict[str, dict]:
    """sand_math500's PRIMARY grade (Hendrycks is_equiv on the boxed answer; cap hit wrong), tasks.py's kept as
    correct_tasks (smath_core.regrade)."""
    return {q: MC.regrade(R[q], gold[q]) for q in ids}


def rates(R: Dict[str, dict], ids: Sequence[str]) -> dict:
    """loopfix lf_core.rates + loop rate / no-answer (loopfix.off_summary's extra fields)."""
    import lf_core as LC
    r = LC.rates(R, ids)
    r.update(loop=float(np.mean([bool(R[q].get("loop")) for q in ids])),
             no_answer=float(np.mean([R[q].get("pred") is None for q in ids])))
    return r


def guard_summary(ids, A: Dict[str, dict], draft: Dict[str, dict], on: Dict[str, dict], n_boot: int = 10000) -> dict:
    """loopfix lean_summary's "SAND + loop guard" (loopfix.py:1096-1114) for ANY draft 2: a FIRED question whose
    fallback row hit the cap or never closed its think block takes draft 1's (A's) answer instead; tokens unchanged
    (the cascade paid for the fallback). With draft E this equals lean_summary's sand_guard (tested on the stored
    GSM8K rows). Needs the fallback on every FIRED question."""
    import think_core as C
    import lf_nudge as LN
    res = LN.with_on(A, draft, on, ids)
    bad = lambda q: bool(on[q].get("cap_hit")) or on[q].get("think_closed") is False      # noqa: E731
    guard = {q: (dict(res[q], correct=bool(A[q]["correct"]), cap_hit=False, guarded=True)
                 if res[q]["fired"] and bad(q) else dict(res[q], guarded=False)) for q in ids}
    g_ok = [float(guard[q]["correct"]) for q in ids]
    s_ok = [float(res[q]["correct"]) for q in ids]
    full = all(q in on for q in ids)
    out = dict(acc=float(np.mean(g_ok)), n_guarded=int(sum(guard[q]["guarded"] for q in ids)),
               tokens=float(np.mean([res[q]["tokens"] for q in ids])),
               cap=float(np.mean([guard[q]["cap_hit"] for q in ids])),
               vs_sand=C.bootstrap_diff(g_ok, s_ok, n_boot=n_boot, seed=0),
               vs_base_off=C.bootstrap_diff(g_ok, [float(A[q]["correct"]) for q in ids], n_boot=n_boot, seed=0),
               vs_edited_on=(C.bootstrap_diff(g_ok, [float(on[q]["correct"]) for q in ids], n_boot=n_boot, seed=0)
                             if full else None))
    return out


def paired(a: Dict[str, dict], b: Dict[str, dict], ids: Sequence[str], n_boot: int) -> dict:
    import think_core as C
    d = C.bootstrap_diff([float(a[q]["correct"]) for q in ids], [float(b[q]["correct"]) for q in ids],
                         n_boot=n_boot, seed=0)
    d.update(n=len(ids), gains=int(sum(bool(a[q]["correct"]) and not bool(b[q]["correct"]) for q in ids)),
             losses=int(sum(bool(b[q]["correct"]) and not bool(a[q]["correct"]) for q in ids)))
    return d


SINGLE_LABELS = dict(A="A base thinking-off (b0)", N="N base thinking-off + v_hard at the answer start (nudge stream)",
                     E="E Astra-edited thinking-off (nudge stream)", edited_on="Astra-edited thinking-on (on stream)",
                     B="B plain second sample (nudge stream)",
                     vstart_on="base thinking-on + v_hard at trace start (exploratory; on stream)",
                     base_on="base thinking-on (on stream; the other models' reference row)")


def section(ids: Sequence[str], rows: Dict[str, Dict[str, dict]], nudge_name: str, level_of: Dict[str, int],
            n_boot: int = 10000) -> dict:
    """One id set (headline levels 1-4, or all levels) from REGRADED records. rows: A, B, N, E, edited_on (required),
    base_on, vstart_on (optional: absent / incomplete -> n/a). Single rows (+ paired CIs vs A / edited-on / base-on),
    SAND with draft 2 = B / E / N on draft 1 A with the edited thinking-on fallback (lf_nudge.sand3_summary, unchanged)
    and the loop-guard variant per draft (guard_summary); per-level accuracies."""
    import lf_nudge as LN
    need = ("A", "B", "N", "E", "edited_on")
    for k in need:
        miss = [q for q in ids if q not in rows.get(k, {})]
        if miss:
            fail(f"row {k}: {len(miss)} of {len(ids)} questions missing")
    have = {k: R for k, R in rows.items() if R is not None and all(q in R for q in ids)}
    singles = {}
    for k in ("A", "N", "E", "edited_on", "B", "vstart_on", "base_on"):
        if k not in have:
            singles[k] = dict(label=SINGLE_LABELS[k], pending=True)
            continue
        r = rates(have[k], ids)
        r.update(label=SINGLE_LABELS[k], vs_A=paired(have[k], have["A"], ids, n_boot),
                 vs_edited_on=paired(have[k], have["edited_on"], ids, n_boot),
                 vs_base_on=paired(have[k], have["base_on"], ids, n_boot) if "base_on" in have else None,
                 by_level={str(lv): float(np.mean([bool(have[k][q]["correct"]) for q in ids if level_of[q] == lv]))
                           for lv in sorted({level_of[q] for q in ids})})
        singles[k] = r
    drafts = {"B (plain second sample)": have["B"], "E (Astra-edited off)": have["E"], f"N {nudge_name}": have["N"]}
    s3 = LN.sand3_summary(ids, have["A"], drafts, have["edited_on"], n_boot)
    guard = {k: guard_summary(ids, have["A"], d, have["edited_on"], n_boot) for k, d in drafts.items()}
    vs_base_on = None
    if "base_on" in have:
        vs_base_on = {k: paired({q: r for q, r in LN.with_on(have["A"], d, have["edited_on"], ids).items()},
                                have["base_on"], ids, n_boot) for k, d in drafts.items()}
    return dict(n=len(ids), singles=singles, sand=s3, sand_guard=guard, sand_vs_base_on=vs_base_on,
                levels=sorted({level_of[q] for q in ids}))


def smm_table(ids, gold, A, B, N, base_on, nudge_name: str, n_boot: int = 10000) -> dict:
    """The OTHER models' MATH-500 table, unchanged (smm_core.derive: thinking-off, thinking-on = BASE thinking-on,
    SAND / DART-style d2s + d2e-style with the BASE thinking-on fallback, nudge alone, plain alone) from RAW records."""
    P = {q: {"off": A[q], "plain": B[q], nudge_name: N[q]} for q in ids}
    ON = {q: {"on": base_on[q]} for q in ids}
    d = K.derive(ids, gold, P, ON, nudge_name, n_boot=n_boot)
    d.pop("recs", None)
    return d


# ------------------------------------------------------------------------------------------------ GSM8K row 6
def gsm8k_vstart(ids, A, e_on, b_on, v_on, n_boot: int = 10000) -> dict:
    """GSM8K test: row 6 (base thinking-on + v_hard at trace start) vs base thinking-on (on the ids base-on has),
    Astra-edited thinking-on and base thinking-off A; loopfix's record grades (GSM8K scorer) unchanged."""
    sub = [q for q in ids if q in b_on]
    out = dict(n=len(ids), n_base_on=len(sub), rows=dict(vstart_on=rates(v_on, ids), edited_on=rates(e_on, ids),
                                                         base_off=rates(A, ids),
                                                         base_on=rates(b_on, sub) if sub else None,
                                                         vstart_on_on_base_on_ids=rates(v_on, sub) if sub else None),
               ci=dict(vstart_minus_edited_on=paired(v_on, e_on, ids, n_boot),
                       vstart_minus_base_off=paired(v_on, A, ids, n_boot),
                       vstart_minus_base_on=paired(v_on, b_on, sub, n_boot) if sub else None))
    return out


# ------------------------------------------------------------------------------------------------ paged steered plan
BS = 32                       # ds_paged.DEFAULT_BLOCK (smm_core.PAGED_BS)


def paged_glen(L: int, st: int, bs: int = BS) -> int:
    """loopfix.memfit_shapes' paged admission length (loopfix.py:1275-1277; an upper bound of bc_mlx's glen for a row
    of L tokens): 32-token blocks of L + 128, + state, + 256, rounded up to 256."""
    return -(-(-(-(int(L) + 128) // bs) * bs + int(st) + 256) // 256) * 256


def steer_on_plan(base: dict, L: int, P: int, st: int, env: Optional[dict], bs: int = BS) -> dict:
    """The CAP-BOUND plan of a PUSHED (pinned: never parked) thinking-on pass on the PAGED engine. lf_plan.plan returns
    the profile for budget-bound pushed rows ("restarts, not parks", lf_plan.py:221-223): pinned rows growing past
    the fail line are RESTARTED (work discarded). Here the rows are sized so that NO restart and NO pool relief can
    ever happen while every row runs to its cap, at the KV budget / fail line / pool of `base` (the unpushed pass's
    plan: lf_plan on_budget under the passed memfit_plan gate, else the profile), so the pool -- the memory -- is the
    one memfit_plan tested:
      R = min(base max_rows, floor(budget / paged_glen(L)))                  (admission never refuses below R rows)
      no restart:     R x (max(real, pressure) + bs) <= fail                 (sm_mlx.RestartMixin with GROW = bs)
                      real = ceil(L / bs) x bs + st; pressure = ds_paged_q35_r3.capacity's pool term
      no pool relief: R x ceil(L / bs) + R <= NB, pool = budget - st + 2 R bs (PagedQ35Mixin._pool_target_tokens)
      envelope:       lf_plan.within((R, fail), the paged memfit_plan points)
    -> a plan dict in lf_plan's format (mode cap_bound, kind paged) + proof + problems ([] = usable)."""
    B, F, R0, A0 = (int(base[k]) for k in ("kv_budget", "kv_fail_token_rows", "max_rows", "admit_rows"))
    g = paged_glen(L, st, bs)
    R = max(0, min(R0, B // g))
    nblk = -(-int(L) // bs)
    probs = []
    if R < 1:
        probs.append(f"budget {B} holds no row of {L} tokens (glen {g})")
        R = 1
    pool = max(B - int(st), bs) + 2 * R * bs
    NB = -(-pool // bs)
    real = nblk * bs + int(st)
    press = -(-B * (R * nblk + R) // (NB * R))
    proj = R * (max(real, press) + bs)
    relief = R * nblk + R
    if proj > F:
        probs.append(f"projected {R} x ({max(real, press)} + {bs}) = {proj} > fail {F}: a pinned row could restart")
    if relief > NB:
        probs.append(f"{R} rows x {nblk} blocks + {R} > pool {NB} blocks: pool relief could restart a pinned row")
    if env is not None:
        import lf_plan as LP
        if not LP.within(dict(max_rows=R, kv_fail_token_rows=F), env):
            probs.append(f"(rows {R}, fail {F}) outside the paged memfit_plan envelope {env.get('points')}")
    p = dict(base)
    p.update(mode="cap_bound", kind="paged", max_rows=R, admit_rows=min(A0, R), kv_budget=B, kv_fail_token_rows=F,
             row_tr=g, steer=True,
             proof=dict(L=int(L), P=int(P), glen=g, rows=R, pool_tokens=pool, pool_blocks=NB, real_cap=real,
                        pressure_cap=press, projected=proj, fail=F, relief_blocks=relief),
             why=f"pushed thinking-on (unparkable): {R} rows x glen {g} <= budget {B}; projected {proj} <= fail {F}; "
                 f"{relief} <= {NB} blocks: no restart, no relief (base plan {base.get('mode')})",
             problems=probs)
    return p


# ------------------------------------------------------------------------------------------------ GPU-h estimate
# Measured on this model (logs/loopfix_08b_*.log, 2026-12-13/14), tok/s:
RATES = dict(off_grid=(198, 246),       # test/lf_ntest_grid, padded cap-bound 28 rows (pushed width-1/2 groups)
             off_single=(169, 220),     # fit/lf_nfit_base_off, padded (20 rows)
             edited_on=(235, 266),      # test/lf_astra_on, paged35 (fit35, up to 32 rows)
             base_on=(187, 193),        # test/lf_base_on, paged35 on_budget 375k (mean rows 11.2: loops)
             steered_paged10=(160, 190))  # ASSUMED: 10 pinned rows (base-on held 11.2 at 187-193 tok/s)
# GSM8K test means on this model (tokens/row): off A 1,287 / E 1,384 (off.json); edited-on 12,525 (lean.json, cap
# 32,768); base-on 28,271 (the running x300 pass's first chunk; 29,275 on the first 48).
GSM = dict(off=1287, off_e=1384, edited_on=12525, base_on=28271, cap_on=32768)


def gpu_h(n: int = 300) -> Dict[str, dict]:
    """Per row: (low, high) GPU-h with its basis. MATH lengths of this model are UNMEASURED: thinking-off
    its GSM8K length 1.0-2.7x (rev 1.2, audit S3a: Qwen3-1.7B MATH off 954 vs GSM8K ~350 = 2.7x); thinking-on rows as a
    fraction of the 16,384 cap: low 0.5 (audit S3b: edited-on's GSM8K fraction 0.38 of a 32k cap is optimistic on
    harder problems at 16k), high = base-on's GSM8K fraction (28,271 / 32,768 = 0.86). headline213 (audit S1) saves
    ~35-50% of every MATH row (level 5 = 29% of the ids, 45-53% of Qwen3-1.7B's MATH tokens)."""
    def h(tok, rate):
        return tok / rate / 3600.0
    f_lo, f_hi = 0.5, GSM["base_on"] / GSM["cap_on"]
    off_lo, off_hi = 1.0 * GSM["off"], 2.7 * GSM["off"]
    r = {}
    r["math A + B + N (one shared prefill, padded)"] = dict(
        lo=h(3 * n * off_lo, RATES["off_grid"][1]), hi=h(3 * n * off_hi, RATES["off_grid"][0]),
        basis="3 rows x 300 x 1.0-2.7x GSM8K off mean 1,287 at 198-246 tok/s (ntest_grid)")
    r["math E (edited off, padded)"] = dict(
        lo=h(n * off_lo, RATES["off_single"][1]), hi=h(n * off_hi, RATES["off_single"][0]),
        basis="300 x 1.0-2.7x 1,287 at 169-220 tok/s")
    r["math edited-on (paged, cap 16,384)"] = dict(
        lo=h(n * f_lo * CAP_ON, RATES["edited_on"][1]), hi=h(n * f_hi * CAP_ON, RATES["base_on"][0]),
        basis="300 x (0.5-0.86) x 16,384 at 266 (short) to 187 tok/s (looping)")
    r["math base-on (paged, cap 16,384)"] = dict(
        lo=h(n * f_lo * CAP_ON, RATES["edited_on"][1]), hi=h(n * f_hi * CAP_ON, RATES["base_on"][0]),
        basis="as edited-on (base-on loops on GSM8K: high end likelier)")
    r["math vstart-on (paged cap-bound, ~19 rows)"] = dict(
        lo=h(n * f_lo * CAP_ON, RATES["edited_on"][1]), hi=h(n * f_hi * CAP_ON, RATES["base_on"][0]),
        basis="0.5-0.86 of the cap; 19 pinned rows (below the 32-row edited-on rate if short: audit S3c)")
    r["gsm8k vstart-on (paged cap-bound, 10 rows, cap 32,768)"] = dict(
        lo=h(n * GSM["edited_on"], RATES["steered_paged10"][1]), hi=h(n * GSM["base_on"], RATES["steered_paged10"][0]),
        basis="300 x 12,525 (like edited-on) .. 300 x 28,271 (like base-on) at 160-190 tok/s (10 pinned rows; ASSUMED)")
    r["gpu_check + smoke"] = dict(lo=0.4, hi=0.8, basis="parity 2 engines x 4 probes x 64 tokens; 2 memfit legs "
                                  "(~0.1 h each, loopfix memfit_plan paged took ~7 min); smoke 4 ids at cap 2,048")
    for v in r.values():
        v["lo"], v["hi"] = round(v["lo"], 1), round(v["hi"], 1)
    r["total"] = dict(lo=round(sum(v["lo"] for v in r.values()), 1), hi=round(sum(v["hi"] for v in r.values()), 1),
                      basis="sum of the rows")
    return r
