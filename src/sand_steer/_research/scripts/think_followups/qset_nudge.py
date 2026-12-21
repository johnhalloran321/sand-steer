"""qset_nudge (stage qset_nudge, spec research-notes/research/question_set_loss.md sections 2-4 and 7):
Qwen3-1.7B / GSM8K thinking OFF on the think_steer pair (read only). The user's question-set nudge, applied UNGATED at
the answer-start position only (fu_mlx.AnswerStartAdd = think_followups item 1's policy):

    v_full = mean({h_off(q): both right} U {h_on(q): off wrong & on right}) - mean({h_off(q): off wrong & on right})
    v_hard = mean over the hard questions of (h_on(q) - h_off(q))        (the term left after the cancellation)

fitted in closed form on the FIT split only (scripts/think_followups/qset_core.py), at layers 11 / 15 / 19, then
generated on val at relative strengths {0.2, 0.4, raw} (displacement / mean ||h_off|| at the layer; raw = the vector
itself, alpha 1): 2 x 3 x 3 = 18 val arms (800-token loop gate + false-alarm confirm, length batching). Selection gate per
vector (think_followups' fu_core.select_gate: max val acc s.t. mean tokens <= 1.15 x thinking-off, loop and cap-hit
rates <= off's, STRICTLY beat off; else "no edit", NO fallback) -> up to 2 picks, each run ONCE on test (300). Test
never feeds a choice. No random baselines (user decision 2026-12-04): the comparison is thinking-off only.

Every generation goes through think_followups' Run.gen (content-keyed arms "fu_" + hash of policy / layer / vector id
/ vector sha / strength / alpha; think_steer.run_arm underneath: the pair's sampling, caps, seeds policy, scorer, stop
tokens). A vector equal to item 1's mean:L11 under item 1's vector id gets item 1's arm name exactly.

Steps (fit and report load no model; gpu_check / val / test one model load each):
  fit        CPU: the vectors + diagnostics (counts, identity residual, norms, cosines, norm check vs the deltas)
             -> fit.json, qset_vectors.npz. Every later step recomputes the fit and refuses if it changed.
  gpu_check  real-model parity (numbers only): zero vector == nosteer and mean:L11 (item 1's pick strength) via this
             stage == fu_mlx.AnswerStartAdd == think_steer.AnswerStartRowAdd, token-identical; the stage's arm name for
             it == item 1's (think_followups arms_index.jsonl, read only); the 6 vectors' first-token moves (logged);
             peak memory. -> gpu_check.json (ok)
  val        the 18 val arms -> val.json (selection gate per vector)
  test       each vector's pick on test, once (ungated) -> test.json
  report     CPU: qset_nudge.json + summary.md (every val arm and each test pick: n, acc, gains, losses, existence acc,
             mean tokens, loop / cap rates, paired bootstrap CI of acc - off; the thinking-on reference row)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import think_followups as TF   # noqa: E402  (inserts scripts/think_edit and scripts/think)
import qset_core as Q          # noqa: E402

F, TS, TE, C, K, LG, SR = TF.F, TF.TS, TF.TE, TF.C, TF.K, TF.LG, TF.SR
STAGE = "qset_nudge"
QSET_VERSION = 1
STEPS = ("fit", "gpu_check", "val", "test", "report")
MAIN_ROOT = "outputs/qset_nudge"
# SCRUBBED (sand_steer packaging): the research defaults named the paper run's content-hashed onpolicy_edit output
# directories; sand_steer.methods passes the run's own --qset-states-dir / --qset-off-labels instead.
DEFAULT_STATES = ""
DEFAULT_OFF_LABELS = ""
RATIO_MAX = 1.15
VEC_PREFIX = {"full": "qfull", "hard": "qhard"}
SINGLE = ("Every count is SINGLE-SAMPLE (one generation per question per arm; thinking-off and thinking-on labels are "
          "one sample each): about a third of single-sample 'hard' questions are coin flips (spec section 6).")
SEL_NOTE = ("a pick's val accuracy is SELECTION-BIASED (best of {n} re-sampled arms under the selection gate): the honest comparison "
            "is its single test run vs thinking-off")


def fail(msg: str):
    raise SystemExit(f"QSET_FAIL {msg}")


def _ints(s: str) -> List[int]:
    return [int(x) for x in str(s).split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    ap = TF.build_parser()                 # the pair's + think_followups' arguments (gate, batches, smoke, ...)
    ap.description = __doc__
    for act in ap._actions:
        if act.dest == "item":             # think_followups' --item is not used here
            act.required, act.default, act.help = False, "qset", argparse.SUPPRESS
    g = ap.add_argument_group("qset_nudge")
    g.add_argument("--step", required=True, choices=STEPS)
    g.add_argument("--qset-out-root", default=MAIN_ROOT)
    g.add_argument("--qset-layers", default="11,15,19")
    g.add_argument("--qset-strengths", default="0.2,0.4,raw",
                   help="relative strengths (displacement / mean ||h_off|| at the layer); raw = alpha 1")
    g.add_argument("--qset-vectors", default="full,hard")
    g.add_argument("--qset-states-dir", default=DEFAULT_STATES,
                   help="onpolicy_edit's cached thinking-off answer-start states of the FIT split (read only)")
    g.add_argument("--qset-off-labels", default=DEFAULT_OFF_LABELS, help="thinking-off fit labels (read only)")
    g.add_argument("--qset-on-labels", default="", help="thinking-on fit labels (default <pair>/gens/fit_on.jsonl)")
    g.add_argument("--qset-norm-tol", type=float, default=0.02,
                   help="max relative |  ||h_off|| - hoff_norm | and | ||h_off + d|| - hon_norm | per item")
    g.add_argument("--qset-parity-layer", type=int, default=11)
    g.add_argument("--qset-parity-strength", default="0.4", help="item 1's pick strength at the parity layer")
    g.add_argument("--qset-parity-optional", type=int, choices=(0, 1), default=0,
                   help="tests only: item 1's arms index may be absent (the arm-name parity is then not required)")
    g.add_argument("--qset-smoke-test-anyway", type=int, choices=(0, 1), default=0,
                   help="smoke only: a vector without a gate pick runs its first grid arm on test")
    g.add_argument("--qset-gc-rows", type=int, default=4)
    g.add_argument("--qset-gc-tokens", type=int, default=64)
    g.add_argument("--qset-gc-max-gb", type=float, default=10.5)
    return ap


# --------------------------------------------------------------------------------------------------------- setup
class QRun(TF.Run):
    """think_followups' Run with this stage's vectors registered (ids "qfull:L<l>" / "qhard:L<l>"). The normaliser
    hn[l] is think_followups' own (Run.mean_vec: mean ||h_off|| over the fit deltas), so strengths mean the same
    thing as item 1's, and the mean:L<l> vector stays available under item 1's id for the parity check."""

    def register(self, fr: dict, layers: Sequence[int], kinds: Sequence[str]) -> None:
        for l in layers:
            self.mean_vec(int(l))                         # fills hn[l] exactly as item 1 does
            for k in kinds:
                self.vecs[self.vid(k, l)] = np.asarray(fr["vectors"][f"{k}:L{int(l)}"], np.float32)

    @staticmethod
    def vid(kind: str, l: int) -> str:
        return f"{VEC_PREFIX[kind]}:L{int(l)}"

    def alpha_of(self, vid: str, l: int, s) -> float:
        try:
            return C.relative_alpha(s, self.vecs[vid], self.hn[int(l)])
        except ValueError as e:
            fail(f"{vid}: {e}")

    def rel_of(self, vid: str, l: int, alpha: float) -> float:
        return float(alpha * np.linalg.norm(self.vecs[vid]) / self.hn[int(l)])

    def conf_of(self, vid: str, l: int, s) -> dict:
        return self.conf("answer_start", [(int(l), vid, s, self.alpha_of(vid, l, s))])


class Setup:
    pass


def setup(a, backend=None) -> Setup:
    if a.task != "gsm8k":
        fail("qset_nudge is GSM8K only")
    if SR.is_shared(a):
        fail("no random baselines in this stage (user decision 2026-12-04): drop --random-baseline shared")
    if a.extra_val_items:
        fail("--extra-val-items must be 0 (val = think_steer's 150)")
    if not a.loop_gate_at:
        fail("the 800-token val loop gate is part of the protocol (--loop-gate-at 0 is refused)")
    S = Setup()
    S.src = TE.load_src(a)                                       # read only; config.json must equal these args
    TF.check_stage4_settings(S.src)
    out = os.path.join(a.qset_out_root, a.model, os.path.basename(S.src.out))
    others = {os.path.abspath(x) for x in (a.out_root, a.fu_out_root, "outputs/think_steer", "outputs/think_followups",
                                           "outputs/think_edit", "outputs/onpolicy_edit", "outputs/answer_start_edits",
                                           "outputs/random_config_baseline", "outputs/ridge_edit")}
    if os.path.abspath(a.qset_out_root) in others:
        fail(f"--qset-out-root {a.qset_out_root} is another stage's out-root")
    if os.path.abspath(out).startswith(os.path.abspath(S.src.out) + os.sep):
        fail("the qset_nudge out dir must not be inside the think_steer pair dir")
    if a.smoke_items and os.path.abspath(a.qset_out_root) == os.path.abspath(MAIN_ROOT):
        fail("--smoke-items needs its own --qset-out-root (never the main one)")
    if a.qset_smoke_test_anyway and not a.smoke_items:
        fail("--qset-smoke-test-anyway is a smoke-only flag")
    os.makedirs(out, exist_ok=True)
    S.dst = TS.Ctx(a, S.src.cfg, out, S.src.items, S.src.splits)
    C.check_or_init_config(os.path.join(out, "pair_config.json"), TS.gen_config(S.src.cfg))
    S.run = QRun(a, S.src, S.dst, backend)
    S.ratio = float(S.src.cfg["token_ratio_max"])
    if S.ratio != RATIO_MAX:
        fail(f"token_ratio_max {S.ratio} != the selection gate's commissioned {RATIO_MAX}")
    S.layers = _ints(a.qset_layers)
    S.strengths = C.parse_strengths(a.qset_strengths)
    if any(s == 0 for s in S.strengths) or not S.strengths:
        fail("--qset-strengths: no 0 (and not empty)")
    S.kinds = [k.strip() for k in a.qset_vectors.split(",") if k.strip()]
    if not S.kinds or any(k not in Q.VECTORS for k in S.kinds) or len(set(S.kinds)) != len(S.kinds):
        fail(f"--qset-vectors must be a subset of {Q.VECTORS}")
    S.on_labels = a.qset_on_labels or S.src.p("gens", "fit_on.jsonl")
    S.ns, S.cm, S.nb = S.run.ns, int(S.src.cap_m), int(S.src.cfg["n_boot"])
    return S


def do_fit(a, S) -> dict:
    """The closed-form fit (CPU, fit split only)."""
    try:
        fr = Q.fit(a.qset_states_dir, S.src.p("deltas_fit.npz"), a.qset_off_labels, S.on_labels, S.layers,
                   S.src.splits["fit"], a.qset_norm_tol)
    except Q.QsetFail as e:
        raise SystemExit(str(e))
    return fr


def load_fit(a, S, write: bool = False) -> dict:
    """Recompute the fit; the fit step writes fit.json / qset_vectors.npz, every other step requires them and refuses
    if the recomputed vectors differ (inputs changed -> rerun --step fit, which renames every arm by content)."""
    fr = do_fit(a, S)
    pub = Q.public(fr)
    shas = {k: Q.vec_sha(v) for k, v in fr["vectors"].items()}
    p = S.dst.p("fit.json")
    if write:
        pub = dict(pub, vec_sha=shas, stage=STAGE, qset_version=QSET_VERSION)
        C.atomic_write_json(p, pub)
        tmp = S.dst.p("qset_vectors.tmp.npz")
        np.savez(tmp, **{k.replace(":", "_"): v for k, v in fr["vectors"].items()})
        os.replace(tmp, S.dst.p("qset_vectors.npz"))
    else:
        if not os.path.exists(p):
            fail(f"{p} missing: run --step fit first")
        old = json.load(open(p))
        if old.get("vec_sha") != shas:
            fail(f"the recomputed fit differs from {p} (inputs changed): rerun --step fit")
    S.run.register(fr, S.layers, S.kinds)
    S.fit = fr
    return fr


def fit_lines(fr: dict) -> List[str]:
    out = [f"QSET_FIT nudged vectors: qfull = v_full (items with states), qhard = v_hard over EVERY hard fit item",
           f"QSET_FIT counts_all={json.dumps(fr['counts_all'])} counts_used={json.dumps(fr['counts_used'])} "
           f"dropped_no_state={json.dumps(fr['dropped_no_state'])} n_states={fr['n_states']}/{fr['n_fit']}"]
    for l, r in fr["layers"].items():
        out.append(f"QSET_FIT L{l} |v_full|={r['norm']['v_full']:.3f} ({r['rel']['v_full']:.3f} x |h|) "
                   f"|v_hard|={r['norm']['v_hard']:.3f} ({r['rel']['v_hard']:.3f} x |h|) "
                   f"|mean d_all|={r['norm']['mean_delta_all']:.3f} cos(v_hard,mean d_all)={r['cos']['v_hard__mean_delta_all']:.4f} "
                   f"cos(v_full,v_hard)={r['cos']['v_full__v_hard']:.4f} identity_max_abs={r['identity_max_abs']:.2e} "
                   f"nudged v_hard n={r['v_hard_nudge']['n']} |.|={r['v_hard_nudge']['norm']:.3f} "
                   f"cos(mean d_all)={r['v_hard_nudge']['cos_mean_delta_all']:.4f} "
                   f"norm_check off/on rel max={r['norm_check']['off_rel_max']:.2e}/{r['norm_check']['on_rel_max']:.2e}")
    return out


# ------------------------------------------------------------------------------------------------------ grid
def grid(S) -> List[dict]:
    """The val grid in a fixed order: vector, layer, strength."""
    out, o = [], 0
    for k in S.kinds:
        for l in S.layers:
            vid = S.run.vid(k, l)
            for s in S.strengths:
                c = S.run.conf_of(vid, l, s)
                al = c["entries"][0]["alpha"]
                out.append(dict(kind=k, layer=l, strength=s, vid=vid, alpha=al, rel=S.run.rel_of(vid, l, al),
                                conf=c, arm=S.run.arm(c), label=S.run.label(c), order=o))
                o += 1
    return out


def arm_store(S, split: str, arm: str, ids: Sequence[str], gated: bool) -> Optional[object]:
    """A finished arm's records on `split` (gated val arms: the confirmed view, as Run.gen builds it), else None."""
    p = S.dst.p("gens", f"{split}_{arm}.jsonl")
    if not os.path.exists(p):
        return None
    st = TE.ROStore(p)
    if any((i, 0) not in st.records for i in ids):
        return None
    if gated:
        fk = LG.flagged_keys(st.records, [(i, 0) for i in ids])
        if fk and LG.confirm_rule(fk, S.run.gate_spec(split)):
            cp = S.dst.p("gens", f"{split}_{arm}_gc.jsonl")
            if not os.path.exists(cp):
                return None
            cst = TE.ROStore(cp)
            if any(k not in cst.records for k in fk):
                return None
            return LG.GatedView(LG.merge_confirmed(st.records, cst.records, fk), {})
    return LG.GatedView(dict(st.records), {})


def base_acc(S, split: str) -> Tuple[dict, np.ndarray]:
    """Thinking-off on the stage's scorer: val = think_steer's val_off.jsonl rescored with the 800-token gate rule
    (Run.base_store -> loop_gate.rescore_records), test = test_off.jsonl at the matched cap; both read only."""
    ids = S.run.ids(split)
    st = S.run.base_store(split)
    row = F.arm_row("off", st.records, ids, S.ns, S.cm)
    return row, F.item_acc(st.records, ids, S.ns, S.cm)


def metrics(S, row: dict, acc: np.ndarray, off_acc: np.ndarray) -> dict:
    m = Q.flips(acc, off_acc)
    m.update(mean_gen_tokens=row["mean_gen_tokens"], loop_rate=row["loop_rate"], cap_hit_rate=row["cap_hit_rate"],
             length=row["length"], diff_vs_off=F.bootstrap_diff(acc, off_acc, S.nb, 0))
    return m


def selection(S, rows: List[dict], base: dict) -> Dict[str, dict]:
    """Selection gate separately per vector (no fallback: a vector whose best within-cutoff arm does not strictly beat
    thinking-off has NO pick)."""
    out = {}
    for k in S.kinds:
        rk = [r for r in rows if r["kind"] == k]
        pick, info = F.select_gate(rk, base, S.ratio)
        out[k] = dict(pick=pick, info=info, n_rows=len(rk))
    return out


def val_rows(S, strict: bool) -> Tuple[List[dict], List[str]]:
    rows, miss = [], []
    ids = S.run.ids("val")
    for g in grid(S):
        st = arm_store(S, "val", g["arm"], ids, gated=True)
        if st is None:
            miss.append(g["label"])
            continue
        r = F.arm_row(g["arm"], st.records, ids, S.ns, S.cm, label=g["label"], conf=g["conf"], order=g["order"])
        r.update(kind=g["kind"], layer=g["layer"], strength=g["strength"], alpha=g["alpha"], rel=g["rel"], vid=g["vid"])
        r["_acc"] = F.item_acc(st.records, ids, S.ns, S.cm)
        rows.append(r)
    if miss and strict:
        fail(f"val stores incomplete for {miss} (run the val step first)")
    return rows, miss


# ------------------------------------------------------------------------------------------------------ steps
def step_fit(a, S, led=None) -> dict:
    fr = load_fit(a, S, write=True)
    for ln in fit_lines(fr):
        print(ln, flush=True)
    par = parity_arm(a, S)
    print(f"QSET_PARITY_ARM ours={par['ours']} item1={par['item1']} equal={par['equal']}", flush=True)
    if par["equal"] is not True and not (par["equal"] is None and a.qset_parity_optional):
        raise SystemExit(f"QSET_FIT_FAIL arm-name parity with think_followups item 1 not shown ({par['index']}: "
                         f"item1={par['item1']}, ours={par['ours']})")
    j = json.load(open(S.dst.p("fit.json")))
    j["parity_arm"] = par
    C.atomic_write_json(S.dst.p("fit.json"), j)
    return dict(counts_used=fr["counts_used"])


def parity_arm(a, S) -> dict:
    """This stage's arm name for item 1's mean:L<layer> config at item 1's pick strength vs item 1's own arm name
    (think_followups arms_index.jsonl, read only; None if that file / row is absent)."""
    l, s = int(a.qset_parity_layer), C.parse_strengths(a.qset_parity_strength)[0]
    vid = S.run.mean_vec(l)
    c = S.run.conf("answer_start", [(l, vid, s, S.run.alpha(l, s))])
    ours, lab = S.run.arm(c), S.run.label(c)
    idx = os.path.join(TF.fu_dir(a, S.src), "arms_index.jsonl")      # --fu-out-root / --fu-tag (read only)
    fu = None
    if os.path.exists(idx):
        for line in open(idx):
            if line.strip():
                o = json.loads(line)
                if o.get("label") == lab:
                    fu = o["arm"]
    return dict(label=lab, ours=ours, item1=fu, equal=None if fu is None else fu == ours, index=idx,
                conf=S.run.ident(c))


def step_val(a, S, led) -> dict:
    load_fit(a, S)
    base, _ = base_acc(S, "val")
    G = grid(S)
    for g in G:
        print(f"QSET_VAL_ARM {g['label']} arm={g['arm']} alpha={g['alpha']:.6g} rel={g['rel']:.4f}", flush=True)
        S.run.gen("val", g["conf"], order=g["order"])
    rows, _ = val_rows(S, strict=True)
    sel = selection(S, rows, base)
    for k, s_ in sel.items():
        p = s_["pick"]
        print(f"QSET_SELECT {k} pick={p['label'] if p else 'none (no edit)'} reason={s_['info']['reason']} "
              f"off_acc={base['acc']:.4f}", flush=True)
    res = dict(stage=STAGE, step="val", n_arms=len(G), base=base,
               rows=[{k: v for k, v in r.items() if k != "_acc"} for r in rows],
               selection={k: dict(pick=None if v["pick"] is None else v["pick"]["label"], info=v["info"])
                          for k, v in sel.items()}, complete=True)
    C.atomic_write_json(S.dst.p("val.json"), res)
    return dict(n_arms=len(G))


def test_plan(a, S, strict: bool = True) -> Dict[str, dict]:
    """Each vector's test run: its gate pick (recomputed from the val stores), none -> no edit (nothing generated).
    Smoke with --qset-smoke-test-anyway: a vector without a pick runs its first grid arm."""
    base, _ = base_acc(S, "val")
    rows, miss = val_rows(S, strict=strict)
    sel = selection(S, rows, base)
    out = {}
    for k in S.kinds:
        p = None if miss else sel[k]["pick"]
        forced = False
        if p is None and a.qset_smoke_test_anyway and not miss:
            p, forced = sorted([r for r in rows if r["kind"] == k], key=lambda r: r["order"])[0], True
        out[k] = dict(pick=p, forced=forced, info=sel[k]["info"], rows=[r for r in rows if r["kind"] == k],
                      missing=miss)
    return out


def step_test(a, S, led) -> dict:
    load_fit(a, S)
    plan = test_plan(a, S)
    res = dict(stage=STAGE, step="test", vectors={}, complete=False)
    for k, t in plan.items():
        p = t["pick"]
        if p is None:
            res["vectors"][k] = dict(pick=None, note="no arm beat thinking-off on val under the selection gate: no edit (test = "
                                                     "thinking-off, nothing generated)")
            print(f"QSET_TEST {k} no pick (no edit)", flush=True)
            continue
        bsz, why = S.run.test_batch_for(p)
        print(f"QSET_TEST {k} pick={p['label']} arm={p['name']} batch={bsz} ({why}){' [SMOKE forced]' if t['forced'] else ''}",
              flush=True)
        S.run.gen("test", p["conf"], batch=bsz, why=why)
        res["vectors"][k] = dict(pick=p["label"], arm=p["name"], test_batch=bsz, test_batch_why=why,
                                 forced_smoke=t["forced"])
        C.atomic_write_json(S.dst.p("test.json"), res)
    res["complete"] = True
    C.atomic_write_json(S.dst.p("test.json"), res)
    return dict(n_test=sum(1 for t in plan.values() if t["pick"] is not None))


# ---------------------------------------------------------------------------------------------------- gpu check
def _peak_gb(b) -> Optional[float]:
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    mp = None
    try:
        mp = b.peak_memory_mb() / 1024.0 if hasattr(b, "peak_memory_mb") and b.peak_memory_mb() else None
    except Exception:                    # noqa: BLE001
        mp = None
    return max(rss, mp or 0.0)


def step_gpu_check(a, S, led) -> dict:
    """Numbers only (no prompt / answer text). Required: c1 zero vector == nosteer at every stage layer; c2 the stage's
    mean:L<parity> config == fu_mlx.AnswerStartAdd == think_steer.AnswerStartRowAdd (token-identical) and its arm name
    == item 1's (when item 1's index is readable); c4 peak memory. Logged: c3 first-token moves of the 6 vectors."""
    from steering.backends.base import SamplingConfig
    import fu_mlx as FM
    load_fit(a, S)
    b = S.run.b()
    is_mlx = getattr(b, "name", "") == "mlx"
    res, ok = {}, True
    gids = list(S.src.splits["val"][:a.qset_gc_rows])
    cv = TS.convs(S.dst, gids, thinking_on=False)
    smp_ = dict(S.dst.cfg["sampling"]["off"])
    smp_.pop("presence_penalty", None)        # the pair's are neutral (0.0 / 1.0); SamplingConfig takes neither
    smp_.pop("repetition_penalty", None)

    def gen(sts=None, n_tok=None):
        smp = SamplingConfig(max_new_tokens=int(n_tok or a.qset_gc_tokens), seed=0, **smp_)
        with TS.prompt_mode(b, False, S.dst.off_prefill):
            return [list(o.token_ids) for o in b.generate(cv, smp, steering=sts or None, row_keys=list(gids),
                                                          show_progress=False)]
    t0 = time.time()
    g_none, g_none1 = gen(), gen(n_tok=1)
    # c1 zero vector == nosteer (AnswerStartAdd with an all-zero vector, alpha 1: h + 0 in the model dtype)
    D = int(b.hidden_size)
    c1 = {}
    for l in S.layers:
        g0 = gen(FM.build_steering([(l, np.zeros(D, np.float32), 1.0)], "answer_start"))
        c1[f"L{l}"] = g0 == g_none
    res["c1"] = dict(rows=len(gids), tokens=a.qset_gc_tokens, eq_nosteer=c1, ok=all(c1.values()))
    ok &= res["c1"]["ok"]
    print(f"QSET_GPU c1 {json.dumps(res['c1'])}", flush=True)
    # c2 item 1's mean:L<parity> at item 1's pick strength: this stage's steering == fu_mlx == think_steer's oracle path
    l2, s2 = int(a.qset_parity_layer), C.parse_strengths(a.qset_parity_strength)[0]
    vid = S.run.mean_vec(l2)
    al = S.run.alpha(l2, s2)
    c = S.run.conf("answer_start", [(l2, vid, s2, al)])
    v = S.run.vecs[vid]
    from steering.interventions import Steering
    g_ours = gen(S.run.steering(c)(gids))
    g_fu = gen([Steering(l2, FM.AnswerStartAdd(v, al, "generated"))])
    g_ts = gen([Steering(l2, TS.AnswerStartRowAdd({i: v for i in gids}, al, "generated"))])
    par = parity_arm(a, S)
    c2 = dict(layer=l2, strength=s2, alpha=al, arm=par["ours"], item1_arm=par["item1"], arm_eq_item1=par["equal"],
              eq_fu_answer_start_add=g_ours == g_fu, eq_think_steer_answer_start_row_add=g_ours == g_ts,
              moves_rows=int(sum(x != y for x, y in zip(g_ours, g_none))))
    c2["ok"] = bool(c2["eq_fu_answer_start_add"] and c2["eq_think_steer_answer_start_row_add"] and
                    (par["equal"] is True or (par["equal"] is None and a.qset_parity_optional)) and
                    (c2["moves_rows"] > 0 or not is_mlx))
    res["c2"] = c2
    ok &= c2["ok"]
    print(f"QSET_GPU c2 {json.dumps(c2)}", flush=True)
    # c3 (logged): each stage vector at each strength, first answer token vs nosteer
    c3 = {}
    for gg in grid(S):
        g1 = gen(S.run.steering(gg["conf"])(gids), n_tok=1)
        c3[gg["label"]] = dict(rel=round(gg["rel"], 4), first_token_flips=int(sum(x != y for x, y in zip(g1, g_none1))))
    res["c3"] = dict(rows=len(gids), arms=c3, note="logged only (not required)")
    print(f"QSET_GPU c3 {json.dumps(res['c3'])}", flush=True)
    pk = _peak_gb(b)
    res["c4"] = dict(peak_gb=None if pk is None else round(pk, 2), max_gb=a.qset_gc_max_gb,
                     ok=bool(pk is not None and pk <= a.qset_gc_max_gb),
                     note="the main runs use think_followups' measured batching (item 1 / 2b peak_mb ~6.6 GB)")
    ok &= res["c4"]["ok"]
    print(f"QSET_GPU c4 {json.dumps(res['c4'])}", flush=True)
    res["wall_s"] = round(time.time() - t0, 1)
    res["ok"] = bool(ok)
    print(f"QSET_GPU_DONE ok={res['ok']}", flush=True)
    return res


# ---------------------------------------------------------------------------------------------------------- report
def ref_on(S, split: str, off_acc: np.ndarray) -> dict:
    """The thinking-on reference row vs thinking-off (read only): at the matched cap (the arms' cap) and at
    thinking-on's own full cap (the spec's table)."""
    ids = S.run.ids(split)
    st = S.run.ro(split, "on")
    out = {}
    for name, cap in (("matched_cap", S.cm), ("full_cap", None)):
        acc = F.item_acc(st.records, ids, S.ns, cap)
        m = Q.flips(acc, off_acc)
        m.update(diff_vs_off=F.bootstrap_diff(acc, off_acc, S.nb, 0), cap=cap or "full")
        out[name] = m
    return out


def step_report(a, S) -> dict:
    load_fit(a, S)
    base_v, off_v = base_acc(S, "val")
    base_t, off_t = base_acc(S, "test")
    rows, miss = val_rows(S, strict=False)
    plan = test_plan(a, S, strict=False)
    gate_info = S.run.base_gate_info.get("val")
    val = []
    for r in rows:
        m = metrics(S, r, r["_acc"], off_v)
        val.append(dict(label=r["label"], arm=r["name"], kind=r["kind"], layer=r["layer"], strength=r["strength"],
                        alpha=r["alpha"], rel=r["rel"], gate_failed=F.gate_reasons(r, base_v, S.ratio), **m))
    picks, complete = {}, not miss
    for k, t in plan.items():
        p = t["pick"]
        e = dict(selection=t["info"], pick=None, test=None, pick_val_note=SEL_NOTE.format(n=len(t["rows"])))
        if p is not None:
            e["pick"] = dict(label=p["label"], arm=p["name"], layer=p["layer"], strength=p["strength"], rel=p["rel"],
                             alpha=p["alpha"], forced_smoke=t["forced"], val=metrics(S, p, p["_acc"], off_v))
            ids = S.run.ids("test")
            st = arm_store(S, "test", p["name"], ids, gated=False)
            if st is None:
                complete = False
            else:
                tr = F.arm_row(p["name"], st.records, ids, S.ns, S.cm)
                e["test"] = metrics(S, tr, F.item_acc(st.records, ids, S.ns, S.cm), off_t)
        else:
            e["test"] = dict(metrics(S, base_t, off_t, off_t), note="no edit: test = thinking-off (nothing generated)")
        if miss:
            e["selection"] = dict(t["info"], reason="val incomplete (missing arms): no selection")
        picks[k] = e
    fit = Q.public(S.fit)
    fit.pop("classes_used", None)
    res = dict(stage=STAGE, smoke=bool(a.smoke_items), single_sample_note=SINGLE, ratio_max=S.ratio, matched_cap=S.cm,
               n_boot=S.nb, n_val=len(S.run.ids("val")), n_test=len(S.run.ids("test")),
               off_files=dict(val=S.src.p("gens", "val_off.jsonl"), test=S.src.p("gens", "test_off.jsonl"),
                              scorer=("val: think_steer's val_off.jsonl rescored with the 800-token loop-gate rule "
                                      "(loop_gate.rescore_records, the val arms' scorer); test: test_off.jsonl at the "
                                      f"matched cap {S.cm} (the test arms' scorer)")),
               off=dict(val=base_v, test=base_t, val_gate=gate_info, val_metrics=metrics(S, base_v, off_v, off_v),
                        test_metrics=metrics(S, base_t, off_t, off_t)),
               thinking_on_reference=dict(val=ref_on(S, "val", off_v), test=ref_on(S, "test", off_t)),
               fit=fit, val_rows=val, picks=picks, missing_val=miss, complete=bool(complete),
               note=("ungated nudge alpha * v added at the answer-start position only (fu_mlx.AnswerStartAdd: the last "
                     "column of the prefill call holding the last prompt token; nothing at decode). Selection gate per vector on "
                     "val (no fallback); each pick once on test. Paired = item bootstrap of acc - thinking-off (95% "
                     "percentile CI, fu_core.bootstrap_diff, seed 0). gains = #(off wrong, arm right), losses = "
                     "#(off right, arm wrong), existence acc = (off right + gains) / n = the oracle classifier-gated "
                     "nudge. No random baselines (user decision 2026-12-04)."))
    C.atomic_write_json(S.dst.p("qset_nudge.json"), res)
    with open(S.dst.p("summary.md"), "w") as f:
        f.write(summary_md(res))
    print(f"QSET_REPORT complete={res['complete']} -> {S.dst.p('summary.md')}", flush=True)
    return res


def _f(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _ci(d):
    return "-" if not d else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def _md(x) -> str:
    return str(x).replace("|", "\\|")             # arm labels contain "|" (as|L11:...)


def _mrow(name, m, extra=""):
    return (f"| {_md(name)} | {m['n']} | {_f(m['acc'])} | {m['gains']} | {m['losses']} | {_f(m['existence_acc'])} | "
            f"{_f(m.get('mean_gen_tokens'), 0)} | {_f(m.get('loop_rate'))} | {_f(m.get('cap_hit_rate'))} | "
            f"{_ci(m.get('diff_vs_off'))} |{extra}")


HDR = ("| row | n | acc | gains | losses | existence acc | mean tok | loop | cap-hit | acc - off [95% CI] |",
       "|---|---|---|---|---|---|---|---|---|---|")


def summary_md(res: dict) -> str:
    o, fit = res["off"], res["fit"]
    L = ["# qset_nudge" + (" (SMOKE)" if res["smoke"] else ""), "", f"**{res['single_sample_note']}**", "", res["note"], "",
         f"Thinking-off: val {_f(o['val']['acc'])} (n {res['n_val']}), test {_f(o['test']['acc'])} (n {res['n_test']}). "
         f"Scorer: {res['off_files']['scorer']}. Files: `{res['off_files']['val']}`, `{res['off_files']['test']}`. "
         f"Selection gate: mean tokens <= {res['ratio_max']} x off, loop / cap-hit <= off's, strictly beat off.", "",
         "## Fit (fit split only)", "",
         "The nudged qhard vector is v_hard over EVERY hard fit item (deltas only); the table's v_hard column is the "
         "identity's term over the items with cached states (the same items as v_full).", "",
         f"Classes on all {fit['n_fit']} fit items: {json.dumps(fit['counts_all'])}; with cached states "
         f"({fit['n_states']}): {json.dumps(fit['counts_used'])}; dropped (no state): {json.dumps(fit['dropped_no_state'])}.",
         "", "| layer | mean ‖h_off‖ | ‖v_full‖ (rel) | ‖v_hard‖ (rel) | ‖mean d_all‖ (rel) | cos(v_hard, mean d_all) | "
             "cos(v_full, v_hard) | cos(v_full, term1) | identity max abs | NUDGED v_hard (every hard item): n, ‖·‖ (rel), "
             "cos(mean d_all) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for l, r in fit["layers"].items():
        va = r.get("v_hard_nudge") or {}
        L.append(f"| {l} | {r['h_norm_mean']:.2f} | {r['norm']['v_full']:.3f} ({r['rel']['v_full']:.3f}) | "
                 f"{r['norm']['v_hard']:.3f} ({r['rel']['v_hard']:.3f}) | {r['norm']['mean_delta_all']:.3f} "
                 f"({r['rel']['mean_delta_all']:.3f}) | {r['cos']['v_hard__mean_delta_all']:.4f} | "
                 f"{r['cos']['v_full__v_hard']:.4f} | {r['cos']['v_full__term1']:.4f} | {r['identity_max_abs']:.2e} | "
                 f"n {va.get('n', '-')}, {_f(va.get('norm'))} ({_f(va.get('rel'))}), {_f(va.get('cos_mean_delta_all'), 4)} |")
    L += ["", "## Test picks (one run each)", "", *HDR, _mrow("thinking-off (test)", o["test_metrics"])]
    for k, e in res["picks"].items():
        if e["pick"] is None and res["missing_val"]:
            L.append(_mrow(f"{k}: not selected (val incomplete)", e["test"]))
        elif e["pick"] is None:
            L.append(_mrow(f"{k}: none (no edit) -> thinking-off", e["test"]))
        else:
            p = e["pick"]
            nm = f"{k}: {p['label']} (rel {p['rel']:.3f})" + (" [SMOKE forced]" if p["forced_smoke"] else "")
            L.append(_mrow(nm, e["test"]) if e["test"] else f"| {_md(nm)} | (test run missing) |||||||||")
    L += ["", "## Val grid (every arm; gate scorer)", "", "*" + SEL_NOTE.format(n="the vector's") + ".*", "",
          HDR[0] + " rel | selection-gate cutoffs failed |", HDR[1] + "---|---|", _mrow("thinking-off (val, gate scorer)", o["val_metrics"], " - | - |")]
    for r in res["val_rows"]:
        L.append(_mrow(r["label"], r, f" {r['rel']:.3f} | {','.join(r['gate_failed']) or '-'} |"))
    for k, e in res["picks"].items():
        L.append(f"| selection {k}: {e['selection']['reason']} ({_md(e['pick']['label']) if e['pick'] else 'no edit'}) |"
                 + " |" * 11)
    if res["missing_val"]:
        L += ["", f"Missing val arms: {', '.join(res['missing_val'])}"]
    L += ["", "## Reference: thinking-on vs thinking-off (stored think_steer runs)", "", *HDR]
    for sp in ("val", "test"):
        for nm, m in res["thinking_on_reference"][sp].items():
            L.append(_mrow(f"{sp} thinking-on ({nm})", m))
    L += ["", f"complete: {res['complete']}"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------------ main
STEP_FN = dict(gpu_check=step_gpu_check, val=step_val, test=step_test)


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    S = setup(a, backend)
    if a.step in ("fit", "report"):
        if a.step == "fit":
            step_fit(a, S)
        else:
            step_report(a, S)
        print(f"QSET_DONE {a.step}", flush=True)
        return 0
    sfx = ".smoke" if a.smoke_items else ""
    led = K.Ledger(S.dst.p("ledgers", f"{a.step}{sfx}.jsonl"), tag=a.step)
    S.run.led = led
    t0 = time.time()
    res = STEP_FN[a.step](a, S, led)
    pk = S.run._b.peak_memory_mb() if (S.run._b is not None and hasattr(S.run._b, "peak_memory_mb")) else None
    res = dict(res or {}, step=a.step, complete=True, wall_s=round(time.time() - t0, 1), compute=led.to_json(),
               peak_mb=pk, model_loaded=S.run._b is not None)
    if a.step == "gpu_check":
        C.atomic_write_json(S.dst.p("gpu_check.json"), res)
        if not res.get("ok"):
            print("QSET_FAIL gpu_check not ok (see QSET_GPU lines)", flush=True)
            return 1
    else:
        C.atomic_write_json(S.dst.p(f"{a.step}_done{sfx}.json"), res)
    t = res["compute"]["totals"]
    print(f"QSET_COMPUTE {a.step} gpu_h={t['gpu_h']:.3f} wall_s={res['wall_s']} peak_mb={pk}", flush=True)
    print(f"QSET_DONE {a.step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
