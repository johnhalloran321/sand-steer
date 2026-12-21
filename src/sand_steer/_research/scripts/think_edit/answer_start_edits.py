"""answer_start_edits (PRIORITY stage, user 2026-12-04): Qwen3-1.7B / GSM8K thinking OFF on the think_steer pair. Every
fitted edit so far was applied at EVERY generated position; think_steer's step-3 oracle worked at the ANSWER-START
position only (val 0.873 / 0.887 / 0.873 / 0.840 at L7 / 11 / 15 / 19 vs 0.527 / 0.067 / 0.367 / 0.693 at every generated
token; thinking-off 0.833). This stage re-runs the four best stored edits (no refit) applied ONLY at the answer-start
position = the last column of the prefill call that holds the last prompt token (phase "final"), nothing at decode:
think_steer's own "answer_start" definition (AnswerStartRowAdd / think_followups' AnswerStartAdd), te_answer_start.

  e1   think_edit E1 lp_barry pick lpb_L27_e0.1_k8_s0.2          (teacher-forced Barry LP, L27)
  rb   ridge_edit ridge_b pick br_l0.2_kfull_s4                (teacher-forced two-stage residual ridge, L27)
  op   onpolicy_edit op_ridge_last pick last_r0_d_l0.2_k64_s4  (on-policy ridge, L27)
  jlp  onpolicy_edit op_jlp pick opjlp_d2_e1_x2               (on-policy J-lens LP, 12 layers; each layer's part at
                                                                the answer start only)

Grid per edit (rev 2): the fitted push times m; e1 / rb / op (last layer) m in --ase-mults (default 1,2,4,8,16,32),
jlp (multi-layer) m in --ase-mults-multi (default 1,2,4,8). Val = the pair's 150 (800-token loop gate +
false-alarm confirm, think_edit.gated_run; scored with rcb_rescore.val_records, the same scorer for thinking-off);
selection = think_followups' selection gate (max val acc s.t. mean tokens <= 1.15 x thinking-off, loop and cap-hit rates <=
thinking-off's; must STRICTLY beat thinking-off, else "no edit"). Test = 300, once per edit pick (ungated). Every
generation through think_steer.run_arm (the pair's sampling, caps, seeds policy, scorer, stop tokens).

Steps (one model load each; `report` loads none):
  gpu_check  parity on the real model (numbers only): g1 generation (the "generated" objects == the original stages'
             objects; answer_start m=0 == nosteer; construction check: answer_start first token == every-position
             first token; real check (last-layer edits, m = 1 and the largest m, batch 1): a row whose first token
             equals nosteer's continues EXACTLY as nosteer, i.e. the edit is inactive at decode), g2 logits
             (answer_start == every-position at the answer start, bit-exact; the edit moves those logits at the
             largest m; per-m first-token top-1 flips / TV distance logged; last-layer edits: later logits == nosteer's,
             bit-exact; multi-layer: later logits closer to the answer-start-only teacher-forced reference than the
             every-position run's), g3 constant vector (AnswerStartEdit(ConstDelta) == fu_mlx.AnswerStartAdd ==
             think_steer.AnswerStartRowAdd, token-identical), g4 memory. -> gpu_check.json (ok)
  val        every (edit, m) on val (gated) -> val.json (selection gate per edit)
  test       each edit's pick on test (ungated), once -> test.json
  report     CPU: answer_start_edits.json + summary.md (vs thinking-off, vs the same edit at every position (stored),
             vs the shared fully random baseline (beats_random) + all 5 draws: mean +- sd, median, per-draw table)
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import onpolicy_edit as OPE      # noqa: E402  (imports ridge_edit, think_edit, think_steer, ...)
import te_answer_start as A      # noqa: E402

TE, TS, C, K, M, LG, RE = OPE.TE, OPE.TS, OPE.C, OPE.K, OPE.M, OPE.LG, OPE.RE
SK, RS, F = A.SK, A.RS, A.F
STEPS = ("gpu_check", "val", "test", "report")
fail = A.fail
MAIN_ROOT = "outputs/answer_start_edits"
EVERY_NOTE = ("vs every position = stored runs, different batching/seeds: reference only; the paired tests that "
              "count are vs thinking-off and vs the shared random baseline")
SEL_NOTE = ("the pick's val accuracy is SELECTION-BIASED (best of {n} arms under the selection gate; every arm re-samples, "
            "so a near-nosteer arm can beat thinking-off by noise): the honest comparisons are on test vs thinking-off "
            "and vs the shared random baseline")
RATIO_MAX = 1.15                 # selection gate: mean tokens <= 1.15 x thinking-off (think_followups / the pair's step 4)


def build_parser():
    ap = OPE.build_parser()
    ap.description = __doc__
    for act in ap._actions:
        if act.dest == "step":
            act.choices = STEPS
            act.help = "answer_start_edits step"
    g = ap.add_argument_group("answer_start_edits")
    g.add_argument("--ase-out-root", default=MAIN_ROOT)
    g.add_argument("--ase-rcb-root", default="outputs/random_config_baseline")
    g.add_argument("--ase-edits", default=",".join(A.EDIT_KEYS), help="which stored picks (e1, rb, op, jlp)")
    g.add_argument("--ase-mults", default=",".join(f"{m:g}" for m in A.DEFAULT_MULTS),
                   help="multipliers m of the LAST-LAYER edits' fitted push (e1, rb, op; LP scale / ridge strength x m)")
    g.add_argument("--ase-mults-multi", default=",".join(f"{m:g}" for m in A.DEFAULT_MULTS_MULTI),
                   help="multipliers m of the multi-layer edit (jlp)")
    for k in A.EDIT_KEYS:
        g.add_argument(f"--ase-{k}-pick", default=A.PICKS[k], help=f"the {k} pick this stage was commissioned for")
    g.add_argument("--ase-smoke-items", type=int, default=0,
                   help="GPU smoke only: the first N val / test ids (needs a non-default --ase-out-root)")
    g.add_argument("--ase-smoke-test-anyway", type=int, choices=(0, 1), default=0,
                   help="smoke only: an edit without a gate pick runs its first m on test (exercises the test path)")
    g.add_argument("--ase-gc-rows", type=int, default=4)
    g.add_argument("--ase-gc-tokens", type=int, default=32)
    g.add_argument("--ase-gc-logit-rows", type=int, default=2)
    g.add_argument("--ase-gc-layer", type=int, default=15,
                   help="g3: layer of the constant-vector parity (the oracle's mean fit delta there, alpha 1)")
    g.add_argument("--ase-gc-max-gb", type=float, default=10.5)
    return ap


class Setup:
    pass


def setup(a) -> Setup:
    S = Setup()
    S.src = TE.load_src(a)
    S.samp = TE.check_sampling(a, S.src)
    S.gate = TE.loop_gate_cfg(a)
    if S.gate is None:
        fail("the 800-token val loop gate is part of the protocol (--loop-gate-at 0 is refused)")
    S.edits = A.parse_edits(a.ase_edits)
    ml, mm = A.parse_mults(a.ase_mults), A.parse_mults(a.ase_mults_multi)
    if any(not (m > 0) for m in ml + mm):
        fail(f"--ase-mults / --ase-mults-multi: every m must be > 0 (m = 0 is the gpu_check's nosteer parity only)")
    S.mults = {k: (mm if k in A.MULTI_LAYER_KEYS else ml) for k in S.edits}      # rev 1 D1: per-edit grid
    S.dirs = dict(te=TE.te_dir(a, S.src), re=RE.rdir(a, S.src), op=OPE.odir(a, S.src))        # read only
    S.rcbd = os.path.join(a.ase_rcb_root, a.model, os.path.basename(S.src.out))                # read only
    out = os.path.join(a.ase_out_root, a.model, os.path.basename(S.src.out))
    others = {os.path.abspath(x) for x in (a.out_root, a.te_out_root, a.op_out_root, a.ridge_out_root, a.ase_rcb_root,
                                           "outputs/think_steer", "outputs/think_edit", "outputs/onpolicy_edit",
                                           "outputs/ridge_edit", "outputs/random_config_baseline",
                                           "outputs/stack_pilot", "outputs/noise_reg", "outputs/think_followups")}
    if os.path.abspath(a.ase_out_root) in others:
        fail(f"--ase-out-root {a.ase_out_root} is another stage's out-root")
    if a.ase_smoke_items and os.path.abspath(a.ase_out_root) == os.path.abspath(MAIN_ROOT):
        fail("--ase-smoke-items needs its own --ase-out-root (never the main one)")
    if a.ase_smoke_test_anyway and not a.ase_smoke_items:
        fail("--ase-smoke-test-anyway is a smoke-only flag")
    S.dst = TS.Ctx(a, S.src.cfg, out, S.src.items, S.src.splits)
    S.dst.sampling_preflight = S.samp
    os.makedirs(out, exist_ok=True)
    C.check_or_init_config(os.path.join(out, "pair_config.json"), TS.gen_config(S.src.cfg))
    n = a.ase_smoke_items
    S.vids = list(S.src.splits["val"])[:n] if n else list(S.src.splits["val"])
    S.tids = list(S.src.splits["test"])[:n] if n else list(S.src.splits["test"])
    S.n, S.cm, S.nb = int(S.src.cfg["n_samples"]), int(S.src.cap_m), int(S.src.cfg["n_boot"])
    S.ratio_max = float(S.src.cfg["token_ratio_max"])
    if S.ratio_max != RATIO_MAX:
        fail(f"token_ratio_max {S.ratio_max} != the selection gate's commissioned {RATIO_MAX}")
    return S


def load_edits(a, S, keys: Optional[List[str]] = None) -> Dict[str, tuple]:
    """{key: (row, info)}: each stored pick rebuilt and verified (te_answer_start.load_edit); the pick names are the
    commissioned ones (--ase-<key>-pick), anything missing or different fails loudly."""
    out = {}
    for k in keys or S.edits:
        row, info = A.load_edit(k, S.dirs, getattr(a, f"ase_{k}_pick"))
        print(f"ASE_EDIT {k} name={row['name']} kind={row['kind']} layers={A.edit_layers(row)} "
              f"{'scale' if row['kind'] == 'lp' else 'strength'}={row.get('scale', row.get('strength'))} sha={info['sha']} "
              f"stored val={info.get('val_acc')} test={info.get('test_acc')}", flush=True)
        out[k] = (row, info)
    return out


def gen_flags(a) -> dict:
    return {k: getattr(a, k, None) for k in ("off_completion_batch_size", "completion_batch_size", "prefill_batch_size",
                                              "length_batch_val", "length_batch_test", "length_short_batch",
                                              "length_long_batch", "tok_budget", "chunk_tokens")}


def gp(S, name: str, split: str) -> str:
    return S.dst.p("gens", f"{split}_{name}.jsonl")


def gen_split(a, S, b, run: dict, split: str, ids) -> dict:
    t0 = time.time()
    sts, taps = A.steering_parts(run["edit"], run["mode"])
    spec = dict(run["spec"])
    info = None
    with SK.installed(b, taps):
        if split == "val":
            spec["loop_gate"] = LG.arm_spec(S.gate)
            _, info = TE.gated_run(S.dst, b, run["name"], "val", ids, spec, sts, S.gate)
            print(f"ASE_LOOP_GATE {run['name']} rows_flagged={info['flagged']}/{info['n_rows']} "
                  f"confirm={'yes' if info['confirmed'] else 'no'}", flush=True)
        else:
            TS.run_arm(S.dst, run["name"], split, ids, False, spec, lambda rows: sts, S.dst.cfg["caps_off"])
    dt = time.time() - t0
    with open(S.dst.p("timings.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(run=run["name"], key=run["key"], mult=run["mult"], split=split, secs=round(dt, 1),
                                n=len(ids), gen_flags=gen_flags(a), time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
    print(f"ASE_GEN_DONE {split} {run['key']} m={run['mult']:g} {run['name']} {dt:.0f}s", flush=True)
    return dict(flagged=None if info is None else info["flagged"])


def cell(S, vp: Optional[str], tp: Optional[str]) -> dict:
    return SK.score_cell(vp, tp, S.vids, S.tids, S.n, S.gate, S.cm)


def base_off(S) -> dict:
    """Thinking-off (the pair's stores, read only) on the SAME scorers as the arms: val = the 800-token gate rule
    emulated on the stored tokens (rcb_rescore.val_records), test at the matched cap."""
    c = cell(S, S.src.p("gens", "val_off.jsonl"), S.src.p("gens", "test_off.jsonl"))
    if c["val"] is None:
        fail("thinking-off val store incomplete for the stage's val ids")
    return c


def selection(S, key: str, row: dict, off_val: dict, strict: bool = True) -> dict:
    """Selection gate over this edit's m grid (val, gate scorer). strict: every grid row must be complete."""
    rows, miss = [], []
    for i, m in enumerate(S.mults[key]):
        run = A.make_run(key, row, m)
        v = cell(S, gp(S, run["name"], "val"), None)["val"]
        r = A.sel_row(run["name"], v, i, m)
        if r is None:
            miss.append(run["name"])
            continue
        rows.append(r)
    if miss and strict:
        fail(f"edit {key}: val stores incomplete for {miss} (run the val step first)")
    base = A.sel_row("thinking_off", off_val, -1, 0.0)
    pick, info = A.select(rows, base, S.ratio_max)
    return dict(rows=rows, base=base, pick=pick, info=info, missing=miss)


def step_val(a, S, b, led) -> dict:
    E = load_edits(a, S)
    off = base_off(S)
    out = dict(stage=A.STAGE, step="val", mults=S.mults, edits={}, complete=False)
    for k in S.edits:
        row, info = E[k]
        for m in S.mults[k]:
            run = A.make_run(k, row, m)
            with led.stage(f"val.{k}.m{m:g}", "gpu"):
                gen_split(a, S, b, run, "val", S.vids)
        sel = selection(S, k, row, off["val"])
        out["edits"][k] = dict(name=row["name"], spec=A.edit_spec(row), sha=info["sha"], selection=sel)
        p = sel["pick"]
        print(f"ASE_SELECT {k} pick={'m=%g' % p['mult'] if p else 'none (no edit)'} reason={sel['info']['reason']} "
              f"rows={json.dumps([(r['mult'], round(r['acc'], 4), round(r['mean_gen_tokens'], 1)) for r in sel['rows']])} "
              f"off_acc={sel['base']['acc']:.4f}", flush=True)
        C.atomic_write_json(S.dst.p("val.json"), out)
    out["complete"] = True
    C.atomic_write_json(S.dst.p("val.json"), out)
    return dict(n_runs=sum(len(S.mults[k]) for k in S.edits))


def test_runs(a, S, E: dict, off: dict, strict: bool = True) -> Dict[str, dict]:
    """Each edit's test run (its gate pick; none -> no edit, nothing generated), selection recomputed from the val
    stores (the same rule as val.json)."""
    out = {}
    for k in S.edits:
        row, _ = E[k]
        sel = selection(S, k, row, off["val"], strict=strict)
        p = None if sel["missing"] else sel["pick"]
        forced = False
        if p is None and a.ase_smoke_test_anyway:
            p, forced = dict(mult=S.mults[k][0]), True
        out[k] = dict(selection=sel, run=None if p is None else A.make_run(k, row, p["mult"]), forced=forced)
    return out


def step_test(a, S, b, led) -> dict:
    E = load_edits(a, S)
    off = base_off(S)
    tr = test_runs(a, S, E, off)
    out = dict(stage=A.STAGE, step="test", edits={}, complete=False)
    for k in S.edits:
        run = tr[k]["run"]
        if run is None:
            out["edits"][k] = dict(pick=None, note="no m beat thinking-off on val under the selection gate: no edit (test = "
                                                   "thinking-off, nothing generated)")
            print(f"ASE_TEST {k} no pick (no edit)", flush=True)
        else:
            with led.stage(f"test.{k}.m{run['mult']:g}", "gpu"):
                gen_split(a, S, b, run, "test", S.tids)
            out["edits"][k] = dict(pick=dict(name=run["name"], mult=run["mult"], spec=run["spec"]),
                                   forced_smoke=tr[k]["forced"])
        C.atomic_write_json(S.dst.p("test.json"), out)
    out["complete"] = True
    C.atomic_write_json(S.dst.p("test.json"), out)
    return dict(n_test=sum(1 for k in S.edits if tr[k]["run"] is not None))


# ------------------------------------------------------------------------------------------------------ gpu check
def _peak_gb(b) -> Optional[float]:
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    mp = None
    try:
        mp = b.peak_memory_mb() / 1024.0 if hasattr(b, "peak_memory_mb") and b.peak_memory_mb() else None
    except Exception:                    # noqa: BLE001
        mp = None
    return max(rss, mp or 0.0)


def step_gpu_check(a, S, b, led) -> dict:
    """Numbers only (no prompt / answer text)."""
    from steering.backends.base import SamplingConfig
    from steering.interventions import Steering
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "think_followups"))
    import fu_mlx as FM
    res, ok = {}, True
    is_mlx = getattr(b, "name", "") == "mlx"
    E = load_edits(a, S)
    res["edits"] = {k: dict(spec=A.edit_spec(r), sha=i["sha"], stores=i["stores"]) for k, (r, i) in E.items()}
    L = b.num_layers - 1
    gids = list(S.src.splits["val"][:a.ase_gc_rows])
    cv = TS.convs(S.dst, gids, thinking_on=False)
    smp_ = dict(S.dst.cfg["sampling"]["off"])
    smp_.pop("presence_penalty", None)
    smp_.pop("repetition_penalty", None)

    def gen(sts=None, taps=(), n_tok=None, rows=None):
        smp = SamplingConfig(max_new_tokens=int(n_tok or a.ase_gc_tokens), seed=0, **smp_)
        rr = list(range(len(gids))) if rows is None else list(rows)
        with SK.installed(b, taps), TS.prompt_mode(b, False, S.dst.off_prefill):
            return [list(o.token_ids) for o in b.generate([cv[r] for r in rr], smp, steering=sts or None,
                                                          row_keys=[gids[r] for r in rr], show_progress=False)]
    t0 = time.time()
    g_none = gen()
    g_none1 = gen(n_tok=1)
    # ---- g1: generation
    g1 = dict(rows=len(gids), tokens=a.ase_gc_tokens, edits={})
    for k, (row, _) in E.items():
        if row["kind"] == "lp":                                   # think_edit.gen_arm's objects
            prov = M.LPDelta(row["u"], row["v"], row["scale"])
            orig = ([Steering(int(row["layer"]), M.GenEdit(provider=prov, positions="generated"))],
                    [(int(row["layer"]), prov.tap)])
        else:                                                     # ridge_edit.ridge_gen's objects
            provs, sts = RE.steering_for(row)
            orig = (sts, [(l, p_.tap) for l, p_ in provs.items() if p_.needs_tap])
        g_orig = gen(*orig)
        e1_ = A.scaled(row, 1.0)
        g_gen = gen(*A.steering_parts(e1_, "generated"))
        g_as0 = gen(*A.steering_parts(A.scaled(row, 0.0), "answer_start"))
        g_as = gen(*A.steering_parts(e1_, "answer_start"))
        g_as1 = gen(*A.steering_parts(e1_, "answer_start"), n_tok=1)
        g_gen1 = gen(*A.steering_parts(e1_, "generated"), n_tok=1)
        d = dict(generated_eq_original=g_gen == g_orig, answer_start_m0_eq_nosteer=g_as0 == g_none,
                 construction_first_token_eq_every_position=g_as1 == g_gen1,
                 first_token_differs_from_nosteer_rows=int(sum(x != y for x, y in zip(g_as1, g_none1))),
                 answer_start_differs_from_nosteer_rows=int(sum(x != y for x, y in zip(g_as, g_none))),
                 answer_start_differs_from_every_position_rows=int(sum(x != y for x, y in zip(g_as, g_gen))),
                 every_position_differs_from_nosteer_rows=int(sum(x != y for x, y in zip(g_gen, g_none))))
        # audit SF2: REAL generate path at decode for an edit that is ON (last-layer edits; batch 1 per row so no other
        # row's length can change the sampling layout): a row whose first token equals nosteer's must continue exactly
        # as nosteer (the edit fires at the answer start only, and a last-layer push there reaches only token 0)
        if A.edit_layers(row) == [L]:
            solo_none = [gen(rows=[r])[0] for r in range(len(gids))]
            dec = {}
            for mm in sorted({1.0, max(S.mults[k])}):
                sp_ = A.steering_parts(A.scaled(row, mm), "answer_start")
                n_same = n_eq = 0
                for r in range(len(gids)):
                    ga = gen(*sp_, rows=[r])[0]
                    if ga[:1] == solo_none[r][:1]:
                        n_same += 1
                        n_eq += int(ga == solo_none[r])
                dec[f"{mm:g}"] = dict(rows_same_first_token=n_same, rows_identical=n_eq)
            d["decode_inactive"] = dec
            d["decode_inactive_ok"] = bool(sum(x["rows_same_first_token"] for x in dec.values()) > 0 and
                                           all(x["rows_identical"] == x["rows_same_first_token"] for x in dec.values()))
        else:
            d["decode_inactive"] = "n/a (multi-layer: the push persists through the KV cache; see g2 tf reference)"
            d["decode_inactive_ok"] = True
        d["required_ok"] = bool(d["generated_eq_original"] and d["answer_start_m0_eq_nosteer"] and
                                d["construction_first_token_eq_every_position"] and d["decode_inactive_ok"])
        g1["edits"][k] = d
        ok &= d["required_ok"]
    g1["wall_s"] = round(time.time() - t0, 1)
    res["g1"] = g1
    print(f"ASE_GPU g1 {json.dumps(g1)}", flush=True)
    # ---- g2: logits at the answer start and after it (stepwise phases, forced continuation = nosteer's tokens)
    t0 = time.time()
    g2 = dict(rows=a.ase_gc_logit_rows, edits={})
    prompts = []
    for i in gids[:a.ase_gc_logit_rows]:
        with TS.prompt_mode(b, False, S.dst.off_prefill):
            prompts.append(list(b.chat_tokens(TS.convs(S.dst, [i], thinking_on=False)[0])))
    conts = [g_none[r][:a.ase_gc_tokens] for r in range(len(prompts))]
    base = [A.step_logits(b, p, c) for p, c in zip(prompts, conts)]
    for k, (row, _) in E.items():
        e1_ = A.scaled(row, 1.0)
        last_only = A.edit_layers(row) == [L]
        acc = dict(first_eq_every_position=True, first_moves=True, later_eq_nosteer=True, later_differs_every=False,
                   max_abs_first_vs_nosteer=0.0, max_abs_later_vs_nosteer=0.0, max_abs_later_vs_every=0.0)
        for p, c, lb in zip(prompts, conts, base):
            la = A.step_logits(b, p, c, *A.steering_parts(e1_, "answer_start"))
            lg = A.step_logits(b, p, c, *A.steering_parts(e1_, "generated"))
            acc["first_eq_every_position"] &= bool(np.array_equal(la[0], lg[0]))
            acc["first_moves"] &= bool(not np.array_equal(la[0], lb[0]))
            acc["max_abs_first_vs_nosteer"] = max(acc["max_abs_first_vs_nosteer"], float(np.max(np.abs(la[0] - lb[0]))))
            if len(c):
                acc["later_eq_nosteer"] &= bool(np.array_equal(la[1:], lb[1:]))
                acc["later_differs_every"] |= bool(not np.array_equal(la[1:], lg[1:]))
                acc["max_abs_later_vs_nosteer"] = max(acc["max_abs_later_vs_nosteer"], float(np.max(np.abs(la[1:] - lb[1:]))))
                acc["max_abs_later_vs_every"] = max(acc["max_abs_later_vs_every"], float(np.max(np.abs(la[1:] - lg[1:]))))
                if not last_only:          # review N3: a REAL check (the construction check is later_differs_every)
                    ref = A.tf_logits(b, p, c, e1_)
                    da, dg = float(np.max(np.abs(la[1:] - ref[1:]))), float(np.max(np.abs(lg[1:] - ref[1:])))
                    acc["max_abs_later_vs_tf_ref"] = max(acc.get("max_abs_later_vs_tf_ref", 0.0), da)
                    acc["max_abs_every_vs_tf_ref"] = max(acc.get("max_abs_every_vs_tf_ref", 0.0), dg)
                    acc["later_closer_to_tf_ref"] = acc.get("later_closer_to_tf_ref", True) and da < dg
                    del ref
            del la, lg
        acc["last_layer_only"] = last_only
        mmax = max(S.mults[k])                 # review S3: "moves" required at the grid's largest m (m = 1 only logged)
        per_m = {}                             # audit SF1: first answer token vs nosteer at every m (one final call)
        for mm in S.mults[k]:
            fl, tv, mv = 0, [], True
            for p, lb in zip(prompts, base):
                lm_ = A.step_logits(b, p, [], *A.steering_parts(A.scaled(row, mm), "answer_start"))[0]
                fl += int(int(np.argmax(lm_)) != int(np.argmax(lb[0])))
                tv.append(A.tv_distance(lm_, lb[0]))
                mv &= bool(not np.array_equal(lm_, lb[0]))
            per_m[f"{mm:g}"] = dict(top1_flips=fl, n_rows=len(prompts), mean_tv=float(np.mean(tv)),
                                    max_tv=float(np.max(tv)), moves_all_rows=mv)
        acc["first_token_per_m"] = per_m
        acc["first_moves_at_max_m"] = bool(per_m[f"{mmax:g}"]["moves_all_rows"])
        acc["max_m"] = mmax
        acc["construction_checks"] = ["later_differs_every"]      # passes by construction (decode push present / absent)
        req = ["first_eq_every_position", "first_moves_at_max_m"] + (["later_eq_nosteer"] if last_only else
                                                                     ["later_closer_to_tf_ref"])
        acc["required"] = req
        acc["required_ok"] = all(acc[x] for x in req)
        g2["edits"][k] = acc
        ok &= acc["required_ok"]
    del base
    g2["wall_s"] = round(time.time() - t0, 1)
    res["g2"] = g2
    print(f"ASE_GPU g2 {json.dumps(g2)}", flush=True)
    # ---- g3: constant vector: AnswerStartEdit(ConstDelta) == fu_mlx.AnswerStartAdd == think_steer.AnswerStartRowAdd
    fit = TS.load_deltas(S.src, "fit")
    l3 = int(a.ase_gc_layer)
    if l3 not in fit["layers"]:
        fail(f"--ase-gc-layer {l3} not in the pair's extraction layers {fit['layers']}")
    v = np.asarray(fit["d"][l3].mean(0), np.float32)
    g_mine = gen([Steering(l3, A.AnswerStartEdit(provider=M.ConstDelta(v, 1.0), positions="generated"))])
    g_fu = gen([Steering(l3, FM.AnswerStartAdd(v, 1.0, "generated"))])
    g_ts = gen([Steering(l3, TS.AnswerStartRowAdd({i: v for i in gids}, 1.0, "generated"))])
    g3 = dict(layer=l3, vec_norm=float(np.linalg.norm(v)), eq_fu_answer_start_add=g_mine == g_fu,
              eq_think_steer_answer_start_row_add=g_mine == g_ts, moves_rows=int(sum(x != y for x, y in zip(g_mine, g_none))))
    g3["required_ok"] = bool(g3["eq_fu_answer_start_add"] and g3["eq_think_steer_answer_start_row_add"] and
                             (g3["moves_rows"] > 0 or not is_mlx))
    ok &= g3["required_ok"]
    res["g3"] = g3
    print(f"ASE_GPU g3 {json.dumps(g3)}", flush=True)
    # ---- g4: memory
    pk = _peak_gb(b)
    kv_tok = 2 * b.num_layers * 8 * 128 * 2 / 2 ** 30         # Qwen3-1.7B: 8 KV heads x 128 dims, bf16 (GiB / token)
    g4 = dict(peak_gb=None if pk is None else round(pk, 2), max_gb=a.ase_gc_max_gb,
              kv_gib_long_batch=round(kv_tok * 6 * max(S.dst.cfg["caps_off"]), 2),
              kv_gib_short_batch=round(kv_tok * 32 * 0.25 * max(S.dst.cfg["caps_off"]), 2),
              note="the main runs use random_config_baseline's batching (measured memguard peak 11.0 GB); this check "
                   "does not exercise the caps")
    g4["mem_ok"] = bool(pk is not None and pk <= a.ase_gc_max_gb)
    ok &= g4["mem_ok"]
    res["g4"] = g4
    print(f"ASE_GPU g4 {json.dumps(g4)}", flush=True)
    res["ok"] = bool(ok)
    print(f"ASE_GPU_DONE ok={ok}", flush=True)
    return res


# ---------------------------------------------------------------------------------------------------------- report
def _f(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _diff(d):
    return "-" if not d else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def gen_hours(S) -> Dict[tuple, float]:
    out: Dict[tuple, float] = {}
    p = S.dst.p("timings.jsonl")
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                o = json.loads(line)
                k = (o["run"], o["split"])
                out[k] = out.get(k, 0.0) + float(o["secs"]) / 3600.0
    return out


def step_report(a, S) -> dict:
    E = load_edits(a, S)
    off = base_off(S)
    gh = gen_hours(S)
    tr = test_runs(a, S, E, off, strict=False)          # review S1: a partial val store never crashes the report
    rcb = A.rcb_table(S.rcbd, lambda vp, tp: cell(S, vp, tp))
    shared = TE.SR.is_shared(a)
    strip = lambda r: {k: v for k, v in r.items() if k != "test_acc_items"}      # noqa: E731
    edits = {}
    complete = shared and all(d["val"] is not None and d["test"] is not None for d in rcb["draws"])     # review S2
    for k in S.edits:
        row, info = E[k]
        every = cell(S, info["stores"]["val"], info["stores"]["test"])
        grid = []
        for i, m in enumerate(S.mults[k]):
            run = A.make_run(k, row, m)
            c = cell(S, gp(S, run["name"], "val"), None)
            grid.append(dict(mult=m, name=run["name"], val=c["val"], val_gate=c["val_gate"],
                             gate=None if c["val"] is None else F.gate_reasons(A.sel_row(run["name"], c["val"], i, m),
                                                                                A.sel_row("off", off["val"], -1, 0),
                                                                                S.ratio_max),
                             gen_h_val=round(gh.get((run["name"], "val"), 0.0), 4)))
        e = dict(label=A.LABELS[k], name=row["name"], spec=A.edit_spec(row), sha=info["sha"], grid=grid,
                 every_position=dict(stored_val_acc=info.get("val_acc"), stored_test_acc=info.get("test_acc"),
                                     stores=info["stores"], **strip(every)),
                 selection=None, pick=None, test=None, paired_test={})
        complete &= every["test_acc_items"] is not None and every["val"] is not None
        if tr[k]["selection"]["missing"]:
            complete = False
        sel = tr[k]["selection"]
        e["selection"] = dict(info=sel["info"], rows=sel["rows"], base=sel["base"], val_rows_full=sel["rows"],
                              pick_val_note=SEL_NOTE.format(n=len(S.mults[k])))
        run = tr[k]["run"]
        if run is not None:
            c = cell(S, None, gp(S, run["name"], "test"))
            e["pick"] = dict(mult=run["mult"], name=run["name"], forced_smoke=tr[k]["forced"])
            e["test"] = c["test"]
            e["gen_h_test"] = round(gh.get((run["name"], "test"), 0.0), 4)
            t = c["test_acc_items"]
            if t is None:
                complete = False
            else:
                e["paired_test"] = dict(vs_thinking_off=SK.paired(t, off["test_acc_items"], S.nb),
                                        vs_every_position_stored=SK.paired(t, every["test_acc_items"], S.nb))
                e["paired_test_note"] = EVERY_NOTE
                if shared:
                    sb = TE.SR.block(a, S.src, t, S.tids, S.n, S.cm, S.nb)
                    e["vs_random"] = sb["vs_random"]
                    e["shared_random"] = {kk: vv for kk, vv in sb["shared_random"].items() if kk != "racc"}
        else:
            e["test"] = dict(off["test"] or {}, note="no edit: test = thinking-off")
        edits[k] = e
    res = dict(stage=A.STAGE, smoke=bool(a.ase_smoke_items), mults=S.mults, every_position_note=EVERY_NOTE, matched_cap=S.cm, loop_gate=S.gate,
               ratio_max=S.ratio_max, n_val=len(S.vids), n_test=len(S.tids), n_boot=S.nb,
               off=dict(val=off["val"], test=off["test"]), edits=edits, random_baseline=rcb,
               random_baseline_shared=shared,
               note=("answer_start = the last column of the prefill call holding the last prompt token (phase 'final'), "
                     "nothing at decode (think_steer's answer_start). Selection = the selection gate on val (gate scorer); test once "
                     "per pick. Paired = think_core.bootstrap_diff on per-item test accuracy (95% percentile CI). The "
                     "stored every-position runs used their own stages' batching (bf16 results depend on batch shape) "
                     "and arm-keyed chunk seeds: item-paired, not on common random numbers. Last-layer edits (e1, rb, "
                     "op) at the answer start change ONLY the first answer token's distribution. After a memory-abort "
                     "retry a run's rows may mix batching regimes (timings.jsonl gen_flags records each run's flags). "
                     "complete requires every pick's test, every stored every-position cell, all random draws and the "
                     "shared beats-random block."),
               complete=bool(complete))
    C.atomic_write_json(S.dst.p("answer_start_edits.json"), res)
    with open(S.dst.p("summary.md"), "w") as f:
        f.write(summary_md(res))
    print(f"ASE_REPORT complete={res['complete']} -> {S.dst.p('summary.md')}", flush=True)
    return res


def summary_md(res: dict) -> str:
    o = res["off"]
    L = ["# answer_start_edits" + (" (SMOKE)" if res["smoke"] else ""), "",
         res["note"], "", "**Pick val acc is selection-biased** (best of up to 6 arms under the selection gate; every arm re-samples): "
         "the honest comparisons are on test vs thinking-off and vs the shared random baseline. Every val row is "
         "listed in the val grid below.", "",
         f"Thinking-off: val {_f((o['val'] or {}).get('acc'))} (gate scorer), test {_f((o['test'] or {}).get('acc'))} "
         f"(matched cap {res['matched_cap']}). Selection gate: mean tokens <= {res['ratio_max']} x off, loop / cap-hit <= off's, "
         "strictly beat off.", "", "## Test", "", f"*{EVERY_NOTE}.*", "",
         "| edit | pick m | val acc (selection-biased) | test acc | test loop | test cap-hit | test mean tok | vs thinking-off | "
         "every position (stored, reference only) test | vs every position (reference only) | vs random (mean of draws) | "
         "beats random |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in res["edits"].items():
        t, pt, ev = e.get("test") or {}, e.get("paired_test") or {}, e["every_position"]
        sel = e.get("selection") or {}
        pv = None
        if e.get("pick"):
            pv = next((r["acc"] for r in sel.get("rows", []) if r["mult"] == e["pick"]["mult"]), None)
        vr = e.get("vs_random") or {}
        vm = vr.get("vs_mean") if isinstance(vr, dict) else None
        L.append(f"| {k}: {e['name']} | {e['pick']['mult'] if e.get('pick') else 'none (no edit)'} | {_f(pv)} | "
                 f"{_f(t.get('acc'))} | {_f(t.get('loop_rate'))} | {_f(t.get('cap_hit_rate'))} | "
                 f"{_f(t.get('mean_gen_tokens'), 0)} | {_diff(pt.get('vs_thinking_off'))} | "
                 f"{_f((ev.get('test') or {}).get('acc'))} | {_diff(pt.get('vs_every_position_stored'))} | "
                 f"{_diff(vm) if isinstance(vm, dict) else '-'} | {vr.get('beats', '-') if vr else '-'} |")
    L += ["", "## Val grid (gate scorer)", "",
          "| edit | m | val acc | mean tok | loop | cap-hit | selection-gate cutoffs failed | gen h |", "|---|---|---|---|---|---|---|---|"]
    for k, e in res["edits"].items():
        ev = e["every_position"].get("val") or {}
        L.append(f"| {k} every position (stored) | 1 | {_f(ev.get('acc'))} | {_f(ev.get('mean_gen_tokens'), 0)} | "
                 f"{_f(ev.get('loop_rate'))} | {_f(ev.get('cap_hit_rate'))} | | |")
        for g in e["grid"]:
            v = g["val"] or {}
            L.append(f"| {k} answer_start | {g['mult']:g} | {_f(v.get('acc'))} | {_f(v.get('mean_gen_tokens'), 0)} | "
                     f"{_f(v.get('loop_rate'))} | {_f(v.get('cap_hit_rate'))} | {','.join(g['gate'] or []) or '-'} | "
                     f"{g['gen_h_val']} |")
        if e.get("selection"):
            L.append(f"| {k} selection | | {e['selection']['info']['reason']} | | | | | |")
    rb = res["random_baseline"]
    L += ["", "## Fully random baseline (random_config_baseline, all draws)", "",
          f"* val: {RS.fmt_ms(rb['val'])} (mean ± sd, ddof=1), median {_f(rb['val']['median'])}",
          f"* test: {RS.fmt_ms(rb['test'])} (mean ± sd, ddof=1), median {_f(rb['test']['median'])}", "",
          "| draw | layer | strength | displacement | val | test | test cap-hit | test loop |", "|---|---|---|---|---|---|---|---|"]
    for d in rb["draws"]:
        L.append(f"| {d['k']} | {d['layer']} | {d['strength']} | {d['displacement']:.3f} | {_f(d['val'])} | {_f(d['test'])} | "
                 f"{_f(d['test_cap_hit'])} | {_f(d['test_loop'])} |")
    if not res["random_baseline_shared"]:
        L += ["", "(beats-random not computed: run the report with --random-baseline shared --shared-random-gens ...)"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------------ main
STEP_FN = dict(gpu_check=step_gpu_check, val=step_val, test=step_test)


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    S = setup(a)
    if a.step == "report":
        step_report(a, S)
        print("ANSWER_START_EDITS_DONE report", flush=True)
        return 0
    sfx = ".smoke" if a.ase_smoke_items else ""
    led = K.Ledger(S.dst.p("ledgers", f"{a.step}{sfx}.jsonl"), tag=a.step)
    with led.stage(f"{a.step}.model_load", "gpu"):
        b = TE.get_backend(S.dst, backend)
    t0 = time.time()
    res = STEP_FN[a.step](a, S, b, led)
    res = dict(res or {}, step=a.step, complete=True, wall_s=round(time.time() - t0, 1), compute=led.to_json(),
               gen_flags=gen_flags(a))
    if a.step == "gpu_check":
        C.atomic_write_json(S.dst.p("gpu_check.json"), res)
        if not res.get("ok"):
            print("ANSWER_START_EDITS_FAIL gpu_check not ok (see ASE_GPU lines)", flush=True)
            return 1
    else:
        C.atomic_write_json(S.dst.p(f"{a.step}_done{sfx}.json"), res)
    t = res["compute"]["totals"]
    print(f"ASE_COMPUTE {a.step} gpu_h={t['gpu_h']:.3f} wall_s={res['wall_s']}", flush=True)
    print(f"ANSWER_START_EDITS_DONE {a.step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
