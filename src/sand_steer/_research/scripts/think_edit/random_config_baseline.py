"""random_config_baseline: a truly random baseline (user request 2026-12-03): "a randomly chosen layer + strength +
vector, repeated over n (something like 5) times, each graded on (val, test), and average performance + error bars".
It REPLACES think_steer's L19 random controls as the shared random baseline of every stage (user decision
2026-12-03): its TEST stores are think_steer-format random arm stores that `--random-baseline shared
--shared-random-gens <paths>` (te_shared_random) loads unchanged.

Pair, task, settings: Qwen3-1.7B / GSM8K thinking OFF on the think_steer pair (outputs/think_steer/<model>/<task>,
read only): the same val (150) / test (300) splits, sampling, caps, seeds policy, scorer, stop tokens
(think_edit.load_src + check_sampling preflight), think_steer.run_arm for every generation, the 800-token VAL loop
gate with the false-alarm confirm (think_edit.gated_run, the same function think_edit / ridge_edit use; test never
gated), and the steering mechanics of think_steer's constant-vector arms (think_steer.const_steering: AddVector at
the OUTPUT of decoder layer L, positions "generated").

Draws (k = 0..n-1, --rcb-seed, recorded in draws.json):
  config     rng = numpy default_rng(rcb_seed); per k: layer = uniform over the CV search's layers, then strength =
             uniform over its strengths (both read from the pair's step4.json: its select rows and stage_config;
             today {7,11,15,19} x {raw, 0.025, 0.05, 0.1, 0.2}). With replacement over configs.
  direction  think_core.random_directions(D, ||v_L||, 1, rcb_seed + 1 + k): a Gaussian direction with the norm of
             think_steer's own fit-mean vector v_L at that layer, applied with alpha = think_core.relative_alpha(s,
             v_L, mean ||h_L||) -- exactly how think_steer's random{k}_L19 arms are built, so the displacement
             alpha * ||u|| equals the CV arm const_L<L>_<s>'s: s * mean ||h|| (relative) or ||v_L|| ("raw"). Each
             draw is checked against step4.json's select row (alpha, vec_norm) before any model loads.
  seeds      rcb_seed 20261203 (config) and 20261204..20261208 (directions): distinct from every seed used so far
             (think_steer random_seed 1000-1002; the stages' random_seed + offsets, the largest being onpolicy_v's
             controls 1000 + 800 + 5000 * arm_seed + 1009 k + layer, about 143,900 at most); seeds < 10**6 refused.
Length batching (--length-batch-val/test) re-partitions the rows by predicted length and seeds each chunk in its own
namespace (think_steer._chunk_seed(..., split + '|lb', chunk)): the sampling DISTRIBUTION is think_steer's, the
per-row random streams differ from the L19 arms' and the picks' test runs (statistical comparability only).
Arms: rcb<k>_L<L>_<skey>; gens/val_<arm>.jsonl (gated; + __lgconfirm) and gens/test_<arm>.jsonl, header
steering = {type: "random", k, seed, layer, alpha, vec_norm, strength, draw_seed, baseline: "random_config_baseline",
vec_sha}.

Steps: draws (CPU: draw + check + log), gen (one model load: val then test per draw; resumable per row), report
(CPU) -> <rcb-out-root>/<model>/<task>/random_config_baseline.json + summary.md: per draw (layer, strength,
displacement, val acc, test acc, cap-hit / loop rates, tokens, loop-gate flags) and, for val and test separately,
the mean over the draws' accuracies +- the sample standard deviation (ddof=1) plus the individual scores (user
change 2026-12-03: no bootstrap CIs, no t-interval). `--step all` = draws + gen + report.

    python scripts/think_edit/random_config_baseline.py --model qwen3-1.7b --task gsm8k \\
        --fit-data data/think/gsm8k/train.jsonl --test-data data/think/gsm8k/test.jsonl --step all
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "think"))
import think_core as C            # noqa: E402
import think_steer as TS          # noqa: E402
import loop_gate as LG            # noqa: E402
import think_edit as TE           # noqa: E402  (load_src, check_sampling, get_backend, gated_run, loop_gate_cfg)
import rcb_rescore as RS          # noqa: E402  (read-only stores, the val gate scorer, mean +- sd)

RCB_VERSION = 1
STAGE = "random_config_baseline"
STEPS = ("draws", "gen", "report", "all")
DEFAULT_SEED = 20261203
MIN_SEED = 10 ** 6                # seeds used so far reach ~143,900 (onpolicy_v controls; audit S3)


def fail(msg: str):
    raise SystemExit(f"RCB_FAIL {msg}")


def build_parser():
    ap = TS.build_parser()                     # the think_steer pair's arguments (config.json must match)
    ap.description = __doc__
    g = ap.add_argument_group("random_config_baseline")
    g.add_argument("--step", required=True, choices=STEPS)
    g.add_argument("--rcb-out-root", default="outputs/random_config_baseline")
    g.add_argument("--n-draws", type=int, default=5)
    g.add_argument("--rcb-seed", type=int, default=DEFAULT_SEED)
    g.add_argument("--smoke-items", type=int, default=0,
                   help="GPU smoke only: the first N val / test ids (needs a non-default --rcb-out-root)")
    # think_edit's val loop gate flags, same names and defaults
    g.add_argument("--loop-gate-at", type=int, default=800)
    g.add_argument("--loop-gate-n", type=int, default=20)
    g.add_argument("--loop-gate-min-repeats", type=int, default=3)
    g.add_argument("--loop-gate-confirm-max", type=int, default=2)
    return ap


def skey(s) -> str:
    return TS._skey(s)


# ------------------------------------------------------------------------------------------------------- draws
def search_space(step4: dict) -> Tuple[List[int], list, Dict[Tuple[int, str], dict]]:
    """The CV search's space from the pair's step4.json: layers of its select rows x stage_config strengths."""
    strengths = list((step4.get("stage_config") or {}).get("strengths") or [])
    rows = {(int(r["layer"]), skey(r["strength"])): r for r in step4.get("select") or []}
    layers = sorted({l for l, _ in rows})
    if not strengths or not layers:
        fail("step4.json has no select grid")
    miss = [(l, skey(s)) for l in layers for s in strengths if (l, skey(s)) not in rows]
    if miss or len(rows) != len(layers) * len(strengths):
        fail(f"step4.json select grid is not layers x strengths (missing {miss})")
    return layers, strengths, rows


def draw_configs(seed: int, n: int, layers: List[int], strengths: list) -> List[dict]:
    """Reproducible (layer, strength) draws, with replacement; direction seed seed + 1 + k."""
    if n < 2:
        fail("--n-draws must be >= 2 (the sd needs two draws)")
    if seed < MIN_SEED:
        fail(f"--rcb-seed {seed} < {MIN_SEED} (collides with the seed range already used)")
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        l = int(layers[int(rng.integers(len(layers)))])
        s = strengths[int(rng.integers(len(strengths)))]
        out.append(dict(k=k, layer=l, strength=s, dir_seed=int(seed + 1 + k), arm=f"rcb{k}_L{l}_{skey(s)}"))
    return out


def build_vectors(fit: dict, draws: List[dict], rows: Dict[Tuple[int, str], dict]) -> List[Tuple[dict, np.ndarray]]:
    """Each draw's direction and alpha, built as think_steer stage 4 builds its random arms; checked against the CV
    arm of the same (layer, strength) in step4.json."""
    out = []
    for d in draws:
        l, s = d["layer"], d["strength"]
        v = fit["d"][l].mean(0)
        hn = float(np.mean(fit["hoff"][l]))
        alpha = C.relative_alpha(s, v, hn)
        vn = float(np.linalg.norm(v))
        r = rows[(l, skey(s))]
        if not (np.isclose(alpha, r["alpha"], rtol=1e-5, atol=0) and np.isclose(vn, r["vec_norm"], rtol=1e-5, atol=0)):
            fail(f"draw {d['k']} L{l} {skey(s)}: alpha {alpha} / ||v|| {vn} != step4.json {r['arm']} "
                 f"({r['alpha']} / {r['vec_norm']}): deltas_fit.npz and step4.json disagree")
        u = C.random_directions(len(v), vn, 1, d["dir_seed"])[0]
        un = float(np.linalg.norm(u))
        out.append((dict(d, alpha=float(alpha), vec_norm=un, mean_h_norm=hn, displacement=float(alpha * un),
                         cv_arm=r["arm"], cv_displacement=float(r["displacement"]), vec_sha=TE.vsha(u)), u))
    return out


def steering_spec(d: dict, seed: int) -> dict:
    return dict(type="random", k=int(d["k"]), seed=int(d["dir_seed"]), layer=int(d["layer"]), alpha=float(d["alpha"]),
                vec_norm=float(d["vec_norm"]), strength=d["strength"], draw_seed=int(seed), baseline=STAGE,
                vec_sha=d["vec_sha"])


# ------------------------------------------------------------------------------------------------------- setup
def out_dir(a, src) -> str:
    return os.path.join(a.rcb_out_root, a.model, os.path.basename(src.out))


def setup(a):
    if os.path.abspath(a.rcb_out_root) in {os.path.abspath(x) for x in (a.out_root, "outputs/think_steer",
                                                                         "outputs/think_edit")}:
        fail(f"--rcb-out-root {a.rcb_out_root} is another stage's out-root")
    if a.smoke_items and os.path.abspath(a.rcb_out_root) == os.path.abspath("outputs/random_config_baseline"):
        fail("--smoke-items needs its own --rcb-out-root (never the main one)")
    src = TE.load_src(a)
    samp = TE.check_sampling(a, src)
    gate = TE.loop_gate_cfg(a)
    if gate is None:
        fail("the 800-token val loop gate is part of this stage's protocol (--loop-gate-at 0 is refused)")
    d = out_dir(a, src)
    dst = TS.Ctx(a, src.cfg, d, src.items, src.splits)
    dst.sampling_preflight = samp
    os.makedirs(d, exist_ok=True)
    C.check_or_init_config(os.path.join(d, "pair_config.json"), TS.gen_config(src.cfg))
    return src, dst, gate


def ids_of(a, dst, split: str) -> List[str]:
    ids = list(dst.splits[split])
    return ids[:a.smoke_items] if a.smoke_items else ids


def settings(a, src, gate, layers, strengths) -> dict:
    return dict(version=RCB_VERSION, rcb_seed=a.rcb_seed, n_draws=a.n_draws, layers=layers, strengths=strengths,
                gen=src.gen_hash, smoke_items=a.smoke_items, loop_gate=gate)


def step_draws(a, src, dst, gate) -> List[Tuple[dict, np.ndarray]]:
    s4 = json.load(open(src.p("step4.json")))
    layers, strengths, rows = search_space(s4)
    draws = draw_configs(a.rcb_seed, a.n_draws, layers, strengths)
    vecs = build_vectors(TS.load_deltas(src, "fit"), draws, rows)
    st = settings(a, src, gate, layers, strengths)
    rec = dict(stage=STAGE, settings=st, draws=[d for d, _ in vecs],
               note="config draw: default_rng(rcb_seed), per draw layer then strength, uniform, with replacement; "
                    "direction: think_core.random_directions(D, ||v_L||, 1, dir_seed) with alpha = relative_alpha")
    p = dst.p("draws.json")
    if os.path.exists(p):
        old = json.load(open(p))
        if json.loads(C.canon(old)) != json.loads(C.canon(rec)):
            fail(f"{p} differs from this run's draws/settings (a different seed / grid / pair needs a new out-root)")
    else:
        C.atomic_write_json(p, rec)
    for d, _ in vecs:
        print(f"RCB_DRAW k={d['k']} layer={d['layer']} strength={d['strength']} dir_seed={d['dir_seed']} "
              f"alpha={d['alpha']:.6g} displacement={d['displacement']:.4f} (CV {d['cv_arm']} "
              f"{d['cv_displacement']:.4f}) vec_sha={d['vec_sha']}", flush=True)
    return vecs


def step_gen(a, src, dst, gate, vecs, backend=None) -> None:
    b = TE.get_backend(dst, backend)
    vids, tids = ids_of(a, dst, "val"), ids_of(a, dst, "test")
    tl = dst.p("timings.jsonl")
    for d, u in vecs:
        st = TS.const_steering(u, d["layer"], d["alpha"])(None)    # the think_steer const arm's Steering object
        spec = steering_spec(d, a.rcb_seed)
        for split, ids in (("val", vids), ("test", tids)):
            t0 = time.time()
            if split == "val" and gate is not None:
                vs = dict(spec, loop_gate=LG.arm_spec(gate))
                _, info = TE.gated_run(dst, b, d["arm"], "val", ids, vs, st, gate)
                print(f"RCB_LOOP_GATE {d['arm']} rows_flagged={info['flagged']}/{info['n_rows']} "
                      f"confirm={'yes' if info['confirmed'] else 'no'}", flush=True)
            else:
                TS.run_arm(dst, d["arm"], split, ids, False, spec, lambda rows: st, dst.cfg["caps_off"])
            with open(tl, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(arm=d["arm"], split=split, secs=round(time.time() - t0, 1), n=len(ids),
                                        time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
            print(f"RCB_GEN_DONE {split} {d['arm']} {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------------------------------------------- report
def _summ(recs, ids, n, cm) -> dict:
    s = C.summarize(recs, ids, n, cm)
    return {k: s[k] for k in ("n", "acc", "cap_hit_rate", "loop_rate", "no_answer_rate", "mean_gen_tokens",
                              "mean_answer_tokens", "emitted_think_rate")}


def secs(dst) -> Dict[Tuple[str, str], float]:
    out: Dict[Tuple[str, str], float] = {}
    p = dst.p("timings.jsonl")
    if os.path.exists(p):
        for line in open(p):
            if line.strip():
                o = json.loads(line)
                out[(o["arm"], o["split"])] = out.get((o["arm"], o["split"]), 0.0) + float(o["secs"])
    return out


def step_report(a, src, dst, gate) -> dict:
    p = dst.p("draws.json")
    if not os.path.exists(p):
        fail("no draws.json (run --step draws / gen first)")
    dj = json.load(open(p))
    n, cm = int(src.cfg["n_samples"]), int(src.cap_m)
    vids, tids = ids_of(a, dst, "val"), ids_of(a, dst, "test")
    g = gate
    tm = secs(dst)
    rows, done = [], True
    for d in dj["draws"]:
        vp, tp = dst.p("gens", f"val_{d['arm']}.jsonl"), dst.p("gens", f"test_{d['arm']}.jsonl")
        r = dict({k: d[k] for k in ("k", "layer", "strength", "dir_seed", "alpha", "vec_norm", "displacement",
                                    "cv_arm", "cv_displacement", "arm", "vec_sha")}, val_path=vp, test_path=tp)
        vr, vinfo = RS.val_records(vp, vids, n, g, cm) if os.path.exists(vp) else (None, dict(missing=True))
        tr, _ = RS.test_records(tp, tids, n) if os.path.exists(tp) else (None, None)
        r["val"] = None if vr is None else dict(_summ(vr, vids, n, cm), loop_gate=vinfo)
        r["test"] = None if tr is None else _summ(tr, tids, n, cm)
        r["gen_h"] = dict(val=round(tm.get((d["arm"], "val"), 0.0) / 3600, 4),
                          test=round(tm.get((d["arm"], "test"), 0.0) / 3600, 4))
        done &= vr is not None and tr is not None
        rows.append(r)
    agg = {sp: RS.mean_sd([r[sp]["acc"] for r in rows if r[sp] is not None]) for sp in ("val", "test")}
    # context (no CIs): thinking-off and think_steer's CV pick, val on the same gate scorer, test at the matched cap
    s4 = json.load(open(src.p("step4.json")))
    cv = s4["pick"]["arm"]
    ctx = {}
    for name, arm in (("thinking_off", "off"), ("cv_pick_" + cv, cv)):
        vr, _ = RS.val_records(src.p("gens", f"val_{arm}.jsonl"), vids, n, g, cm)
        tr, _ = RS.test_records(src.p("gens", f"test_{arm}.jsonl"), tids, n)
        ctx[name] = dict(val_acc=None if vr is None else C.summarize(vr, vids, n, cm)["acc"],
                         test_acc=None if tr is None else C.summarize(tr, tids, n, cm)["acc"])
    res = dict(stage=STAGE, complete=bool(done and not a.smoke_items), smoke=bool(a.smoke_items),
               settings=dj["settings"], matched_cap=cm, loop_gate=gate, val_ids=vids if a.smoke_items else None,
               test_ids=tids if a.smoke_items else None, draws=rows, val=agg["val"], test=agg["test"],
               error_bars="mean over the draws' accuracies +- sample standard deviation (ddof=1); no bootstrap / t CI "
                          "(user change 2026-12-03)",
               context=ctx, gen_h_total=round(sum(r["gen_h"]["val"] + r["gen_h"]["test"] for r in rows), 4),
               shared_random_gens=",".join(r["test_path"] for r in rows),
               shared_random_val_gens=",".join(r["val_path"] for r in rows))
    C.atomic_write_json(dst.p("random_config_baseline.json"), res)
    with open(dst.p("summary.md"), "w") as f:
        f.write(summary_md(res))
    print(f"RCB_RESULT val {RS.fmt_ms(agg['val'])} test {RS.fmt_ms(agg['test'])} (mean ± sd ddof=1, "
          f"{len(rows)} draws) complete={res['complete']}", flush=True)
    return res


def summary_md(res: dict) -> str:
    f3 = lambda x: "-" if x is None else f"{x:.3f}"       # noqa: E731
    L = ["# Fully random baseline (random layer x strength x direction)", "",
         f"Qwen3-1.7B GSM8K thinking off, think_steer pair; {len(res['draws'])} draws (seed "
         f"{res['settings']['rcb_seed']}); val = 800-token loop-gate scorer, test at cap {res['matched_cap']}.", "",
         f"* **val**: {RS.fmt_ms(res['val'])} (mean ± sample sd, ddof=1); scores "
         f"{', '.join(f'{x:.3f}' for x in res['val']['scores'])}",
         f"* **test**: {RS.fmt_ms(res['test'])} (mean ± sample sd, ddof=1); scores "
         f"{', '.join(f'{x:.3f}' for x in res['test']['scores'])}", "",
         "| draw | layer | strength | displacement | val acc | test acc | test cap-hit | test loop | test tokens | "
         "val gate flagged | gen h (val/test) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["draws"]:
        v, t = r["val"] or {}, r["test"] or {}
        L.append(f"| {r['k']} | {r['layer']} | {r['strength']} | {r['displacement']:.3f} | {f3(v.get('acc'))} | "
                 f"{f3(t.get('acc'))} | {f3(t.get('cap_hit_rate'))} | {f3(t.get('loop_rate'))} | "
                 f"{'-' if not t else round(t['mean_gen_tokens'])} | "
                 f"{(v.get('loop_gate') or {}).get('flagged', '-')} | {r['gen_h']['val']}/{r['gen_h']['test']} |")
    L += ["", "Context: " + "; ".join(f"{k} val {f3(c['val_acc'])} test {f3(c['test_acc'])}"
                                     for k, c in res["context"].items()), "",
          f"Shared baseline switch value: `--random-baseline shared --shared-random-gens {res['shared_random_gens']}`"]
    return "\n".join(L) + "\n"


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    src, dst, gate = setup(a)
    if a.step in ("draws", "gen", "all"):
        vecs = step_draws(a, src, dst, gate)
    if a.step in ("gen", "all"):
        step_gen(a, src, dst, gate, vecs, backend)
    if a.step in ("report", "gen", "all"):
        step_report(a, src, dst, gate)
    print(f"RCB_DONE {a.step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
