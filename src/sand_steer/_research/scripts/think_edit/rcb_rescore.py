"""CPU re-scoring against the fully random baseline (stage random_config_baseline; user decisions 2026-12-03).

The fully random baseline (scripts/think_edit/random_config_baseline.py) = 5 draws, each a uniformly random
(layer, strength) from think_steer's CV search space with its own Gaussian direction at that config's displacement,
graded on val (800-token loop gate) and test. It REPLACES the L19 constant-vector controls as the shared random
baseline for every stage. This script re-scores every already-finished pick against it from SAVED generations
(no model, no GPU):

  headline   pick val / test accuracy  vs  random mean +- sd (sample sd, ddof=1, over the 5 draws' accuracies)
  secondary  paired beats_random(pick, the 5 draws) = te_shared_random.vs_random = think_core.beats_random (the exact
             function the `--random-baseline shared` switch uses), and the pick's stored per-pick / L19 verdict

Picks covered (each stage's out-root, <root>/<model>/<task>*, smoke dirs skipped):
  think_steer      the CV pick (step4.json test.const_arm): gens/{val,test}_<arm>.jsonl of the pair
  every other stage (think_edit e1-e4, ridge_edit, ridge_edit_all, onpolicy_edit, onpolicy_v, think_followups,
                   qk_backprop): every thinking-OFF TEST store in the stage's gens dirs that is not a random control
                   (steering type "random", a rand<k> / random<k> name or vector id), not a loop-gate confirm rerun
                   and not the off / on baseline. In these stages test generations exist only for picks and their
                   controls. Each is cross-referenced with the stage's result jsons (`in_result_json`: its arm name,
                   or the pick name it ends with, occurs as a string in a result json). Its val counterpart is the
                   val store of the same arm (hash suffix ignored) when one exists.
  --pick label=test.jsonl[,val.jsonl]   extra stores by hand.
Scorer: test = think_core.per_item / summarize at the pair's matched cap (every test_block's rule). Val = the
800-token loop-gate scorer: a gated store as stored (+ its false-alarm confirm rerun merged), an ungated store
(think_steer's val arms) re-scored with loop_gate.rescore_records (think_edit's reused-arm rule), so every val cell
uses the same scorer as the baseline's gated val draws. Incomplete stores (a running stage) are listed, not scored.

    python scripts/think_edit/rcb_rescore.py --pair outputs/think_steer/qwen3-1.7b/gsm8k \
        --rcb outputs/random_config_baseline/qwen3-1.7b/gsm8k
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import types
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "think"))
import think_core as C            # noqa: E402
import loop_gate as LG            # noqa: E402
import te_shared_random as SR     # noqa: E402

STAGE = "random_config_baseline"
DDOF = 1
STAGE_ROOTS = (("think_edit", "outputs/think_edit"), ("ridge_edit", "outputs/ridge_edit"),
               ("ridge_edit_all", "outputs/ridge_edit_all"), ("onpolicy_edit", "outputs/onpolicy_edit"),
               ("onpolicy_v", "outputs/onpolicy_v"), ("think_followups", "outputs/think_followups"),
               ("qk_backprop", "outputs/qk_backprop"))
GATE_DEFAULT = dict(at=800, n=20, min_repeats=3, confirm_max=2)       # think_edit's --loop-gate-* defaults
RAND_RE = re.compile(r"(^|[_:\"'])rand(om)?\d+([_:\"']|$)")
HASH_RE = re.compile(r"_[0-9a-f]{8}$")
SKIP_DIRS = {"cache", "lp", "queue_state", "jobs", "data", "tf", "tf_fit"}


def fail(msg: str):
    raise SystemExit(f"RCB_FAIL {msg}")


# ------------------------------------------------------------------------------------------------------- stores
def read_store(path: str) -> Tuple[dict, Dict[Tuple[str, int], dict]]:
    """Read-only parse of a RecordStore file (never written): header + records; a torn LAST line is ignored in memory
    (a store still being written), any other bad line fails."""
    head, recs = None, {}
    with open(path, "r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            if n >= len(lines) - 2:
                break
            fail(f"{path}: undecodable line {n + 1}")
        if "header" in o:
            head = o["header"]
        else:
            recs[(o["id"], int(o["sample"]))] = o
    if not isinstance(head, dict):
        fail(f"{path}: no arm header")
    return head, recs


def read_header(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            line = f.readline()
        h = json.loads(line).get("header") if line.endswith("\n") else None
        return h if isinstance(h, dict) else None
    except (OSError, json.JSONDecodeError, AttributeError):
        return None


def keys_of(ids: Sequence[str], n: int) -> List[Tuple[str, int]]:
    return [(i, s) for i in ids for s in range(int(n))]


CONFIRM_SUFFIXES = ("__lgconfirm", "_gc")      # think_edit.gated_run / think_followups.confirm_gate (also qk_backprop)


def is_confirm(stem: str, head: Optional[dict]) -> bool:
    st = (head or {}).get("steering") or {}
    return stem.endswith(CONFIRM_SUFFIXES) or bool(st.get("confirm_of")) or \
        st.get("type") == "think_followups_gate_confirm"


def confirm_path(path: str, head: dict) -> Optional[str]:
    """The false-alarm confirm store of a gated val arm: '<arm>__lgconfirm' (think_edit.gated_run, steering
    confirm_of) or '<arm>_gc' (think_followups.confirm_gate, steering of)."""
    stem = path[:-len(".jsonl")]
    for sfx in CONFIRM_SUFFIXES:
        if os.path.exists(stem + sfx + ".jsonl"):
            return stem + sfx + ".jsonl"
    d = os.path.dirname(path)
    for q in sorted(glob.glob(os.path.join(d, "val_*.jsonl"))):
        st = (read_header(q) or {}).get("steering") or {}
        if head.get("arm") is not None and (st.get("confirm_of") == head.get("arm") or st.get("of") == head.get("arm")):
            return q
    return None


def val_records(path: str, ids: Sequence[str], n: int, gate: dict, cap: int):
    """The val loop-gate scorer for a stored val arm -> (records, info). Gated store: as stored, flagged rows
    (record loop_gate) count as cap-length loops, 1..confirm_max flagged rows replaced by the confirm rerun. Ungated
    store: loop_gate.rescore_records (emulated on the stored tokens, same confirm rule)."""
    head, recs = read_store(path)
    keys = keys_of(ids, n)
    miss = [k for k in keys if k not in recs]
    if miss:
        return None, dict(incomplete=len(miss))
    st = head.get("steering") or {}
    if st.get("loop_gate"):
        g = dict(gate, **{k: st["loop_gate"][k] for k in ("at", "n", "min_repeats") if k in st["loop_gate"]})
        # the confirm decision is the stage's: over ALL of the store's rows (think_followups gates 400 val ids, the
        # pair's 150 are a subset); the merge then applies to the flagged rows among `ids`
        fl_all = LG.flagged_keys(recs, sorted(recs))
        fl = [k for k in fl_all if k in set(keys)]
        info = dict(gated=True, flagged=len(fl), flagged_store=len(fl_all), confirmed=False, settings=g)
        if fl and LG.confirm_rule(fl_all, g):
            cp = confirm_path(path, head)
            if cp is None:
                return None, dict(incomplete=len(fl), why="confirm rerun missing")
            _, crec = read_store(cp)
            if any(k not in crec for k in fl):
                return None, dict(incomplete=len(fl), why="confirm rerun incomplete")
            recs = LG.merge_confirmed(recs, crec, fl)
            info["confirmed"] = True
        return recs, info
    out, info = LG.rescore_records(recs, keys, gate, cap)
    return out, dict(info, gated=False)


def test_records(path: str, ids: Sequence[str], n: int):
    head, recs = read_store(path)
    miss = [k for k in keys_of(ids, n) if k not in recs]
    return (None, dict(incomplete=len(miss))) if miss else (recs, dict(head=head))


def mean_sd(xs: Sequence[float]) -> dict:
    x = np.asarray(xs, float)
    return dict(mean=float(x.mean()) if len(x) else None,
                sd=float(x.std(ddof=DDOF)) if len(x) > DDOF else None, ddof=DDOF, n=int(len(x)),
                scores=[float(v) for v in x])


def fmt_ms(m: dict, nd: int = 3) -> str:
    if m.get("mean") is None:
        return "-"
    return f"{m['mean']:.{nd}f} ± {m['sd']:.{nd}f}" if m.get("sd") is not None else f"{m['mean']:.{nd}f}"


# ------------------------------------------------------------------------------------------------------- the pair
def pair_ctx(pair: str):
    """A light think_steer Ctx (te_shared_random.load needs out / p / splits / cfg / gen_hash / cap_m)."""
    cfg = json.load(open(os.path.join(pair, "config.json")))
    splits = json.load(open(os.path.join(pair, "splits.json")))
    common = set(cfg["caps_off"]) & set(cfg["caps_on"])
    if not common:
        fail("pair config: no matched cap")
    src = types.SimpleNamespace(out=pair, cfg=cfg, splits=splits, gen_hash=C.config_hash(cfg), cap_m=int(max(common)))
    src.p = lambda *parts: os.path.join(pair, *parts)
    return src


def load_baseline(rcb: str, src, n_boot_default: int = 10000, allow_smoke: bool = False) -> dict:
    """The fully random baseline: its result json, the 5 TEST stores validated by te_shared_random.load (exactly the
    `--random-baseline shared --shared-random-gens` loader) and the gated val views."""
    rp = os.path.join(rcb, "random_config_baseline.json")
    if not os.path.exists(rp):
        fail(f"no {rp} (the random_config_baseline gen + report steps must have finished)")
    res = json.load(open(rp))
    if not res.get("complete") and not allow_smoke:
        fail(f"{rp} is not complete (smoke={res.get('smoke')}); --allow-smoke only for tests / smoke roots")
    n, cm = int(src.cfg["n_samples"]), int(src.cap_m)
    test_paths = [d["test_path"] for d in res["draws"]]
    val_paths = [d["val_path"] for d in res["draws"]]
    tids = res.get("test_ids") or src.splits["test"]
    vids = res.get("val_ids") or src.splits["val"]
    gate = res.get("loop_gate") or dict(GATE_DEFAULT)
    racc_t, tacc, sh = [], [], None
    if not res.get("smoke"):
        sh = SR.load(types.SimpleNamespace(shared_random_gens=",".join(test_paths)), src, n, cm)
        racc_t = [C.per_item(r["records"], tids, n, "correct", cm) for r in sh["runs"]]
    else:
        for p in test_paths:
            recs, info = test_records(p, tids, n)
            if recs is None:
                fail(f"{p}: incomplete")
            racc_t.append(C.per_item(recs, tids, n, "correct", cm))
    tacc = [float(np.mean(a)) for a in racc_t]
    vacc = []
    for p in val_paths:
        recs, info = val_records(p, vids, n, gate, cm)
        if recs is None:
            fail(f"{p}: incomplete val baseline store ({info})")
        vacc.append(C.summarize(recs, vids, n, cm)["acc"])
    return dict(result=rp, test_paths=test_paths, val_paths=val_paths, test_ids=tids, val_ids=vids, gate=gate,
                racc_test=racc_t, test=mean_sd(tacc), val=mean_sd(vacc), smoke=bool(res.get("smoke")),
                draws=[{k: d.get(k) for k in ("k", "layer", "strength", "arm")} for d in res["draws"]],
                shared_label=(sh or {}).get("label"))


# ------------------------------------------------------------------------------------------------------- discovery
def is_random(head: dict, stem: str) -> bool:
    st = head.get("steering") or {}
    if st.get("type") == "random":
        return True
    return bool(RAND_RE.search(stem) or RAND_RE.search(json.dumps(st, sort_keys=True, default=str)))


def strip_hash(stem: str) -> str:
    return HASH_RE.sub("", stem)


def json_strings(obj, out: set, depth: int = 0) -> None:
    if depth > 60:
        return
    if isinstance(obj, str):
        if len(obj) < 300:
            out.add(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            json_strings(v, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            json_strings(v, out, depth + 1)


def stage_dirs(root: str, model: str, task: str) -> List[str]:
    return sorted(d for d in glob.glob(os.path.join(root, model, task + "*"))
                  if os.path.isdir(d) and "smoke" not in os.path.basename(d))


def scan_stage(stage: str, sdir: str) -> Tuple[List[dict], List[str]]:
    """-> (candidate picks, result json paths) of one stage dir."""
    gens, jsons = [], []
    for dp, dn, fn in os.walk(sdir):
        dn[:] = [d for d in dn if d not in SKIP_DIRS and "smoke" not in d]
        if os.path.basename(dp) == "gens":
            gens.append(dp)
        for f in fn:
            if f.endswith(".json") and ".smoke." not in f and os.path.basename(dp) != "gens":
                p = os.path.join(dp, f)
                if os.path.getsize(p) < 64 << 20:
                    jsons.append(p)
    strings: set = set()
    for p in jsons:
        try:
            json_strings(json.load(open(p)), strings)
        except (OSError, json.JSONDecodeError):
            continue
    picks = []
    names_idx = arm_labels(sdir)
    for g in gens:
        vals = {}
        for vp in sorted(glob.glob(os.path.join(g, "val_*.jsonl"))):
            stem = os.path.basename(vp)[len("val_"):-len(".jsonl")]
            if is_confirm(stem, read_header(vp)):
                continue
            vals.setdefault(strip_hash(stem), []).append(vp)
        for tp in sorted(glob.glob(os.path.join(g, "test_*.jsonl"))):
            stem = os.path.basename(tp)[len("test_"):-len(".jsonl")]
            h = read_header(tp)
            if h is None or h.get("split") != "test" or h.get("mode") != "off":
                continue
            st = h.get("steering") or {}
            if stem in ("off", "on") or st.get("type") == "none" or is_confirm(stem, h):
                continue
            if is_random(h, stem):
                continue
            base = strip_hash(stem)
            arm = str(h.get("arm", stem))
            # exact names only: the arm / stem / un-hashed stem, or the pick name under a one-token experiment
            # prefix (think_edit arm 'e1_dim_raw' <- pick name 'dim_raw')
            names = {arm, stem, base} | {x.split("_", 1)[1] for x in (arm, base) if "_" in x}
            ref = bool(names & strings)
            exact = os.path.join(g, f"val_{stem}.jsonl")
            cands = vals.get(base, [])
            if os.path.exists(exact) and not is_confirm(stem, read_header(exact)):
                vp, vstat = exact, None
            elif len(cands) == 1:
                vp, vstat = cands[0], None
            else:                                 # rev 2 (audit S4): never guess between hash variants
                vp, vstat = None, ("ambiguous" if cands else None)
            nice = names_idx.get(arm) or names_idx.get(stem)
            lab = f"{stage}:{os.path.relpath(g, sdir)}:{base}" + (f" [{nice}]" if nice else "")
            picks.append(dict(stage=stage, label=lab, test_path=tp, val_path=vp, n_val_candidates=len(cands),
                              val_candidates=cands if vstat else None, val_match=vstat, in_result_json=ref))
    return picks, jsons


def arm_labels(sdir: str) -> Dict[str, str]:
    """Readable names of content-keyed arms (think_followups / qk_backprop 'fu_<hash>'): every arms_index.jsonl under
    the stage dir ({arm, label, conf} per line)."""
    out: Dict[str, str] = {}
    for dp, dn, fn in os.walk(sdir):
        dn[:] = [d for d in dn if d not in SKIP_DIRS and "smoke" not in d and d != "gens"]
        if "arms_index.jsonl" in fn:
            for line in open(os.path.join(dp, "arms_index.jsonl"), encoding="utf-8"):
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(o, dict) and o.get("arm") and o.get("label"):
                    out[str(o["arm"])] = str(o["label"])
    return out


def think_steer_pick(src) -> List[dict]:
    s4 = json.load(open(src.p("step4.json")))
    arm = (s4.get("test") or {}).get("const_arm") or s4["pick"]["arm"]
    vp = src.p("gens", f"val_{arm}.jsonl")
    return [dict(stage="think_steer", label=f"think_steer:CV pick {arm}", test_path=src.p("gens", f"test_{arm}.jsonl"),
                 val_path=vp if os.path.exists(vp) else None, n_val_candidates=1, in_result_json=True)]


# ------------------------------------------------------------------------------------------------------- scoring
def score_pick(p: dict, src, bl: dict, n_boot: int) -> dict:
    n, cm = int(src.cfg["n_samples"]), int(src.cap_m)
    row = dict(p)
    recs, info = test_records(p["test_path"], bl["test_ids"], n)
    if recs is None:
        row.update(status="incomplete test store", detail=info)
        return row
    acc = C.per_item(recs, bl["test_ids"], n, "correct", cm)
    sm = C.summarize(recs, bl["test_ids"], n, cm)
    vs = SR.vs_random(acc, bl["racc_test"], n_boot)
    row.update(status="ok", test_acc=sm["acc"], test=sm, test_minus_random_mean=sm["acc"] - bl["test"]["mean"],
               test_z_sd=((sm["acc"] - bl["test"]["mean"]) / bl["test"]["sd"]) if bl["test"].get("sd") else None,
               beats_fully_random=None if vs is None else vs["beats"],
               vs_fully_random=None if vs is None else dict(vs_mean=vs["vs_mean"], vs_each=vs["vs_each"]))
    if p.get("val_match") == "ambiguous":
        row["val_status"] = f"ambiguous ({len(p.get('val_candidates') or [])} val stores match; none used)"
    elif p.get("val_path"):
        vr, vinfo = val_records(p["val_path"], bl["val_ids"], n, bl["gate"], cm)
        if vr is None:
            row.update(val_status="incomplete", val_detail=vinfo)
        else:
            vs_ = C.summarize(vr, bl["val_ids"], n, cm)
            row.update(val_status="ok", val_acc=vs_["acc"], val_minus_random_mean=vs_["acc"] - bl["val"]["mean"],
                       val_gate=vinfo)
    else:
        row["val_status"] = "no val store"
    return row


def report_md(res: dict) -> str:
    bl = res["baseline"]
    L = [f"# Picks vs the fully random baseline ({len(bl['draws'])} draws: random layer x strength x direction)", "",
         f"Random baseline: val {fmt_ms(bl['val'])}, test {fmt_ms(bl['test'])} (mean ± sample sd, ddof={DDOF}, over "
         f"the draws' accuracies). Draw scores: val {', '.join(f'{x:.3f}' for x in bl['val']['scores'])}; test "
         f"{', '.join(f'{x:.3f}' for x in bl['test']['scores'])}.", "",
         "Val = 800-token loop-gate scorer for every cell (ungated stores re-scored); test at the matched cap. "
         "'beats (paired)' = think_core.beats_random vs the 5 draws (secondary).", "",
         "| stage | pick | val acc | val random mean ± sd | test acc | test random mean ± sd | test - random mean | "
         "beats (paired) | in result json |", "|---|---|---|---|---|---|---|---|---|"]
    for r in res["picks"]:
        if r["status"] != "ok":
            L.append(f"| {r['stage']} | {r['label']} | - | - | {r['status']} | - | - | - | {r['in_result_json']} |")
            continue
        va = f"{r['val_acc']:.3f}" if r.get("val_acc") is not None else r.get("val_status", "-")
        L.append(f"| {r['stage']} | {r['label']} | {va} | {fmt_ms(bl['val'])} | {r['test_acc']:.3f} | "
                 f"{fmt_ms(bl['test'])} | {r['test_minus_random_mean']:+.3f} | {r['beats_fully_random']} | "
                 f"{r['in_result_json']} |")
    if res.get("not_found"):
        L += ["", "Stages with no out-root / no pick test stores yet: " + ", ".join(res["not_found"])]
    L += ["", "Reports produced with the L19 shared baseline (think_steer random{0,1,2}_L19) or per-pick controls are "
          "superseded by this table for the random comparison (user decision 2026-12-03)."]
    return "\n".join(L) + "\n"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="outputs/think_steer/qwen3-1.7b/gsm8k")
    ap.add_argument("--rcb", default="outputs/random_config_baseline/qwen3-1.7b/gsm8k")
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--task", default="gsm8k")
    ap.add_argument("--stage-roots", default=",".join(f"{s}={r}" for s, r in STAGE_ROOTS),
                    help="comma list stage=out_root")
    ap.add_argument("--pick", action="append", default=[], help="label=test.jsonl[,val.jsonl] (repeatable)")
    ap.add_argument("--n-boot", type=int, default=0, help="0 = the pair's stage-4 n_boot (10000)")
    ap.add_argument("--out", default="", help="output stem (default <rcb>/rescore -> rescore.json / rescore.md)")
    ap.add_argument("--allow-smoke", action="store_true", help="tests / smoke roots only")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    src = pair_ctx(a.pair)
    nb = a.n_boot or int((json.load(open(src.p("step4.json"))).get("stage_config") or {}).get("n_boot", 10000))
    bl = load_baseline(a.rcb, src, allow_smoke=a.allow_smoke)
    picks, not_found, jsons = think_steer_pick(src), [], {}
    for tok in [t for t in a.stage_roots.split(",") if t.strip()]:
        stage, root = tok.split("=", 1)
        dirs = stage_dirs(root, a.model, a.task)
        got = 0
        for d in dirs:
            ps, js = scan_stage(stage, d)
            picks += ps
            got += len(ps)
            jsons[stage] = jsons.get(stage, []) + js
        if not got:
            not_found.append(stage)
    for tok in a.pick:
        lab, paths = tok.split("=", 1)
        tp, vp = (paths.split(",") + [None])[:2]
        picks.append(dict(stage="manual", label=lab, test_path=tp, val_path=vp, n_val_candidates=int(bool(vp)),
                          in_result_json=None))
    seen, uniq = set(), []
    for p in picks:
        k = os.path.realpath(p["test_path"])
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    rows = [score_pick(p, src, bl, nb) for p in uniq]
    res = dict(stage=STAGE, baseline={k: v for k, v in bl.items() if k != "racc_test"}, n_boot=nb, picks=rows,
               not_found=not_found, result_jsons={k: sorted(v) for k, v in jsons.items()},
               headline="pick val/test accuracy vs fully random mean ± sd (sample sd, ddof=1)")
    stem = a.out or os.path.join(a.rcb, "rescore")
    C.atomic_write_json(stem + ".json", res)
    with open(stem + ".md", "w") as f:
        f.write(report_md(res))
    for r in rows:
        if r["status"] == "ok":
            print(f"RCB_RESCORE {r['label']} test {r['test_acc']:.3f} vs random {fmt_ms(bl['test'])} "
                  f"val {r.get('val_acc') if r.get('val_acc') is None else round(r['val_acc'], 3)} vs random "
                  f"{fmt_ms(bl['val'])} beats_paired={r['beats_fully_random']}", flush=True)
        else:
            print(f"RCB_RESCORE {r['label']} {r['status']}", flush=True)
    print(f"RCB_RESCORE_DONE {len(rows)} picks -> {stem}.json / .md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
