"""MATH-500 transfer evaluation (paper Sec. "SAND on MATH-500"; research stages sand_math500 / sand_math500_models).

Protocol (smath_core.py docstring and constants):
  * pure transfer: the nudge artifact fitted and selected on GSM8K is used frozen; nothing is fit or selected on MATH;
  * test ids: 300 of the 500 MATH-500 problems by the GSM8K split rule (smath_core.make_ids -> tasks.make_splits, seed
    0: sorted ids permuted by default_rng(1)); --levels restricts them (the paper's headline subset is levels 1-4,
    chosen after partial results had been seen -- say so when you report it);
  * caps: thinking-off 8,192, thinking-on 16,384 generated tokens; sampling and seed as on GSM8K;
  * grading (primary): Hendrycks MATH ``is_equiv`` on the last \\boxed{} (vendored, MIT; smath_core.grade /
    regrade), a cap hit is wrong; the drafts agree iff their raw boxed strings are equal (smath_core.agree_string,
    the GSM8K rule). The secondary grade (tasks.py's math500 scorer) is kept per record as ``correct_tasks``.
The dataset is read from the work directory's data/think/math500/test.jsonl (built by `sand-data` from the pinned
HuggingFaceH4/MATH-500 revision at run time); MATH train (probe pool of make_ids) from data/think/math/train.jsonl.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import artifacts, paths

CAP_OFF, CAP_ON = 8192, 16384


def load(work: str):
    from sand_steer import _research
    _research.activate()
    import tasks as T
    import smath_core as SMC
    test = T.load_items("math500", os.path.join(work, paths.MATH500_TEST), "test")
    train = T.load_items("math500", os.path.join(work, paths.MATH_TRAIN), "fitval")
    levels = {}
    with open(os.path.join(work, paths.MATH500_TEST)) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                levels[str(r["unique_id"])] = int(r["level"])
    return SMC, {it["id"]: it for it in test}, train, levels


def test_ids(work: str, n_test: int = 300, levels: Optional[Sequence[int]] = None) -> List[str]:
    SMC, items, train, lv = load(work)
    ids = SMC.make_ids(train, list(items.values()), n_test)
    if not ids["ok"]:
        raise SystemExit("SAND_FAIL MATH-500 ids: probe / test overlap")
    out = list(ids["test"])
    if levels:
        keep = set(int(x) for x in levels)
        out = [q for q in out if lv[q] in keep]
    if n_test == 300 and levels and sorted(set(int(x) for x in levels)) == [1, 2, 3, 4]:
        # the paper's headline subset: pinned by sand_math500_models (smm_core.IDS_L14_SHA1, sha1 of the 213 ids
        # joined by newlines in test300 order); a mismatch means the data or the split rule differs from the paper's
        import hashlib
        import smm_core as SMM
        got = hashlib.sha1("\n".join(out).encode()).hexdigest()
        if got != SMM.IDS_L14_SHA1:
            raise SystemExit(f"SAND_FAIL MATH-500 levels 1-4 ids differ from the paper's (sha1 {got} != "
                             f"{SMM.IDS_L14_SHA1}, n {len(out)})")
    return out


def evaluate(work: str, model: str, repo: str, artifact: str, mode: str, opts, n_test: int = 300,
             levels: Optional[Sequence[int]] = None, limit: int = 0, plain: bool = False,
             on_reference: bool = False, n_boot: int = 10000) -> dict:
    from .. import registry
    from ..sand import engines, runner
    engines.check_supported(registry.get(model).family, opts.engine, opts.kv_cache)     # before the model loads
    opts = engines.replace(opts, task="math500")
    SMC, items, _train, lv = load(work)
    import think_core as C
    ids = test_ids(work, n_test, levels)
    if limit:
        ids = ids[:limit]
    art = artifacts.load_nudge(artifact, model)
    setup = runner.load_setup(model, repo, task="math500", items=items, caps=dict(off=CAP_OFF, on=CAP_ON))
    setup.grader = SMC.regrade
    rows = {"SAND": runner.run(setup, ids, art, opts, mode=mode)}
    if plain:
        rows["SAND(plain v=0)"] = runner.run(setup, ids, artifacts.zero_nudge(model, art["layer"], len(art["vector"])),
                                             opts, mode=mode)
    out = dict(model=model, repo=repo, artifact_run_key=art["run_key"], mode=mode, engine=opts.engine,
               kv_cache=opts.kv_cache, n=len(ids),
               levels=sorted(set(levels)) if levels else [1, 2, 3, 4, 5], ids=ids, rows={})
    off_ok = {q: float(rows["SAND"]["results"][q]["off_correct"]) for q in ids}
    for name, r in rows.items():
        out["rows"][name] = summary = runner.summarize(r, ids, n_boot=n_boot)
        per_level = {}
        for L in sorted({lv[q] for q in ids}):
            sub = [q for q in ids if lv[q] == L]
            per_level[str(L)] = runner.summarize(r, sub, n_boot=n_boot)
        summary["per_level"] = per_level
        summary["results"] = r["results"]
        summary["timing"] = runner.timing(r)
    out["rows"]["thinking-off"] = dict(acc=float(np.mean(list(off_ok.values()))) if ids else None)
    if on_reference:
        recs = runner.decode_groups(setup, [[setup.row(q, "on")] for q in ids], None, opts, pass_name="fallback")
        on_ok = np.array([float(recs[q][0]["correct"]) for q in ids])
        offa = np.array([off_ok[q] for q in ids])
        sand = np.array([float(rows["SAND"]["results"][q]["correct"]) for q in ids])
        out["rows"]["thinking-on"] = dict(acc=float(on_ok.mean()), vs_off=C.bootstrap_diff(on_ok, offa, n_boot, 0),
                                          mean_tokens=float(np.mean([recs[q][0]["n_gen"] for q in ids])))
        out["rows"]["SAND"]["vs_on"] = C.bootstrap_diff(sand, on_ok, n_boot, 0)
    dst = os.path.join(work, paths.OUT, "sand_math500_eval", model,
                       f"math500_{mode}_{opts.label()}_{art['run_key']}_L{''.join(map(str, out['levels']))}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".tmp", "w") as f:
        json.dump(out, f, indent=1, default=str)
    os.replace(dst + ".tmp", dst)
    s = out["rows"]["SAND"]
    print(f"SAND_MATH500 {model} n {len(ids)} levels {out['levels']}: SAND {s['acc']:.3f} (off {s['off_acc']:.3f}) "
          f"fire {s['fire_rate']:.3f} casc tokens {s['casc_tokens_mean']:.0f} -> {dst}", flush=True)
    return out
