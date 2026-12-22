"""SAND train / validate / test (paper Sec. 5 and App. "Selection Details"; protocol of sand_models/sand_models.py).

train     the GSM8K "pair" (think_steer setup only: fit / val / test splits 500 / 150 / 300, seed 0, prompt suffix,
          loop rule, gen seed 123 -- model independent), then sand_models steps
            preflight  CPU fact checks of the local snapshot (skippable: --skip-preflight)
            step0      thinking-off vs thinking-on gap (continue only if on - off >= 0.03, sm_core.step0_gate)
            fit        thinking-off on fit, thinking-on where off is wrong; hard = off wrong & on right;
                       v_hard[L] = mean over hard of h_L(on prompt + trace + </think>) - h_L(off prompt) at the
                       answer start (sand_models.step_fit, l.241-294; paper Eq. vhard)
validate  sand_models val (nudge grid layers x {raw, 0.2, 0.4} + the plain v = 0 second sample, one prefill per
          question) and select: the selection gate on the nudge alone ("nudge pick", sm_core.select_nudge) and the best SAND row
          strictly above plain-sample SAND ("SAND pick", sm_core.select_sand); exported as artifacts
          (artifacts/<model>/sand_pick, nudge_pick; sand_steer.artifacts)
test      --protocol deploy (default): the pick decoded ONCE on the test split by sand_steer.sand.runner in the chosen
          setting (--sand-mode cascade | live), engine (--engine paged | padded, default paged = QuickSAND) and KV cache
          (--kv-cache bf16 | 8bit | rot4, default bf16), memory-fit sized per pass;
          --protocol paper: sand_models test + report (every row decoded in full by the base engine, SAND and both
          accountings derived on CPU -- how the paper's stored rows were made).
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

from .. import artifacts, data, methods, paths, research

PAIR_MODEL = "qwen3-1.7b"          # sand_models uses the Qwen3-1.7B think_steer pair's splits for every model
PAIR_DIR = os.path.join(paths.OUT, "think_steer", PAIR_MODEL, "gsm8k")
SM_OUT = paths.stage_out("sand_models")


def sm_args(model: str, extra: Optional[List[str]] = None) -> List[str]:
    return ["--model", model, "--out-root", SM_OUT, "--pair-dir", PAIR_DIR, "--fit-data", paths.GSM8K_TRAIN,
            "--test-data", paths.GSM8K_TEST, "--post-step0-ack"] + list(extra or [])


def _run(module, argv, work, model, repo, dry):
    rc = research.run(module, argv, work, model=model, repo=repo, dry_run=dry)
    if rc != 0:
        raise SystemExit(f"SAND_FAIL step {module} {' '.join(argv[:2])} exited {rc}")


def ensure_pair(work: str, dry: bool = False) -> None:
    if not dry and not data.ready(work):
        raise SystemExit("SAND_FAIL data missing: run `sand-data` first")
    st = methods.STAGES["think_steer"]
    _run(st.module, st.base(PAIR_MODEL) + ["--stages", ""], work, PAIR_MODEL, None, dry)


def ensure_snapshot(repo: str, dry: bool = False) -> None:
    """The research steps read the LOCAL snapshot (local_files_only); download it once."""
    if dry:
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo)


def train(model: str, repo: str, work: str, extra: List[str], skip_preflight: bool = False, dry: bool = False):
    ensure_pair(work, dry)
    ensure_snapshot(repo, dry)
    steps = ([] if skip_preflight else ["preflight"]) + ["step0", "fit"]
    for s in steps:
        _run("sand_models", ["--step", s] + sm_args(model, extra), work, model, repo, dry)


def validate(model: str, repo: str, work: str, extra: List[str], dry: bool = False):
    for s in ("val", "select"):
        _run("sand_models", ["--step", s] + sm_args(model, extra), work, model, repo, dry)
    if not dry:
        export(model, repo, work)


def export(model: str, repo: str, work: str) -> dict:
    """val.json picks + vectors.npz -> nudge artifacts (sand_pick / nudge_pick)."""
    import numpy as np
    d = os.path.join(work, SM_OUT, model, "gsm8k")
    v = json.load(open(os.path.join(d, "val.json")))
    cap = json.load(open(os.path.join(d, "capture.json")))
    z = np.load(os.path.join(d, "vectors.npz"))
    G = {g["name"]: g for g in v["grid"]}
    out = {}
    for which in ("sand", "nudge"):
        name = v["picks"].get(which)
        if name is None:
            print(f"SAND_EXPORT {model}: no {which} pick on val (selection gate)", flush=True)
            continue
        g = G[name]
        vec = z[f"v_hard_L{g['layer']}"]
        if artifacts.vec_sha(vec) != cap["v_sha"][str(g["layer"])]:
            raise SystemExit("SAND_FAIL vectors.npz does not match capture.json")
        man = artifacts.save_nudge(os.path.join(work, paths.ARTIFACTS, model, f"{which}_pick"), vec, model, repo,
                                   g["layer"], g["strength"], g["alpha"],
                                   source=dict(stage="sand_models", val_key=artifacts.run_key(v["key"]), cfg=name),
                                   selected_by=f"{which} pick (selection gate, GSM8K val)")
        out[which] = man
        print(f"SAND_EXPORT {model} {which}_pick {name} alpha {g['alpha']:.4g} run_key {man['run_key']}", flush=True)
    return out


PAPER_SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits", "gsm8k.json")


def paper_splits(work: str) -> dict:
    """The paper's GSM8K split (the pair's splits.json, shipped as question ids), for runs without sand-train
    outputs. It indexes the jsonl files `sand-data` builds; their sha1 must equal the recorded ones."""
    import hashlib
    with open(PAPER_SPLITS) as fh:
        sp = json.load(fh)
    for key, rel in (("fit", paths.GSM8K_TRAIN), ("test", paths.GSM8K_TEST)):
        f = os.path.join(work, rel)
        if not os.path.exists(f):
            raise SystemExit("SAND_FAIL data missing: run `sand-data` first")
        with open(f, "rb") as fh:
            got = hashlib.sha1(fh.read()).hexdigest()
        if got != sp["data_sha1"][key]:
            raise SystemExit(f"SAND_FAIL {rel} differs from the data the paper's splits index (sha1 {got[:12]})")
    return sp


def split_ids(work: str, split: str) -> List[str]:
    """The pair's splits from sand-train if present, else the paper's shipped splits (identical for the paper's data)."""
    p = os.path.join(work, PAIR_DIR, "splits.json")
    sp = json.load(open(p)) if os.path.exists(p) else paper_splits(work)
    return list(sp[split])


def gsm8k_items(work: str) -> dict:
    from sand_steer import _research
    _research.activate()
    import tasks as T
    return {it["id"]: it for it in T.load_items("gsm8k", os.path.join(work, paths.GSM8K_TRAIN), "fitval")
            + T.load_items("gsm8k", os.path.join(work, paths.GSM8K_TEST), "test")}


def test_paper(model: str, repo: str, work: str, extra: List[str], dry: bool = False):
    for s in ("test", "report"):
        _run("sand_models", ["--step", s] + sm_args(model, extra), work, model, repo, dry)


def test_deploy(model: str, repo: str, work: str, mode: str, opts, pick: str = "sand", limit: int = 0,
                split: str = "test", artifact: Optional[str] = None) -> dict:
    from . import engines, runner
    art = artifacts.load_nudge(artifact or os.path.join(work, paths.ARTIFACTS, model, f"{pick}_pick"), model)
    ids = split_ids(work, split)
    if limit:
        ids = ids[:limit]
    from .. import registry
    engines.check_supported(registry.get(model).family, opts.engine, opts.kv_cache)     # before the model loads
    setup = runner.load_setup(model, repo, items=gsm8k_items(work))
    setup.val_gate = split == "val"
    opts = engines.for_split(opts, split)
    if opts.ladder and mode == "cascade":
        out = run_halves(setup, ids, art, opts, mode)
    else:
        out = runner.run(setup, ids, art, opts, mode=mode)
    summ = runner.summarize(out, ids)
    tm = runner.timing(out)
    res = dict(model=model, repo=repo, split=split, pick=pick, artifact_run_key=art["run_key"], layer=art["layer"],
               alpha=art["alpha"], mode=mode, engine=opts.engine, kv_cache=opts.kv_cache,
               halves=bool(opts.ladder and mode == "cascade"),
               policy=dict(park=opts.park, readmit=opts.readmit, fallback_order=opts.fallback_order) if opts.paged()
               else None, summary=summ, timing=tm, results=out["results"], stats=out["stats"])
    dst = os.path.join(work, paths.OUT, "sand", model, "gsm8k", f"{split}_{mode}_{opts.label()}_{pick}.json")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".tmp", "w") as f:
        json.dump(res, f, indent=1, default=str)
    os.replace(dst + ".tmp", dst)
    print(f"SAND_TEST {model} {mode} {opts.label()}: acc {summ['acc']:.3f} (off {summ['off_acc']:.3f}, diff "
          f"{summ['vs_off']['diff']:+.3f} [{summ['vs_off']['lo']:+.3f}, {summ['vs_off']['hi']:+.3f}]) fire "
          f"{summ['fire_rate']:.3f} casc tokens {summ['casc_tokens_mean']:.0f} wall {tm['wall_s']}s "
          f"{tm['tok_s']} tok/s -> {dst}", flush=True)
    return res


def halves(ids: List[str]):
    """The ladder's two halves: sorted(ids) split in the middle."""
    srt = sorted(ids)
    return srt[:len(srt) // 2], srt[len(srt) // 2:]


def run_halves(setup, ids: List[str], art: dict, opts, mode: str) -> dict:
    """The tab:speeda1 ladder protocol: the validation questions in two halves of the SORTED ids (sorted(ids)[:75] and
    [75:], as the research ladder split them), each its own cascade (drafts pass, then fallback pass); results merged, every pass's stats kept
    (stats keys <pass>_h1 / <pass>_h2), so runner.timing sums walls and tokens over both halves as the paper does."""
    from . import runner
    h1, h2 = halves(ids)
    res, rec, stats, wall = {}, {}, {}, 0.0
    for tag, half in (("h1", h1), ("h2", h2)):
        o = runner.run(setup, half, art, opts, mode=mode)
        res.update(o["results"])
        rec.update(o["records"])
        stats.update({f"{k}_{tag}": v for k, v in o["stats"].items()})
        wall += float(o["wall"])
    return dict(mode=mode, results=res, records=rec, stats=stats, wall=wall)


def speed_table(work: str, models: Optional[List[str]] = None, split: str = "val", mode: str = "cascade",
                pick: str = "sand") -> List[dict]:
    """The runtime table (engine x KV cache x model) from the stored deploy results of `sand-test --split val`."""
    import glob
    rows = []
    base = os.path.join(work, paths.OUT, "sand")
    if not os.path.isdir(base):
        return rows
    for m in sorted(models or os.listdir(base)):
        for f in sorted(glob.glob(os.path.join(base, m, "gsm8k", f"{split}_{mode}_*_{pick}.json"))):
            d = json.load(open(f))
            if "timing" not in d:
                continue
            s, t = d["summary"], d["timing"]
            rows.append(dict(model=m, engine=d.get("engine"), kv_cache=d.get("kv_cache"), n=s["n"], acc=s["acc"],
                             fire=s["fire_rate"], tokens=s["casc_tokens_mean"], tok_s=t["tok_s"], wall_s=t["wall_s"],
                             mx_peak_gib=t["mx_peak_gib"], kernels=",".join(t.get("kernels") or [])))
    return rows
