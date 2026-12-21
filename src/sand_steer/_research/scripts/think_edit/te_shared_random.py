"""Shared random baseline (stage shared_random; user decision 2026-12-03).

"We don't need the random run for every method. We just need to compare to one random": the random controls of the
reference row "One constant vector, picked on validation" (think_steer's CV pick at layer 19), whose random-direction
TEST runs already exist in the think_steer pair (gens/test_random{0,1,2}_L19.jsonl, listed in step4.json
test.random_arms). With `--random-baseline shared` a stage generates NO per-pick random controls (nor any work done only
for them, e.g. onpolicy_v's control calibration) and reports "pick vs the shared random baseline": the SAME
think_core.beats_random (paired bootstrap CI vs every random run and vs their item-wise mean) with racc = the shared
runs' per-item correctness at the matched cap (think_core.per_item, the rule every test_block uses).

Default `--random-baseline per_pick` = today's behaviour. Both flags use default=argparse.SUPPRESS (as length_batching):
without them the argument namespace, and so every settings hash built from vars(a), is byte-identical to before; with
them, ARG_KEYS are excluded from every step / item settings hash (runtime only), so a step finished in per-pick mode
keeps its run key and resumes as finished.

The shared files are checked before use (SHARED_RANDOM_FAIL otherwise): each is a think_steer TEST, thinking-OFF,
type=random arm store of THIS pair (header config == the pair's gen hash, sampling == the pair's thinking-off
sampling); its (id, sample) keys are exactly the pair's test split x n_samples; the matched cap is its generation cap
or a derived cap present on every record; the stage's test ids are all in it; the files are distinct runs (seeds).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import think_core as C

MODES = ("per_pick", "shared")
ARG_KEYS = ("random_baseline", "shared_random_gens")     # runtime only: never part of a settings hash


def fail(msg: str):
    raise SystemExit(f"SHARED_RANDOM_FAIL {msg}")


def add_args(ap: argparse.ArgumentParser) -> argparse.ArgumentParser:
    g = ap.add_argument_group("shared random baseline (stage shared_random)")
    g.add_argument("--random-baseline", choices=MODES, default=argparse.SUPPRESS,
                   help="per_pick (default): n norm-matched random controls generated per pick on test. shared: none "
                        "generated; beats-random vs the shared think_steer random runs (--shared-random-gens)")
    g.add_argument("--shared-random-gens", default=argparse.SUPPRESS,
                   help="shared mode: comma-separated think_steer random TEST stores (default: the pair's "
                        "step4.json test.random_arms, i.e. gens/test_random{0,1,2}_L19.jsonl)")
    return ap


SHARED_LABEL = "vs shared random baseline (L19 constant vector, 3 draws)"
SHARED_NOTE = ("Shared random baseline (--random-baseline shared; user decision 2026-12-03): rows tagged '" + SHARED_LABEL
               + "' compare the pick with think_steer's random-direction TEST runs of its CV constant-vector pick "
               "(gens/test_random{0,1,2}_L19.jsonl), with the same paired bootstrap (think_core.beats_random). These "
               "controls are NOT norm- or push-matched to the pick, and the SAME 3 draws serve every pick, so "
               "beats-random calls across arms and stages are correlated. 'random acc' = the shared runs' accuracies.")


# random_config_baseline (user decision 2026-12-03): the fully random baseline (random layer x strength x direction,
# scripts/think_edit/random_config_baseline.py) REPLACES the L19 runs as the shared baseline. Its TEST stores carry
# steering.baseline == RCB_BASELINE; load() then sets the label / note below (module state of this process, so the
# report tables of a stage that loaded the shared runs say which baseline they used). Default = the L19 text above.
RCB_BASELINE = "random_config_baseline"
RCB_LABEL = "vs fully random baseline (random layer x strength x direction, {n} draws)"
RCB_NOTE = ("Fully random baseline (--random-baseline shared; user decision 2026-12-03): rows tagged '{label}' compare "
            "the pick with the random_config_baseline TEST runs: each draw a uniformly random (layer, strength) from "
            "think_steer's CV search space (layers {layers}) with its own Gaussian direction at that config's "
            "displacement, with the same paired bootstrap (think_core.beats_random). The SAME draws serve every pick, "
            "so beats-random calls across arms and stages are correlated. 'random acc' = the draws' accuracies; the "
            "headline comparison (pick vs random mean +- sd) is in outputs/random_config_baseline/.../rescore.md.")
_ACTIVE: Dict[str, str] = {}


def _label_note(heads: Sequence[dict]) -> Tuple[str, str]:
    """(label, note) for the loaded shared runs: the fully random baseline iff every run is one of its draws, the
    L19 text iff none is; a mix fails."""
    rcb = [((h.get("steering") or {}).get("baseline") == RCB_BASELINE) for h in heads]
    if any(rcb) and not all(rcb):
        fail("the shared runs mix fully random baseline draws and other random runs")
    if heads and all(rcb):
        lab = RCB_LABEL.format(n=len(heads))
        lay = sorted({(h.get("steering") or {}).get("layer") for h in heads}, key=str)
        return lab, RCB_NOTE.format(label=lab, layers=lay)
    return SHARED_LABEL, SHARED_NOTE


def tag(x) -> str:
    """Report-cell suffix for a test block / report row in shared mode ('' otherwise): the row's own shared_random
    label when it carries one, else the label of the shared runs this process loaded, else the L19 label."""
    x = x or {}
    if x.get("random_baseline") != "shared":
        return ""
    lab = (x.get("shared_random") or {}).get("label") or _ACTIVE.get("label") or SHARED_LABEL
    return f" ({lab})"


def md_note(rows) -> List[str]:
    """Lines to append under a report table when any of its rows is in shared mode."""
    sh = [r for r in rows if (r or {}).get("random_baseline") == "shared"]
    if not sh:
        return []
    # rev 2 (audit S6): the rows' own baseline first (a report-only process may never call load()), then the runs this
    # process loaded, then the L19 note
    own = [(r.get("shared_random") or {}) for r in sh]
    if any(o.get("baseline") == RCB_BASELINE for o in own):
        lab = next(o.get("label") for o in own if o.get("baseline") == RCB_BASELINE)
        lay = next(o.get("layers") for o in own if o.get("baseline") == RCB_BASELINE)
        return ["", RCB_NOTE.format(label=lab, layers=lay)]
    if any(o.get("label") for o in own):
        return ["", SHARED_NOTE]
    return ["", _ACTIVE.get("note") or SHARED_NOTE]


def mode(a) -> str:
    return getattr(a, "random_baseline", "per_pick")


def is_shared(a) -> bool:
    return mode(a) == "shared"


def n_random(a, n: int) -> int:
    """Per-pick random controls to generate: 0 in shared mode."""
    return 0 if is_shared(a) else int(n)


def vs_random(acc, racc: Sequence, n_boot: int) -> Optional[dict]:
    """think_core.beats_random, or None when there is no random run (n = 0: beats_random would raise)."""
    if len(racc) == 0:
        return None
    return C.beats_random(acc, racc, n_boot)


def file_sha1(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def resolve_paths(a, src) -> List[str]:
    given = str(getattr(a, "shared_random_gens", "") or "")
    paths = [p.strip() for p in given.split(",") if p.strip()]
    if not paths:
        s4p = src.p("step4.json")
        if not os.path.exists(s4p):
            fail(f"no --shared-random-gens and no think_steer step4.json at {s4p}")
        arms = (json.load(open(s4p)).get("test") or {}).get("random_arms") or []
        paths = [src.p("gens", f"test_{x}.jsonl") for x in arms]
    if not paths:
        fail("no shared random runs (empty --shared-random-gens and step4.json test.random_arms)")
    if len({os.path.realpath(p) for p in paths}) != len(paths):
        fail(f"duplicate shared random paths: {paths}")
    return paths


def _read(path: str):
    """Strict read of a finished think_steer RecordStore (never written): a header line, then records. A torn or
    undecodable line fails (the shared runs are finished files)."""
    if not os.path.exists(path):
        fail(f"shared random run missing: {path}")
    head, recs, dup = None, {}, 0
    with open(path, "r", encoding="utf-8") as f:
        for n, line in enumerate(f):
            if not line.strip():
                continue
            if not line.endswith("\n"):
                fail(f"{path}: torn last line (file still being written?)")
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                fail(f"{path}: undecodable line {n + 1}")
            if "header" in obj:
                if head is not None or recs:
                    fail(f"{path}: header not on the first line")
                head = obj["header"]
                continue
            k = (obj["id"], int(obj["sample"]))
            dup += k in recs
            recs[k] = obj                       # last wins (think_core.RecordStore / ROStore convention)
    if not isinstance(head, dict):
        fail(f"{path}: no arm header")
    return head, recs, dup


def load(a, src, n_samples: int, cap: int) -> dict:
    """The shared random runs, validated against the pair `src` (a think_steer Ctx), n_samples and the matched cap."""
    paths = resolve_paths(a, src)
    want = {(i, s) for i in src.splits["test"] for s in range(int(n_samples))}
    off = src.cfg["sampling"]["off"]
    runs, seeds, layers, heads = [], set(), set(), []
    for p in paths:
        h, recs, dup = _read(p)
        st = h.get("steering") or {}
        probs = []
        if h.get("split") != "test":
            probs.append(f"split {h.get('split')!r} != 'test'")
        if h.get("mode") != "off":
            probs.append(f"mode {h.get('mode')!r} != 'off'")
        if st.get("type") != "random":
            probs.append(f"steering type {st.get('type')!r} != 'random'")
        if h.get("config") != src.gen_hash:
            probs.append(f"gen config {h.get('config')} != the pair's {src.gen_hash} (another pair / settings)")
        if h.get("sampling") != off:
            probs.append(f"sampling {h.get('sampling')} != the pair's thinking-off sampling {off}")
        keys = set(recs)
        if keys != want:
            miss, extra = want - keys, keys - want
            probs.append(f"(id, sample) keys != the pair's test split x {n_samples} samples "
                         f"({len(miss)} missing, {len(extra)} extra)")
        if int(cap) != int(h.get("cap", -1)):
            if int(cap) not in [int(x) for x in h.get("derived_caps", [])]:
                probs.append(f"matched cap {cap} is neither the run's cap {h.get('cap')} nor a derived cap")
            elif any(str(cap) not in r.get("caps", {}) for r in recs.values()):
                probs.append(f"derived cap {cap} missing on some records")
        if probs:
            fail(f"{p}: " + "; ".join(probs))
        sd = (st.get("seed"), st.get("k"))
        if sd in seeds:
            fail(f"{p}: the same random draw (seed, k) = {sd} as another shared run")
        seeds.add(sd)
        layers.add(st.get("layer"))
        heads.append(h)
        runs.append(dict(path=p, sha1=file_sha1(p), arm=h.get("arm"), layer=st.get("layer"), seed=st.get("seed"),
                         k=st.get("k"), alpha=st.get("alpha"), vec_norm=st.get("vec_norm"), duplicate_lines=int(dup),
                         records=recs))
    label, note = _label_note(heads)
    _ACTIVE.update(label=label, note=note)
    return dict(runs=runs, cap=int(cap), n_samples=int(n_samples), layers=sorted(layers, key=str), label=label,
                note=note, baseline=RCB_BASELINE if label != SHARED_LABEL else "think_steer_L19")


def block(a, src, acc, ids: Sequence[str], n_samples: int, cap: int, n_boot: int) -> dict:
    """pick vs the shared random baseline. acc = the pick's per-item correctness on `ids` (the stage's test ids, in
    order) at `cap`. -> dict(vs_random=beats_random(acc, racc_shared, n_boot), random=[per-run summaries],
    shared_random=provenance, racc=[per-item arrays])."""
    sh = load(a, src, n_samples, cap)
    test = set(src.splits["test"])
    bad = [i for i in ids if i not in test]
    if bad:
        fail(f"{len(bad)} stage test ids are not in the pair's test split (the shared runs cover only that split)")
    if len(ids) != len(acc):
        fail(f"pick accuracy has {len(acc)} items, the stage's test ids {len(ids)}")
    racc = [C.per_item(r["records"], ids, n_samples, "correct", cap) for r in sh["runs"]]
    rnd = [dict(name=r["arm"], shared=True, path=r["path"], sha1=r["sha1"],
                summary=C.summarize(r["records"], ids, n_samples, cap)) for r in sh["runs"]]
    prov = dict(random_baseline="shared", paths=[r["path"] for r in sh["runs"]],
                sha1=[r["sha1"] for r in sh["runs"]], arms=[r["arm"] for r in sh["runs"]],
                layers=sh["layers"], seeds=[r["seed"] for r in sh["runs"]], matched_cap=int(cap),
                n_samples=int(n_samples), n_items=len(ids),
                label=sh["label"], baseline=sh["baseline"],
                note=(f"pick vs the shared random baseline: think_steer's random-direction TEST runs of its CV "
                      f"constant-vector pick (layer(s) {sh['layers']}, {len(sh['runs'])} draws); no per-pick controls. "
                      "NOT norm- or push-matched to the pick; the SAME draws for every pick (beats-random calls across "
                      "picks and stages are correlated).") if sh["label"] == SHARED_LABEL else
                     (f"pick vs the fully random baseline (random_config_baseline: random layer x strength x direction, "
                      f"layers {sh['layers']}, {len(sh['runs'])} draws); no per-pick controls. The SAME draws for every "
                      "pick (beats-random calls across picks and stages are correlated)."))
    return dict(vs_random=vs_random(acc, racc, n_boot), random=rnd, shared_random=prov, racc=racc)
