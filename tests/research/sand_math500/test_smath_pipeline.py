"""End-to-end CPU test of scripts/sand_math500/smath.py (data -> probe -> test -> report, smoke, resume, refusals, the
probe HOLD, the zero-nudge == plain parity, the d_full-layout export read the way the paper's derived_draft() reads it,
and the GPU-check helpers) on FAKE MATH files with a tiny random-weight mlx_vlm Qwen3 (MLX CPU; no real model, no GPU).
Sizes (caps, probe size, layer, hidden) are shrunk; every other path is production code."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pytest

import _tiny as TT            # noqa: E402,F401  (paths, CPU)
import smath_core as SC       # noqa: E402
import smath as SG            # noqa: E402
import tasks as T             # noqa: E402
from _env import env, args, outdir   # noqa: E402,F401  (the shared fixture)


def test_pipeline_hold_ack_resume_export(env, monkeypatch, capsys):
    e = env
    assert SG.main(args(e, "data")) == 0
    dj = json.load(open(os.path.join(outdir(e), "data.json")))
    assert dj["ok"] and len(dj["probe"]) == 4 and not set(dj["probe"]) & set(dj["test"])
    with pytest.raises(SC.SMathFail):
        SG.main(args(e, "test"))                                   # no probe yet
    assert SG.main(args(e, "probe")) == 0
    pj = json.load(open(os.path.join(outdir(e), "probe.json")))
    assert pj["hold"] and pj["n"] == 4                               # a random toy never closes its think block
    assert "SMATH_HOLD_USER" in capsys.readouterr().out
    with pytest.raises(SC.SMathFail):
        SG.main(args(e, "test"))                                   # HOLD: no test without the user's ack
    assert SG.main(args(e, "test", ["--probe-ack"])) == 0
    gd = os.path.join(outdir(e), "gens")
    pick = [f for f in os.listdir(gd) if f.startswith("test_pick_") and f.endswith(".jsonl")]
    on = [f for f in os.listdir(gd) if f.startswith("test_base_on_") and f.endswith(".jsonl")]
    assert len(pick) == 1 and len(on) == 1
    rows = [json.loads(l) for l in open(os.path.join(gd, pick[0])).read().splitlines()[1:] if l.strip()]
    assert len(rows) == 8 and all(set(r["recs"]) == {"off", "plain", "n|L1|raw"} for r in rows)
    assert all(r["recs"]["plain"]["stream"] == r["recs"]["n|L1|raw"]["stream"] == "nudge" for r in rows)
    # resume: a complete store never decodes again (CPU report refuses to decode at all)
    import smath_mlx as SM                                         # (not a hashed decode function: keys unchanged)
    monkeypatch.setattr(SM, "make_engine", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded again")))
    assert SG.main(args(e, "test", ["--probe-ack"])) == 0
    assert SG.main(args(e, "report")) == 0
    rep = json.load(open(os.path.join(outdir(e), "sand_math500.json")))
    hl = {r["name"]: r for r in rep["by_cap"]["20"]["headline"]}
    assert {"thinking-off", "thinking-on (cap 20)", "SAND (d2s, GSM8K nudge draft)", "DART-style (d2s, plain draft v=0)",
            "SAND (d2e-style, GSM8K nudge draft)", "DART-style (d2e-style, plain draft v=0)"} <= set(hl)
    # the export in d_full layout, read exactly as paper/sand_gsm8k/build_tables.py load_groups / flat_or_groups do
    ex = rep["by_cap"]["20"]["export"]
    lines = open(ex["d_full"]).readlines()
    assert "header" in json.loads(lines[0])
    D = {}
    for line in lines[1:]:
        r = json.loads(line)
        D[r["id"]] = {x["branch"]: (int(x["n_gen"]), bool(x["correct"]), x["pred"]) for x in r["recs"]}
    second = {}
    for line in open(ex["plain"]):
        r = json.loads(line)
        if "recs" in r:
            x = next(x for x in r["recs"] if x["branch"] == 1)
            second[r["id"]] = (int(x["n_gen"]), bool(x["correct"]), x["pred"])
    assert set(D) == set(second) and len(D) == 8
    for split_d, name in ((D, "SAND (d2s, GSM8K nudge draft)"),):
        acc = np.mean([float(br[0][1] if (br[0][2] is not None and br[0][2] == br[1][2]) else
                             (False if br[2][0] >= 20 else br[2][1])) for br in split_d.values()])
        assert abs(acc - hl[name]["acc"]) < 1e-12
    accp = np.mean([float(D[i][0][1] if (D[i][0][2] is not None and D[i][0][2] == second[i][2]) else
                          (False if D[i][2][0] >= 20 else D[i][2][1])) for i in D])
    assert abs(accp - hl["DART-style (d2s, plain draft v=0)"]["acc"]) < 1e-12


def test_zero_nudge_equals_plain_and_nudge_differs(env, monkeypatch):
    """The plain row and the nudge row share the prefill and the RNG stream: with alpha 0 they are token-identical
    (the nudge is the ONLY difference); with the frozen vector at a large alpha they differ."""
    e = env
    SG.main(args(e, "data"))
    SG.main(args(e, "probe"))
    monkeypatch.setattr(SG, "NUDGE_CFG", dict(SG.NUDGE_CFG, alpha=0.0))
    monkeypatch.setattr(SC, "NUDGE", dict(SC.NUDGE, alpha=0.0))
    assert SG.main(args(e, "probe", ["--allow-rekey"])) == 0       # the nudge is in the decode key: re-probe
    assert SG.main(args(e, "test", ["--probe-ack"])) == 0
    gd = os.path.join(outdir(e), "gens")
    [p] = glob.glob(os.path.join(gd, "test_pick_*.jsonl"))
    rows = [json.loads(l) for l in open(p).read().splitlines()[1:] if l.strip()]
    assert all(r["recs"]["plain"]["token_ids"] == r["recs"]["n|L1|raw"]["token_ids"] for r in rows)
    monkeypatch.setattr(SG, "NUDGE_CFG", dict(SG.NUDGE_CFG, alpha=40.0))
    monkeypatch.setattr(SC, "NUDGE", dict(SC.NUDGE, alpha=40.0))
    assert SG.main(args(e, "probe", ["--allow-rekey"])) == 0
    assert SG.main(args(e, "test", ["--probe-ack", "--allow-rekey"])) == 0
    [p2] = [x for x in glob.glob(os.path.join(gd, "test_pick_*.jsonl")) if x != p]
    rows2 = [json.loads(l) for l in open(p2).read().splitlines()[1:] if l.strip()]
    assert any(r["recs"]["plain"]["token_ids"] != r["recs"]["n|L1|raw"]["token_ids"] for r in rows2)
    # the off and plain rows do not depend on the nudge
    assert [r["recs"]["plain"]["token_ids"] for r in rows] == [r["recs"]["plain"]["token_ids"] for r in rows2]


def test_rekey_refused_and_smoke_and_refusals(env, monkeypatch, capsys):
    e = env
    SG.main(args(e, "data"))
    SG.main(args(e, "probe"))
    monkeypatch.setattr(SC, "SEED", 124)                           # a decode-relevant change re-keys every store
    with pytest.raises(SC.SMathFail):
        SG.main(args(e, "probe"))                                  # base stores exist under another key
    monkeypatch.setattr(SC, "SEED", 123)
    with pytest.raises(SC.SMathFail):
        SG.main(args(e, "probe", ["--smoke-items", "2"]))           # smoke items only with --step smoke
    assert SG.main(args(e, "smoke", ["--smoke-items", "2"])) == 0
    assert "SMATH_SMOKE_DONE" in capsys.readouterr().out
    assert os.path.exists(os.path.join(outdir(e, e["smoke"]), "sand_math500.json"))
    with pytest.raises(SC.SMathFail):
        SG.main(args(e, "smoke") + ["--smoke-out-root", e["out"]])  # smoke never shares the main out-root
    # a wrong frozen vector is refused
    np.savez(os.path.join(e["qset"], "qset_vectors.npz"), hard_L11=e["v"] * 2)
    with pytest.raises(SC.SMathFail):
        SG.nudge_vec(SG.build_parser().parse_args(args(e, "test")))


def test_data_step_refuses_changed_file(env, monkeypatch):
    e = env
    p = os.path.join(e["data"], "math500", "test.jsonl")
    with open(p, "a") as f:
        f.write("\n")
    monkeypatch.setattr(SG, "build_data", lambda a: (_ for _ in ()).throw(SC.SMathFail("SMATH_FAIL no network")))
    with pytest.raises(SC.SMathFail):
        SG.main(args(e, "data"))                                    # sha differs -> builder (stubbed) -> fail
