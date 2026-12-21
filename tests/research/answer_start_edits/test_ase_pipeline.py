"""End to end on CPU: ridge_edit's fake think_steer pair (+ stages 2-4 and random_config_baseline as the READ-ONLY
random baseline) on the hybrid backend (fake tokenizer / templates / generation + a tiny random Qwen3 for every
forward that step_logits makes), then every answer_start_edits step: gpu_check, val, test, report; resume without
generation; smoke-root and settings refusals; the read-only inputs are byte-identical afterwards. The four stored picks
are replaced by synthetic edits of the same kinds at the tiny model's dims (the real loaders are covered by
test_ase_core.py on the real outputs); the fake generator ignores non-AddVector edits (ridge_edit's pipeline
convention), so the generation arithmetic is covered by test_ase_mlx.py on the real MLXBackend.generate."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_UP2 = os.environ["SAND_TEST_ROOT"]
_APPLIED = os.path.exists(os.path.join(_UP2, "scripts", "think", "think_steer.py"))
TREE = os.environ.get("ASE_TREE", _UP2 if os.path.exists(os.path.join(_UP2, "scripts", "think_edit",
                                                                        "answer_start_edits.py"))
                      else os.path.join(os.path.dirname(HERE), "tree"))
ROOT = os.environ.get("ASE_REPO", _UP2 if _APPLIED else os.environ["SAND_TEST_ROOT"])
for p in (os.path.join(ROOT, "scripts", "think"), os.path.join(ROOT, "scripts", "think_followups"),
          os.path.join(ROOT, "scripts", "think_edit"), os.path.join(ROOT, "tests", "think"),
          os.path.join(ROOT, "tests", "ridge_edit"), os.path.join(TREE, "scripts", "think_edit")):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)


def _tree_sha(d):
    h = hashlib.sha1()
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(p.encode())
            h.update(open(p, "rb").read())
    return h.hexdigest()


def _edits(D, NL, Fd):
    import te_onpolicy_mlx as OM
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.normal(size=(D, 3)))[0].astype(np.float32)
    return dict(
        e1=dict(kind="lp", name="lpb_t", layer=NL - 1, u=rng.normal(size=D).astype(np.float32),
                v=(rng.normal(size=Fd) * 0.5).astype(np.float32), scale=2.0),
        rb=dict(kind="ridge", name="br_t", key="resid", strength=4.0, k="full", lam=0.2,
                edits={NL - 1: dict(kind="dense", W=(rng.normal(size=(D, D)) * 0.1).astype(np.float32))}),
        op=dict(kind="ridge", name="last_t", key="down", strength=4.0, k=3, lam=0.2,
                edits={NL - 1: dict(kind="factors", U=U, V=(rng.normal(size=(Fd, 3)) * 0.5).astype(np.float32))}),
        jlp=dict(kind="ridge", name="opjlp_t", key="down", strength=2.0, k=4, lam=None,
                 edits={l: OM.lp_edit(rng.normal(size=D).astype(np.float32),
                                      (rng.normal(size=Fd) * 0.5).astype(np.float32)) for l in (2, 4)}))


def _build(tmp_path, monkeypatch):
    from test_ridge_pipeline import make_env
    import think_steer as TS
    import random_config_baseline as RCB
    import te_answer_start as A
    import ridge_edit as RE
    import think_edit as TE
    env = make_env(tmp_path, monkeypatch, force_pick=False)
    fb, tmp = env["fb"], env["tmp"]
    assert TS.main(env["base"] + ["--stages", "2,3,4", "--ignore-gate", "--ignore-stop"], backend=fb) == 0
    rcb = os.path.join(tmp, "rcb")
    assert RCB.main(env["base"] + ["--ignore-gate", "--rcb-out-root", rcb, "--n-draws", "5", "--step", "all"],
                    backend=fb) == 0
    rd = os.path.join(rcb, "qwen3.5-2b", "gsm8k")
    draws = json.load(open(os.path.join(rd, "draws.json")))["draws"]
    Fd = int(fb.lm.model.layers[0].mlp.down_proj.weight.shape[1])
    E = _edits(fb.hidden_size, fb.num_layers, Fd)
    pair = env["pair"]
    stored = dict(val=os.path.join(pair, "gens", "val_off.jsonl"), test=os.path.join(pair, "gens", "test_off.jsonl"))
    picks = dict(e1="lpb_t", rb="br_t", op="last_t", jlp="opjlp_t")

    def load_edit(key, dirs, expect):
        if expect != picks[key]:
            A.fail(f"edit {key}: commissioned {expect!r} != {picks[key]!r}")
        row = dict(E[key], edit_key=key)
        sha = TE.vsha(row["u"], row["v"]) if row["kind"] == "lp" else RE.edits_sha(row["edits"])
        return row, dict(stores=stored, sha=sha, val_acc=None, test_acc=None, source="synthetic")
    monkeypatch.setattr(A, "load_edit", load_edit)
    dz = np.load(os.path.join(pair, "deltas_fit.npz"))
    gcl = int(dz["layers"][0])
    sr = ",".join(os.path.join(rd, "gens", f"test_{d['arm']}.jsonl") for d in draws)
    out = os.path.join(tmp, "ase")
    argv = env["base"] + env["common"] + [
        "--ridge-out-root", os.path.join(tmp, "re"), "--op-out-root", os.path.join(tmp, "op"),
        "--ase-out-root", out, "--ase-rcb-root", rcb, "--ase-gc-layer", str(gcl), "--ase-gc-rows", "2",
        "--ase-gc-tokens", "4", "--ase-gc-logit-rows", "1", "--random-baseline", "shared", "--shared-random-gens", sr]
    for k, v in picks.items():
        argv += [f"--ase-{k}-pick", v]
    return dict(env, argv=argv, d=os.path.join(out, "qwen3.5-2b", "gsm8k"), rcbd=rd, E=E,
                shas={x: _tree_sha(x) for x in (pair, rd, env["cache_dir"])})


def test_pipeline(tmp_path, monkeypatch, capsys):
    import answer_start_edits as ASE
    import te_answer_start as A
    B = _build(tmp_path, monkeypatch)
    fb, argv, d = B["fb"], B["argv"], B["d"]
    # ---- gpu check (the fake's generate gets no steering: the arithmetic is test_ase_mlx's; step_logits is real)
    orig_gen = fb.generate
    fb.generate = lambda cv, smp, steering=None, row_keys=None, **k: orig_gen(cv, smp, None, row_keys, **k)
    assert ASE.main(argv + ["--step", "gpu_check"], backend=fb) == 0
    del fb.generate                        # back to the class method (the loop gate patches the instance)
    gc = json.load(open(os.path.join(d, "gpu_check.json")))
    assert gc["ok"] and sorted(gc["edits"]) == ["e1", "jlp", "op", "rb"]
    for k in ("e1", "rb", "op"):
        g2 = gc["g2"]["edits"][k]
        assert g2["last_layer_only"] and g2["later_eq_nosteer"] and g2["first_eq_every_position"] and g2["first_moves"]
    j2 = gc["g2"]["edits"]["jlp"]
    assert not j2["last_layer_only"] and j2["later_differs_every"] and j2["required_ok"]
    assert j2["later_closer_to_tf_ref"] and "later_closer_to_tf_ref" in j2["required"]
    assert j2["construction_checks"] == ["later_differs_every"] and j2["max_m"] == 8.0
    assert gc["g2"]["edits"]["e1"]["max_m"] == 32.0
    fm = gc["g2"]["edits"]["e1"]["first_token_per_m"]                    # audit SF1: every m logged
    assert sorted(fm, key=float) == ["1", "2", "4", "8", "16", "32"] and all(0 <= x["mean_tv"] <= 1 for x in fm.values())
    assert sorted(gc["g2"]["edits"]["jlp"]["first_token_per_m"], key=float) == ["1", "2", "4", "8"]
    for k in ("e1", "rb", "op"):                                         # audit SF2: decode inactivity (real path)
        di = gc["g1"]["edits"][k]["decode_inactive"]
        assert gc["g1"]["edits"][k]["decode_inactive_ok"] and sorted(di, key=float) == ["1", "32"]
        assert all(x["rows_identical"] == x["rows_same_first_token"] for x in di.values())
    assert gc["g1"]["edits"]["jlp"]["decode_inactive"].startswith("n/a")
    assert all("construction_first_token_eq_every_position" in x for x in gc["g1"]["edits"].values())
    assert all(x["required_ok"] for x in gc["g1"]["edits"].values()) and gc["g3"]["required_ok"]
    # ---- val: e1 forced to pick m = 2 (the fake ignores the edits, so no real pick can be expected); others: selection gate
    real_select = A.select

    def select(rows, base, ratio_max):
        if rows and rows[0]["name"].startswith("ase_e1_"):
            r = [x for x in rows if x["mult"] == 2.0][0]
            return r, dict(reason="forced (test)", pick=r["name"], excluded={})
        p, info = real_select(rows, base, ratio_max)
        return None, dict(info, reason="no edit (test)")
    monkeypatch.setattr(A, "select", select)
    assert ASE.main(argv + ["--step", "val"], backend=fb) == 0
    vj = json.load(open(os.path.join(d, "val.json")))
    grid = dict(e1=[1.0, 2.0, 4.0, 8.0, 16.0, 32.0], rb=[1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
                op=[1.0, 2.0, 4.0, 8.0, 16.0, 32.0], jlp=[1.0, 2.0, 4.0, 8.0])         # rev 1: per-edit grid
    assert vj["complete"] and vj["mults"] == grid
    for k in ("e1", "rb", "op", "jlp"):
        rows = vj["edits"][k]["selection"]["rows"]
        assert [r["mult"] for r in rows] == grid[k]
        for r in rows:
            h = json.loads(open(os.path.join(d, "gens", f"val_{r['name']}.jsonl")).readline())["header"]
            st = h["steering"]
            assert st["type"] == "answer_start_edits" and st["positions"] == "answer_start" and "loop_gate" in st
            assert st["mult"] == r["mult"] and st["edit_key"] == k
            if k == "e1":
                assert st["effective"]["scale"] == 2.0 * r["mult"] and st["edit"]["scale"] == 2.0
    assert vj["edits"]["e1"]["selection"]["pick"]["mult"] == 2.0 and vj["edits"]["rb"]["selection"]["pick"] is None
    # ---- test: exactly the e1 pick
    n0 = fb.calls["generate"]
    assert ASE.main(argv + ["--step", "test"], backend=fb) == 0
    tj = json.load(open(os.path.join(d, "test.json")))
    assert tj["complete"] and tj["edits"]["e1"]["pick"]["mult"] == 2.0 and tj["edits"]["jlp"]["pick"] is None
    name = tj["edits"]["e1"]["pick"]["name"]
    h = json.loads(open(os.path.join(d, "gens", f"test_{name}.jsonl")).readline())["header"]
    assert "loop_gate" not in h["steering"] and name == vj["edits"]["e1"]["selection"]["pick"]["name"]
    assert fb.calls["generate"] > n0
    assert sorted(f for f in os.listdir(os.path.join(d, "gens")) if f.startswith("test_")) == [f"test_{name}.jsonl"]
    # ---- report
    assert ASE.main(argv + ["--step", "report"], backend=fb) == 0
    rep = json.load(open(os.path.join(d, "answer_start_edits.json")))
    assert rep["complete"] and rep["random_baseline_shared"]
    rb = rep["random_baseline"]
    assert len(rb["draws"]) == 5 and rb["test"]["ddof"] == 1 and rb["test"]["median"] is not None
    assert np.isclose(rb["test"]["mean"], np.mean([x["test"] for x in rb["draws"]]))
    e1 = rep["edits"]["e1"]
    assert e1["pick"]["mult"] == 2.0 and e1["test"]["n"] > 0
    for k_ in ("vs_thinking_off", "vs_every_position_stored"):
        assert {"diff", "lo", "hi", "n"} <= set(e1["paired_test"][k_])
    assert e1["vs_random"] is not None and "beats" in e1["vs_random"] and len(e1["vs_random"]["vs_each"]) == 5
    assert rep["edits"]["jlp"]["pick"] is None and "thinking-off" in rep["edits"]["jlp"]["test"]["note"]
    assert "SELECTION-BIASED" in e1["selection"]["pick_val_note"] and len(e1["selection"]["val_rows_full"]) == 6
    assert "reference only" in e1["paired_test_note"] and "reference only" in rep["every_position_note"]
    assert len(rep["edits"]["op"]["grid"]) == 6 and len(rep["edits"]["jlp"]["grid"]) == 4 and rep["edits"]["op"]["every_position"]["test"] is not None
    md = open(os.path.join(d, "summary.md")).read()
    assert "selection-biased" in md and "Fully random baseline" in md and "none (no edit)" in md and "answer_start" in md
    # ---- resume: no generation
    n1 = fb.calls["generate"]
    for step in ("val", "test"):
        assert ASE.main(argv + ["--step", step], backend=fb) == 0
    assert fb.calls["generate"] == n1
    # ---- read-only inputs untouched
    for k, v in B["shas"].items():
        assert _tree_sha(k) == v, k


def test_smoke_and_refusals(tmp_path, monkeypatch):
    import answer_start_edits as ASE
    B = _build(tmp_path, monkeypatch)
    fb, argv = B["fb"], B["argv"]
    # a smoke on the main root, another stage's out-root, m <= 0 and the smoke-only flag outside a smoke are refused
    base = [x for x in argv]
    i = base.index("--ase-out-root")
    main_root = base[:i] + base[i + 2:]
    for bad in (main_root + ["--ase-smoke-items", "2"],
                base[:i + 1] + [os.path.join(B["tmp"], "te")] + base[i + 2:],
                base + ["--ase-mults", "0,1"], base + ["--ase-mults-multi", "0,1"], base + ["--ase-smoke-test-anyway", "1"],
                base + ["--ase-e1-pick", "other"]):
        with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL"):
            a = ASE.build_parser().parse_args(bad + ["--step", "val"])
            S = ASE.setup(a)
            ASE.load_edits(a, S)
    # the smoke (own root, 2 items, m 1 / 8, test forced on the first m) runs val + test + report
    sm = base[:i + 1] + [os.path.join(B["tmp"], "ase_smoke")] + base[i + 2:] + [
              "--ase-smoke-items", "2", "--ase-smoke-test-anyway", "1", "--ase-mults", "1,32", "--ase-mults-multi", "1,8",
        "--ase-edits", "e1,jlp"]
    for step in ("val", "test", "report"):
        assert ASE.main(sm + ["--step", step], backend=fb) == 0, step
    d = os.path.join(B["tmp"], "ase_smoke", "qwen3.5-2b", "gsm8k")
    tj = json.load(open(os.path.join(d, "test.json")))
    assert sorted(tj["edits"]) == ["e1", "jlp"]
    for k in ("e1", "jlp"):
        p = tj["edits"][k]["pick"]
        assert p is not None and (p["mult"] in ((1.0, 32.0) if k == "e1" else (1.0, 8.0)))
    rep = json.load(open(os.path.join(d, "answer_start_edits.json")))
    assert rep["smoke"] and rep["n_val"] == 2 and rep["n_test"] == 2
