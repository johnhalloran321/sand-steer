"""End to end on CPU: ridge_edit's fake think_steer pair + think_edit's cache (tests/ridge_edit make_env, via
onpolicy_edit's pipeline env), onpolicy_edit's round-0 data / op_ridge_last / tf_ridge_last and think_edit E1 (barry
variant) as the read-only references, then every noise_reg step: gpu_check, on_conf, ridge drop_op / drop_tf, lp conf /
robust, report; resume without work; the read-only inputs are byte-identical afterwards. The fake generator ignores
edits (ridge_edit's pipeline convention); selection is forced to the first finalist so the test path runs."""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "tests", "onpolicy_edit"))
sys.path.insert(0, os.path.join(ROOT, "tests", "ridge_edit"))

LP = ["--pdhg-iters", "2500", "--lp-max-div", "60", "--lp-max-agree", "60", "--lp-eps-fracs", "0.1,1",
      "--lp-strengths", "0.1,0.2"]


def _tree_sha(d):
    import hashlib
    h = hashlib.sha1()
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(p.encode())
            h.update(open(p, "rb").read())
    return h.hexdigest()


def test_pipeline(tmp_path, monkeypatch, capsys):
    from test_op_pipeline import _env
    import onpolicy_edit as OE
    import think_edit as TE
    import noise_reg as NRS
    env = _env(tmp_path, monkeypatch)
    fb, op, tmp = env["fb"], env["op"], env["tmp"]
    op0 = [x for x in op]
    op0[op0.index("--op-rounds") + 1] = "0"
    for step, arm in (("data", "base"), ("ridge", "last"), ("ridge_select", "last"), ("tf_ridge", "")):
        argv = op0 + ["--step", step, "--op-arm", arm] + (["--op-round", "0"] if step in ("data", "ridge") else [])
        assert OE.main(argv, backend=fb) == 0, step
    e1 = env["base"] + env["common"] + ["--step", "e1", "--lp-variants", "barry", "--rdo-steps", "2",
                                        "--rdo-eval-every", "1", "--rdo-lams", "1", "--rdo-scales", "1",
                                        "--e1-strengths", "0.1"] + LP
    assert TE.main(e1, backend=fb) == 0
    opd = os.path.join(tmp, "op", "qwen3.5-2b", "gsm8k")
    sha_op, sha_cache, sha_pair = _tree_sha(opd), _tree_sha(env["cache_dir"]), _tree_sha(env["pair"])
    nr = op0 + LP + ["--nr-out-root", os.path.join(tmp, "nr"), "--nr-drop-ps", "0.1,0.5", "--nr-conf-taus", "0,0.95",
                     "--nr-robust-rs", "0.03,0.1"]
    d = os.path.join(tmp, "nr", "qwen3.5-2b", "gsm8k")
    # ---- gpu check (parity c1 / c2 required; this pair has no k64 pick, so only the stored-fit parity binds)
    rc = NRS.main(nr + ["--step", "gpu_check"], backend=fb)
    gc = json.load(open(os.path.join(d, "gpu_check.json")))
    for t in ("op", "tf"):
        assert gc["c1"][t]["rho0_equals_onpolicy_edit"] and gc["c1"][t]["stored_fit_found"]
        assert gc["c1"][t]["stored_fit_max_ulp"] == 0.0 and gc["c1"][t]["p03_rel_change_fro"] > 0
    assert gc["c2"]["e1_key_found"] and gc["c2"]["w_all_one"] and gc["c2"]["conf_w1_bit_exact"]
    assert "est_on_conf_s" in gc["c5"] and gc["c6"]["mem_ok"]
    assert rc == 0 and gc["ok"]
    # ---- main steps
    steps = [("on_conf", ""), ("ridge", "drop_op"), ("ridge", "drop_tf"), ("lp", "conf"), ("lp", "robust")]
    for step, arm in steps:
        assert NRS.main(nr + ["--step", step] + (["--nr-arm", arm] if arm else []), backend=fb) == 0, (step, arm)
    oc = json.load(open(os.path.join(d, "on_conf.json")))
    assert oc["n_positions"] > 0 and oc["stats"]["change"]["n"] > 0
    refs = dict(drop_op=json.load(open(os.path.join(opd, "select_last.json")))["arms"]["op_ridge_last"]["pick"],
                drop_tf=json.load(open(os.path.join(opd, "tf_ridge_last.json")))["arms"]["tf_ridge_last"]["pick"])
    for arm, lv in (("drop_op", {"p0.1", "p0.5"}), ("drop_tf", {"p0.1", "p0.5"})):
        j = json.load(open(os.path.join(d, f"ridge_{arm}.json")))
        assert {r["nr_level"] for r in j["screen"]} == lv | {"ref"} and len(j["finalists"]) == 3
        fl = [r["nr_level"] for r in j["screen"] if r["name"] in j["finalists"]]
        assert sorted(fl) == sorted(lv | {"ref"})                # one finalist per level + the reference row
        rr = next(r for r in j["screen"] if r["nr_level"] == "ref")
        rp = refs[arm]                                           # audit S1: the reference's exact config, regenerated
        assert (rr["lam"], str(rr["k"]), rr["strength"]) == (rp["lam"], str(rp["k"]), rp["strength"])
        assert j["reference"]["row"] == rr["name"] and rr["name"] in [v["name"] for v in j["val"]]
        assert j["gen_flags"] is not None
        assert j["pick"] is not None and j["test"]["pick"]["name"] == j["pick"]["name"]
        assert len(j["test"]["random"]) == 3 and j["settings_match"]["mu"] == 0.1
    e1p = json.load(open(os.path.join(env["cache_dir"], "e1.json")))["picks"]["lp_barry"]
    for arm, lv in (("conf", {"t0", "t0.95"}), ("robust", {"r0.03", "r0.1"})):
        j = json.load(open(os.path.join(d, f"lp_{arm}.json")))
        assert {s["level"] for s in j["solves"]} == lv | {"ref"} and len(j["solves"]) == 5
        rr = [r for r in j["screen"] if r["nr_level"] == "ref"]
        assert len(rr) == 1 and rr[0]["strength"] == e1p["strength"] and rr[0]["eps_frac"] == e1p["eps_frac"]
        assert rr[0]["name"] in j["finalists"] and rr[0]["name"] in [v["name"] for v in j["val"]]
        if arm == "conf":       # the tiny model's p_on never exceeds 0.95: that level is skipped loudly, not solved
            assert all(s["info"].get("skipped") for s in j["solves"] if s["level"] == "t0.95")
        assert {r["nr_level"] for r in j["screen"] if r["name"] in j["finalists"]} <= lv | {"ref"}
        assert j["pick"] is not None and j["test"]["summary"]["n"] > 0
        if arm == "conf":
            assert all(s["conf"]["w_max"] <= 1.0 and not s["conf"]["renorm"] for s in j["solves"] if s["level"] == "t0")
        else:
            assert all((s["info"].get("stage2") or {}).get("solver") == "pdhg_robust" for s in j["solves"]
                       if s["info"].get("stage2") and s["level"] != "ref")
    # robust stage 1 is shared across the radius grid (one stage-1 file per eps)
    assert len(os.listdir(os.path.join(d, "lp", "stage1"))) == 2
    # ---- report
    assert NRS.main(nr + ["--step", "report"], backend=fb) == 0
    md = open(os.path.join(d, "summary.md")).read()
    assert "nr_drop_op_ridge_last" in md and "nr_robust_lp_barry LP solves" in md
    s = json.load(open(os.path.join(d, "summary.json")))
    assert set(s["arms"]) == {"drop_op", "drop_tf", "conf", "robust"}
    assert s["references"]["op_ridge_last"]["pick"] is not None and s["references"]["lp_barry"]["pick"] is not None
    # ---- resume: every step finishes without work; read-only inputs unchanged
    capsys.readouterr()
    for step, arm in steps:
        assert NRS.main(nr + ["--step", step] + (["--nr-arm", arm] if arm else []), backend=fb) == 0
    assert capsys.readouterr().out.count("NR_RESUME") == len(steps)
    # a changed setting reruns the step and KEEPS the old result json (review S2); another arm's grid is not an input
    assert NRS.main(nr + ["--step", "ridge", "--nr-arm", "drop_op", "--nr-conf-taus", "0.2"], backend=fb) == 0
    assert "NR_RESUME" in capsys.readouterr().out
    assert NRS.main(nr + ["--step", "ridge", "--nr-arm", "drop_op", "--nr-drop-ps", "0.1"], backend=fb) == 0
    kept = [f for f in os.listdir(d) if f.startswith("ridge_drop_op.") and f.count(".") > 1]
    assert len(kept) == 1 and json.load(open(os.path.join(d, kept[0])))["complete"]
    assert _tree_sha(opd) == sha_op and _tree_sha(env["cache_dir"]) == sha_cache and _tree_sha(env["pair"]) == sha_pair


def test_smoke_needs_its_own_root_and_screen_only(tmp_path, monkeypatch):
    import pytest
    import noise_reg as NRS
    from test_op_pipeline import _env
    import onpolicy_edit as OE
    env = _env(tmp_path, monkeypatch)
    fb, op, tmp = env["fb"], env["op"], env["tmp"]
    op0 = list(op)
    op0[op0.index("--op-rounds") + 1] = "0"
    assert OE.main(op0 + ["--step", "data", "--op-arm", "base", "--op-round", "0"], backend=fb) == 0
    with pytest.raises(SystemExit, match="NOISE_REG_FAIL"):
        NRS.main(op0 + LP + ["--step", "ridge", "--nr-arm", "drop_op", "--ridge-screen-only"], backend=fb)
    sm = os.path.join(tmp, "nr_smoke")
    argv = op0 + LP + ["--nr-out-root", sm, "--ridge-screen-only", "--nr-drop-ps", "0.3", "--nr-ref", "0"]
    assert NRS.main(argv + ["--step", "ridge", "--nr-arm", "drop_op"], backend=fb) == 0
    j = json.load(open(os.path.join(sm, "qwen3.5-2b", "gsm8k", "ridge_drop_op.json")))
    assert j["pick"] is None and j["finalists"] and j["test"] is None
    gens = os.listdir(os.path.join(sm, "qwen3.5-2b", "gsm8k", "gens")) if os.path.isdir(
        os.path.join(sm, "qwen3.5-2b", "gsm8k", "gens")) else []
    assert not any(f.startswith(("val_", "test_")) for f in gens)
    assert not os.path.exists(os.path.join(tmp, "nr")) or not os.listdir(os.path.join(tmp, "nr"))
    # the smoke subset (review S4): on_conf and the LP rows restricted to the first 3 fit questions
    argv3 = argv + ["--nr-smoke-items", "3"]
    assert NRS.main(argv3 + ["--step", "on_conf"], backend=fb) == 0
    assert NRS.main(argv3 + ["--step", "lp", "--nr-arm", "conf", "--nr-conf-taus", "0"], backend=fb) == 0
    sd = os.path.join(sm, "qwen3.5-2b", "gsm8k")
    oc = json.load(open(os.path.join(sd, "on_conf.json")))
    import think_edit as TE
    fit = TE.Split(TE.TS.Ctx(None, None, os.path.join(env["cache_dir"]), None, None), "fit")
    first3 = set(json.load(open(os.path.join(env["pair"], "splits.json")))["fit"][:3])
    n3 = sum(fit.items[int(q)]["id"] in first3 for q in fit.sel["item"])
    assert 0 < oc["n_positions"] == n3 < len(fit.sel["item"])
    lj = json.load(open(os.path.join(sd, "lp_conf.json")))
    assert all(s["n_div"] + s["n_agree"] <= n3 for s in lj["solves"]) and lj["pick"] is None


def test_missing_reference_fails_loudly(tmp_path, monkeypatch):
    import pytest
    import noise_reg as NRS
    from test_op_pipeline import _env
    import onpolicy_edit as OE
    env = _env(tmp_path, monkeypatch)
    op0 = list(env["op"])
    op0[op0.index("--op-rounds") + 1] = "0"
    assert OE.main(op0 + ["--step", "data", "--op-arm", "base", "--op-round", "0"], backend=env["fb"]) == 0
    with pytest.raises(SystemExit, match="NOISE_REG_FAIL --nr-ref: reference result"):
        NRS.main(op0 + LP + ["--nr-out-root", os.path.join(env["tmp"], "nr"), "--step", "ridge", "--nr-arm", "drop_op"],
                 backend=env["fb"])
