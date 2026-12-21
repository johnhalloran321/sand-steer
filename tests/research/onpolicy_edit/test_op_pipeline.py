"""End to end on CPU: ridge_edit's fake think_steer pair (think_steer's FAKE backend, stages 0-1) + think_edit's cache on
the hybrid backend (fake tokenizer / templates / generation + a tiny random Qwen3 for every teacher-forced forward),
then every onpolicy_edit step: gpu_check, data r0 (shared) -> per arm ridge r0 -> data r1 (generated with the r0
current edit) -> ridge r1 -> data r2 (val-only) -> ridge_select; jlp on the think_edit cache (tf) and on the on-policy
data (op); report. The fake generator ignores ridge / LP edits (ridge_edit's pipeline test convention); the generation
arithmetic is covered by test_op_mlx.py and by ridge_edit's tests."""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

from op_helpers import ROOT, write_jlens

sys.path.insert(0, os.path.join(ROOT, "tests", "ridge_edit"))


def _tree_sha(d):
    h = hashlib.sha1()
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(p.encode())
            h.update(open(p, "rb").read())
    return h.hexdigest()


def _env(tmp_path, monkeypatch):
    from test_ridge_pipeline import make_env
    import te_onpolicy as OP
    env = make_env(tmp_path, monkeypatch, force_pick=True)
    orig = OP.fork_agree

    def fork_agree(off_tok, on_top, p_top, control, tau):
        """The tiny random model never puts p >= 0.5 on one token: label every third position whose ON top-1 differs
        as a fork and every other non-excluded position as agree (labels only; everything downstream is real)."""
        f, a, ex = orig(off_tok, on_top, p_top, control, 0.0)
        j = np.arange(len(off_tok))
        fork = (j % 3 == 0) & (np.asarray(on_top) != np.asarray(off_tok)) & ~ex
        return fork, ~fork & ~ex, ex
    monkeypatch.setattr(OP, "fork_agree", fork_agree)
    tmp = env["tmp"]
    jl = write_jlens(os.path.join(tmp, "jlens.npz"), 8, 64)
    op = env["base"] + env["common"] + [
        "--ridge-out-root", os.path.join(tmp, "re"), "--op-out-root", os.path.join(tmp, "op"),
        "--op-rounds", "1", "--op-fit-cap", "64", "--op-topk", "5", "--op-K", "2", "--op-tau", "0.5",
        "--op-max-agree-per-item", "4", "--ridge-lams", "0.2,2", "--op-last-ks", "1,full", "--op-last-strengths", "1,2",
        "--op-chain-layers", "2,4", "--op-chain-ks", "full", "--op-chain-strengths", "1", "--op-jlp-deltas", "1",
        "--op-jlp-scales", "1,2", "--op-jlp-k", "8", "--op-jlp-verify-items", "4", "--op-jlp-resolve", "1",
        "--pdhg-iters", "2500", "--jlens", jl, "--jlens-min-agree", "0", "--op-gen-batch", "4",
        "--off-test-batch-short", "4", "--gc-items", "3", "--gc-rows", "2", "--gc-gen-rows", "2",
        "--gc-gen-tokens", "4", "--op-jlp-max-div", "60", "--op-jlp-max-agree", "60"]
    env["op"] = op
    env["d"] = os.path.join(tmp, "op", "qwen3.5-2b", "gsm8k")
    return env


SEQ = [("data", "base", 0), ("ridge", "last", 0), ("data", "last", 1), ("ridge", "last", 1), ("data", "last", 2),
       ("ridge_select", "last", None), ("ridge", "chain", 0), ("data", "chain", 1), ("ridge", "chain", 1),
       ("data", "chain", 2), ("ridge_select", "chain", None), ("tf_ridge", "", None), ("jlp", "tf", None),
       ("jlp", "op", None)]


def _argv(op, step, arm, r):
    out = op + ["--step", step, "--op-arm", arm]
    if r is not None:
        out += ["--op-round", str(r)]
    return out


def test_pipeline_all_steps(tmp_path, monkeypatch):
    import onpolicy_edit as OE
    env = _env(tmp_path, monkeypatch)
    fb, op, d = env["fb"], env["op"], env["d"]
    # ---- smoke on the MAIN out-root (screen only, sub-grid): results in *.smoke.json, nothing generated for val/test
    smoke = op + ["--ridge-screen-only", "--ridge-lams", "2", "--op-last-strengths", "1"]
    for step, arm, r in [("data", "base", 0), ("ridge", "last", 0), ("ridge", "chain", 0), ("jlp", "tf", None)]:
        assert OE.main(_argv(smoke, step, arm, r), backend=fb) == 0, (step, arm)
    assert os.path.exists(os.path.join(d, "data_base_r0.smoke.json")) and not os.path.exists(os.path.join(d,
                                                                                                         "data_base_r0.json"))
    assert os.path.exists(os.path.join(d, "ridge", "last", "r0", "current.smoke.npz"))
    assert not os.path.exists(os.path.join(d, "ridge", "last", "r0", "current.npz"))
    gens = os.listdir(os.path.join(d, "gens"))
    assert not any(f.startswith(("val_", "test_")) for f in gens)
    n_gen_calls = fb.calls["generate"]
    # ---- gpu check (hybrid backend: real tiny-model forwards; the fake's generate ignores edits)
    orig_gen = fb.generate
    fb.generate = lambda cv, smp, steering=None, row_keys=None, **k: orig_gen(cv, smp, None, row_keys, **k)
    assert OE.main(op + ["--step", "gpu_check"], backend=fb) in (0, 1)
    gc = json.load(open(os.path.join(d, "gpu_check.json")))
    assert gc["c1"]["zero_bit_exact"] and gc["c1"]["joint_rank1_vs_lpdelta_bit_exact"] and gc["c1"]["moves_states"]
    assert gc["c2"]["zero_identical"] and gc["c2"]["joint_vs_lpdelta_identical"]
    assert "rss_peak_gb" in gc["c5"] and gc["c4"]["items"] == 3
    del fb.generate                           # back to the class method (the loop gate patches it)
    n_gen_calls = fb.calls["generate"]
    # ---- the main run
    for step, arm, r in SEQ:
        assert OE.main(_argv(op, step, arm, r), backend=fb) == 0, (step, arm, r)
    # the smoke's round-0 fit generation and label passes were reused (only later rounds generated fit data)
    d0 = json.load(open(os.path.join(d, "data_base_r0.json")))
    d0s = json.load(open(os.path.join(d, "data_base_r0.smoke.json")))
    assert d0["splits"]["fit"]["labels_key"] == d0s["splits"]["fit"]["labels_key"]
    assert d0["splits"]["fit"]["keep_dir"] == d0s["splits"]["fit"]["keep_dir"]
    assert set(d0["splits"]) == {"fit", "val", "test"} and d0["edit"] == "none"
    for sp in ("fit", "val", "test"):
        al = d0["splits"][sp]["all_positions"]
        assert al["n_fork"] > 0 and al["n_items"] > 0 and "digit_share_of_forks" in al
        assert d0["splits"][sp]["kept"]["n_fork"] > 0 and d0["splits"][sp]["kept"]["n_agree"] > 0
    assert d0["splits"]["val"]["source"]["source"].startswith("think_steer")
    assert len(d0["splits"]["fit"]["per_item"]) == d0["splits"]["fit"]["n_items"]               # per-item stats saved
    assert {"id", "n", "n_fork", "first_fork", "n_fork_digit"} <= set(d0["splits"]["fit"]["per_item"][0])
    # kept positions: every item up to its 2nd fork; agree before it; positions sorted
    import te_onpolicy as OP
    kd = OE.OPSplit(d0["splits"]["fit"]["keep_dir"])
    for q in range(len(kd.items)):
        m = kd.sel["item"] == q
        js, dv = kd.sel["j"][m], kd.sel["div"][m]
        assert list(js) == sorted(js) and dv.sum() <= 2
        if dv.sum() == 2:
            assert js.max() == js[dv].max() and kd.items[q]["n"] == js[dv].max() + 1
    assert np.all(kd.sel["target"][kd.sel["div"]] == kd.sel["on_top"][kd.sel["div"]])
    assert np.all(kd.sel["top1"] == kd.sel["off_tok"])
    # rounds: r1 data generated by the r0 current edit, r2 is val-only
    for arm in ("last", "chain"):
        r0 = json.load(open(os.path.join(d, f"ridge_{arm}_r0.json")))
        d1 = json.load(open(os.path.join(d, f"data_{arm}_r1.json")))
        d2 = json.load(open(os.path.join(d, f"data_{arm}_r2.json")))
        assert d1["edit"] == r0["current"]["hash"] and set(d1["splits"]) == {"fit", "val"}
        assert set(d2["splits"]) == {"val"} and "keep_dir" not in d2["splits"]["val"]
        r1 = json.load(open(os.path.join(d, f"ridge_{arm}_r1.json")))
        assert "tf_r0val" in r1["current"] and r1["n_fit_positions"] > r0["n_fit_positions"]      # aggregated
        sel = json.load(open(os.path.join(d, f"select_{arm}.json")))
        assert sel["round_choice"] in (0, 1) and set(sel["rounds"]) == {"0", "1"}
        a_ = sel["arms"][OE.ARM_NAME[arm]]
        assert a_["pick"] is not None and len(a_["test"]["random"]) == 3 and len(a_["test"]["tf_random"]) == 3
    ch = json.load(open(os.path.join(d, "ridge_chain_r0.json")))
    assert all([x["layer"] for x in f["layers"]] == [2, 4] and all(x["T"] == 7 for x in f["layers"]) for f in ch["fits"])
    # gens were made only for the data rounds, val selection and test (the fake ignores the edits)
    gens = sorted(os.listdir(os.path.join(d, "gens")))
    assert any(f.startswith("opfit_op_") for f in gens) and any(f.startswith("opval_op_") for f in gens)
    assert any(f.startswith("val_ridge_") for f in gens) and any(f.startswith("test_ridge_") for f in gens)
    # jlp: J-lens accuracy recorded per layer and overall, before re-solve; rows are rank-1 'down' edits
    for srck in ("tf", "op"):
        j = json.load(open(os.path.join(d, f"jlp_{srck}.json")))
        assert j["layers"] == [3, 4] and j["jlens"]["orientation"] in ("Jh", "hJ")
        assert j["jlens_accuracy"] and "overall_fork" in j["jlens_accuracy"][0]
        assert all(set(r["layers"]) <= {3, 4} and r["key"] == "down" for r in j["screen"])
        assert j["arms"][OE.ARM_NAME[srck]]["pick"] is not None
    # tf_ridge_last: the same solver settings as op_ridge_last, on think_edit's cache, own pick / test
    tr = json.load(open(os.path.join(d, "tf_ridge_last.json")))
    sl = json.load(open(os.path.join(d, "select_last.json")))
    assert tr["settings_match"] == sl["settings_match"] and tr["arms"]["tf_ridge_last"]["pick"] is not None
    assert {(r["lam"], str(r["k"]), r["strength"]) for r in tr["screen"]} == \
        {(r["lam"], str(r["k"]), r["strength"]) for r in sl["screen"]}
    assert sl["guard"] in ("ok",) or sl["guard"].startswith("no round") and "gen" in sl["rounds"]["0"]
    assert "on_agree_by_offset" in gc["c3"]
    # report
    assert OE.main(op + ["--step", "report"], backend=None) == 0
    md = open(os.path.join(d, "summary.md")).read()
    for s in ("op_ridge_last", "op_ridge_chain", "op_jlp", "tf_jlp", "tf_ridge_last", "J-lens accuracy",
              "Data source x solver", "own-gen val fork rate", "solver settings: MATCHED", "data-size confound"):
        assert s in md, s
    # read only: think_edit's cache and the pair are untouched
    assert _tree_sha(os.path.join(env["cache_dir"], "cache")) == env["sha_cache"]
    assert _tree_sha(env["pair"]) == env["sha_pair"]
    # resume: a finished step loads no model (backend=None would try a real load)
    for step, arm, r in SEQ:
        assert OE.main(_argv(op, step, arm, r), backend=None) == 0
    # a changed round-0 current edit changes data r1's input fingerprint (so it is not treated as finished)
    a_ = OE.build_parser().parse_args(_argv(op, "data", "last", 1))
    import think_steer as TS
    dst = TS.Ctx(a_, None, d, None, None)
    fp0 = OE.input_fingerprint(a_, dst, None)
    cur = OE.load_current(OE.current_path(dst, "last", 0))
    cur2 = dict(cur, strength=cur["strength"] * 2)
    OE.save_current(OE.current_path(dst, "last", 0), cur2)
    assert OE.input_fingerprint(a_, dst, None) != fp0
    OE.save_current(OE.current_path(dst, "last", 0), cur)
    assert OE.input_fingerprint(a_, dst, None) == fp0
    # a crashed ridge step resumes from its content-keyed fits (chain: no refresh forward)
    os.remove(os.path.join(d, "ridge_chain_r1.json"))
    assert OE.main(_argv(op, "ridge", "chain", 1), backend=fb) == 0
    rc = json.load(open(os.path.join(d, "ridge_chain_r1.json")))
    assert rc["refresh_forwards"] == 0 and all(x["cached"] for f in rc["fits"] for x in f["layers"])
    assert rc["current"]["hash"] == json.load(open(os.path.join(d, "select_chain.json")))["rounds"]["1"]["hash"]


def test_cheap_preset_rounds_zero(tmp_path, monkeypatch):
    """OP_PRESET=cheap's python side: --op-rounds 0 -> ridge_select picks round 0 directly (no val-only data round)."""
    import onpolicy_edit as OE
    env = _env(tmp_path, monkeypatch)
    fb, d = env["fb"], env["d"]
    op = env["op"] + ["--op-rounds", "0", "--op-jlp-resolve", "1"]
    for step, arm, r in [("data", "base", 0), ("ridge", "last", 0), ("ridge_select", "last", None),
                         ("tf_ridge", "", None)]:
        assert OE.main(_argv(op, step, arm, r), backend=fb) == 0, step
    sl = json.load(open(os.path.join(d, "select_last.json")))
    assert sl["round_choice"] == 0 and sl["guard"] is None and not os.path.exists(os.path.join(d, "data_last_r1.json"))
    assert sl["arms"]["op_ridge_last"]["pick"] is not None


def test_ridge_select_refuses_stale_round_data(tmp_path, monkeypatch):
    """data r1 must have been generated by the round-0 current edit (content hash); otherwise ridge refuses."""
    import onpolicy_edit as OE
    import pytest
    env = _env(tmp_path, monkeypatch)
    fb, op, d = env["fb"], env["op"], env["d"]
    for step, arm, r in SEQ[:3]:
        assert OE.main(_argv(op, step, arm, r), backend=fb) == 0
    a_ = OE.build_parser().parse_args(_argv(op, "ridge", "last", 1))
    import think_steer as TS
    dst = TS.Ctx(a_, None, d, None, None)
    cur = OE.load_current(OE.current_path(dst, "last", 0))
    OE.save_current(OE.current_path(dst, "last", 0), dict(cur, strength=cur["strength"] * 3))
    with pytest.raises(SystemExit, match="ONPOLICY_EDIT_FAIL"):
        OE.main(_argv(op, "ridge", "last", 1), backend=fb)
