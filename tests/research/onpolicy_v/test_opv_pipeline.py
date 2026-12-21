"""End to end on CPU: onpolicy_edit's pipeline environment (ridge_edit's fake think_steer pair + think_edit's cache on
the hybrid backend: fake tokenizer / templates / generation + a tiny random Qwen3 with 4 query / 2 KV heads for every
teacher-forced forward), onpolicy_edit's data:base:0 and jlp:tf / jlp:op (its outputs are this stage's inputs), then
every onpolicy_v step: gpu_check, vlp (tf / op x v, the band ablation with and without --opv-keep-band, the optional
o site, a budget-forced subsample), report. The fake generator ignores the edits (ridge_edit's pipeline convention);
the edit arithmetic is covered by test_opv_mlx.py."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from opv_helpers import ROOT

sys.path.insert(0, os.path.join(ROOT, "tests", "onpolicy_edit"))
sys.path.insert(0, os.path.join(ROOT, "tests", "ridge_edit"))


def _setup(tmp_path, monkeypatch):
    from test_op_pipeline import _env, _argv
    import onpolicy_edit as OE
    env = _env(tmp_path, monkeypatch)
    fb, op = env["fb"], env["op"]
    for step, arm, r in [("data", "base", 0), ("jlp", "tf", None), ("jlp", "op", None)]:
        assert OE.main(_argv(op, step, arm, r), backend=fb) == 0, (step, arm)
    tmp = env["tmp"]
    opv = op + ["--opv-out-root", os.path.join(tmp, "opv"), "--opv-z-chunk-tokens", "16"]
    env.update(opv=opv, vd=os.path.join(tmp, "opv", "qwen3.5-2b", "gsm8k"))
    return env


def _tree_sha(d):
    from test_op_pipeline import _tree_sha as t
    return t(d)


def _vlp(opv, src, site="v", tag="full", band=None, extra=()):
    out = opv + ["--step", "vlp", "--op-arm", src, "--opv-site", site, "--opv-band-tag", tag] + list(extra)
    if band:
        out += ["--jlens-band", band]
    return out


def test_pipeline_vlp_arms_report_resume(tmp_path, monkeypatch, capsys):
    import onpolicy_v as OV_
    env = _setup(tmp_path, monkeypatch)
    fb, opv, d, vd = env["fb"], env["opv"], env["d"], env["vd"]
    sha_op = _tree_sha(d)
    # ---- gpu check (hybrid backend: real tiny-model forwards; the fake's generate ignores edits)
    orig_gen = fb.generate
    fb.generate = lambda cv, smp, steering=None, row_keys=None, **k: orig_gen(cv, smp, None, row_keys, **k)
    # the fake generator ignores edits and is not the tiny model's greedy output: the unedited floor is low too, and
    # rev 3 (audit S2) gates c2b relative to that floor (the rev-2 absolute 0.95 failed here)
    rc = OV_.main(opv + ["--step", "gpu_check"], backend=fb)
    gc = json.load(open(os.path.join(vd, "gpu_check.json")))
    assert gc["c1"]["zero_v_bit_exact"] and gc["c1"]["zero_o_bit_exact"] and gc["c1"]["capture_leaves_states"]
    assert gc["c3"]["rel_err"] < 0.2 and gc["c2"]["zero_identical"] and gc["c2"]["phase_positions"] > 0
    assert "mem_ok" in gc["c5"] and gc["c5"]["z_capture_layers"] == 2
    assert gc["c2"]["gen_threshold"] <= gc["c2"]["gen_tf_agree_unedited"] - 0.02 + 1e-9 or gc["c2"]["gen_threshold"] == 0.95
    assert gc["c5"]["candidate_4p5gb"] is not None and "rss_peak_gb_at_default_budget" in gc["c5"]
    assert gc["c2"]["gen_tf_positions"] > 0 and gc["c2"]["vdown_gen_tf_positions"] > 0 and gc["c2"]["vdown_ok"]
    assert "lp_rows_rel_err" in gc["c3"] and gc["c3"]["lp_rows_rel_err"] < 0.1 and gc["c6"]["ok"]
    assert rc == 0 and gc["ok"] and gc["c2"]["phase_emulation_top1_agree"] >= 0.95 and gc["c2"]["emu_closer_to_edited_tf"]
    del fb.generate
    # ---- arms
    runs = [_vlp(opv, "tf"), _vlp(opv, "op"), _vlp(opv, "tf", tag="b45", band="4,5"),
            _vlp(opv, "op", tag="b45", band="4,5", extra=["--opv-keep-band", "1"]), _vlp(opv, "tf", site="o"),
            _vlp(opv, "op", site="o", tag="tiny", band="3,4", extra=["--opv-host-gb", "0.00003", "--opv-min-rows", "10",
                                                                  "--opv-min-verify-items", "1"])]
    for argv in runs:
        assert OV_.main(argv, backend=fb) == 0, argv
    out = capsys.readouterr().out
    assert "OPV_BAND tf_vlp band=[3, 4]" in out and "OPV_SUBSAMPLE op_olp_tiny" in out
    for name, arm, src, site in [("vlp_v_tf", "tf_vlp", "tf", "v"), ("vlp_v_op", "op_vlp", "op", "v"),
                                 ("vlp_o_tf", "tf_olp", "tf", "o")]:
        j = json.load(open(os.path.join(vd, f"{name}.json")))
        assert j["arm"] == arm and j["layers"] == [3, 4] and j["site"] == site
        assert j["settings_match"]["available"] and j["settings_match"]["matched"], j["settings_match"]
        assert j["jlens_accuracy"] and "overall_fork" in j["jlens_accuracy"][0]
        assert all(r["key"] == site and set(r["layers"]) <= {3, 4} for r in j["screen"])
        a_ = j["arms"][arm]
        assert a_["pick"] is not None and len(a_["test"]["random"]) == 3 and len(a_["test"]["tf_random"]) == 3
        assert not j["budget"]["subsampled"]
        if site == "v":                                    # residual-matched random controls (review should-fix 2)
            rr = a_["test"]["random"]
            assert all(x["random_kind"] == "v_resid_dir_calibrated" for x in rr)
            for x in rr:                                   # rev 3 (audit M1): per-layer realised push calibrated
                assert all(abs(c["factor"]) > 0 and c["pick"] > 0 for c in x["calibration"].values())
                assert x["last_push_ratio"] > 0
        if site == "v":
            assert j["n_cols"] == 2 * 2 * 64 and len(j["u_stats"]["3"]["group_cos_with_u"]) == 2
            # the same LP rows as onpolicy_edit's jlp arm of the same source (same caps, same sampling)
            jl = json.load(open(os.path.join(d, f"jlp_{src}.json")))
            assert (j["n_lp_div"], j["n_lp_agree"], j["n_verify"]) == (jl["n_lp_div"], jl["n_lp_agree"], jl["n_verify"])
    b0 = json.load(open(os.path.join(vd, "vlp_v_tf_b45.json")))
    b1 = json.load(open(os.path.join(vd, "vlp_v_op_b45.json")))
    assert b0["band"] == [4, 5] and set(b0["layers"]) == set(b0["offset_check_pass"]) and not b0["keep_band"]
    assert b1["layers"] == [4, 5] and b1["keep_band"] and b1["arm"] == "op_vlp_b45"
    assert b0["settings_match"]["matched"] or "jlens_band" not in b0["settings_match"]["mismatched"]
    tiny = json.load(open(os.path.join(vd, "vlp_o_op_tiny.json")))
    assert tiny["budget"]["subsampled"] and tiny["budget"]["fits"] and tiny["budget"]["max_div"] < 60
    assert tiny["n_lp_div"] <= tiny["budget"]["max_div"] and tiny["n_lp_agree"] <= tiny["budget"]["max_agree"]
    gens = sorted(os.listdir(os.path.join(vd, "gens")))
    assert any(f.startswith("val_ridge_tfvlp") for f in gens) and any(f.startswith("test_ridge_tfvlp") for f in gens)
    # random-control seeds differ per arm
    seeds = {json.load(open(os.path.join(vd, f)))["seed0"] for f in os.listdir(vd) if f.startswith("vlp_")}
    assert len(seeds) == len([f for f in os.listdir(vd) if f.startswith("vlp_")])
    # ---- report
    assert OV_.main(opv + ["--step", "report"], backend=None) == 0
    md = open(os.path.join(vd, "summary.md")).read()
    for s in ("tf_vlp", "op_vlp", "tf_vlp_b45", "op_vlp_b45", "tf_olp", "tf_jlp", "op_jlp", "reference", "MATCHED",
              "J-lens accuracy", "Bands and memory", "CONFOUNDED vs jlp", "matched to jlp"):
        assert s in md, s
    # read only: onpolicy_edit's outputs, think_edit's cache and the pair are untouched
    assert _tree_sha(d) == sha_op
    assert _tree_sha(os.path.join(env["cache_dir"], "cache")) == env["sha_cache"]
    assert _tree_sha(env["pair"]) == env["sha_pair"]
    # resume: a finished step loads no model (backend=None would try a real load)
    for argv in runs:
        assert OV_.main(argv, backend=None) == 0
    # LP solves are content-cached: deleting a result and rerunning re-solves nothing
    os.remove(os.path.join(vd, "vlp_v_tf.json"))
    lpd = os.path.join(vd, "vlp", "v_tf", "lp")
    mt = {f: os.stat(os.path.join(lpd, f)).st_mtime_ns for f in os.listdir(lpd) if f.endswith(".npz")}
    assert OV_.main(runs[0], backend=fb) == 0
    assert {f: os.stat(os.path.join(lpd, f)).st_mtime_ns for f in os.listdir(lpd) if f.endswith(".npz")} == mt


def test_args_and_out_root_guards(tmp_path, monkeypatch):
    import pytest
    import onpolicy_v as OV_
    env = _setup(tmp_path, monkeypatch)
    opv, fb = env["opv"], env["fb"]
    with pytest.raises(SystemExit, match="ONPOLICY_V_FAIL"):
        OV_.main(_vlp(opv, "tf", band="4,5"), backend=fb)                  # a band needs its own tag
    with pytest.raises(SystemExit, match="ONPOLICY_V_FAIL"):
        OV_.main(_vlp(opv, "tf", tag="b45"), backend=fb)                   # a tag needs a band
    bad = [x if x != os.path.join(env["tmp"], "opv") else os.path.join(env["tmp"], "op") for x in opv]
    with pytest.raises(SystemExit, match="ONPOLICY_V_FAIL"):
        OV_.main(_vlp(bad, "tf"), backend=fb)                              # never onpolicy_edit's out-root
    # a host budget even the floor caps exceed is refused before any capture (review should-fix 6)
    with pytest.raises(SystemExit, match="floor caps"):
        OV_.main(_vlp(opv, "tf", site="o", tag="t2", band="3,4", extra=["--opv-host-gb", "0.0000001"]), backend=fb)
    # rev 3 (audit S1): the no-model preflight derives onpolicy_edit's jlp settings the command line does not set
    import io
    import contextlib
    argv = list(opv)
    i = argv.index("--op-jlp-deltas")
    del argv[i:i + 2]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert OV_.main(argv + ["--step", "preflight"], backend=None) == 0
    assert "OPV_DERIVED_ARGS --op-jlp-deltas 1" in buf.getvalue()
    with pytest.raises(SystemExit, match="explicit flags disagree"):
        OV_.main(opv + ["--step", "preflight", "--op-jlp-resolve", "0"], backend=None)
    # a protocol deviation from onpolicy_edit's jlp arm fails before any GPU work unless allowed (the smoke's sub-grid)
    with pytest.raises(SystemExit, match="settings differ"):
        OV_.main(_vlp(opv, "tf", extra=["--op-jlp-resolve", "0"]), backend=fb)
    assert OV_.main(_vlp(opv, "tf", extra=["--op-jlp-resolve", "0", "--opv-allow-mismatch", "1",
                                           "--ridge-screen-only"]), backend=fb) == 0
    j = json.load(open(os.path.join(env["vd"], "vlp_v_tf.smoke.json")))       # rev 7: smoke results on the main root
    assert j["settings_match"]["matched"] is False and "op_jlp_resolve" in j["settings_match"]["mismatched"]
    assert j["arms"]["tf_vlp"]["pick"] is None                         # screen only: no val / test generation
    assert not os.path.exists(os.path.join(env["vd"], "vlp_v_tf.json"))     # never a main-run result / resume target
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):                               # the main run reuses the smoke's captures
        assert OV_.main(_vlp(opv, "tf"), backend=fb) == 0
    assert "OPV_CAPTURE_REUSE ha" in buf.getvalue() and "OPV_CAPTURE_REUSE z" in buf.getvalue()
    # the op arm refuses to run without onpolicy_edit's round-0 data
    os.rename(os.path.join(env["d"], "data_base_r0.json"), os.path.join(env["d"], "x.json"))
    with pytest.raises(SystemExit, match="ONPOLICY_EDIT_FAIL"):
        OV_.main(_vlp(opv, "op"), backend=fb)
    os.rename(os.path.join(env["d"], "x.json"), os.path.join(env["d"], "data_base_r0.json"))


def test_rev4_ablation_parity_and_table(tmp_path, monkeypatch):
    """rev 4: the MLP-only arm (site down, L1) at a restricted band == onpolicy_edit's jlp on the same band through
    jlp's own code path (identical LP solutions, edits and screening metrics); V, V + MLP and o at L1 / L2 run on the
    SAME layers, LP rows and verification items; the 4 x 2 table is written; V + MLP keeps the total Barry k."""
    import onpolicy_v as OV_
    import onpolicy_edit as OE
    from test_op_pipeline import _argv
    env = _setup(tmp_path, monkeypatch)
    fb, opv, op = env["fb"], env["opv"], env["op"]
    # onpolicy_edit's jlp restricted to the band, in its own tagged dir (read-only reference)
    assert OE.main(_argv(op + ["--jlens-band", "4,5", "--op-tag", "b45"], "jlp", "tf", None), backend=fb) == 0
    jl = json.load(open(os.path.join(env["tmp"], "op", "qwen3.5-2b", "gsm8k_b45", "jlp_tf.json")))
    runs = {}
    for site in ("down", "v", "vdown", "o"):
        for pen in ("l1", "l2"):
            assert OV_.main(_vlp(opv, "tf", site=site, tag="b45", band="4,5", extra=["--opv-penalty", pen,
                                                                                    "--opv-ablation-tag", "b45",
                                                                                    "--opv-caps-site", "vdown"]),
                            backend=fb) == 0, (site, pen)
            runs[(site, pen)] = json.load(open(os.path.join(env["vd"], f"vlp_{site}_tf_b45"
                                                            + ("_l2" if pen == "l2" else "") + ".json")))
    m = runs[("down", "l1")]
    # parity with jlp: layers, rows, LP solutions per chain, edit arrays and screening metrics
    assert m["layers"] == jl["layers"] and (m["n_lp_div"], m["n_lp_agree"], m["n_verify"]) == \
        (jl["n_lp_div"], jl["n_lp_agree"], jl["n_verify"])
    assert [c["history"][0]["nnz_per_layer"] for c in m["chains"]] == [c["history"][0]["nnz_per_layer"]
                                                                        for c in jl["chains"]]
    assert [h["verify"] for c in m["chains"] for h in c["history"]] == \
        [h["verify"] for c in jl["chains"] for h in c["history"]]
    mt = {(r["delta_margin"], r["strength"]): r["tf"] for r in m["screen"]}
    jt = {(r["delta_margin"], r["strength"]): r["tf"] for r in jl["screen"]}
    assert mt == jt and mt
    # every arm of the table: same layers, rows, verify items; V + MLP has both column sets and the same total k
    for (site, pen), j in runs.items():
        assert j["layers"] == m["layers"] and (j["n_lp_div"], j["n_lp_agree"], j["n_verify"]) == \
            (m["n_lp_div"], m["n_lp_agree"], m["n_verify"]), (site, pen)
        assert j["penalty"] == pen and not j["budget"]["subsampled"]
        if pen == "l1" and j["screen"]:
            assert all(r["k"] == m["screen"][0]["k"] for r in j["screen"])
        if pen == "l2" and j["screen"]:
            assert all(r["k"] is None and r["variant"].endswith("_l2") for r in j["screen"])
    vd = runs[("vdown", "l1")]
    h0 = vd["chains"][0]["history"][0]                                         # rev 5 (audit S4)
    assert set(h0["pred_share"]) <= {"down", "v"} and abs(sum(h0["pred_share"].values()) - 1) < 1e-6
    assert h0["block_norm"] and all(int(k_) in (4, 5, 1004, 1005) for k_ in h0["block_norm"])
    assert "gap" in "".join(str(h_.get("info", {}).keys()) for c in runs[("vdown", "l2")]["chains"]
                            for h_ in c["history"]) or all("rel_gap" in h_["info"] for c in runs[("vdown", "l2")]
                                                            ["chains"] for h_ in c["history"] if h_.get("info"))
    assert [b_[0] for b_ in vd["blocks"]] == ["down", "v"] * len(vd["layers"])
    assert vd["n_cols"] == runs[("down", "l1")]["n_cols"] + runs[("v", "l1")]["n_cols"]
    gn = runs[("vdown", "l2")]["l2_gonogo"]                                   # rev 6: vs the matching L1 cell
    assert gn["go"] in (True, False) and gn["l1_available"] and set(gn["per_delta"]) and \
        all("l1_stage1_div" in x and "n_at_vmax" in x
                                                               for x in gn["per_delta"].values())
    assert runs[("vdown", "l1")].get("l2_gonogo") is None
    l2 = runs[("vdown", "l2")]
    nz = [sum(h_["nnz_per_layer"].values()) for c in l2["chains"] for h_ in c["history"][:1]]
    assert nz and max(nz) > 8 * len(l2["layers"])                               # dense: no top-k cut
    # random controls of the mixed arm: down part ridge_edit's, V part calibrated
    rr = vd["arms"][vd["arm"]]["test"]["random"]
    assert rr and all(x["random_kind"] == "v_resid_dir_calibrated+down_random_like" for x in rr)
    import te_opv as OVn
    import te_ridge as RGn
    for x in rr:                     # one explicit rho_l per (control, layer), the seed's draw (rev 5, audit S1)
        assert x["rho_sha"] and all(v_ == RGn.arr_sha(OVn.random_dir(64, x["seed"] + int(l_)).astype(np.float32))
                                    for l_, v_ in x["rho_sha"].items())
    assert all(j["caps_site"] == "vdown" for j in runs.values())
    # review S3: with the caps sized for the largest cell (vdown), a budget that would cut vdown's rows but not
    # down's gives both the SAME rows; review S4: the batch shapes are recorded
    small = ["--opv-host-gb", "0.0003", "--opv-min-rows", "10", "--opv-min-verify-items", "1",
             "--opv-caps-site", "vdown"]
    got = {}
    for site in ("down", "vdown"):
        assert OV_.main(_vlp(opv, "tf", site=site, tag="b45c", band="4,5", extra=small), backend=fb) == 0
        got[site] = json.load(open(os.path.join(env["vd"], f"vlp_{site}_tf_b45c.json")))
    assert got["vdown"]["budget"]["subsampled"] and got["down"]["budget"]["subsampled"]
    assert (got["down"]["n_lp_div"], got["down"]["n_lp_agree"], got["down"]["n_verify"]) == \
        (got["vdown"]["n_lp_div"], got["vdown"]["n_lp_agree"], got["vdown"]["n_verify"])
    assert got["down"]["fw"] == m["fw"] and "tok_budget" in m["fw"]
    assert OV_.main(opv + ["--step", "report", "--opv-ablation-tag", "b45"], backend=None) == 0
    md = open(os.path.join(env["vd"], "summary.md")).read()
    assert "## Ablation at band b45, data tf" in md and "V + MLP (one LP)" in md and "o_proj (control)" in md
    assert "params nonzero" in md
    assert "CONFOUNDED (" not in md.split("## Ablation at band b45")[1].split("##")[0]



def test_n_random_test_guard(tmp_path, monkeypatch):
    import pytest
    import onpolicy_v as OV_
    env = _setup(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="n-random-test"):
        OV_.main(_vlp(env["opv"], "tf", extra=["--n-random-test", "5"]), backend=env["fb"])


def _strip_time(x):
    """Drop wall-clock fields (solve seconds, timings) so solver OUTPUTS can be compared exactly."""
    if isinstance(x, dict):
        return {k: _strip_time(v) for k, v in x.items() if not (k.endswith("_s") or k in ("wall", "t", "time"))}
    if isinstance(x, list):
        return [_strip_time(v) for v in x]
    return x


def test_rev7_pool_and_shared_captures_are_exact(tmp_path, monkeypatch, capsys):
    """rev 7 (exact speedups): (1) worker-pool solves == serial in-process solves, byte for byte (LP / QP solution
    files, chains, screens, picks) for an L1 and an L2 V + MLP arm; (2) captures shared through the content-keyed cache
    == captured separately (the same LP cache keys, i.e. the same column arrays), and the 4 x 2 grid of one source
    needs exactly 3 captures (h/a, z, o)."""
    import onpolicy_v as OV_
    env = _setup(tmp_path, monkeypatch)
    fb, opv, tmp = env["fb"], env["opv"], env["tmp"]

    def root(argv, r):
        i = argv.index("--opv-out-root")
        return argv[:i + 1] + [os.path.join(tmp, r)] + argv[i + 2:]
    ab = ["--opv-ablation-tag", "b45", "--opv-caps-site", "vdown"]
    res = {}
    for r, w, cache in (("ser", "0", "0"), ("pool", "2", "0"), ("shared", "2", "1")):
        o = root(opv, r)
        sites = ("down", "v", "vdown", "o") if r == "shared" else ("vdown",)
        for site in sites:
            for pen in ("l1", "l2"):
                assert OV_.main(_vlp(o, "tf", site=site, tag="b45", band="4,5",
                                     extra=ab + ["--opv-penalty", pen, "--opv-lp-workers", w,
                                                 "--opv-capture-cache", cache]), backend=fb) == 0, (r, site, pen)
        res[r] = os.path.join(tmp, r, "qwen3.5-2b", "gsm8k")
    out = capsys.readouterr().out
    assert "OPV_LP_POOL" in out and "OPV_LP_OVERLAP" in out and "OPV_CAPTURE_REUSE" in out
    for pen in ("", "_l2"):
        js = {r: json.load(open(os.path.join(res[r], f"vlp_vdown_tf_b45{pen}.json"))) for r in res}
        lp = {r: sorted(os.listdir(os.path.join(res[r], "vlp", "vdown_tf", "lp"))) for r in res}
        lp = {r: [f for f in v if f.endswith(".npz")] for r, v in lp.items()}
        assert lp["ser"] == lp["pool"] == lp["shared"] and lp["ser"]          # same keys: same inputs and cc
        for f in lp["ser"]:
            zs = [np.load(os.path.join(res[r], "vlp", "vdown_tf", "lp", f)) for r in ("ser", "pool", "shared")]
            assert all(np.array_equal(zs[0]["v"], z_["v"]) for z_ in zs[1:])   # byte-identical solutions
            assert all(_strip_time(json.loads(str(zs[0]["info"]))) == _strip_time(json.loads(str(z_["info"])))
                       for z_ in zs[1:])
        for k in ("chains", "screen", "jlens_accuracy", "l2_gonogo", "arms"):
            assert _strip_time(js["ser"].get(k)) == _strip_time(js["pool"].get(k)) == _strip_time(js["shared"].get(k)), k
    caps = sorted(os.listdir(os.path.join(res["shared"], "captures")))
    assert len(caps) == 3 and {c.split("_")[0] for c in caps} == {"ha", "z", "o"}, caps
    assert not os.path.isdir(os.path.join(res["ser"], "captures"))
    jobs = os.path.join(res["pool"], "vlp", "vdown_tf", "lp", "jobs")
    assert not [f for f in os.listdir(jobs) if f.endswith(".npy")]                 # worker inputs removed


def test_rev7_multichain_pool_equals_serial(tmp_path, monkeypatch):
    """rev-7 review: several chains (3 deltas x 2 eps) with secant re-solves up to depth 2, interleaved by the pool,
    give exactly the serial results (chains, LP files, screens)."""
    import onpolicy_v as OV_
    env = _setup(tmp_path, monkeypatch)
    fb, opv, tmp = env["fb"], env["opv"], env["tmp"]
    grid = ["--op-jlp-deltas", "0.5,1,2", "--op-jlp-eps-fracs", "0.25,0.5", "--op-jlp-resolve", "2",
            "--opv-allow-mismatch", "1", "--ridge-screen-only", "--opv-caps-site", "vdown"]
    out = {}
    for r, w in (("s", "0"), ("p", "2")):
        argv = list(opv)
        i = argv.index("--opv-out-root")
        argv[i + 1] = os.path.join(tmp, r)
        for pen in ("l1", "l2"):
            assert OV_.main(_vlp(argv, "tf", site="vdown", tag="b45", band="4,5",
                                 extra=grid + ["--opv-penalty", pen, "--opv-lp-workers", w]), backend=fb) == 0
        out[r] = os.path.join(tmp, r, "qwen3.5-2b", "gsm8k")
    for pen in ("", "_l2"):
        a_, b_ = (json.load(open(os.path.join(out[r], f"vlp_vdown_tf_b45{pen}.smoke.json"))) for r in ("s", "p"))
        assert len(a_["chains"]) == 6
        for k in ("chains", "screen", "jlens_accuracy", "l2_gonogo"):
            assert _strip_time(a_.get(k)) == _strip_time(b_.get(k)), k
    fs = sorted(f for f in os.listdir(os.path.join(out["s"], "vlp", "vdown_tf", "lp")) if f.endswith(".npz"))
    assert fs == sorted(f for f in os.listdir(os.path.join(out["p"], "vlp", "vdown_tf", "lp")) if f.endswith(".npz"))
    for f in fs:
        assert np.array_equal(np.load(os.path.join(out["s"], "vlp", "vdown_tf", "lp", f))["v"],
                              np.load(os.path.join(out["p"], "vlp", "vdown_tf", "lp", f))["v"])
