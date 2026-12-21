"""End to end on CPU: a think_steer pair made by think_steer itself with its FAKE backend (stages 0-1), think_edit's
cache step on a hybrid backend (fake tokenizer / templates / generation + a tiny random Qwen3 for the teacher-forced
forwards), then every ridge_edit step. Ridge edits are generated unsteered by the fake (it only knows AddVector);
the generation-time arithmetic is covered by test_ridge_mlx.py."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import types

import numpy as np

from ridge_helpers import ROOT, mx, tiny  # noqa: E402


def _tree_sha(d):
    h = hashlib.sha1()
    for root, _, files in sorted(os.walk(d)):
        for f in sorted(files):
            p = os.path.join(root, f)
            h.update(p.encode())
            h.update(open(p, "rb").read())
    return h.hexdigest()


def make_env(tmp_path, monkeypatch, force_pick=True):
    """Fake pair (think_steer stages 0-1) + think_edit cache on the hybrid backend; relabelled sel (see below)."""
    sys.path.insert(0, os.path.join(ROOT, "tests", "think"))
    from fake_think_backend import FakeBackend, args_for, write_gsm8k
    import think_steer as TS
    import think_edit as TE
    import ridge_edit as RE
    from steering.backends import mlx_backend as MB
    from steering.interventions import AddVector, as_steering_list
    tmp = str(tmp_path)
    write_gsm8k(os.path.join(tmp, "train.jsonl"), 40, offset=0)
    write_gsm8k(os.path.join(tmp, "test.jsonl"), 20, offset=1000)
    base = args_for(tmp)
    fb = FakeBackend()
    assert TS.main(base + ["--stages", "0,1", "--ignore-gate"], backend=fb) == 0
    t = tiny(mx.bfloat16, d=64, nl=8, v=256)
    fb.lm, fb.layers, fb.mx, fb._controls = t.lm, t.layers, mx, {}
    fb._control = types.MethodType(MB.MLXBackend._control, fb)
    fb._clear_controls = types.MethodType(MB.MLXBackend._clear_controls, fb)
    orig = TS.run_arm
    seen = []

    def run_arm(ctx, arm, split, ids, on, spec, steering=None, *a, **k):
        if steering is not None:
            sts = as_steering_list(steering(None))
            seen.append((arm, [type(s.intervention.provider).__name__ if hasattr(s.intervention, "provider") else
                               type(s.intervention).__name__ for s in sts], [s.layer for s in sts]))
            if not all(isinstance(s.intervention, AddVector) for s in sts):
                steering = None
        return orig(ctx, arm, split, ids, on, spec, steering, *a, **k)
    monkeypatch.setattr(TS, "run_arm", run_arm)
    # the fake ignores ridge edits, so no finalist can beat thinking-off: force the first finalist as the pick so the
    # test path (pick + 3 norm-matched randoms, short-batch choice, tf metrics) runs
    import te_core as K
    if force_pick:
        monkeypatch.setattr(K, "select_val",
                            lambda rows, oa, ot, rm: (rows[0], dict(best=rows[0]["name"], forced=True)))
    common = ["--te-out-root", os.path.join(tmp, "te"), "--max-answer", "16", "--chunk-tokens", "16",
              "--tok-budget", "256", "--ignore-gate", "--e2-subset", "40", "--screen-items", "4", "--test-tf-items", "4", "--finalists", "1"]
    assert TE.main(base + common + ["--step", "cache"], backend=fb) == 0
    cache_dir = os.path.join(tmp, "te", "qwen3.5-2b", "gsm8k")
    # the tiny random model never agrees with the forced tokens (every position is "change"): relabel every other
    # sel position as leave-alone so the protected set is non-empty (labels only; keys / states untouched)
    for sp in ("fit", "val", "test"):
        p = os.path.join(cache_dir, "cache", sp, "sel.npz")
        z = dict(np.load(p))
        z["div"] = np.arange(len(z["div"])) % 2 == 0
        if sp == "fit":                  # the e2 subset (thinking-ON states) stays on change positions
            e2p = np.load(os.path.join(cache_dir, "cache", "fit", "e2.npz"))["p"]
            z["div"][e2p] = True
        np.savez(p, **z)
    pair = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    sha_cache, sha_pair = _tree_sha(os.path.join(cache_dir, "cache")), _tree_sha(pair)
    return dict(tmp=tmp, base=base, common=common, fb=fb, seen=seen, cache_dir=cache_dir, pair=pair,
                sha_cache=sha_cache, sha_pair=sha_pair)


def test_pipeline_ridge_b_on_pass_ridge_a_report(tmp_path, monkeypatch):
    import ridge_edit as RE
    env = make_env(tmp_path, monkeypatch)
    tmp, base, common, fb, seen = env["tmp"], env["base"], env["common"], env["fb"], env["seen"]
    cache_dir, pair, sha_cache, sha_pair = env["cache_dir"], env["pair"], env["sha_cache"], env["sha_pair"]
    rg = base + common + ["--ridge-out-root", os.path.join(tmp, "re"), "--ridge-lams", "0.2,2", "--ridge-ks", "1,8,full",
                          "--ridge-b-strengths", "1,4", "--ridge-a-strengths", "1", "--ridge-a-layers", "2,4",
                          "--ridge-a27", "--off-test-batch-short", "4"]
    d = os.path.join(tmp, "re", "qwen3.5-2b", "gsm8k")
    # rev 3: the smoke (screen only, sub-grid) runs on the MAIN out-root first; its results go to *.smoke.json
    smoke = rg + ["--ridge-screen-only", "--ridge-lams", "2", "--ridge-ks", "8,full"]
    for step in ("ridge_b", "on_pass", "ridge_a"):
        assert RE.main(smoke + ["--step", step], backend=fb) == 0, step
    assert all(os.path.exists(os.path.join(d, f"{st}.smoke.json")) and not os.path.exists(os.path.join(d, f"{st}.json"))
               for st in ("ridge_b", "on_pass", "ridge_a"))
    sm = json.load(open(os.path.join(d, "ridge_a.smoke.json")))
    # smoke chains: 2 kinds x 2 ranks x (a: 1 refresh + a27: 2 refreshes) = 12
    assert sm["refresh_forwards"] == 12 and all(r["pick"] is None and r["test"] is None for r in sm["arms"].values())
    n_gens = len(os.listdir(os.path.join(d, "gens"))) if os.path.isdir(os.path.join(d, "gens")) else 0
    assert n_gens == 0 or all(not f.startswith(("val_", "test_")) for f in os.listdir(os.path.join(d, "gens")))
    for step in ("ridge_b", "on_pass", "ridge_a", "report"):
        assert RE.main(rg + ["--step", step], backend=fb) == 0, step
    rb = json.load(open(os.path.join(d, "ridge_b.json")))
    assert set(rb["arms"]) == {"b_down", "b_resid"}
    names = [r["name"] for r in rb["screen"]]
    assert len(names) == len(set(names))
    assert rb["grid"]["n_rows"] >= 2 * 2 * 3 * 2 and all("tf_score" in r["tf"] for r in rb["screen"])
    assert {r["key"] for r in rb["screen"]} == {"down", "resid"}
    assert any(r["variant"] == "alphaedit" for r in rb["screen"])
    onp = json.load(open(os.path.join(d, "on_pass.json")))
    assert onp["layers"] == [4, 7] and all(v["exact_rows"] == 1.0 for v in onp["e2_parity"].values())
    ra = json.load(open(os.path.join(d, "ridge_a.json")))
    assert set(ra["arms"]) == {"a_down", "a_resid", "a27_down", "a27_resid"}
    assert ra["arms_layers"] == {"a": [2, 4], "a27": [2, 4, 7]}
    # one refresh per non-first layer per chain: 2 kinds x 2 lams x 3 ranks x (1 + 2) = 36, minus the smoke's 12
    # (its content-keyed chains: lam 2, k 8 / full, both kinds, a and a27) whose fits the main run reuses
    assert ra["refresh_forwards"] == 36 - 12
    assert json.load(open(os.path.join(d, "on_pass.json"))).get("reused") is True       # smoke's capture reused
    assert all(r["memit"] == ("MEMIT" if r["strength"] == 1 else "scaled MEMIT") for r in ra["screen"])
    for f in ra["fits"]:
        assert [x["layer"] for x in f["layers"]] in ([2, 4], [2, 4, 7]) and f["layers"][-1]["share"] == 1.0
    # val / test generations carried the ridge edits at every edited layer (fake drops them afterwards)
    multi = [s for s in seen if s[0].startswith("ridge_a27")]
    assert multi and all(s[1] == ["RidgeDelta"] * 3 and s[2] == [2, 4, 7] for s in multi)
    for arms in (rb["arms"], ra["arms"]):
        for arm, r in arms.items():
            assert len(r["finalists"]) <= 1
            assert r["pick"] is not None and r["pick"]["name"] == r["finalists"][0]
            if r["pick"] is not None:
                assert len(r["test"]["random"]) == 3 and "tf" in r["test"] and len(r["test"]["tf_random"]) == 3
                for x in r["test"]["random"]:
                    assert np.allclose(x["fro"], r["test"]["pick_fro"], rtol=1e-4)
    md = open(os.path.join(d, "summary.md")).read()
    assert "a_resid" in md and "b_down" in md
    # read only: the think_edit cache and the pair are untouched
    assert _tree_sha(os.path.join(cache_dir, "cache")) == sha_cache and _tree_sha(pair) == sha_pair
    # chain refresh semantics, rebuilt independently (review should-fix 4): layer 4's keys and the top-layer state must
    # equal a fresh capture with ONLY layer 2's fitted edit installed (pre-edit hook input for resid; down_proj input
    # for down), for every (kind, lam, k) chain of the a arms
    import glob
    import te_ridge as RG
    import te_ridge_mlx as RM
    import think_edit as TE2
    a_ns = RE.build_parser().parse_args(rg + ["--step", "ridge_a"])
    infos = []
    for f in glob.glob(os.path.join(d, "ridge_a", "fits", "*.npz")):
        z = np.load(f)
        e = dict(kind="dense", W=z["W"]) if "W" in z.files else dict(kind="factors", U=z["U"], V=z["V"])
        infos.append((json.loads(str(z["info"])), e))
    cctx = RE.TS.Ctx(a_ns, None, cache_dir, None, None)
    fit = TE2.Split(cctx, "fit")
    ic = np.flatnonzero(np.asarray(fit.sel["div"], bool))
    want, slot = RM.sel_want(fit.sel["item"], fit.sel["j"], np.arange(len(fit.sel["div"])))
    n_checked = 0
    for info, e in infos:
        if info["i"] != 1 or info["layers"] != [2, 4]:
            continue
        kind = info["kind"]
        prev = [e2 for i2, e2 in infos if i2["i"] == 0 and i2["layers"] == [2, 4] and i2["kind"] == kind
                and i2["lam"] == info["lam"] and i2["k"] == info["k"]]
        assert len(prev) == 1
        e2 = prev[0]
        bits = RM.capture_bits(fb, fit.rows, want, slot, len(fit.sel["div"]), h_layers=[4],
                               a_layers=[4] if kind == "down" else [], edits=[(2, RM.RidgeDelta(e2, 1.0, kind))],
                               stop_at=4, fw=RE.fw_of(a_ns, fb))
        X = bits["a4"] if kind == "down" else bits["h4"]
        assert RG.arr_sha(X) == info["keys_sha"]
        assert RG.arr_sha(RG.bits_f32(bits["h4"][ic])) == info["top_sha"]
        n_checked += 1
    assert n_checked == 2 * 2 * 3          # 2 kinds x 2 lams x 3 ranks
    # resume: a finished step loads no model
    assert RE.main(rg + ["--step", "ridge_a"], backend=None) == 0
    # a crashed step resumes from its content-keyed fits (no refresh forward, no re-solve)
    os.remove(os.path.join(d, "ridge_a.json"))
    assert RE.main(rg + ["--step", "ridge_a"], backend=fb) == 0
    ra2 = json.load(open(os.path.join(d, "ridge_a.json")))
    assert ra2["refresh_forwards"] == 0 and all(x["cached"] for f in ra2["fits"] for x in f["layers"])
    assert [r["tf"] for r in ra2["screen"]] == [r["tf"] for r in ra["screen"]]
    # a changed setting refuses nothing but recomputes the affected step (settings hash)
    assert RE.main(rg + ["--step", "ridge_b", "--ridge-mu", "2e-3"], backend=fb) == 0
    assert json.load(open(os.path.join(d, "ridge_b.json")))["settings"]["ridge_mu"] == 2e-3


def test_gpu_check_script_runs_on_cpu(tmp_path, monkeypatch):
    """ridge_gpu_check.py end to end on the hybrid backend (real tiny-model forwards for c1 / c3 / c4; the fake's
    generate ignores edits, so c2 only exercises the plumbing here)."""
    import ridge_gpu_check as RGC
    env = make_env(tmp_path, monkeypatch, force_pick=False)
    fb = env["fb"]
    orig = fb.generate

    def gen(cv, smp, steering=None, row_keys=None, **k):
        return orig(cv, smp, None, row_keys, **k)
    fb.generate = gen
    args = env["base"] + env["common"] + ["--ridge-out-root", os.path.join(env["tmp"], "re"), "--ridge-a-layers", "2,4",
                                          "--rows", "3", "--gen-rows", "2", "--gen-tokens", "8"]
    assert RGC.main(args, backend=fb) == 0
    j = json.load(open(os.path.join(env["tmp"], "re", "qwen3.5-2b", "gsm8k", "gpu_check.json")))
    assert j["ok"] and j["c1"]["zero_bit_exact"] and j["c1"]["rank1_vs_lpdelta_bit_exact"] and j["c1"]["rank1_moves_states"]
    assert j["c3"]["cached_vs_forward_exact_share"] > 0.9 and j["c4"]["wall_s"] >= 0


def test_arm_block_frees_non_finalist_edits(monkeypatch):
    import types
    import ridge_edit as RE
    rows = [dict(name=f"r{i}", arm="x", tf=dict(tf_score=float(i), kl_agree=0.0), edits={1: i}) for i in range(5)]
    monkeypatch.setattr(RE, "val_select", lambda dst, src, b, led, fa: (None, dict(reason="t"), []))
    monkeypatch.setattr(RE, "test_block", lambda *a, **k: None)
    dst = types.SimpleNamespace(a=types.SimpleNamespace(finalists=2, ridge_screen_only=False))
    out = RE.arm_block(dst, None, None, None, rows, ["x"], 0, None)
    assert out["x"]["finalists"] == ["r4", "r3"]
    assert [("edits" in r) for r in rows] == [False, False, False, True, True]
