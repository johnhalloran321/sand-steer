"""CPU tests of rev 7 (stage think_edit_gate): LP solves in CPU worker processes, overlapped with GPU work.
Parity: E1 / E4 / E3 with --lp-workers 2 give byte-identical LP solutions and identical step results (timing fields
aside) to --lp-workers 0 (sequential in the model process), on the fake pair + tiny random Qwen3 used by the
pipeline test (stub backend; deterministic seeds). Also: worker failure is loud, resume reuses the cache files, the
worker never imports MLX, and the ledger splits overlapped vs exposed CPU time. No weights are loaded."""
from __future__ import annotations

import glob
import json
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in ("think_edit", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", p))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tests", "think"))
mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import te_lp_pool as LPP   # noqa: E402

TIMING = {"compute", "wall_s", "solve_s", "lp_solve_s", "lp_pool", "peak_mb", "secs", "t_submit"}


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in TIMING}
    if isinstance(o, list):
        return [strip(x) for x in o]
    return o


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The pipeline (cache, e1, e4, e2, e3) twice on one fake pair: --lp-workers 0 and 2 (separate te tags)."""
    from test_think_edit import tiny
    from fake_think_backend import FakeBackend, args_for, write_gsm8k
    import think_steer as TS
    import think_edit as TE
    from steering.backends import mlx_backend as MB
    from steering.interventions import AddVector
    tmp = str(tmp_path_factory.mktemp("lppool"))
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

    def run_arm(ctx, arm, split, ids, on, spec, steering=None, *a, **k):
        if steering is not None:
            st = steering(None)
            if not isinstance(st.intervention, AddVector):
                steering = None
        return orig(ctx, arm, split, ids, on, spec, steering, *a, **k)
    TS.run_arm = run_arm
    rng = np.random.default_rng(0)
    jl = os.path.join(tmp, "jl.npz")
    np.savez(jl, meta=np.array("{}"), **{f"L{l}": (np.eye(64) + 0.01 * rng.normal(size=(64, 64))).astype(np.float32)
                                          for l in range(8)})
    te = base + ["--te-out-root", os.path.join(tmp, "te"), "--max-answer", "16", "--rdo-steps", "4",
                 "--rdo-eval-every", "2", "--rdo-batch", "8", "--lp-ks", "4", "--lp-eps-fracs", "0.3,1.0",
                 "--lp-prefilter", "16", "--lp-strengths", "0.05", "--e1-strengths", "raw,0.1", "--rdo-lams", "1",
                 "--rdo-scales", "1", "--screen-items", "4", "--test-tf-items", "4", "--finalists", "1",
                 "--e4-finalists", "1", "--jlens", jl, "--jlens-min-agree", "0", "--e3-layers", "2",
                 "--e3-deltas", "1", "--e3-scales", "1", "--e3-resolve", "1", "--e3-verify-items", "4",
                 "--e3-k", "4", "--chunk-tokens", "16", "--tok-budget", "256", "--pdhg-iters", "3000",
                 "--ignore-gate", "--jlens-offset-margin", "1.0"]
    out = {}
    try:
        for w in (0, 2):
            args = te + ["--te-tag", f"w{w}", "--lp-workers", str(w)]
            for step in ("cache", "e1", "e4", "e2", "e3"):
                assert TE.main(args + ["--step", step], backend=fb) == 0, (w, step)
            out[w] = os.path.join(tmp, "te", "qwen3.5-2b", f"gsm8k_w{w}")
    finally:
        TS.run_arm = orig
    return out, te, fb


def test_workers_byte_identical_to_sequential(runs):
    out, _, _ = runs
    for exp in ("e1", "e4", "e3"):
        f0 = sorted(os.path.basename(x) for x in glob.glob(os.path.join(out[0], exp, "lp", "L*.npz")))
        f2 = sorted(os.path.basename(x) for x in glob.glob(os.path.join(out[2], exp, "lp", "L*.npz")))
        assert f0 and f0 == f2, exp                                  # the same cache keys
        for f in f0:
            v0, i0 = LPP.load_npz(os.path.join(out[0], exp, "lp", f))
            v2, i2 = LPP.load_npz(os.path.join(out[2], exp, "lp", f))
            assert (v0 is None) == (v2 is None)
            if v0 is not None:
                assert v0.dtype == v2.dtype and v0.tobytes() == v2.tobytes(), (exp, f)
            assert strip(i0) == strip(i2), (exp, f)
        j0 = json.load(open(os.path.join(out[0], f"{exp}.json")))
        j2 = json.load(open(os.path.join(out[2], f"{exp}.json")))
        assert "lp_pool" in j2 and "lp_pool" not in j0
        for k in ("screen", "finalists", "val", "selection", "pick", "test", "variants", "solves", "lp"):
            if k in j0:
                assert strip(j0[k]) == strip(j2[k]), (exp, k)
        assert j0["settings_hash"] == j2["settings_hash"] or j0["settings"]["te_tag"] != j2["settings"]["te_tag"]
        assert not os.path.exists(os.path.join(out[2], exp, "lp", "data"))     # worker inputs removed


def test_ledger_splits_overlapped_and_exposed(runs):
    out, _, _ = runs
    for exp in ("e1", "e4"):
        j2 = json.load(open(os.path.join(out[2], f"{exp}.json")))
        devs = {r["device"] for r in j2["compute"]["stages"] if r["stage"].split(".")[1] in ("lp_solve", "lp_wait")}
        assert devs == {"cpu_overlapped", "cpu"}, (exp, devs)           # worker solves + exposed waits
        assert j2["lp_pool"]["jobs"] > 0 and j2["lp_pool"]["exposed_s"] >= 0
        assert "cpu_overlapped_h" in j2["compute"]["totals"]
        j0 = json.load(open(os.path.join(out[0], f"{exp}.json")))
        assert {r["device"] for r in j0["compute"]["stages"] if r["stage"].split(".")[1] in ("lp_solve", "lp_wait")} == {"cpu"}
    j3 = json.load(open(os.path.join(out[2], "e3.json")))
    assert j3["lp_pool"]["jobs"] >= 2 * 2 * 2           # first solves of 2 layers x 2 variants x 2 eps queued


def test_resume_reuses_finished_solves(runs, tmp_path):
    """A rerun of a finished LP step loads every solve from the cache files (no worker job, no in-process solve)."""
    import think_edit as TE
    out, te, fb = runs
    os.remove(os.path.join(out[2], "e4.json"))
    calls = []
    orig = LPP.solve_lp_job
    LPP.solve_lp_job = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        assert TE.main(te + ["--te-tag", "w2", "--lp-workers", "2", "--step", "e4"], backend=fb) == 0
    finally:
        LPP.solve_lp_job = orig
    j = json.load(open(os.path.join(out[2], "e4.json")))
    assert not calls and j["lp_pool"]["jobs"] == 0


def test_worker_failure_is_loud_and_worker_has_no_mlx(tmp_path):
    import te_core as K
    pool = LPP.LPPool(1, str(tmp_path / "jobs"))
    pool.submit(str(tmp_path / "out_bad.npz"), dict(key=dict(variant="ours"), A_div=str(tmp_path / "missing.npy"),
                                                    A_agree=str(tmp_path / "missing2.npy"), delta=1.0, eps=0.1,
                                                    C=10.0, prefilter=8, k=4, tl=60.0))
    with pytest.raises(SystemExit, match="THINK_EDIT_FAIL lp-worker"):
        pool.wait(str(tmp_path / "out_bad.npz"))
    # a good job: the worker result equals the in-process solve, and the worker never imported MLX
    r = np.random.default_rng(3)
    Ad = (np.abs(r.standard_normal((40, 24))) * 0.5).astype(np.float32)
    Ag = (r.standard_normal((30, 24)) * 0.3).astype(np.float32)
    d = LPP.save_array(str(tmp_path / "d.npy"), Ad)
    g = LPP.save_array(str(tmp_path / "g.npy"), Ag)
    pool = LPP.LPPool(2, str(tmp_path / "jobs2"))
    key = dict(variant="barry", k=4, v_max_x_delta=10.0)
    out = str(tmp_path / "ok.npz")
    pool.submit(out, dict(key=key, A_div=d, A_agree=g, delta=1.0, eps=1.0, C=10.0, prefilter=8, k=4, tl=60.0,
                          pdhg=dict(iters=2000, omega=100.0, tol=1e-5)))
    _, res = pool.wait(out)
    assert res["mlx_imported"] is False
    v_w, _ = LPP.load_npz(out)
    v_s, _ = LPP.solve_lp_job(key, Ad, Ag, 1.0, 1.0, 10.0, 8, 4, 60.0, None, dict(iters=2000, omega=100.0, tol=1e-5))
    assert v_w.tobytes() == v_s.tobytes()
    st = pool.close()
    assert st["jobs"] == 1 and not any(f.startswith("job_") for f in os.listdir(tmp_path / "jobs2"))
    assert K.Ledger().totals()["cpu_overlapped_h"] == 0
