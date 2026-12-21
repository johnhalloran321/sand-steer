"""stage mlx_lp: the MLX PDHG solvers against the numpy ones, on the MLX CPU DEVICE ONLY (nothing touches the Metal GPU).

Covers: parity (objective, v, nonzero pattern, Barry support / columns) at real shapes scaled down, the check / stopping
schedule (stopping iteration identical, including an early stop), the qp_l2 diagnostics (rel_gap, conv_*, converged,
best_is_last, n_at_vmax, div_satisfied), the operator-norm estimate, iteration-count semantics (0, 1, 199, 200, 201),
near-tie detection (support cut, stopping rule), the memory gate and the worker guard.
On the CPU device MLX's matvecs often reduce exactly as numpy's Accelerate BLAS does; for the fixture of
test_cpu_device_bit_exact the results are bit-identical, the strongest available check that the port keeps numpy's
operation order. Other shapes differ at ~1e-7 (another reduction order), as the GPU will (larger); the tolerances are
checked on real problems by the CPU replay tests and the GPU check (README).
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in (os.path.join(ROOT, "scripts", "think_edit"), os.path.join(ROOT, "scripts", "think")):
    if p not in sys.path:
        sys.path.insert(0, p)

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)                  # hard rule: CPU device only in tests

import te_core as K           # noqa: E402
import te_lp_mlx as LM        # noqa: E402
import te_opv as OV           # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_and_clean_env(monkeypatch):
    mx.set_default_device(mx.cpu)
    monkeypatch.delenv(LM.ENV_WORKER, raising=False)
    monkeypatch.delenv(LM.ENV_MAX_GB, raising=False)
    yield
    assert mx.default_device() == mx.cpu


def _lp(seed=0, nR=40, nA=60, P=900, scale=1.0, sparse_cols=None):
    """Real-like rows: heavy-tailed activations (down_proj inputs / joint V columns are spiky), optional informative
    columns so the LP has a clear sparse answer."""
    rng = np.random.default_rng(seed)
    Ad = (rng.standard_t(4, size=(nR, P)) * scale).astype(np.float32)
    Ag = (rng.standard_t(4, size=(nA, P)) * scale).astype(np.float32)
    if sparse_cols:
        Ad[:, :sparse_cols] += 3.0 * scale
    return Ad, Ag


SHAPES = [("e1_like", 60, 60, 240), ("opv_like_wide", 20, 20, 3000), ("agree_heavy", 10, 90, 400)]


@pytest.mark.parametrize("name,nR,nA,P", SHAPES)
@pytest.mark.parametrize("iters", [0, 1, 199, 200, 201, 2400])
def test_pdhg_parity(name, nR, nA, P, iters):
    Ad, Ag = _lp(1, nR, nA, P, sparse_cols=5)
    v0, i0 = K.pdhg(Ad, Ag, 1.0, 0.3, 10.0, cost=1.0, v_max=10.0, iters=iters, tol=1e-5)
    v1, i1 = K.pdhg(Ad, Ag, 1.0, 0.3, 10.0, cost=1.0, v_max=10.0, iters=iters, tol=1e-5, backend="mlx")
    assert i1["backend"] == "mlx" and "backend" not in i0
    assert i1["iters"] == i0["iters"]
    for k in ("solver", "v_max", "n_at_vmax", "status", "nnz_v", "div_satisfied", "agree_within", "size"):
        assert i1[k] == i0[k], k
    if np.isfinite(i0["objective"]):
        c = LM.compare(v0, v1, i0["objective"], i1["objective"])
        assert c["obj_rel"] <= LM.OBJ_REL_TOL and c["v_rel_l2"] <= LM.V_REL_TOL and c["same_pattern"]
    else:
        assert not np.isfinite(i1["objective"])
    assert set(i0) <= set(i1)                      # every numpy field is present, mlx adds backend / mlx only
    assert set(i1) - set(i0) == {"backend", "mlx"}


def test_cpu_device_bit_exact():
    """On the CPU device the port reproduces numpy bit for bit (same BLAS, same operation order, same host
    arithmetic). Strongest check of the port itself; the GPU's reduction order is covered by the GPU check."""
    Ad, Ag = _lp(2, 50, 70, 700, sparse_cols=4)
    v0, i0 = K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, cost=1.0, v_max=10.0, iters=2601)
    v1, i1 = LM.pdhg(Ad, Ag, 1.0, 0.5, 10.0, cost=1.0, v_max=10.0, iters=2601)
    assert np.array_equal(v0, v1) and i0["objective"] == i1["objective"]
    q0, j0 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.1, 10.0, 2601)
    q1, j1 = LM.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.1, 10.0, 2601)
    assert np.array_equal(q0, q1) and j0["rel_gap"] == j1["rel_gap"] and j0["dual"] == j1["dual"]


def test_power_iteration_L_matches():
    Ad, Ag = _lp(3, 30, 50, 500)
    K_ = np.concatenate([-Ad, Ag])
    x = np.random.default_rng(0).standard_normal(500).astype(np.float32)
    for _ in range(50):
        x = K_.T @ (K_ @ x)
        x /= np.linalg.norm(x) + 1e-30
    L_np = float(np.linalg.norm(K_ @ x))
    _, i1 = LM.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=1)
    assert abs(i1["mlx"]["L"] - L_np) / L_np <= 1e-6


def test_schedule_matches_numpy_checks():
    for iters in (0, 1, 2, 199, 200, 201, 401, 1000, 2001, 20000):
        mine = [c for _, c in LM._schedule(iters)]
        ref = [it for it in range(iters) if it % 200 == 0 or it == iters - 1]
        assert mine == ref, iters
        starts = [s for s, _ in LM._schedule(iters)]
        assert starts == [0] + [c + 1 for c in ref[:-1]] if ref else starts == []


def test_early_stop_same_iteration():
    """An easy LP whose objective settles: numpy stops at a check after 2000 iterations; mlx must stop at the same
    check, and report the stop and its ratio."""
    Ad, Ag = _lp(4, 30, 30, 60, sparse_cols=6)
    v0, i0 = K.pdhg(Ad, Ag, 1.0, 5.0, 10.0, cost=1.0, v_max=10.0, iters=20000, tol=1e-4)
    v1, i1 = K.pdhg(Ad, Ag, 1.0, 5.0, 10.0, cost=1.0, v_max=10.0, iters=20000, tol=1e-4, backend="mlx")
    assert i0["iters"] < 20000, "fixture must stop early"
    assert i1["iters"] == i0["iters"]
    st = i1["mlx"]["stop"]
    assert st["stopped_early"] and st["ratio_at_stop"] < 1.0 and st["ratio_min"] <= st["ratio_at_stop"]


def test_qp_l2_diagnostics_match():
    Ad, Ag = _lp(5, 40, 40, 800, sparse_cols=3)
    for iters in (2001, 4200):
        v0, i0 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.05, 2.0, iters)
        v1, i1 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.05, 2.0, iters, backend="mlx")
        assert set(i1) - set(i0) == {"backend", "mlx"}
        for k in ("iters", "converged", "best_is_last", "n_at_vmax", "div_satisfied", "agree_within", "nnz_v",
                  "conv_first_iter", "size", "solver", "variant", "lam", "v_max"):
            assert i1[k] == i0[k], k
        for k in ("rel_gap", "objective", "dual", "l2", "conv_angle_last", "conv_rate", "conv_remaining_angle",
                  "obj_rel_change"):
            a, b = i0[k], i1[k]
            assert (a is None and b is None) or abs(a - b) <= LM.OBJ_REL_TOL * max(1.0, abs(a)), k
        assert LM.compare(v0, v1)["v_rel_l2"] <= LM.V_REL_TOL


def test_qp_l2_none_paths():
    Ad, Ag = _lp(6, 5, 5, 30)
    v0, i0 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 1.0, 10.0, 0)
    v1, i1 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 1.0, 10.0, 0, backend="mlx")
    assert v0 is None and v1 is None and i0["iters"] == i1["iters"] == 1


def test_per_row_delta_and_empty_agree():
    Ad, Ag = _lp(7, 25, 0, 300)
    dl = np.linspace(0.5, 2.0, 25)
    v0, i0 = K.pdhg(Ad, Ag, dl, 0.5, 10.0, cost=1.0, v_max=20.0, iters=601)
    v1, i1 = K.pdhg(Ad, Ag, dl, 0.5, 10.0, cost=1.0, v_max=20.0, iters=601, backend="mlx")
    assert i0["agree_within"] is None and i1["agree_within"] is None
    assert LM.compare(v0, v1, i0["objective"], i1["objective"])["obj_rel"] <= LM.OBJ_REL_TOL


@pytest.mark.parametrize("k", [3, 8])
def test_lp_fit_barry_support_and_pattern(k):
    Ad, Ag = _lp(8, 60, 60, 500, sparse_cols=12)
    sc = np.concatenate([Ad, Ag]).astype(np.float64).std(0)
    v0, i0 = K.lp_fit_barry(Ad, Ag, 1.0, 0.3, 10.0, k=k, scale=sc, iters=2201, v_max=10.0)
    v1, i1 = K.lp_fit_barry(Ad, Ag, 1.0, 0.3, 10.0, k=k, scale=sc, iters=2201, v_max=10.0, backend="mlx")
    assert "support_cut" not in i0 and "stage2_small_nonzero" not in i0      # numpy info unchanged
    assert i1["columns"] == i0["columns"]
    assert i1["stage1"]["iters"] == i0["stage1"]["iters"] and i1["stage2"]["iters"] == i0["stage2"]["iters"]
    assert i1["support_cut"]["k"] == k and isinstance(i1["support_cut"]["near_tie"], bool)
    assert LM.compare(v0, v1)["same_pattern"]


def test_topk_margin_flags_near_ties():
    s = np.array([5.0, 4.0, 3.0, 2.9999, 1.0])
    m = LM.topk_margin(s, 3)
    assert m["near_tie"] and m["kth"] == 3.0 and m["next"] == 2.9999
    m = LM.topk_margin(np.array([5.0, 4.0, 3.0, 1.0]), 3)
    assert not m["near_tie"] and abs(m["gap_rel"] - 2.0 / 3.0) < 1e-12
    # the cut is te_core's: argsort(-s, stable)[:k]; equal scores -> lower index kept, gap 0 -> near tie
    s = np.array([1.0, 2.0, 2.0, 0.5])
    keep = np.sort(np.argsort(-s, kind="stable")[:2])
    assert list(keep) == [1, 2] and not LM.topk_margin(s, 2)["near_tie"]
    assert LM.topk_margin(s, 1)["near_tie"] and LM.topk_margin(s, 1)["gap_rel"] == 0.0
    assert LM.topk_margin(s, 4)["gap_rel"] is None


def test_stop_near_tie_flag():
    d = {}
    hist = [10.0] * 5 + [10.0 + 1.03e-4]                  # ratio ~1.03: not stopped, but within 5 %
    assert not LM._stop(hist, hist[-1], 2200, 1e-5, d)
    assert LM._stop_info(d, False)["near_tie"]
    d = {}
    hist = [10.0] * 5 + [12.0]
    assert not LM._stop(hist, 12.0, 2200, 1e-5, d) and not LM._stop_info(d, False)["near_tie"]
    d = {}
    assert not LM._stop([1.0] * 6, 1.0, 2000, 1e-5, d) and "ratio_min" not in d     # it > 2000 is strict


def test_memory_gate(monkeypatch):
    monkeypatch.setenv(LM.ENV_MAX_GB, "0.0001")
    Ad, Ag = _lp(9, 5, 5, 40)
    with pytest.raises(RuntimeError, match="THINK_EDIT_FAIL lp-mlx memory"):
        K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=3, backend="mlx")
    monkeypatch.delenv(LM.ENV_MAX_GB)
    plan = LM.mem_plan(1228, 196608, "full_band")
    assert abs(plan["k_gb"] - 1228 * 196608 * 4 / 2 ** 30) < 1e-3 and plan["add_peak_gb"] > 2 * plan["k_gb"] - 1e-3


def test_worker_guard(monkeypatch):
    monkeypatch.setenv(LM.ENV_WORKER, "1")
    Ad, Ag = _lp(10, 5, 5, 40)
    with pytest.raises(RuntimeError, match="worker"):
        K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=3, backend="mlx")
    v, _ = K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=3)          # numpy unaffected
    assert v is not None


def test_bad_backend():
    Ad, Ag = _lp(11, 5, 5, 40)
    with pytest.raises(ValueError):
        K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=3, backend="cuda")


def test_compile_off_same_result():
    Ad, Ag = _lp(12, 20, 20, 300, sparse_cols=3)
    v1, i1 = LM.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=401)
    v2, i2 = LM.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=401, compile_=False)
    assert i1["iters"] == i2["iters"]
    c = LM.compare(v1, v2, i1["objective"], i2["objective"])
    assert c["obj_rel"] <= LM.OBJ_REL_TOL and c["v_rel_l2"] <= LM.V_REL_TOL and c["same_pattern"]


def test_eval_cadence_irrelevant(monkeypatch):
    Ad, Ag = _lp(13, 20, 20, 300, sparse_cols=3)
    monkeypatch.setenv(LM.ENV_EVAL_EVERY, "7")
    v1, i1 = LM.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=401)
    monkeypatch.setenv(LM.ENV_EVAL_EVERY, "200")
    v2, i2 = LM.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=401)
    assert i1["mlx"]["eval_every"] == 7 and i2["mlx"]["eval_every"] == 200
    assert np.array_equal(v1, v2)


def test_robust_parity_if_noise_reg_present():
    NR = pytest.importorskip("te_noise_reg")
    Ad, Ag = _lp(14, 50, 50, 8, sparse_cols=2)
    for rho in (0.0, 0.05):
        v0, i0 = NR.pdhg_robust(Ad, Ag, 1.0, 0.5, 10.0, rho, cost=1e-3, v_max=10.0, iters=2601)
        v1, i1 = LM.pdhg_robust(Ad, Ag, 1.0, 0.5, 10.0, rho, cost=1e-3, v_max=10.0, iters=2601)
        assert i1["iters"] == i0["iters"] and set(i1) - set(i0) == {"backend", "mlx"}
        for k in ("div_satisfied", "agree_within", "div_satisfied_robust", "agree_within_robust", "n_at_vmax",
                  "nnz_v", "size"):
            assert i1[k] == i0[k], k
        c = LM.compare(v0, v1, i0["objective"], i1["objective"])
        assert c["obj_rel"] <= LM.OBJ_REL_TOL and c["v_rel_l2"] <= LM.V_REL_TOL and c["same_pattern"]


# ------------------------------------------------------------------------------------------------ rev 2 (review)
def test_device_memory_released_after_solve():
    """review M1: the solver drops its K and returns MLX's buffer cache (no ~K-sized leftover in the process)."""
    Ad, Ag = _lp(15, 200, 200, 4000)
    mx.clear_cache()
    K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=201, backend="mlx")
    kb = (400 * 4000 * 4)
    assert mx.get_cache_memory() < 0.1 * kb and mx.get_active_memory() < 0.1 * kb
    OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.1, 10.0, 201, backend="mlx")
    assert mx.get_cache_memory() < 0.1 * kb and mx.get_active_memory() < 0.1 * kb


@pytest.mark.parametrize("vmax", [None, 0, 0.0])
def test_falsy_vmax(vmax):
    Ad, Ag = _lp(16, 20, 20, 120, sparse_cols=3)
    v0, i0 = K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, v_max=vmax, iters=801)
    v1, i1 = K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, v_max=vmax, iters=801, backend="mlx")
    assert i0["v_max"] is None and i1["v_max"] is None and i0["n_at_vmax"] == i1["n_at_vmax"] == 0
    assert LM.compare(v0, v1, i0["objective"], i1["objective"])["obj_rel"] <= LM.OBJ_REL_TOL
    q0, j0 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.1, vmax, 801)
    q1, j1 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.1, vmax, 801, backend="mlx")
    assert j0["v_max"] is None and j1["v_max"] is None and abs(j0["rel_gap"] - j1["rel_gap"]) <= LM.OBJ_REL_TOL


def test_no_change_rows():
    Ad, Ag = _lp(17, 0, 30, 100)
    Ad = np.zeros((0, 100), np.float32)
    v0, i0 = K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=401)
    v1, i1 = K.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=401, backend="mlx")
    assert i0["div_satisfied"] is None and i1["div_satisfied"] is None and i0["iters"] == i1["iters"]
    assert LM.compare(v0, v1, i0["objective"], i1["objective"])["obj_rel"] <= LM.OBJ_REL_TOL


def test_stop_near_tie_any_check():
    """review S3: a check at ratio ~1.02 before a later stop is still flagged."""
    d = {}
    hist = [10.0] * 5 + [10.0 + 1.02e-4]
    assert not LM._stop(hist, hist[-1], 2200, 1e-5, d)
    hist = hist + [10.0] * 4 + [10.0]
    assert LM._stop(hist, 10.0, 3200, 1e-5, d)
    info = LM._stop_info(d, True)
    assert info["stopped_early"] and info["near_tie"]


def test_eval_every_zero_is_clamped(monkeypatch):
    monkeypatch.setenv(LM.ENV_EVAL_EVERY, "0")
    Ad, Ag = _lp(18, 5, 5, 40)
    _, i1 = LM.pdhg(Ad, Ag, 1.0, 0.5, 10.0, iters=31)
    assert i1["mlx"]["eval_every"] == 1


# ------------------------------------------------------------------------------------------------ rev 2: warm start
def _orig_qp_l2():
    """The pre-mlx_lp te_opv.qp_l2 (the live repo's file while it is unpatched), loaded under another name."""
    import importlib.util
    live = os.path.join(os.environ["SAND_TEST_ROOT"], "scripts", "think_edit", "te_opv.py")
    if not os.path.exists(live) or "warm_init" in open(live).read():
        pytest.skip("the unpatched te_opv.py is not available (patch applied)")
    spec = importlib.util.spec_from_file_location("te_opv_orig", live)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.qp_l2


def test_qp_l2_warm_off_is_the_original():
    """Warm start off (default) == the pre-patch qp_l2, bit for bit (v and every info field but the timing)."""
    orig = _orig_qp_l2()
    Ad, Ag = _lp(19, 30, 30, 400, sparse_cols=3)
    v0, i0 = orig(Ad, Ag, 1.0, 0.5, 10.0, 0.01, 10.0, 2601)
    v1, i1 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.01, 10.0, 2601)
    assert np.array_equal(v0, v1)
    i0.pop("solve_s"), i1.pop("solve_s")
    # rev 3: the only differences are the gap guard's: conv_gap_ok added, converged = old converged AND the gap test
    gap_ok = i1.pop("conv_gap_ok")
    assert gap_ok == (i1["rel_gap"] <= OV.CONV_MAX_GAP)
    assert i1.pop("converged") == (i0.pop("converged") and gap_ok)
    assert i0 == i1


def test_qp_l2_warm_numpy_vs_mlx_and_state():
    Ad, Ag = _lp(20, 30, 30, 400, sparse_cols=3)
    x0 = np.random.default_rng(0).standard_normal(400).astype(np.float32) * 0.1
    y0 = np.abs(np.random.default_rng(1).standard_normal(60)).astype(np.float32)
    v0, i0 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.01, 10.0, 2601, x0=x0, y0=y0, return_state=True)
    v1, i1 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.01, 10.0, 2601, x0=x0, y0=y0, return_state=True, backend="mlx")
    assert i0["warm"] == i1["warm"] == dict(x0=True, y0=True) and len(i0["y_last"]) == len(i1["y_last"]) == 60
    assert i0["iters"] == i1["iters"] and LM.compare(v0, v1)["v_rel_l2"] <= LM.V_REL_TOL
    assert abs(i0["rel_gap"] - i1["rel_gap"]) <= LM.OBJ_REL_TOL * max(1.0, abs(i0["rel_gap"]))
    with pytest.raises(ValueError):
        OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.01, 10.0, 10, x0=np.zeros(5))
    # chaining: a second solve warm-started from the first one's (v, y_last) starts where the first stopped
    v2, i2 = OV.qp_l2(Ad, Ag, 1.0, 0.5, 10.0, 0.01, 10.0, 201, x0=v0, y0=np.array(i0["y_last"], np.float32))
    assert LM.compare(v0, v2)["v_rel_l2"] < 0.05


# ------------------------------------------------------------------------------------------------ rev 2: warm-start
# evidence (user Revision 1 asked to SHOW that the warm start converges in fewer iterations). What the synthetic QP
# shows (README "L2 convergence: evidence"), each locked in by a test:
#   * a warm start from the PREVIOUS L2 solve (primal + dual; the chain's secant re-solve) reaches in 2,000 iterations
#     an error the cold start does not reach in 20,000 -> fewer iterations: yes;
#   * a warm start from the L1 / Barry solution does NOT: under omega = 100 the primal step is tiny, the iterate stays
#     near the L1 point (~0.8 rad from the optimum) and conv_estimate even calls it converged;
#   * the step balance omega dominates: omega = 1 cuts the cold error at 20,000 iterations several-fold.
def _syn_qp(seed=0, nR=150, P=1500):
    rng = np.random.default_rng(seed)
    Ad = rng.standard_t(4, size=(nR, P)).astype(np.float32)
    Ag = rng.standard_t(4, size=(nR, P)).astype(np.float32)
    Ad[:, :20] += 1.5
    return Ad, Ag


def _rel(v, ref):
    return float(np.linalg.norm(np.asarray(v, np.float64) - ref) / np.linalg.norm(ref))


@pytest.fixture(scope="module")
def syn():
    Ad, Ag = _syn_qp()
    ref, iref = OV.qp_l2(Ad, Ag, 1.0, 1.0, 10.0, 0.01, 10.0, 150000, tol=0.0, omega=1.0)    # the optimum (gap ~1e-5)
    s = np.random.default_rng(5).uniform(0.9, 1.1, size=(len(Ad), 1)).astype(np.float32)
    Ad2 = (Ad * s).astype(np.float32)                                                     # a secant-rescaled re-solve
    ref2, _ = OV.qp_l2(Ad2, Ag, 1.0, 1.0, 10.0, 0.01, 10.0, 150000, tol=0.0, omega=1.0)
    return dict(Ad=Ad, Ag=Ag, ref=np.asarray(ref, np.float64), Ad2=Ad2, ref2=np.asarray(ref2, np.float64), iref=iref)


def test_warm_from_previous_l2_needs_fewer_iterations(syn):
    Ad, Ag, Ad2 = syn["Ad"], syn["Ag"], syn["Ad2"]
    vp, ip = OV.qp_l2(Ad, Ag, 1.0, 1.0, 10.0, 0.01, 10.0, 20000, tol=0.0, return_state=True)
    yp = np.array(ip["y_last"], np.float32)
    for be in ("numpy", "mlx"):
        vw, iw = OV.qp_l2(Ad2, Ag, 1.0, 1.0, 10.0, 0.01, 10.0, 2000, tol=0.0, x0=vp, y0=yp, backend=be)
        vc, ic = OV.qp_l2(Ad2, Ag, 1.0, 1.0, 10.0, 0.01, 10.0, 20000, tol=0.0, backend=be)
        assert iw["warm"] == dict(x0=True, y0=True)
        assert _rel(vw, syn["ref2"]) < _rel(vc, syn["ref2"]), be      # warm @ 2,000 beats cold @ 20,000


def test_warm_from_l1_does_not_converge_faster(syn):
    Ad, Ag = syn["Ad"], syn["Ag"]
    sc = np.concatenate([Ad, Ag]).astype(np.float64).std(0)
    v1, _ = K.lp_fit_barry(Ad, Ag, 1.0, 1.0, 10.0, k=16, scale=sc, iters=20000, v_max=10.0)
    vw, iw = OV.qp_l2(Ad, Ag, 1.0, 1.0, 10.0, 0.01, 10.0, 20000, tol=0.0, x0=v1)
    vc, ic = OV.qp_l2(Ad, Ag, 1.0, 1.0, 10.0, 0.01, 10.0, 20000, tol=0.0)
    ew, ec = _rel(vw, syn["ref"]), _rel(vc, syn["ref"])
    assert ew > 2 * ec                       # the L1 warm start is far worse at the same budget ...
    assert _rel(vw, v1) < 0.1 * ew           # ... because the iterate barely leaves the L1 point
    assert iw["converged"]                   # the angle estimate is fooled; at this objective scale (~1e-4) rel_gap is
    #                                          absolute and the rev-3 gap guard is inert too (README caveat; the scaled
    #                                          case is test_gap_guard_catches_stalled_warm_start)


def test_omega_dominates_l2_convergence(syn):
    Ad, Ag = syn["Ad"], syn["Ag"]
    e = {om: _rel(OV.qp_l2(Ad, Ag, 1.0, 1.0, 10.0, 0.01, 10.0, 20000, tol=0.0, omega=om)[0], syn["ref"])
         for om in (100.0, 1.0)}
    assert e[1.0] < 0.5 * e[100.0]



# ------------------------------------------------------------------------------------------------ rev 3: gap guard
def test_conv_estimate_without_gap_is_unchanged():
    rng = np.random.default_rng(0)
    snaps = [(2000 + 1000 * i, rng.standard_normal(50) * 0.01 + np.ones(50)) for i in range(4)]
    assert OV.conv_estimate(snaps) == OV._conv_angle(snaps, OV.CONV_MAX_ANGLE, OV.CONV_MIN_FIRST)
    base = OV.conv_estimate(snaps)
    good, bad = OV.conv_estimate(snaps, rel_gap=1e-3), OV.conv_estimate(snaps, rel_gap=0.5)
    assert good["conv_gap_ok"] and good["converged"] == base["converged"]
    assert not bad["conv_gap_ok"] and not bad["converged"]
    assert not OV.conv_estimate(snaps, rel_gap=float("nan"))["converged"]


def test_gap_guard_catches_stalled_warm_start():
    """audit S1 / S2: the L1 warm start's stalled iterate passes the angle test but not the gap test (objective scale
    >= ~0.1; rel_gap = gap / max(1, |obj|) is an absolute gap below that, README caveat); omega 1 passes both; numpy
    and mlx agree on the flags."""
    Ad, Ag = _syn_qp()
    S = 30.0
    sc = np.concatenate([Ad, Ag]).astype(np.float64).std(0)
    v1, _ = K.lp_fit_barry(Ad, Ag, S, S, 10.0, k=16, scale=sc, iters=20000, v_max=10 * S)
    for be in ("numpy", "mlx"):
        _, iw = OV.qp_l2(Ad, Ag, S, S, 10.0, 0.01, 10 * S, 20000, tol=0.0, x0=v1, backend=be)
        assert iw["conv_remaining_angle"] <= OV.CONV_MAX_ANGLE               # the angle test is fooled ...
        assert not iw["conv_gap_ok"] and not iw["converged"], be             # ... the gap guard is not
        _, i1 = OV.qp_l2(Ad, Ag, S, S, 10.0, 0.01, 10 * S, 20000, tol=0.0, omega=1.0, backend=be)
        assert i1["conv_gap_ok"] and i1["converged"], be


def test_l2_gonogo_requires_the_gap():
    import onpolicy_v as OPV
    l1 = [dict(variant="barry", delta_margin=1.0, eps_frac=0.5,
               history=[dict(info=dict(stage1=dict(div_satisfied=0.8)))])]

    def l2(gap):
        return [dict(delta_margin=1.0, eps_frac=0.5, history=[dict(conv=dict(
            converged=True, remaining_angle=0.01, div_satisfied=0.9, gap=gap))])]
    assert OPV.gonogo_from(l1, l2(1e-3))["go"] is True
    assert OPV.gonogo_from(l1, l2(0.5))["go"] is False          # converged by angle, but the gap says no
    assert OPV.gonogo_from(l1, l2(None))["go"] is True          # a pre-rev-3 record without a gap: angle rule only
    assert OV.CONV_MAX_GAP == 0.1
