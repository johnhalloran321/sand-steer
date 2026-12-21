"""numpy-level tests of stage noise_reg (te_noise_reg): the dropout <-> ridge derivation (exact, by enumerating masks),
rho = 0 / w = 1 parity, the confidence map, the robust LP (rho = 0 parity, HiGHS cross-check, worst-case check),
E1's LP row indices, per-level finalists and the random-baseline summary. No model, no MLX."""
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

import te_core as K           # noqa: E402
import te_ridge as RG         # noqa: E402
import te_noise_reg as NR     # noqa: E402


def _data(seed=0, nc=7, na=9, F=4, D=3):
    rng = np.random.default_rng(seed)
    Kc, Ka = rng.normal(size=(nc, F)), rng.normal(size=(na, F))
    R = rng.normal(size=(nc, D))
    Cc, Ca = Kc.T @ Kc / nc, Ka.T @ Ka / na
    B = R.T @ Kc / nc
    return Kc, Ka, R, Cc, Ca, B


# -------------------------------------------------------------------------------------------------------- A
@pytest.mark.parametrize("p", [0.1, 0.3, 0.5])
def test_dropout_second_moment_exact(p):
    k = np.random.default_rng(1).normal(size=5)
    E = NR.dropout_second_moment(k, p)
    rho = NR.dropout_rho(p)
    assert np.allclose(E, np.outer(k, k) + rho * np.diag(k * k), atol=1e-12)


@pytest.mark.parametrize("p,lam", [(0.1, 0.2), (0.3, 2.0), (0.5, 20.0)])
def test_dropout_ridge_is_the_expected_objective_minimiser(p, lam):
    """Build the EXPECTED objective's normal equations by enumerating every dropout mask of every key (change and
    leave-alone), keep mu x the clean mean diagonal, and solve: == ridge_solve_dropout."""
    Kc, Ka, R, Cc, Ca, B = _data()
    Ec = sum(NR.dropout_second_moment(k, p) for k in Kc) / len(Kc)
    Ea = sum(NR.dropout_second_moment(k, p) for k in Ka) / len(Ka)
    mu = 0.1
    m = float(np.trace(Cc + lam * Ca)) / Cc.shape[0]
    G = Ec + lam * Ea + mu * m * np.eye(Cc.shape[0])
    ref = np.linalg.solve(G, B.T).T                     # E[r k~^T] = r k^T: B unchanged
    dW, info = NR.ridge_solve_dropout(Cc, Ca, B, lam, mu, NR.dropout_rho(p))
    assert np.allclose(dW, ref, rtol=1e-9, atol=1e-12)
    assert info["rho"] == pytest.approx(p / (1 - p)) and info["mean_diag"] == pytest.approx(m)


def test_dropout_rho0_bit_exact_with_ridge_solve():
    _, _, _, Cc, Ca, B = _data(3, F=6)
    for lam in (0.2, 2.0):
        a, _ = RG.ridge_solve(Cc, Ca, B, lam, 0.1)
        b, info = NR.ridge_solve_dropout(Cc, Ca, B, lam, 0.1, 0.0)
        assert np.array_equal(a, b) and info["rho"] == 0.0


def test_dropout_shrinks_and_truncation_metric():
    _, _, _, Cc, Ca, B = _data(4, nc=5, na=5, F=8, D=4)
    w0, _ = NR.ridge_solve_dropout(Cc, Ca, B, 0.2, 0.1, 0.0)
    norms = [np.linalg.norm(NR.ridge_solve_dropout(Cc, Ca, B, 0.2, 0.1, NR.dropout_rho(p))[0]) for p in (0.1, 0.3, 0.5)]
    assert norms[0] < np.linalg.norm(w0) and norms[0] > norms[1] > norms[2]
    rho = NR.dropout_rho(0.3)
    dW, _ = NR.ridge_solve_dropout(Cc, Ca, B, 0.2, 0.1, rho)
    G = Cc + 0.2 * Ca + 0.1 * np.trace(Cc + 0.2 * Ca) / 8 * np.eye(8) + rho * np.diag(np.diag(Cc + 0.2 * Ca))
    assert np.allclose(dW @ G, B, atol=1e-10)               # the metric rank_basis(dW, B) uses: dW G = B
    U, _ = RG.rank_basis(dW, B)
    e = RG.truncate(dW, U, 1)
    cost = lambda W: np.trace((W - dW) @ G @ (W - dW).T)    # noqa: E731
    best = cost(RG.dense_of(e))
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=(4, 1))
        q /= np.linalg.norm(q)
        assert cost(q @ q.T @ dW) >= best - 1e-9


def test_dropout_rate_bounds():
    with pytest.raises(ValueError):
        NR.dropout_rho(1.0)
    with pytest.raises(ValueError):
        NR.dropout_rho(-0.1)


# -------------------------------------------------------------------------------------------------------- B
def test_conf_weights_map():
    p = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    raw = np.clip((p - 0.3) / 0.7, 0, 1)
    w, info = NR.conf_weights(p, 0.3)                       # rev 2 default: RAW weights, delta_i <= delta
    assert np.array_equal(w, raw) and w.max() <= 1.0 and np.all(w[:2] == 0) and np.all(np.diff(w) >= 0)
    assert info["renorm"] is False and info["share_zero"] == pytest.approx(2 / 6)
    wn, infon = NR.conf_weights(p, 0.3, renorm=True)        # the rev-1 variant behind --nr-conf-renorm 1
    assert np.allclose(wn, raw / raw.mean()) and wn.mean() == pytest.approx(1.0) and wn.max() > 1.0
    w0, _ = NR.conf_weights(p, 0.0)
    assert np.allclose(w0, p)
    with pytest.raises(ValueError):
        NR.conf_weights(np.array([0.1, 0.2]), 0.5)
    with pytest.raises(ValueError):
        NR.conf_weights(p, 1.0)


@pytest.mark.parametrize("n", [984, 1000, 1500])
def test_conf_weights_exact_ones_at_real_sizes(n):
    """audit S4: the parity inputs give EXACT ones at the real LP sizes (no float32 cast needed)."""
    for t in (0.0, 0.3, 0.6):
        w, _ = NR.conf_weights(np.ones(n), t)              # raw map at p = 1
        assert np.all(w == 1.0)
        wr, _ = NR.conf_weights(np.full(n, 0.8), 0.6, renorm=True)
        assert np.all(wr == 1.0)                            # equal w_raw -> exact ones under renorm


def _lp_data(seed=0, nd=40, na=40, F=24):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=F)
    Ad = rng.normal(size=(nd, F)) + 0.3 * w
    Ag = rng.normal(size=(na, F)) * 0.5
    return Ad.astype(np.float32), Ag.astype(np.float32), np.abs(rng.normal(size=F)) + 0.5


def test_conf_w1_bit_exact_with_e1_lp():
    Ad, Ag, scale = _lp_data()
    kw = dict(k=6, scale=scale, iters=3000, omega=100.0, tol=1e-5, v_max=10.0)
    v_ref, _ = K.lp_fit_barry(Ad, Ag, 1.0, 0.1, 10.0, **kw)
    for w in (NR.conf_weights(np.ones(len(Ad)), 0.3)[0], NR.conf_weights(np.full(len(Ad), 0.7), 0.0, True)[0]):
        assert np.all(w == 1.0)
        v_w, _ = K.lp_fit_barry(Ad, Ag, 1.0 * w, 0.1, 10.0, **kw)
        assert np.array_equal(v_ref, v_w)
    wv, _ = NR.conf_weights(np.linspace(0.2, 1.0, len(Ad)), 0.3)           # raw: margins only relaxed
    v_c, i_c = K.lp_fit_barry(Ad, Ag, 1.0 * wv, 0.1, 10.0, **kw)
    assert v_c is not None and not np.array_equal(v_c, v_ref)


# -------------------------------------------------------------------------------------------------------- C
def test_robust_rho0_dispatch_bit_exact():
    Ad, Ag, scale = _lp_data(1)
    kw = dict(iters=3000, omega=100.0, tol=1e-5)
    v_ref, _ = K.lp_fit_barry(Ad, Ag, 1.0, 0.2, 10.0, k=6, scale=scale, v_max=10.0, **kw)
    v_r, _ = NR.lp_fit_barry_robust(Ad, Ag, 1.0, 0.2, 10.0, 6, scale, kw["iters"], kw["omega"], kw["tol"], 10.0, 0.0)
    assert np.array_equal(v_ref, v_r)


def test_pdhg_robust_rho0_solves_the_same_lp():
    Ad, Ag, _ = _lp_data(2, F=8)
    v0, i0 = K.pdhg(Ad, Ag, 1.0, 0.3, 10.0, cost=1e-3, v_max=10.0, iters=20000, tol=1e-7)
    v1, i1 = NR.pdhg_robust(Ad, Ag, 1.0, 0.3, 10.0, 0.0, cost=1e-3, v_max=10.0, iters=20000, tol=1e-7)
    o0 = NR.robust_objective(Ad, Ag, v0, 1.0, 0.3, 10.0, 0.0, 1e-3)
    o1 = NR.robust_objective(Ad, Ag, v1, 1.0, 0.3, 10.0, 0.0, 1e-3)
    assert abs(o0 - o1) <= 1e-2 * max(1.0, abs(o0))


def _highs_robust(Ad, Ag, delta, eps, Cc, rho, cost):
    """The robust LP in split form, exactly, by HiGHS: x = [v+, v-, xi, zeta]."""
    from scipy.optimize import linprog
    Ad, Ag = np.asarray(Ad, np.float64), np.asarray(Ag, np.float64)
    nD, P = Ad.shape
    nA = len(Ag)
    rows, b = [], []
    for i in range(nD):     # -(a.v - rho |v|) - xi <= -delta
        rows.append(np.concatenate([-Ad[i] + rho, Ad[i] + rho, -np.eye(nD)[i], np.zeros(nA)]))
        b.append(-delta)
    for i in range(nA):     # +-a.v + rho |v| - zeta <= eps
        rows.append(np.concatenate([Ag[i] + rho, -Ag[i] + rho, np.zeros(nD), -np.eye(nA)[i]]))
        rows.append(np.concatenate([-Ag[i] + rho, Ag[i] + rho, np.zeros(nD), -np.eye(nA)[i]]))
        b += [eps, eps]
    c = np.concatenate([np.full(2 * P, cost), np.full(nD + nA, Cc)])
    bounds = [(0, 10.0)] * (2 * P) + [(0, None)] * (nD + nA)
    r = linprog(c, A_ub=np.array(rows), b_ub=np.array(b), bounds=bounds, method="highs")
    assert r.status == 0
    return r.x[:P] - r.x[P:2 * P], float(r.fun)


@pytest.mark.parametrize("rho", [0.05, 0.2])
def test_pdhg_robust_matches_highs_and_holds_robustly(rho):
    Ad, Ag, _ = _lp_data(3, nd=30, na=30, F=6)
    v_h, f_h = _highs_robust(Ad, Ag, 1.0, 0.5, 10.0, rho, 1e-3)
    v_p, info = NR.pdhg_robust(Ad, Ag, 1.0, 0.5, 10.0, rho, cost=1e-3, v_max=10.0, iters=40000, tol=1e-8)
    f_p = NR.robust_objective(Ad, Ag, v_p, 1.0, 0.5, 10.0, rho, 1e-3)
    assert abs(f_p - f_h) <= 2e-2 * max(1.0, abs(f_h))
    # robust_check's closed form == the explicit worst-case perturbations
    ch, up, lo = NR.worst_case_rows(Ad, Ag, v_p, rho)
    l1 = np.abs(v_p).sum()
    assert np.allclose(ch, Ad.astype(np.float64) @ v_p - rho * l1)
    assert np.allclose(np.maximum(up, -lo), np.abs(Ag.astype(np.float64) @ v_p) + rho * l1)
    chk = NR.robust_check(Ad, Ag, v_p, 1.0, 0.5, rho)
    assert chk["div_satisfied_robust"] == pytest.approx(float(np.mean(ch >= 1.0 - 1e-4)))
    # robustness costs margin: the robust solution's worst-case satisfaction beats the nominal solution's
    v_n, _ = NR.pdhg_robust(Ad, Ag, 1.0, 0.5, 10.0, 0.0, cost=1e-3, v_max=10.0, iters=40000, tol=1e-8)
    nom = NR.robust_check(Ad, Ag, v_n, 1.0, 0.5, rho)
    assert chk["div_satisfied_robust"] + chk["agree_within_robust"] >= \
        nom["div_satisfied_robust"] + nom["agree_within_robust"] - 1e-9


def test_lp_fit_barry_robust_shares_stage1_and_support(tmp_path):
    Ad, Ag, scale = _lp_data(4)
    kw = dict(iters=3000, omega=100.0, tol=1e-5)
    s1 = str(tmp_path / "s1.npz")
    v, info = NR.lp_fit_barry_robust(Ad, Ag, 1.0, 0.2, 10.0, 6, scale, kw["iters"], kw["omega"], kw["tol"], 10.0, 0.3, s1)
    v1, i1 = K.pdhg(Ad, Ag, 1.0, 0.2, 10.0, cost=1.0, v_max=10.0, **kw)
    keep = np.sort(np.argsort(-(np.abs(v1) * scale), kind="stable")[:6])
    assert info["support"] == [int(c) for c in keep] and not info["stage1_cached"]
    assert info["rho"] == pytest.approx(0.3 * float(np.mean(scale[keep])))
    assert set(np.flatnonzero(v)) <= set(keep.tolist())
    v2, info2 = NR.lp_fit_barry_robust(Ad, Ag, 1.0, 0.2, 10.0, 6, scale, kw["iters"], kw["omega"], kw["tol"], 10.0, 1.0,
                                       s1)
    assert info2["stage1_cached"] and info2["support"] == info["support"]
    # a larger radius never buys a larger L1 norm here; an all-zero robust solution is reported as no edit (None)
    assert v2 is None or np.abs(v2).sum() <= np.abs(v).sum() + 1e-6


# --------------------------------------------------------------------------------------------- data / selection
class _S:
    def __init__(self, div, A):
        self.sel = dict(div=div)
        self._A = A

    def A(self, l):
        return self._A


def test_lp_index_equals_think_edit_lp_data():
    import types
    import think_edit as TE
    rng = np.random.default_rng(5)
    div = rng.random(300) < 0.4
    A = (rng.normal(size=(300, 8)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    a = types.SimpleNamespace(lp_max_div=50, lp_max_agree=60)
    Ad, Ag = TE.lp_data(_S(div, A), 3, a, 11)
    d, g = NR.lp_index(div, None, 50, 60, 11)
    assert np.array_equal(TE.bits_f32(A[d]), Ad) and np.array_equal(TE.bits_f32(A[g]), Ag)
    allow = np.arange(300) < 150
    d2, g2 = NR.lp_index(div, allow, 50, 60, 11)
    assert np.all(allow[d2]) and np.all(allow[g2]) and np.all(div[d2]) and not np.any(div[g2])


def test_finalists_per_level():
    rows = []
    for lv in ("p0.1", "p0.3", "p0.5"):
        for q in range(3):
            rows.append(dict(name=f"{lv}_{q}", nr_level=lv, tf=dict(tf_score=q * 0.1 - (lv == "p0.5") * 0.5,
                                                                    kl_agree=0.0)))
    fin = NR.finalists_per_level(rows, 1)
    assert [r["name"] for r in fin] == ["p0.1_2", "p0.3_2", "p0.5_2"]
    assert len(NR.finalists_per_level(rows, 2)) == 6


def test_rcb_summary():
    j = dict(val=dict(scores=[0.85, 0.84, 0.19, 0.81, 0.84]), test=dict(scores=[0.83, 0.81, 0.19, 0.82, 0.84]),
             draws=[dict(k=0, layer=19, strength=0.2, displacement=135.0, val=dict(acc=0.85),
                         test=dict(acc=0.83, cap_hit_rate=0.0, loop_rate=0.0))])
    s = NR.rcb_summary(j)
    assert s["val"]["median"] == pytest.approx(0.84) and s["test"]["median"] == pytest.approx(0.82)
    assert s["val"]["sd"] == pytest.approx(np.std([0.85, 0.84, 0.19, 0.81, 0.84], ddof=1))
    assert s["draws"][0]["test"] == 0.83 and s["test"]["n"] == 5


def test_parser_defaults_rev2():
    import noise_reg as NRS
    a = NRS.build_parser().parse_args(["--model", "m", "--task", "gsm8k", "--step", "report", "--fit-data", "f",
                                         "--test-data", "t"])
    assert a.op_last_strengths == "1,2,4,8" and a.nr_conf_renorm == 0 and a.nr_ref == 1     # audit S3, S2, S1
