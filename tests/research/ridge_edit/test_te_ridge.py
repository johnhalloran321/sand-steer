"""CPU tests of scripts/think_edit/te_ridge.py (numpy only, no model, no MLX)."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
sys.path.insert(0, os.path.join(ROOT, "scripts", "think_edit"))
import te_ridge as RG  # noqa: E402


def data(seed=0, D=6, F=10, nc=40, na=50):
    rng = np.random.default_rng(seed)
    Kc = rng.normal(size=(nc, F)).astype(np.float32)
    Ka = rng.normal(size=(na, F)).astype(np.float32) * 2
    R = rng.normal(size=(nc, D))
    return Kc, Ka, R


def test_ridge_solve_matches_lstsq():
    Kc, Ka, R = data()
    nc, na, F = len(Kc), len(Ka), Kc.shape[1]
    lam, mu = 0.7, 1e-2
    Cc, Ca = RG.second_moment(Kc), RG.second_moment(Ka)
    B = RG.cross_moment(R, Kc, np.arange(nc))
    dW, info = RG.ridge_solve(Cc.copy(), Ca.copy(), B, lam, mu)
    m = np.trace(Cc + lam * Ca) / F
    # stacked least squares: rows / sqrt(n_c), lam rows / sqrt(n_a) with target 0, sqrt(mu m) I with target 0
    A = np.vstack([Kc / np.sqrt(nc), np.sqrt(lam / na) * Ka, np.sqrt(mu * m) * np.eye(F)]).astype(np.float64)
    Y = np.vstack([R / np.sqrt(nc), np.zeros((na, R.shape[1])), np.zeros((F, R.shape[1]))])
    ref = np.linalg.lstsq(A, Y, rcond=None)[0].T
    assert np.allclose(dW, ref, atol=1e-8)
    assert info["mean_diag"] == pytest.approx(m)


def test_memit_eq14_mapping():
    """n_c x our normal equations == MEMIT Eq. 14 with K1 = K_c and C0 = lam (n_c/n_a) K_a K_a^T + n_c mu m I."""
    Kc, Ka, R = data(1)
    nc, na, F = len(Kc), len(Ka), Kc.shape[1]
    lam, mu = 2.0, 1e-3
    Cc, Ca = RG.second_moment(Kc), RG.second_moment(Ka)
    dW, info = RG.ridge_solve(Cc.copy(), Ca.copy(), RG.cross_moment(R, Kc, np.arange(nc)), lam, mu)
    K1, K0 = Kc.T.astype(np.float64), Ka.T.astype(np.float64)
    C0 = lam * nc / na * K0 @ K0.T + nc * mu * info["mean_diag"] * np.eye(F)
    memit = R.T @ K1.T @ np.linalg.inv(C0 + K1 @ K1.T)
    assert np.allclose(dW, memit, atol=1e-8)


def test_second_moment_chunked_and_bits():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(37, 5)).astype(np.float32)
    bits = (X.view(np.uint32) >> 16).astype(np.uint16)              # bf16 truncation
    Xb = RG.bits_f32(bits)
    assert np.allclose(RG.second_moment(bits, chunk=4), Xb.T.astype(np.float64) @ Xb / 37, rtol=1e-6)
    rows = np.array([3, 1, 30])
    assert np.allclose(RG.second_moment(X, rows, chunk=2), X[rows].T.astype(np.float64) @ X[rows] / 3, rtol=1e-6)


def test_alphaedit_projection_and_objective():
    rng = np.random.default_rng(3)
    F, D = 12, 5
    Ka = (rng.normal(size=(60, 4)) @ rng.normal(size=(4, F))).astype(np.float32)   # protected keys span 4 dims
    Kc = rng.normal(size=(30, F)).astype(np.float32)
    R = rng.normal(size=(30, D))
    Cc, Ca = RG.second_moment(Kc), RG.second_moment(Ka)
    B = RG.cross_moment(R, Kc, np.arange(30))
    P, pinfo = RG.nullspace_projector(Ca, 1e-2)
    assert pinfo["n_null"] == F - 4
    dW, info = RG.alphaedit_solve(Cc, B, P, 1e-3)
    assert np.allclose(dW @ P, dW, atol=1e-8)                              # dW = dW P (README)
    assert np.abs(Ka @ dW.T).max() < 1e-4 * np.abs(Kc @ dW.T).max()        # protected keys do not move
    # AlphaEdit Eq. 11 (normalised) stationarity: dW (C_c P + mu m I) = B P
    m = np.trace(Cc) / F
    assert np.allclose(dW @ (Cc @ P + 1e-3 * m * np.eye(F)), B @ P, atol=1e-8)


def _obj(dW, Cc, Ca, B, lam, mu, m):
    G = Cc + lam * Ca + mu * m * np.eye(Cc.shape[0])
    return float(np.trace(dW @ G @ dW.T) - 2 * np.trace(dW @ B.T))


def test_rank_truncation_is_optimal_in_solve_metric():
    Kc, Ka, R = data(4, D=8, F=14, nc=60, na=60)
    Cc, Ca = RG.second_moment(Kc), RG.second_moment(Ka)
    B = RG.cross_moment(R, Kc, np.arange(len(Kc)))
    lam, mu = 1.0, 1e-3
    dW, info = RG.ridge_solve(Cc.copy(), Ca.copy(), B, lam, mu)
    U, ev = RG.rank_basis(dW, B)
    assert np.all(np.diff(ev) <= 1e-9)
    m = info["mean_diag"]
    full = RG.truncate(dW, U, "full")
    assert full["kind"] == "dense" and np.allclose(full["W"], dW, atol=1e-6)
    for k in (1, 3):
        e = RG.truncate(dW, U, k)
        assert e["U"].shape == (8, k) and e["V"].shape == (14, k)
        ours = _obj(RG.dense_of(e), Cc, Ca, B, lam, mu, m)
        u, s, vt = np.linalg.svd(dW)                      # plain Frobenius SVD truncation
        plain = _obj((u[:, :k] * s[:k]) @ vt[:k], Cc, Ca, B, lam, mu, m)
        assert ours <= plain + 1e-9
        rng = np.random.default_rng(k)
        for _ in range(5):                                # and beats random rank-k left projections
            Q = RG.random_orthonormal(8, k, int(rng.integers(1 << 30)))
            assert ours <= _obj(Q @ Q.T @ dW, Cc, Ca, B, lam, mu, m) + 1e-9
    assert RG.rank_of(RG.truncate(dW, U, 3)) == 3


@pytest.mark.parametrize("mode", ["count", "depth"])
def test_spread_schedule_sums_to_full_residual(mode):
    layers = [7, 11, 15, 19]
    sh = RG.spread_shares(layers, mode)
    assert sh[-1] == 1.0
    delta = np.random.default_rng(5).normal(size=(3, 4))
    applied = np.zeros_like(delta)
    steps = []
    for f in sh:                       # identity propagation, residual re-collected after every layer (MEMIT Eq. 20)
        st = f * (delta - applied)
        steps.append(st)
        applied += st
    assert np.allclose(applied, delta)
    if mode == "count":                # evenly spread
        for st in steps:
            assert np.allclose(st, delta / 4)
    else:
        assert sh == [1 / 13, 1 / 9, 1 / 5, 1.0]
    assert RG.spread_shares([3, 4, 5], "count") == RG.spread_shares([3, 4, 5], "depth")   # contiguous: identical
    with pytest.raises(ValueError):
        RG.spread_shares([11, 7], mode)


def _margin(h, Wa, Wb, gamma, eps):
    rms = np.sqrt(np.mean(h * h) + eps)
    return (Wa - Wb) @ (gamma * h / rms)


def test_margin_grad_finite_difference_and_min_norm_target():
    rng = np.random.default_rng(6)
    D = 16
    H = rng.normal(size=(4, D)) * 3
    Wa, Wb, gamma = rng.normal(size=(4, D)), rng.normal(size=(4, D)), rng.normal(size=D)
    eps = 1e-6
    g = RG.margin_grad(H, gamma * (Wa - Wb), eps)
    for i in range(4):
        for _ in range(3):
            d = rng.normal(size=D) * 1e-5
            fd = _margin(H[i] + d, Wa[i], Wb[i], gamma, eps) - _margin(H[i] - d, Wa[i], Wb[i], gamma, eps)
            assert fd / 2 == pytest.approx(g[i] @ d, rel=1e-4, abs=1e-12)
    r = RG.min_norm_targets(g, 2.0)
    assert np.allclose(np.sum(g * r, 1), 2.0)
    assert np.allclose(r / np.linalg.norm(r, axis=1, keepdims=True), g / np.linalg.norm(g, axis=1, keepdims=True))


def test_clamp_rows():
    R = np.array([[3.0, 4.0], [0.3, 0.4]])
    H = np.array([[1.0, 0.0], [1.0, 0.0]])
    Rc, info = RG.clamp_rows(R, H, 0.75)
    assert np.allclose(np.linalg.norm(Rc, axis=1), [0.75, 0.5]) and info["frac_clamped"] == 0.5
    assert np.allclose(RG.clamp_rows(R, H, 0)[0], R)


@pytest.mark.parametrize("k", [1, 3, "full"])
def test_random_control_matches_norm_rank_and_push_magnitudes(k):
    rng = np.random.default_rng(7)
    dW = rng.normal(size=(6, 9))
    U, _ = RG.rank_basis(dW, dW @ np.eye(9))
    e = RG.truncate(dW, U, k)
    r1, r2 = RG.random_like(e, 11), RG.random_like(e, 12)
    assert RG.fro(r1) == pytest.approx(RG.fro(e), rel=1e-5) and RG.rank_of(r1) == RG.rank_of(e)
    X = rng.normal(size=(20, 9)).astype(np.float32)
    assert np.allclose(np.linalg.norm(RG.push(r1, X), axis=1), np.linalg.norm(RG.push(e, X), axis=1), rtol=1e-4)
    assert not np.allclose(RG.push(r1, X), RG.push(e, X), atol=1e-3)
    assert not np.allclose(RG.dense_of(r1), RG.dense_of(r2))
    assert np.allclose(RG.dense_of(RG.random_like(e, 11)), RG.dense_of(r1))     # deterministic per seed


def test_content_hashes():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert RG.arr_sha(a) == RG.arr_sha(a.copy()) == RG.arr_sha(np.ascontiguousarray(a))
    assert RG.arr_sha(a) != RG.arr_sha(a[::-1].copy())
    assert RG.arr_sha(a) != RG.arr_sha(a.astype(np.float64))
    assert RG.arr_sha(a) != RG.arr_sha(a.reshape(4, 3))
    e1 = dict(kind="factors", U=np.ones((3, 1), np.float32), V=np.ones((4, 1), np.float32))
    e2 = dict(kind="factors", U=np.ones((3, 1), np.float32), V=np.full((4, 1), 2, np.float32))
    assert RG.edit_sha(e1) != RG.edit_sha(e2)
    assert RG.cfg_hash(dict(a=1, b=[1, 2])) == RG.cfg_hash(dict(b=[1, 2], a=1))


def test_push_reference_matches_dense():
    rng = np.random.default_rng(8)
    dW = rng.normal(size=(5, 7))
    U, _ = RG.rank_basis(dW, dW)
    e = RG.truncate(dW, U, 2)
    X = rng.normal(size=(4, 7)).astype(np.float32)
    assert np.allclose(RG.push(e, X, 1.5), 1.5 * X @ RG.dense_of(e).T, atol=1e-4)
