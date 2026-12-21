"""numpy-only tests of te_opv: GQA groups, the fixed u_g (DIM mapped into head space), the V edit dict and its random
control, the capture-time head combination, and the memory budget."""
from __future__ import annotations

import numpy as np
import pytest

import opv_helpers  # noqa: F401  (paths)
import te_opv as OV
import te_ridge as RG


def test_groups_follow_sdpa_gqa_layout():
    assert OV.groups_of(16, 8) == [[2 * g, 2 * g + 1] for g in range(8)]
    assert OV.groups_of(4, 2) == [[0, 1], [2, 3]]
    with pytest.raises(ValueError):
        OV.groups_of(6, 4)


def test_head_dirs_maximise_alignment_and_shapes():
    rng = np.random.default_rng(0)
    D, H, G, hd = 24, 4, 2, 6
    Wo = rng.normal(size=(D, H * hd))
    u = rng.normal(size=D)
    u /= np.linalg.norm(u)
    Ug, dH, info = OV.head_dirs(Wo, u, H, G, hd)
    assert Ug.shape == (G, hd) and dH.shape == (H, D)
    assert np.allclose(np.linalg.norm(Ug, axis=1), 1, atol=1e-6)
    for h in range(H):
        assert np.allclose(dH[h], Wo[:, h * hd:(h + 1) * hd] @ Ug[h // 2], atol=1e-5)
    # u_g is the argmax of sum_h <W_o,h u_g, u> over unit u_g: random unit vectors never do better
    for g, hs in enumerate(OV.groups_of(H, G)):
        best = sum(u @ (Wo[:, h * hd:(h + 1) * hd] @ Ug[g]) for h in hs)
        for _ in range(200):
            r = rng.normal(size=hd)
            r /= np.linalg.norm(r)
            assert sum(u @ (Wo[:, h * hd:(h + 1) * hd] @ r) for h in hs) <= best + 1e-9
    assert len(info["group_cos_with_u"]) == G and all(c > 0 for c in info["group_cos_with_u"])


def test_v_edit_factors_groups_and_random_control():
    rng = np.random.default_rng(1)
    G, hd, Dm = 3, 4, 10
    Ug = rng.normal(size=(G, hd))
    Ug /= np.linalg.norm(Ug, axis=1, keepdims=True)
    vb = rng.normal(size=G * Dm).astype(np.float32)
    vb[Dm:2 * Dm] = 0                                   # group 1 untouched
    e = OV.v_edit(vb, Ug)
    assert e["kind"] == "factors" and e["U"].shape == (G * hd, 2) and e["V"].shape == (Dm, 2)
    assert OV.v_groups(e, hd) == [0, 2]
    dW = RG.dense_of(e)
    for g in range(G):
        blk = dW[g * hd:(g + 1) * hd]
        want = np.outer(Ug[g], vb[g * Dm:(g + 1) * Dm])
        assert np.allclose(blk, want, atol=1e-6)
    assert OV.v_edit(np.zeros(G * Dm), Ug) is None
    # ridge_edit's random control (Haar output directions, same V) keeps the singular values: norm / rank matched
    r = RG.random_like(e, 7)
    s1 = np.linalg.svd(RG.dense_of(e), compute_uv=False)
    s2 = np.linalg.svd(RG.dense_of(r), compute_uv=False)
    assert np.allclose(s1, s2, atol=1e-5) and r["U"].shape == e["U"].shape


def test_combine_and_pred_push_consistent():
    rng = np.random.default_rng(2)
    n, H, G, hd, Dm, D = 5, 4, 2, 3, 7, 9
    z = rng.normal(size=(n, H, Dm))
    c = rng.normal(size=(n, H))
    R = OV.combine(z, c, G)
    v = rng.normal(size=G * Dm)
    want = sum(c[:, h] * (z[:, h] @ v[(h // 2) * Dm:(h // 2 + 1) * Dm]) for h in range(H))
    assert np.allclose(R @ v, want)
    # pred_push: sum_h W_o,h dW_v,g z_h
    Wo = rng.normal(size=(D, H * hd))
    dWv = rng.normal(size=(G * hd, Dm))
    p = OV.pred_push(z, dWv, Wo, G)
    ref = np.zeros((n, D))
    for h in range(H):
        g = h // 2
        ref += (Wo[:, h * hd:(h + 1) * hd] @ (dWv[g * hd:(g + 1) * hd] @ z[:, h].T)).T
    assert np.allclose(p, ref)


def test_fit_budget_shrinks_deterministically_and_floors():
    calls = []

    def sizes(md, ma, vi):
        calls.append((md, ma, vi))
        return md, ma, md + ma + 30 * vi
    b = OV.fit_budget(sizes, (1000, 1000, 64), 200_000, ["barry"], 3.0)
    assert b["subsampled"] and b["fits"] and b["est_gb"] <= 3.0 and b["max_div"] < 1000
    b2 = OV.fit_budget(sizes, (1000, 1000, 64), 200_000, ["barry"], 3.0)
    assert b2 == b                                       # deterministic
    small = OV.fit_budget(sizes, (1000, 1000, 64), 49_152, ["barry"], 3.0)
    assert not small["subsampled"] and small["max_div"] == 1000 and small["verify_items"] == 64
    floor = OV.fit_budget(sizes, (1000, 1000, 64), 10 ** 9, ["barry"], 0.1)
    assert floor["max_div"] == 100 and floor["verify_items"] == 8 and not floor["fits"]
    assert OV.est_host_bytes(10, 4, 100, ["ours"]) == 10 * 100 * 2 + 4 * 100 * 20


def test_random_v_like_one_residual_direction_per_layer():
    """rev 3 (audit M1): the control maps ONE random residual direction through head_dirs (like the pick's u_g),
    keeps groups / read side, and matches each group's write norm ||sum_h W_o,h u||."""
    rng = np.random.default_rng(3)
    D, H, G, hd, Dm = 20, 4, 2, 5, 9
    Wo = rng.normal(size=(D, H * hd))
    u = rng.normal(size=D)
    Ug, _, _ = OV.head_dirs(Wo, u / np.linalg.norm(u), H, G, hd)
    e = OV.v_edit(rng.normal(size=G * Dm).astype(np.float32), Ug)
    r = OV.random_v_like(e, Wo, H, G, hd, 11)
    assert r["U"].shape == e["U"].shape and OV.v_groups(r, hd) == OV.v_groups(e, hd)
    assert np.allclose(np.linalg.norm(r["U"], axis=0), 1, atol=1e-6)
    for k in range(e["U"].shape[1]):
        cos = r["V"][:, k] @ e["V"][:, k] / (np.linalg.norm(r["V"][:, k]) * np.linalg.norm(e["V"][:, k]))
        assert cos > 1 - 1e-6
    rho = np.random.default_rng(11).standard_normal(D)
    Ur, _, _ = OV.head_dirs(Wo, rho / np.linalg.norm(rho), H, G, hd)
    for k, g, ug in OV._cols(r, hd):
        assert np.allclose(ug, Ur[g], atol=1e-6)                                 # the mapped residual direction
        uk = [x for x in OV._cols(e, hd) if x[0] == k][0][2]
        assert np.isclose(np.linalg.norm(OV.group_write(Wo, g, ug, H, G, hd)) * np.linalg.norm(r["V"][:, k]),
                          np.linalg.norm(OV.group_write(Wo, g, uk, H, G, hd)) * np.linalg.norm(e["V"][:, k]), rtol=1e-5)
    assert OV.random_v_like(e, Wo, H, G, hd, 11)["U"].tolist() == r["U"].tolist()


# ------------------------------------------------------------------------------------------------- rev 4: L2 solver
def _qp_problem(seed=0, nd=6, na=5, P=8):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(nd, P)).astype(np.float32), rng.normal(size=(na, P)).astype(np.float32)


def _qp_obj(v, Ad, Ag, d, e, C, lam):
    return 0.5 * lam * v @ v + C * np.maximum(0, d - Ad @ v).sum() + C * np.maximum(0, np.abs(Ag @ v) - e).sum()


def test_qp_l2_matches_dense_reference_and_kkt():
    """te_opv.qp_l2 == an independent dense solve of the same QP (scipy SLSQP on the slack form), and the KKT
    stationarity lam v = A_div^T y_d - A_agree^T y_a with multipliers in [0, C] holds at the solution."""
    from scipy.optimize import minimize
    import te_core as K
    for seed, lam, C in ((0, 1.0, 1.0), (1, 0.3, 2.0)):
        Ad, Ag = _qp_problem(seed)
        d, e, vmax = 1.0, 0.5, 10.0
        v, info = OV.qp_l2(Ad, Ag, d, e, C, lam, vmax, iters=40000, tol=1e-9)
        nd, na, P = len(Ad), len(Ag), Ad.shape[1]

        def f(x):
            return 0.5 * lam * x[:P] @ x[:P] + C * x[P:].sum()
        cons = [dict(type="ineq", fun=lambda x, i=i: Ad[i] @ x[:P] + x[P + i] - d) for i in range(nd)]
        cons += [dict(type="ineq", fun=lambda x, i=i: e + x[P + nd + i] - Ag[i] @ x[:P]) for i in range(na)]
        cons += [dict(type="ineq", fun=lambda x, i=i: e + x[P + nd + i] + Ag[i] @ x[:P]) for i in range(na)]
        ref = minimize(f, np.zeros(P + nd + na), constraints=cons, method="SLSQP",
                       bounds=[(-vmax, vmax)] * P + [(0, None)] * (nd + na), options=dict(maxiter=2000, ftol=1e-12))
        assert ref.success
        vr = ref.x[:P]
        o, orf = _qp_obj(v.astype(np.float64), Ad, Ag, d, e, C, lam), _qp_obj(vr, Ad, Ag, d, e, C, lam)
        assert o <= orf * (1 + 1e-3) + 1e-6, (o, orf)
        assert np.allclose(v, vr, atol=5e-3 * max(1.0, np.abs(vr).max())), (v, vr)        # strongly convex: unique
        # KKT: subgradient multipliers from the active sets reproduce lam v
        md = Ad.astype(np.float64) @ vr
        ma = Ag.astype(np.float64) @ vr
        assert info["nnz_v"] == P and info["variant"] == "l2"                    # dense: no top-k cut
        # stationarity through a least-squares fit of the multipliers on the boundary rows
        rows = [(Ad[i], 1.0) for i in range(nd) if abs(md[i] - d) < 1e-4] + \
               [(Ag[i], -np.sign(ma[i])) for i in range(na) if abs(abs(ma[i]) - e) < 1e-4]
        fixed = sum(C * Ad[i].astype(np.float64) for i in range(nd) if md[i] < d - 1e-4) - \
            sum(C * np.sign(ma[i]) * Ag[i].astype(np.float64) for i in range(na) if abs(ma[i]) > e + 1e-4)
        rhs = lam * vr - fixed
        if rows:
            Mx = np.stack([r * s for r, s in rows], 1)
            y = np.linalg.lstsq(Mx, rhs, rcond=None)[0]
            assert np.linalg.norm(Mx @ y - rhs) <= 1e-3 * max(1.0, np.linalg.norm(rhs))
            assert np.all(y >= -1e-3) and np.all(y <= C + 1e-3)
        else:
            assert np.linalg.norm(rhs) <= 1e-3 * max(1.0, np.linalg.norm(lam * vr))


def test_zero_v_block_reduces_to_mlp_only():
    """rev 4: V + MLP in one problem with the V columns zeroed == MLP only (L1 Barry and L2), V block stays 0."""
    import te_core as K
    rng = np.random.default_rng(4)
    Ad, Ag = _qp_problem(5, nd=12, na=10, P=14)
    Z = np.zeros((len(Ad), 9), np.float32), np.zeros((len(Ag), 9), np.float32)
    Ad2, Ag2 = np.concatenate([Ad, Z[0]], 1), np.concatenate([Ag, Z[1]], 1)
    v1, _ = OV.qp_l2(Ad, Ag, 1.0, 0.5, 1.0, 1.0, 10.0, iters=30000, tol=1e-9)
    v2, _ = OV.qp_l2(Ad2, Ag2, 1.0, 0.5, 1.0, 1.0, 10.0, iters=30000, tol=1e-9)
    assert np.all(v2[14:] == 0) and np.allclose(v2[:14], v1, atol=2e-3)
    sc = np.concatenate([np.concatenate([Ad, Ag]).std(0), np.zeros(9)])
    b1, _ = K.lp_fit_barry(Ad, Ag, 1.0, 0.5, 1.0, k=4, scale=sc[:14], iters=30000, tol=1e-9)
    b2, _ = K.lp_fit_barry(Ad2, Ag2, 1.0, 0.5, 1.0, k=4, scale=sc, iters=30000, tol=1e-9)
    assert np.all(b2[14:] == 0) and np.array_equal(np.flatnonzero(b1), np.flatnonzero(b2[:14]))
    assert np.allclose(b2[:14], b1, atol=2e-3)
    blocks = OV.split_blocks(b2, [3, 1003], [14, 9])
    assert set(blocks) == {3}



# ------------------------------------------------------------------------------------------------------------ rev 5
def test_qp_l2_gap_and_default_lambda_is_hard_margin():
    """rev 5 (audit M1): the relative primal-dual gap is reported and small at convergence; on a separable toy the
    default lambda (0.01) meets every margin, and lambda / 10 gives the same margins and (nearly) the same direction."""
    import onpolicy_v as OV_
    assert OV_.build_parser().get_default("opv_l2_lam") == 0.01
    rng = np.random.default_rng(7)
    Ad = rng.normal(size=(6, 20)).astype(np.float32)
    Ag = rng.normal(size=(6, 20)).astype(np.float32)
    v1, i1 = OV.qp_l2(Ad, Ag, 1.0, 1.0, 1.0, 0.01, 10.0, iters=60000, tol=1e-12)
    v2, i2 = OV.qp_l2(Ad, Ag, 1.0, 1.0, 1.0, 0.001, 10.0, iters=60000, tol=1e-12)
    for i in (i1, i2):
        assert i["div_satisfied"] == 1.0 and i["agree_within"] == 1.0 and 0 <= i["rel_gap"] + 1e-6
    assert i1["rel_gap"] >= -1e-6 and i1["converged"] and i1["cos_drift"] < 1e-4      # gap: report only
    cos = float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    assert cos > 0.98
    # soft-margin lambda (the rev-4 default) does NOT meet the margins here: the regime the audit flagged
    _, i3 = OV.qp_l2(Ad, Ag, 1.0, 1.0, 1.0, 1000.0, 10.0, iters=20000, tol=1e-12)
    assert i3["div_satisfied"] < 1.0


def test_controls_use_one_explicit_direction_per_layer():
    """rev 5 (audit S1): the down / o control gets rho explicitly (== ridge_edit's draw at the same seed) and the V
    control of the same layer maps the SAME rho through head_dirs."""
    import te_ridge as RG
    rng = np.random.default_rng(2)
    D, H, G, hd, Dm, F = 16, 4, 2, 4, 16, 24
    Wo = rng.normal(size=(D, H * hd))
    rho = OV.random_dir(D, 123)
    e_d = dict(kind="factors", U=rng.normal(size=(D, 1)).astype(np.float32), V=rng.normal(size=(F, 1)).astype(np.float32))
    r_d = OV.random_rank1_like(e_d, rho)
    assert np.allclose(r_d["U"][:, 0], rho) and np.array_equal(r_d["V"], e_d["V"])
    assert np.allclose(RG.random_like(e_d, 123)["U"][:, 0], rho, atol=1e-6)          # == ridge_edit's control draw
    Ug, _, _ = OV.head_dirs(Wo, rng.normal(size=D), H, G, hd)
    e_v = OV.v_edit(rng.normal(size=G * Dm).astype(np.float32), Ug)
    r_v = OV.random_v_like(e_v, Wo, H, G, hd, 999, rho=rho)                           # seed ignored: rho given
    Ur, _, _ = OV.head_dirs(Wo, rho, H, G, hd)
    for k, g, ug in OV._cols(r_v, hd):
        assert np.allclose(ug, Ur[g], atol=1e-6)


def test_arm_seeds_unique_and_draws_disjoint():
    """rev 5 (audit S2): every queue arm has its own table seed; their control draws (seed0 + 1009 k + layer) never
    coincide across arms (the rev-4 crc32 fallback gave 1062 twice)."""
    import onpolicy_v as OV_
    arms = [(s_, "v", "full", "l1") for s_ in ("tf", "op")] + [(s_, "o", "full", "l1") for s_ in ("tf", "op")] + \
        [(s_, si_, "b20", p_) for s_ in ("tf", "op") for p_ in ("l1", "l2") for si_ in ("down", "v", "vdown", "o")]
    seeds = [OV_.arm_seed(*x) for x in arms]
    assert all(x in OV_.ARM_SEED for x in arms) and len(set(seeds)) == len(seeds)
    assert len(set(OV_.ARM_SEED.values())) == len(OV_.ARM_SEED) and min(seeds) >= 5        # onpolicy_edit: 0-4
    draws = {}
    owners = [(x, 800 + 5000 * sd) for x, sd in zip(arms, seeds)] + \
        [(("onpolicy_edit", i), 800 + 50 * i) for i in range(5)]                 # its arms' seed0 (ARM_SEED 0-4)
    for x, s0 in owners:
        for k in range(3):
            for l in range(28):                                                  # every layer (review S6)
                d = s0 + 1009 * k + l
                assert d not in draws, (x, draws.get(d))
                draws[d] = x



def _real_scaled_toy(s, P=512, nrow=300):
    """The auditor's real-scaled generator (audits/onpolicy_v_scratch/rev5/extra/l2_rev5.py), smaller: heavy-tailed
    (lognormal) column scales, a shared low-rank div direction, scale s sweeping the box-limited to the easy regime."""
    r = np.random.default_rng(1)
    w = r.standard_normal(P) / np.sqrt(P)
    colsc = np.exp(r.normal(0, 1.0, P))
    Ad = s * (r.standard_normal((nrow, P)) + 3.0 * np.outer(np.abs(r.standard_normal(nrow)), w) * np.sqrt(P) / 8) * colsc
    Ag = s * r.standard_normal((nrow, P)) * colsc
    return Ad.astype(np.float32), Ag.astype(np.float32)


def test_l2_convergence_flag_against_long_references():
    """rev 6 (audit 'Rev 5 verification' M1): the rate-aware flag vs 100,000-iteration references at lambda = 0.01.
    No solve is flagged converged unless cos to its reference >= 0.99; clearly unconverged solves (cos < 0.95, or
    windows still inside the initial transient) are never flagged; good long solves are flagged (the rev-5 norm-drift
    flag failed 6 of 7 good solves)."""
    d = 2.0
    seen_ok = 0
    for s in (4e-4, 1e-3, 4e-3):
        Ad, Ag = _real_scaled_toy(s)
        ref, _ = OV.qp_l2(Ad, Ag, d, d, 10.0, 0.01, 10 * d, iters=100000, tol=0.0)
        for t in (2000, 4000, 8000, 12000, 20000):
            v, i = OV.qp_l2(Ad, Ag, d, d, 10.0, 0.01, 10 * d, t, 1e-5, 100.0)
            cr = float(v @ ref / (np.linalg.norm(v) * np.linalg.norm(ref)))
            if i["converged"]:                       # review: flagged solves seen at cos >= ~0.985 on other seeds
                assert cr >= 0.985, (s, t, cr, i["conv_remaining_angle"])
            if cr < 0.95:                            # (t <= 4000 is excluded by construction: transient windows)
                assert not i["converged"], (s, t, cr)
            if t == 20000:
                assert i["converged"] and cr >= 0.985, (s, cr, i["conv_remaining_angle"])
                seen_ok += 1
    assert seen_ok == 3


def test_l2_gonogo_logic():
    """rev 6 review must-fix 1/2: margins compared at the FIRST solve on both sides (same caps), missing L1 ->
    UNDETERMINED (not a go), clearly unconverged -> no-go, Barry stage 1 keyed by (delta, eps)."""
    import onpolicy_v as OV_

    def l1(div):
        return [dict(variant="barry", delta_margin=2.0, eps_frac=1.0,
                     history=[dict(info=dict(stage1=dict(div_satisfied=div)))]),
                dict(variant="ours", delta_margin=2.0, eps_frac=1.0, history=[dict(info=dict())])]

    def l2(div0, div_last=0.1, conv=True, rem=0.05):
        c = dict(converged=conv, remaining_angle=rem, n_at_vmax=3)
        return [dict(delta_margin=2.0, eps_frac=1.0,
                     history=[dict(conv=dict(c, div_satisfied=div0)), dict(conv=dict(c, div_satisfied=div_last))])]
    assert OV_.gonogo_from(l1(0.5), l2(0.6))["go"] is True                 # first-solve margins >= L1; last ignored
    assert OV_.gonogo_from(l1(0.5), l2(0.4))["go"] is False
    assert OV_.gonogo_from(None, l2(0.9))["go"] is None                      # L1 missing: UNDETERMINED
    assert OV_.gonogo_from(l1(0.5), l2(0.9, conv=False, rem=0.5))["go"] is False      # clearly unconverged
    assert OV_.gonogo_from(l1(0.5), l2(0.9, conv=False, rem=None))["go"] is False
    assert OV_.gonogo_from(l1(0.5), l2(0.9, conv=False, rem=0.1))["go"] is True        # reported, not a stop
    g = OV_.gonogo_from(l1(0.5), l2(0.6))
    assert g["per_delta"]["2/1.0"]["l1_stage1_div"] == 0.5 and g["per_delta"]["2/1.0"]["n_at_vmax"] == 3


def test_conv_estimate_edge_cases():
    """review S5: a middle spike is not fast convergence; < 3 snapshots, zero vectors, accelerating drift."""
    import te_opv as OVm
    e = lambda th: np.array([np.cos(th), np.sin(th)])                       # noqa: E731
    cum = np.cumsum([0, 0.1, 0.5, 0.001])
    out = OVm.conv_estimate([(2000 + 1000 * i, e(t)) for i, t in enumerate(cum)])
    assert not out["converged"] and out["conv_rate"] > 0.99
    assert not OVm.conv_estimate([(3000, e(0)), (4000, e(0.1))])["converged"]
    z = OVm.conv_estimate([(3000, np.zeros(2)), (4000, np.zeros(2)), (5000, np.zeros(2))])
    assert not z["converged"]
    acc = np.cumsum([0, 0.01, 0.02, 0.04])
    assert not OVm.conv_estimate([(3000 + 1000 * i, e(t)) for i, t in enumerate(acc)])["converged"]
    fast = np.cumsum([0, 0.01, 0.001, 0.0001])
    assert OVm.conv_estimate([(3000 + 1000 * i, e(t)) for i, t in enumerate(fast)])["converged"]
    assert not OVm.conv_estimate([(0 + 1000 * i, e(t)) for i, t in enumerate(fast)])["converged"]     # transient


def test_workers_for_ram_cap():
    """rev-7 review S1: a job above the cap runs serially (0 workers), otherwise as many as fit, at most requested."""
    import te_opv_pool as OPP
    assert OPP.workers_for(2, 2000, 49152, 4048, 3.0) == 1                 # ~1.8 GB per job
    assert OPP.workers_for(2, 2000, 6144, 4048, 3.0) == 2
    assert OPP.workers_for(2, 1228, 196608, 2500, 3.0) == 0                # full V: one job > cap -> serial
    assert OPP.workers_for(0, 10, 10, 10, 3.0) == 0
