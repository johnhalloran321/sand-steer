"""The LP: te_core.pdhg (what the stage runs) reproduces Barry's pdhg (numpy transliteration) and his LP-A optimum
(scipy HiGHS) on a small synthetic instance; fit_layer follows his two-stage recipe."""
import unittest

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
import lf_core as LC
import lf_wslp as W
import te_core as TE


def instance(seed=0, d=40, nR=60, nP=120):
    rng = np.random.default_rng(seed)
    base = np.abs(rng.standard_normal(d)).astype(np.float32)
    HR = (rng.standard_normal((nR, d)) * 0.5 + base + 0.6 * (np.arange(d) < 5)).astype(np.float32)
    HP = (rng.standard_normal((nP, d)) * 0.5 + base).astype(np.float32)
    return HR, HP


class T(unittest.TestCase):
    def test_matches_his_pdhg_and_optimum(self):
        HR, HP = instance()
        delta = np.full(len(HR), 0.8, np.float32)
        for eps in (1.0, 0.25):
            ours, info = TE.pdhg(-HR, HP, 0.8, eps, 10.0, cost=1.0, v_max=10.0, iters=20000, tol=1e-5, omega=1.0)
            his, _ = W.pdhg_ref(HR, HP, delta, eps, 10.0, cost=np.ones(HR.shape[1]), v_max=10.0, iters=20000, tol=1e-5,
                                omega=1.0)
            self.assertLess(np.linalg.norm(ours - his) / max(np.linalg.norm(his), 1e-9), 1e-3)
            vx, fx = W.lp_a_exact(HR, HP, delta, eps, 10.0)
            # optimality: the same solver run to convergence (his early-stop rule off) reaches the LP-A optimum
            _, ic = TE.pdhg(-HR, HP, 0.8, eps, 10.0, cost=1.0, v_max=10.0, iters=80000, tol=1e-12, omega=1.0)
            self.assertLess(abs(ic["objective"] - fx) / max(1.0, fx), 5e-3, (eps, ic["objective"], fx))
            self.assertLess(abs(info["objective"] - fx) / max(1.0, fx), 3e-2)   # his default stop: within 3%

    def test_omega_100_as_the_stage(self):
        HR, HP = instance(3, d=60, nR=80, nP=160)
        delta = np.full(len(HR), 0.8, np.float32)
        ours, info = TE.pdhg(-HR, HP, 0.8, 1.0, 10.0, cost=1.0, v_max=10.0, iters=20000, tol=1e-5, omega=100.0)
        his, _ = W.pdhg_ref(HR, HP, delta, 1.0, 10.0, cost=np.ones(HR.shape[1]), v_max=10.0, iters=20000, tol=1e-5,
                            omega=100.0)
        self.assertLess(np.linalg.norm(ours - his) / max(np.linalg.norm(his), 1e-9), 1e-3)
        _, fx = W.lp_a_exact(HR, HP, delta, 1.0, 10.0)
        self.assertLess(abs(info["objective"] - fx) / max(1.0, fx), 5e-3, (info["objective"], fx))

    def test_fit_layer_equals_his_sweep_loop(self):
        """lf_core.fit_layer over L15 then L19 with one rng(0) == a transliteration of e2_sparsity_sweep.py's loop
        (real u) built on his pdhg (lf_wslp.pdhg_ref): same rng draws, scale mask, support and v."""
        rng = np.random.default_rng(5)
        d, hd, n = 50, 12, 700
        lab = rng.choice([0, 1, 2], n, p=[0.6, 0.15, 0.25])
        trace = np.sort(rng.integers(0, 35, n))
        ho = W.heldout_split(trace)
        data = {}
        for L in (15, 19):
            h = np.abs(rng.standard_normal((n, d))).astype(np.float32)
            h[lab == 2, :5] += 0.8
            r = rng.standard_normal((n, hd)).astype(np.float32)
            r[lab == 2, 0] += 2.0
            data[L] = (h, r, (rng.standard_normal((hd, d)) * 0.2).astype(np.float32))
        ours, his = {}, {}
        g = np.random.default_rng(0)
        for L in (15, 19):
            h, r, W0 = data[L]
            ours[L] = LC.fit_layer(h, W0, LC.direction(r, lab, ho), lab, ho, g, 1.0, 8, 4.0, iters=8000)
        g = np.random.default_rng(0)                                   # his script: rng = default_rng(0) once
        for L in (15, 19):
            h, R, W0 = data[L]
            fitR, fitP = (lab == 2) & ~ho, (lab == 0) & ~ho
            u = R[fitR].mean(0) - R[fitP].mean(0); u /= np.linalg.norm(u)
            s = h @ (u @ W0)
            delta = float(4.0 * (s[fitR].mean() - s[fitP].mean()))
            iR = g.choice(np.flatnonzero(fitR), min(4000, fitR.sum()), replace=False)
            iP = g.choice(np.flatnonzero(fitP), min(8000, fitP.sum()), replace=False)
            dR = np.full(len(iR), delta)
            v1, _ = W.pdhg_ref(h[iR], h[iP], dR, 1.0, 10.0, cost=np.full(d, 1.0), iters=8000, omega=100.0)
            scale = h[fitP | fitR].std(0)
            sup = np.sort(np.argsort(-np.abs(v1) * scale)[:8])
            v2, _ = W.pdhg_ref(h[iR], h[iP], dR, 1.0, 10.0, cost=np.full(d, 1e-3), support=sup, iters=8000, omega=100.0)
            his[L] = (sup, v2, delta)
        for L in (15, 19):
            self.assertAlmostEqual(ours[L]["delta"], his[L][2], places=4)
            self.assertEqual(ours[L]["support"], his[L][0].tolist())
            self.assertLess(np.linalg.norm(ours[L]["v"] - his[L][1]) / max(np.linalg.norm(his[L][1]), 1e-9), 1e-3)

    def test_support_resolve(self):
        HR, HP = instance(1)
        delta = np.full(len(HR), 0.8, np.float32)
        sup = np.array([0, 1, 2, 3, 4, 7])
        cost = np.full(HR.shape[1], 1e-3)
        ours, info = TE.pdhg(-HR[:, sup], HP[:, sup], 0.8, 1.0, 10.0, cost=1e-3, v_max=10.0, iters=80000, tol=1e-12,
                             omega=1.0)
        vx, fx = W.lp_a_exact(HR, HP, delta, 1.0, 10.0, cost=cost, support=sup)
        self.assertLess(abs(info["objective"] - fx) / max(1.0, fx), 5e-3)

    def test_fit_layer_recipe(self):
        rng = np.random.default_rng(2)
        d, hdim = 60, 16
        lab = np.array([0] * 400 + [2] * 200)
        trace = np.repeat(np.arange(30), 20)
        ho = W.heldout_split(trace)
        h = np.abs(rng.standard_normal((600, d))).astype(np.float32)
        h[lab == 2, :4] += 1.0
        resid = rng.standard_normal((600, hdim)).astype(np.float32)
        resid[lab == 2] += 2.0 * np.eye(hdim)[0]
        W0 = rng.standard_normal((hdim, d)).astype(np.float32) * 0.1
        u = LC.direction(resid, lab, ho)
        self.assertAlmostEqual(float(np.linalg.norm(u)), 1.0, 5)
        self.assertGreater(u[0], 0.9)
        f = LC.fit_layer(h, W0, u, lab, ho, np.random.default_rng(0), 1.0, 8, 4.0, iters=6000)
        self.assertLessEqual(int((f["v"] != 0).sum()), 8)
        self.assertGreater(f["delta"], 0)
        self.assertLess(LC.mean_push(h, f["v"], ho), 0)                # pushes along -u
        self.assertEqual(sorted(f["support"]), f["support"])


if __name__ == "__main__":
    unittest.main()
