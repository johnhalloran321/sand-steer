"""Selection rule (lowest cap among accuracy-eligible candidates) and the pre-set gate, on synthetic records; overlay
file round trip and content sha."""
import os
import tempfile
import unittest

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
import lf_core as LC


def recs(acc, cap, n=60, seed=0, tok=1000):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(n):
        c = rng.random() < cap
        out[f"q{i}"] = dict(correct=bool(not c and rng.random() < acc / max(1e-9, 1 - cap)), cap_hit=bool(c),
                            think_closed=not c, n_gen=tok * (4 if c else 1))
    return out


class T(unittest.TestCase):
    def test_select(self):
        ids = [f"q{i}" for i in range(60)]
        C = {"lp": recs(0.55, 0.20, seed=1), "steer_x1": recs(0.52, 0.10, seed=1), "steer_x2": recs(0.10, 0.02, seed=3)}
        s = LC.select(C, ids, ["lp", "steer_x1", "steer_x2"], n_boot=2000)
        el = {r["name"]: r["eligible"] for r in s["rows"]}
        self.assertFalse(el["steer_x2"])                    # far below the best accuracy: not eligible despite cap
        self.assertIn(s["pick"], ("lp", "steer_x1"))
        best_cap = min(r["cap"] for r in s["rows"] if r["eligible"])
        self.assertEqual([r for r in s["rows"] if r["name"] == s["pick"]][0]["cap"], best_cap)

    def test_gate(self):
        ids = [f"q{i}" for i in range(100)]
        on = {q: dict(correct=i % 10 < 6, cap_hit=i % 20 == 0, think_closed=i % 20 != 0, n_gen=10) for i, q in enumerate(ids)}
        off = {q: dict(correct=i % 10 < 3) for i, q in enumerate(ids)}
        g = LC.gate(on, off, ids, 0.03, n_boot=2000)
        self.assertTrue(g["passed"], g["reasons"])
        bad = {q: dict(r, cap_hit=True, think_closed=False) if i < 30 else r for i, (q, r) in enumerate(on.items())}
        self.assertFalse(LC.gate(bad, off, ids, 0.03, n_boot=2000)["passed"])
        self.assertFalse(LC.gate(on, on, ids, 0.03, n_boot=2000)["passed"])     # no gap

    def test_overlay_io(self):
        rng = np.random.default_rng(0)
        ov = dict(kind="rank1", name="x", layers={15: (rng.standard_normal(8), rng.standard_normal(16)),
                                                 19: (rng.standard_normal(8), rng.standard_normal(16))})
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "o.npz")
            sha = LC.save_overlay(p, ov)
            back = LC.load_overlay(p, want_sha=sha)
            self.assertEqual(back["sha"], sha)
            with self.assertRaises(ValueError):
                LC.load_overlay(p, want_sha="0" * 64)
            b = dict(kind="bias", name="s", layers={15: np.ones(8), 19: np.zeros(8)})
            self.assertEqual(LC.load_overlay(os.path.join(d, "b.npz") if LC.save_overlay(os.path.join(d, "b.npz"), b)
                                             else None)["kind"], "bias")

    def test_bf16_round(self):
        x = np.array([1.0, 1.00390625, 1.01171875, -3.3, 0.0], np.float32)
        r = LC.bf16_round(x)
        self.assertEqual(r[0], 1.0)
        self.assertEqual(r[1], 1.0)            # tie -> even
        self.assertEqual(r[2], 1.015625)       # tie -> even (up)
        self.assertEqual(r[4], 0.0)


if __name__ == "__main__":
    unittest.main()
