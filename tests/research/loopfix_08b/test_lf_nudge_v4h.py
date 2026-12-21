"""rev 4h: our own nudge N (lf_nudge) pieces on CPU, no model: the cascade fallback rule (a stub only on quiet
questions, a missing fallback on a fired one fails), the three-variant SAND summary, the grid (sand_models' layers x
strengths for the 24-layer 0.8B, alpha by sm_core.resid_alpha), settings restore, lean's engine variant from a
store header, the fallback need-set. Imports tree_4h."""
import json
import os
import sys
import tempfile
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
T4H = os.path.join(_paths.PATCH, "tree_4h")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T4H, p))
import loopfix as LF   # noqa: E402
import lf_nudge as LN  # noqa: E402


def r(pred, ok, n=300, cap=False, loop=False, closed=None):
    return dict(pred=pred, correct=ok, n_gen=n, cap_hit=cap, loop=loop, think_closed=closed)


class T(unittest.TestCase):
    def test_imports_are_4h(self):
        self.assertTrue(LN.__file__.startswith(T4H) and LF.__file__.startswith(T4H))
        self.assertIn("nudge_fit", LF.STEPS)
        self.assertIn("nudge_report", LF.CPU_STEPS)
        self.assertEqual(LF.PAGED35_STEPS, ("lean",))           # review 4h #3: the nudge steps stay padded

    def test_with_on_cascade(self):
        ids = ["a", "b"]
        A = dict(a=r("1", True), b=r("2", False))
        D = dict(a=r("1", True), b=r("3", True))
        on = dict(b=r("3", True, 5000, closed=True))
        res = LN.with_on(A, D, on, ids)
        self.assertFalse(res["a"]["fired"])
        self.assertEqual(res["a"]["tokens"], 600)                 # off + draft; no fallback paid
        self.assertTrue(res["b"]["fired"] and res["b"]["correct"])
        with self.assertRaises(SystemExit):
            LN.with_on(A, D, {}, ids)                              # fired b without a fallback row

    def test_sand3(self):
        ids = ["a", "b", "c"]
        A = dict(a=r("1", True), b=r("2", False), c=r(None, False, 8192, True))
        on = dict(a=r("1", True, 9000, closed=True), b=r("5", True, 9000, closed=True),
                  c=r(None, False, 32768, True, closed=False))
        drafts = {"B": dict(a=r("1", True), b=r("2", False), c=r("7", True)),
                  "E": dict(a=r("1", True), b=r("4", True), c=r(None, False)),
                  "N": dict(a=r("9", False), b=r("2", False), c=r("7", True))}
        s = LN.sand3_summary(ids, A, drafts, on, n=500)
        v = s["variants"]
        self.assertAlmostEqual(v["B"]["fire"], 1 / 3)            # only c (A has no answer)
        self.assertAlmostEqual(v["E"]["fire"], 2 / 3)            # b, c
        self.assertAlmostEqual(v["N"]["fire"], 2 / 3)            # a, c
        self.assertAlmostEqual(v["E"]["acc"], 2 / 3)             # a (A right), b (on right), c (on capped: wrong)
        self.assertAlmostEqual(v["E"]["cap"], 1 / 3)
        self.assertTrue(s["edited_on_complete"])
        self.assertAlmostEqual(s["edited_on_acc"], 2 / 3)
        self.assertIn("B_minus_E", s["pairwise"])

    def test_grid_and_settings(self):
        LF.LX.register()

        class S:
            name = LF.LX.NAME
            smp = {"off": dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.0), "on": {}}
        layers = LF.SC.layers_for(S.name)
        self.assertEqual(layers, [6, 9, 13, 16])                 # sand_models' depth scaling to 24 layers
        cap = dict(v_norm={str(L): 2.0 for L in layers}, mean_h_off_norm={str(L): 10.0 for L in layers},
                   v_sha={str(L): "x" for L in layers})
        G = LN.grid_rows(S, cap)
        self.assertEqual(len(G), 12)
        self.assertEqual([g["alpha"] for g in G[:3]], [1.0, 0.2 * 10 / 2, 0.4 * 10 / 2])
        with LN.off_settings(S, LF.OFF_CARD):
            self.assertEqual(S.smp["off"]["presence_penalty"], 1.5)
        self.assertEqual(S.smp["off"]["presence_penalty"], 0.0)

    def test_lean_variant_and_need(self):
        d = tempfile.mkdtemp()
        old = LN.on_spec_path
        try:
            LN.on_spec_path = lambda S, a, var: os.path.join(d, f"{var}.jsonl")
            self.assertIsNone(LN.lean_variant(None, None))
            open(os.path.join(d, "f2.jsonl"), "w").write("{}\n")                      # header only: no rows
            self.assertIsNone(LN.lean_variant(None, None))
            open(os.path.join(d, "f2.jsonl"), "a").write("{}\n")
            self.assertEqual(LN.lean_variant(None, None), "f2")
        finally:
            LN.on_spec_path = old
        ids = ["a", "b", "c"]
        rows = dict(A=dict(a=r("1", True), b=r("2", True), c=r("3", True)),
                    B=dict(a=r("1", True), b=r("2", True), c=r("9", True)),
                    E=dict(a=r("1", True), b=r("2", True), c=r("3", True)))
        N = dict(a={"n|L6|raw": r("1", True)}, b={"n|L6|raw": r("8", True)}, c={"n|L6|raw": r("3", True)})
        self.assertEqual(LN.need_on(ids, rows, N, [dict(name="n|L6|raw")]), ["b", "c"])

    def test_read_variants_order_and_engines(self):
        class S:
            cpu_only = False
        seen = []

        def fn():
            seen.append(LF.DS["variant"])
            if LF.DS["variant"] != "f2":
                raise SystemExit("missing")
            return "rows"
        LF.DS["variant"] = "none"
        var, out = LN.read_variants(S(), fn, "x")
        self.assertEqual((var, out, seen), ("f2", "rows", ["paged35", "f2"]))
        self.assertEqual(LN.ENGINES["x"], "f2")
        self.assertEqual(LF.DS["variant"], "none")                # restored
        self.assertFalse(S.cpu_only)


if __name__ == "__main__":
    unittest.main()
