"""rev 4m: nudge_fit's thinking-off pass stays on the padded engine at fit_f2; its UNSTEERED edited thinking-on pass
runs on paged35 at fit35 (--on-engine); S.dec / on_rows are swapped per pass and restored; a refused gate falls back
to the step's padded profile. Fakes for the engine / passes (no model). Imports tree_4m."""
import contextlib
import os
import sys
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
T = os.path.join(_paths.PATCH, "tree_4m")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T, p))
import loopfix as LF   # noqa: E402
import lf_nudge as LN  # noqa: E402

IDS = [f"f{i}" for i in range(6)]


class SA:
    decoder_profile = "fit_f2"


class S:
    cpu_only = False

    def __init__(self):
        self.a = SA()
        self.dec = dict(LF.FIT_F2)
        self.m = dict(on_rows=20)
        self.smp = {"off": {}, "on": {}}
        self.name = LF.LX.NAME

    def ids(self, split):
        return list(IDS)

    def set_overlay(self, ov):
        pass

    def p(self, *parts):
        return "/nonexistent/" + "/".join(parts)


class A:
    smoke, min_hard, engine, on_engine, on_decoder, f2, decoder_profile = False, 10, "padded", "paged35", "fit35", "off", "fit_f2"


class TT(unittest.TestCase):
    def setUp(self):
        self.calls, self.engines = [], []
        self.saved = (LF.enter_engine, LF.pass_off, LF.pass_on, LF.LX.load_pick, LF.stage_key)
        self.gate = "paged35"

        def enter(S_, a, step, st):
            self.engines.append((step, a.engine, S_.dec["max_rows"]))
            return self.gate if a.engine == "paged35" else "f2"
        LF.enter_engine = enter
        LF.pass_off = lambda S_, a, split, ids, tag, stream="b0": (
            self.calls.append(("off", tag, LF.DS["variant"], S_.dec["max_rows"], S_.m["on_rows"])) or
            {q: dict(correct=False) for q in ids})
        LF.pass_on = lambda S_, a, split, ids, tag, cap=None, stop=None: (
            self.calls.append(("on", tag, LF.DS["variant"], S_.dec["max_rows"], S_.m["on_rows"])) or
            {q: dict(correct=False, think_closed=True) for q in ids})
        LF.LX.load_pick = lambda: dict(sha="x" * 64)
        LF.stage_key = lambda S_, a: {}

    def tearDown(self):
        LF.enter_engine, LF.pass_off, LF.pass_on, LF.LX.load_pick, LF.stage_key = self.saved

    def test_imports(self):
        self.assertTrue(LN.__file__.startswith(T))
        self.assertIn("nudge_fit_on", LF.PAGED35_STEPS)

    def test_fit_engines_per_pass(self):
        s = S()
        with self.assertRaises(SystemExit):                 # hard set empty (all on rows wrong): stops after the passes
            LN.step_nudge_fit(s, A)
        self.assertEqual(self.calls, [("off", "nfit_base", "f2", 20, 20), ("on", "nfit_astra", "paged35", 32, 32)])
        self.assertEqual(self.engines, [("nudge_fit", "padded", 20), ("nudge_fit_on", "paged35", 32)])
        self.assertEqual((s.dec, s.m["on_rows"], s.a.decoder_profile), (LF.FIT_F2, 20, "fit_f2"))   # restored

    def test_gate_refused_falls_back(self):
        self.gate = "f2"
        s = S()
        with LN.on_engine(s, A, "nudge_fit_on") as var:
            self.assertEqual(var, "f2")
            self.assertEqual(s.dec, LF.FIT_F2)                # back on the padded profile inside the pass
        self.assertEqual(s.dec, LF.FIT_F2)

    def test_padded_when_not_asked(self):
        class A0(A):
            on_engine = "padded"
        s = S()
        with LN.on_engine(s, A0, "nudge_val_on") as var:
            self.assertEqual(var, "f2")
            self.assertEqual(s.dec, LF.FIT_F2)
        self.assertEqual(self.engines, [("nudge_val", "padded", 20)])


if __name__ == "__main__":
    unittest.main()
