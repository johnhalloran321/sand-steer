"""rev 4j: lean decodes NO thinking-off. step_lean takes its drafts A / E from the off step's stores (lf_nudge.off_rows,
OFF_CARD) and decodes only the two thinking-on passes with S.smp untouched (their store keys unchanged); lean_rows
reads the same off rows. Everything below the step is faked (no model, no stores). Imports tree_4j."""
import contextlib
import os
import sys
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
T4J = os.path.join(_paths.PATCH, "tree_4j")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T4J, p))
import loopfix as LF   # noqa: E402
import lf_nudge as LN  # noqa: E402

IDS = [f"t{i}" for i in range(300)]


class S:
    cpu_only = False

    def __init__(self):
        self.smp = {"off": dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.0), "on": dict(temperature=0.6)}
        self.ov = []

    def ids(self, split):
        return list(IDS)

    def set_overlay(self, ov):
        self.ov.append(ov)


class A:
    smoke, n_base_on, n_boot, engine, f2 = False, 48, 200, "padded", "off"


def rec(pred="1", ok=True):
    return dict(pred=pred, correct=ok, n_gen=100, cap_hit=False, loop=False, think_closed=True)


class T(unittest.TestCase):
    def setUp(self):
        self.saved = (LF.pass_off, LF.pass_on, LN.off_rows, LF.LX.load_pick, LF.enter_engine, LN.read_variants)
        self.on_calls, self.smp_seen = [], []
        LF.pass_off = lambda *a, **k: (_ for _ in ()).throw(AssertionError("lean must not decode thinking-off"))

        def pass_on(S_, a, split, ids, tag, cap=None, stop=None):
            self.on_calls.append((split, tag, len(ids)))
            self.smp_seen.append(dict(S_.smp["off"]))
            return {q: rec() for q in ids}
        LF.pass_on = pass_on
        LN.off_rows = lambda S_, a, ids: ({k: {q: rec() for q in ids} for k in ("A", "B", "E")}, "f2")
        LF.LX.load_pick = lambda: dict(sha="x" * 64, name="astra_p50c", kind="replace", layers={})
        LF.enter_engine = lambda S_, a, step, st: "none"
        LN.read_variants = lambda S_, fn, label=None: ("f2", fn())

    def tearDown(self):
        (LF.pass_off, LF.pass_on, LN.off_rows, LF.LX.load_pick, LF.enter_engine, LN.read_variants) = self.saved

    def test_imports_are_4j(self):
        self.assertTrue(LF.__file__.startswith(T4J), LF.__file__)

    def test_step_lean_decodes_only_thinking_on(self):
        s = S()
        before = dict(s.smp["off"])
        LF.step_lean(s, A)
        self.assertEqual(self.on_calls, [("test", "astra", 300), ("test", "base", 48)])
        self.assertEqual(self.smp_seen, [before, before])            # off settings untouched -> keys unchanged
        self.assertEqual(s.smp["off"], before)

    def test_lean_rows_reads_off_rows(self):
        var, ids, sub, b_off, e_off, e_on, b_on = LF.lean_rows(S(), A)
        self.assertEqual((var, len(ids), len(sub)), ("f2", 300, 48))
        self.assertEqual(len(b_off), 300)
        self.assertEqual(self.on_calls, [("test", "astra", 300), ("test", "base", 48)])

    def test_missing_off_rows_fail(self):
        def missing(S_, a, ids):
            raise SystemExit("LOOPFIX_FAIL rows not stored under any engine variant")
        LN.off_rows = missing
        with self.assertRaises(SystemExit):
            LF.step_lean(S(), A)
        self.assertEqual(self.on_calls, [])                            # nothing decoded


if __name__ == "__main__":
    unittest.main()
