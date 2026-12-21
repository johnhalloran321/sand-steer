"""rev 4f: the thinking-off section's derivation (loopfix.off_summary / agree) on synthetic records, the settings
constant against the card text, and the stream plan. Imports tree_4f first."""
import os
import sys
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
T4F = os.path.join(_paths.PATCH, "tree_4f")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T4F, p))
import loopfix as LF  # noqa: E402


def r(pred, ok, n=300, cap=False, loop=False):
    return dict(pred=pred, correct=ok, n_gen=n, cap_hit=cap, loop=loop, think_closed=None)


class T(unittest.TestCase):
    def test_imports_are_4f(self):
        self.assertTrue(LF.__file__.startswith(T4F), LF.__file__)

    def test_summary(self):
        ids = ["a", "b", "c", "d"]
        R = dict(A=dict(a=r("1", True), b=r("2", False), c=r(None, False, 8192, True, True), d=r("4", True)),
                 B=dict(a=r("1", True), b=r("3", True), c=r(None, False, 8192, True, True), d=r("4", True)),
                 E=dict(a=r("1", True), b=r("2", False), c=r("5", True), d=r("6", False)))
        o = LF.off_summary(ids, R, n=500)
        self.assertAlmostEqual(o["agreement"]["A_vs_B"]["agree"], 0.5)     # a, d agree; c: no answer -> fires
        self.assertAlmostEqual(o["agreement"]["A_vs_E"]["agree"], 0.5)     # a, b
        self.assertAlmostEqual(o["sand_fire"]["plain_second_draft"], 0.5)
        self.assertAlmostEqual(o["rows"]["A"]["cap"], 0.25)
        self.assertAlmostEqual(o["rows"]["A"]["loop"], 0.25)
        self.assertAlmostEqual(o["rows"]["A"]["no_answer"], 0.25)
        self.assertAlmostEqual(o["ci"]["E_minus_A"]["diff"], 0.0)
        self.assertFalse(LF.agree(r(None, False), r(None, False)))         # both empty: fires

    def test_settings_and_streams(self):
        self.assertEqual(LF.OFF_CARD, dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5))
        card = open(os.path.join(_paths.PATCH, "ext", "hf_astra", "qwen35_08b_card.md")).read()
        self.assertIn("Under the non-thinking mode, the sampling parameters were set to top_p=0.8, top_k=20, "
                      "presence_penalty=1.5, and temperature=0.7.", card)
        self.assertEqual([x[3] for x in LF.OFF_ROWS], ["b0", "nudge", "nudge"])
        self.assertEqual([x[2] for x in LF.OFF_ROWS], [None, None, "pick"])
        self.assertEqual(len({x[1] for x in LF.OFF_ROWS}), 3)                 # distinct pass names (re-key guard)


if __name__ == "__main__":
    unittest.main()
