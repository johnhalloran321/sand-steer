"""rev 4 lean SAND derivation (loopfix.lean_summary) on synthetic stored records: Algorithm 1's fire rule (prediction
strings differ, or either draft has no answer), base-off's answer when not fired, edited-on's when fired, cascaded
tokens, cap-hit overall / fired / not fired, the truncation SAND avoids."""
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
import loopfix as LF  # noqa: E402


def rec(pred, correct, n, cap=False, closed=True):
    return dict(pred=pred, correct=correct, n_gen=n, cap_hit=cap, think_closed=closed)


class T(unittest.TestCase):
    def test_derivation(self):
        ids = ["a", "b", "c", "d"]
        b_off = dict(a=rec("5", True, 100), b=rec("7", False, 100), c=rec(None, False, 8192, cap=True),
                     d=rec("9", True, 100))
        e_off = dict(a=rec("5", True, 120), b=rec("8", True, 120), c=rec("3", True, 120), d=rec("9", True, 120))
        e_on = dict(a=rec(None, False, 32768, cap=True, closed=False), b=rec("8", True, 2000), c=rec(None, False, 32768, cap=True),
                    d=rec("9", True, 1500))
        b_on = dict(a=rec(None, False, 32768, cap=True), b=rec(None, False, 32768, cap=True))
        res, fired, rows, ci, tr = LF.lean_summary(ids, ["a", "b"], b_off, e_off, e_on, b_on, n=500)
        self.assertEqual(fired, ["b", "c"])                       # b: strings differ; c: base-off has no answer
        self.assertEqual([res[q]["correct"] for q in ids], [True, True, False, True])
        self.assertEqual(res["a"]["tokens"], 220)                 # not fired: on never decoded in the cascade
        self.assertEqual(res["b"]["tokens"], 100 + 120 + 2000)
        self.assertAlmostEqual(rows["sand"]["acc"], 0.75)
        self.assertAlmostEqual(rows["sand"]["fire_rate"], 0.5)
        self.assertAlmostEqual(tr["edited_on_cap_overall"], 0.5)
        self.assertAlmostEqual(tr["edited_on_cap_fired"], 0.5)
        self.assertAlmostEqual(tr["edited_on_cap_not_fired"], 0.5)
        self.assertAlmostEqual(tr["sand_cap"], 0.25)              # only c: fired AND edited-on capped
        self.assertEqual(tr["avoided"]["rows"], 1)                # a: edited-on capped, SAND used base-off
        self.assertAlmostEqual(tr["base_on_subset_cap"], 1.0)
        self.assertAlmostEqual(ci["sand_vs_edited_on"]["diff"], 0.25)
        # loop guard: c fired and edited-on capped -> base-off's answer (wrong here); b fired, edited-on fine -> kept
        self.assertEqual(rows["sand_guard"]["n_guarded"], 1)
        self.assertAlmostEqual(rows["sand_guard"]["acc"], 0.75)
        self.assertAlmostEqual(rows["sand_guard"]["cap"], 0.0)
        e_on2 = dict(e_on, b=rec("8", True, 2000, closed=False))      # unclosed fallback also triggers the guard
        _, _, rows2, ci2, _ = LF.lean_summary(ids, ["a", "b"], b_off, e_off, e_on2, b_on, n=500)
        self.assertEqual(rows2["sand_guard"]["n_guarded"], 2)
        self.assertAlmostEqual(rows2["sand_guard"]["acc"], 0.5)       # b now takes base-off's wrong answer


if __name__ == "__main__":
    unittest.main()
