"""rev 3 variants: registry entries (32,768 and the 8,192 alternative), report-only step0 for the variants only."""
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
import sm_loopfix as LX  # noqa: E402


class T(unittest.TestCase):
    def test_entries(self):
        LX.register()
        for nm, cap in ((LX.NAME, 32768), (LX.NAME_C8K, 8192)):
            m = LX.SC.MODELS[nm]
            self.assertEqual(m["caps"], dict(off=8192, on=cap))
            self.assertFalse(m["post_step0_ack"])
            self.assertFalse(m["preapproved"])
            self.assertTrue(m["step0_report_only"])
            self.assertNotIn("settings_label", m)
            self.assertEqual(m["repo"], LX.SC.MODELS[LX.BASE]["repo"])
        self.assertNotIn("step0_report_only", LX.SC.MODELS[LX.BASE])

    def test_report_only_step0(self):
        got = []
        old = LX._ORIG_WRITE_STEP0
        LX._ORIG_WRITE_STEP0 = lambda S, g: got.append(g)
        try:
            S = object.__new__(LX.LoopfixSt)
            S.name, S.m = LX.NAME, dict(step0_report_only=True)
            LX.write_step0(S, dict(cont=False, reason="thinking-on cap rate 0.30 > 0.15"))
            self.assertTrue(got[-1]["cont"])
            self.assertEqual(got[-1]["gate_report_only"]["reason"], "thinking-on cap rate 0.30 > 0.15")

            class Other:
                m = dict(step0_report_only=True)
            LX.write_step0(Other(), dict(cont=False, reason="x"))          # any other model: untouched
            self.assertFalse(got[-1]["cont"])
            LX.write_step0(S, dict(cont=False, hold=True, reason="h"))      # holds are never flipped
            self.assertFalse(got[-1]["cont"])
        finally:
            LX._ORIG_WRITE_STEP0 = old


if __name__ == "__main__":
    unittest.main()
