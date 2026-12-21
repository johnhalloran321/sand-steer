"""rev 4l.2: the padded max_rows memfit leg is sized by bc_mlx's PADDED admission length, so all max_rows rows fit
the budget (fail - 1) at once (4l.1: 20 x 13,866 needed 322,560 > 319,999 -> 19 admitted -> peak_rows != 20). The
paged legs are unchanged. Imports tree_4l2; ds_check_q35paged's mem_shapes from live (imports only)."""
import os
import sys
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
_paths.mx_cpu()
T = os.path.join(_paths.PATCH, "tree_4l2")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T, p))
sys.path.insert(0, os.path.join(_paths.LIVE, "scripts", "decode_speed"))
os.environ.setdefault("DS_ROOT", _paths.LIVE)
import loopfix as LF  # noqa: E402
import ds_check_q35paged as D2  # noqa: E402


class TT(unittest.TestCase):
    def test_imports(self):
        self.assertTrue(LF.__file__.startswith(T))

    def test_4l1_shape_did_not_fit(self):
        self.assertEqual(20 * LF.padded_glen(13866, D2.STATE_TOK), 322560)
        self.assertGreater(322560, LF.FIT_F2["kv_fail_token_rows"] - 1)

    def test_padded_max_rows_fits(self):
        F, R = LF.FIT_F2["kv_fail_token_rows"], LF.FIT_F2["max_rows"]
        legs = {t: (n, Ls) for t, n, Ls in LF.memfit_shapes(F, R, 32768, D2, paged=False)}
        n, Ls = legs["max_rows"]
        self.assertEqual(n, R)
        self.assertLessEqual(n * LF.padded_glen(Ls[0], D2.STATE_TOK), F - 1)
        self.assertGreater(n * LF.padded_glen(Ls[0] + 32, D2.STATE_TOK), F - 1 - 256 * n)   # tight, not shrunk away
        self.assertGreaterEqual(n * (Ls[0] + D2.STATE_TOK), 0.9 * F)                       # still fills the line

    def test_paged_unchanged(self):
        F, R = LF.FIT35["kv_fail_token_rows"], LF.FIT35["max_rows"]
        self.assertEqual(LF.memfit_shapes(F, R, 32768, D2, paged=True), D2.mem_shapes(F, R, 32768, D2.STATE_TOK))


if __name__ == "__main__":
    unittest.main()
