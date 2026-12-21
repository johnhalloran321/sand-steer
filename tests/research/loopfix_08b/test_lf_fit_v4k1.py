"""rev 4k.1 (measured calibration; supersedes test_lf_fit_v4k.py, whose q35_peak_gib bounds no longer apply): the memory-fit decoder profiles. fit35 (paged35): ds_speedups.q35_peak_gib at the r3 mem legs' worst
shape <= 8.0 GiB, and the REAL q35paged rev 3 sizing passes wide + narrow for lean's longest prompt (195 tokens in
the live prompt table; 1,184-token margin checked too). fit_f2 (padded): sm_core.mem_peak under the admission cap 2 /
cache clamp 0.25 <= 8.0 GiB. Profiles are in-process only, neither enters a store key (pass_spec / dcode), the
engine/profile pairing is enforced, and a paged35 refusal under fit35 falls back to fit_f2. No model. Imports tree_4k."""
import contextlib
import io
import os
import sys
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
_paths.mx_cpu()
T4K = os.path.join(_paths.PATCH, "tree_4k1")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T4K, p))
import loopfix as LF  # noqa: E402
R3_DIR = os.path.join(_paths.LIVE, "scripts", "decode_speed")          # q35paged r3 is applied in live


class T(unittest.TestCase):
    def test_imports_are_4k(self):
        self.assertTrue(LF.__file__.startswith(T4K), LF.__file__)

    def test_measured_model(self):
        """fit_peak_gib at the fail line: both profiles ~7.5 GiB (target), well above main; FIXED + KV reproduce the
        measured lean f2 main run (12 rows, ~134k live tokens -> 3.06-3.31 GB) to within ~1 GB."""
        p35, pf2 = LF.fit_peak_gib("paged", LF.FIT35), LF.fit_peak_gib("padded", LF.FIT_F2)
        self.assertTrue(7.3 <= p35 <= 7.6, p35)
        self.assertTrue(7.3 <= pf2 <= 7.6, pf2)
        main = dict(max_rows=12, admit_rows=2, kv_fail_token_rows=220000)
        self.assertLess(LF.fit_peak_gib("padded", main), pf2)
        m = LF.MEAS
        live = m["fixed"] + 134000 * m["kv_padded_b"] / LF.G + 12 * m["row"]
        self.assertLess(abs(live - 3.31e9 / LF.G), 1.0, live)
        self.assertGreater(LF.FIT35["max_rows"], 16)
        self.assertGreater(LF.FIT_F2["max_rows"], 16)

    def test_memfit_legs_fill_the_fail_line(self):
        """The memfit legs (ds_check_q35paged.mem_shapes) put at_cap rows of cap-128 tokens and max_rows rows that
        together fill >= 90% of the fail line: the worst case, not a short run."""
        sys.path.insert(0, os.path.join(_paths.LIVE, "scripts", "decode_speed"))
        os.environ.setdefault("DS_ROOT", _paths.LIVE)
        import ds_check_q35paged as D2
        for prof in (LF.FIT35, LF.FIT_F2):
            F, R = prof["kv_fail_token_rows"], prof["max_rows"]
            legs = {t: (n, Ls) for t, n, Ls in D2.mem_shapes(F, R, 32768, D2.STATE_TOK)}
            n, Ls = legs["at_cap"]
            self.assertGreaterEqual(n * (Ls[0] + D2.STATE_TOK), 0.9 * F)
            n, Ls = legs["max_rows"]
            self.assertEqual(n, R)
            self.assertGreaterEqual(n * (Ls[0] + D2.STATE_TOK), 0.9 * F)

    def test_real_r3_sizing_fit35(self):
        os.environ.setdefault("DS_ROOT", _paths.LIVE)
        sys.path.insert(0, R3_DIR)
        import ds_paged_q35_r3 as R3

        class S:
            dec = dict(LF.FIT35)
            m = dict(on_rows=LF.FIT_ON_ROWS["fit35"])
        old = LF.step_prompt_max
        try:
            for mp, n in ((195, 0), (1184, 0)):
                LF.step_prompt_max = lambda S_, a, step, mp=mp: mp
                self.assertEqual(LF.paged35_sizing(S(), None, "lean", r3=R3), [], mp)
            self.assertGreaterEqual(R3.sizing(LF.FIT35["kv_budget"], LF.FIT35["max_rows"], 2)["prompt_limit"], 1184)
        finally:
            LF.step_prompt_max = old

    def test_not_in_store_keys(self):
        import inspect
        src = inspect.getsource(LF.SMD.St.pass_spec) + inspect.getsource(LF.SMD.decode_consts)
        for k in ("max_rows", "kv_budget", "admit_rows", "self.dec", "decoder"):
            self.assertNotIn(k, src, k)

    def test_pairing_and_fallback(self):
        class A:
            decoder_profile, engine = "fit35", "padded"
            smoke, out_root, smoke_out_root, mem_soft_gib, mem_hard_gib = False, "/tmp/x", "/tmp/y", 8.5, 9.0
        with self.assertRaises(SystemExit):
            LF.make_state(A)                               # fit35 needs paged35

        class SA:
            decoder_profile = "fit35"

        class S:
            a = SA()
            b = None
            dec = dict(LF.FIT35)
            m = dict(on_rows=32)
        s = S()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            LF.unfit(s, "gate failed")
        self.assertEqual((s.dec, s.m["on_rows"], s.a.decoder_profile), (LF.FIT_F2, LF.FIT_ON_ROWS["fit_f2"], "fit_f2"))
        self.assertIn("LOOPFIX_DECODER_FALLBACK fit35 -> fit_f2", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
