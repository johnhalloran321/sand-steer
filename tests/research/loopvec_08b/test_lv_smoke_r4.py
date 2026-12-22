"""rev 4 (CPU dry run, its own process for memory): the r3 GPU smoke failure (fit traces LOOP 4 / CLOSE 0 / DROP 2,
no matched pair, r3's fallback needed a CLOSE trace) reproduced with test_lv_dryrun's fake engine and forced fit kinds;
r4's smoke-only pseudo pair carries the smoke through; the main path still refuses an empty hard set."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
import test_lv_dryrun as DR  # noqa: E402

LV, C, FIT_KINDS = DR.LV, DR.C, DR.FIT_KINDS


class SmokeR4(DR.DryRun):
    test_pipeline = None                                             # (test_lv_dryrun runs it)

    def test_r3_smoke_failure_reproduced(self):
        """rev 4: the GPU smoke of r3 (run key 3285752342) sampled LOOP 4 / CLOSE 0 / DROP 2 on its 3 x 2 fit traces and
        r3's fit_vec failed ("no LOOP and CLOSE trace at all"). Reproduced with forced kinds: r4's smoke-only pseudo pair
        carries fit -> vec -> val -> test -> report through; the main path still fails on an empty hard set."""
        S, a, ma, fr, D = self.S, self.a, self.ma, self.fr, self.D
        root = os.path.join(self.root, "smoke_r3fail")
        fq = LV.ids_for(S, a, "fit")
        FIT_KINDS.clear()
        for i, q in enumerate(fq):
            FIT_KINDS[(q, C.fit_stream(0))] = "loop"
            FIT_KINDS[(q, C.fit_stream(1))] = "loop" if i == 0 else "cap"
        try:
            LV.step_fit_sample(S, a, ma, fr, D, root)
            lines, _ = LV.fit_lines(S, D, a, root)
            labs = [o["lv"]["label"] for o in lines.values()]
            self.assertEqual((labs.count(C.LOOP), labs.count(C.CLOSE), labs.count(C.DROP)), (4, 0, 2))
            LV.step_fit_vec(S, a, ma, fr, D, root)
            V = LV.load_vectors(S, D, a, root)
            self.assertTrue(V["meta"]["smoke_pseudo"])
            LV.step_val_grid(S, a, ma, fr, D, root)
            LV.step_test(S, a, ma, fr, D, root)
            LV.step_report(S, a, ma, fr, D, root)
            self.assertTrue(os.path.exists(os.path.join(LV.out_dir(root), "report_smoke_loopvec.json")))
            a.smoke = False                                          # the main path never takes the pseudo pair
            try:
                with self.assertRaises(SystemExit) as cm:
                    LV.step_fit_vec(S, a, ma, fr, D, os.path.join(self.root, "main_never"))
            finally:
                a.smoke = True
            self.assertIn("LOOPVEC_FAIL", str(cm.exception))
        finally:
            FIT_KINDS.clear()



if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
