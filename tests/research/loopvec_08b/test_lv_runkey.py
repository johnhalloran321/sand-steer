"""rev 4: the MAIN path is byte-unchanged from r3. The research run's key line for the default ARGS (run key 3285752342)
was LOOPVEC_KEY e0a6bf316e20 <dcode> <check key> 18450b9f8c92. Here: `sand-loopvec --step key` on the vendored copy
(CPU, its own process, cwd = the work directory) prints the SAME stage code (lv_code) and settings hash. The dcode and
gpu_check's check key hash the bytes of six decode files whose comments / docstrings were edited for the release (and
interventions.py without ODESteer) plus the mlx-vlm version (pinned 0.8.0 by the [mlx] extra), so they are this
package's own values, pinned here; the research queue script that turned the line into the run key is not shipped."""
import os
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402

_paths.need_env(None)
_paths.chdir_live()
R3_CODE = "e0a6bf316e20"                       # lv_code of the research run
R3_SETTINGS = "18450b9f8c92"                   # settings hash of the research run
PKG_DCODE = "0905ca7fc323"                     # this package's dcode (mlx-vlm 0.8.0)
PKG_CHECK = "795cd3f19fde"                     # this package's gpu_check key
ARGS = ("--out-root outputs/loopvec_08b --smoke-out-root outputs/loopvec_08b_smoke --m08-out-root outputs/math500_08b "
        "--m32-out-root outputs/m08_32k --lf-out-root outputs/loopfix_08b --fit-layers 11,13,15,17,19,21 "
        "--grid-layers 15,19 --modes gproj,gsub --strengths 0.1 --k 4 --k-topup 8 --topup-below 40 ")   # queue defaults


class RunKey(unittest.TestCase):
    def test_main_run_key_code_and_settings_unchanged(self):
        _paths.need_work(self)
        env = dict(os.environ, PYTHONPATH=os.path.join(_paths.GH, "src"), HF_HUB_OFFLINE="1")
        env.pop("HF_TOKEN", None)
        r = subprocess.run([sys.executable, "-u", "-m", "sand_steer._exec", "sand_steer.qwen35:loopvec_step", "--step",
                            "key"] + ARGS.split(), cwd=os.getcwd(), env=env, capture_output=True, text=True, timeout=600)
        kl = [x for x in r.stdout.splitlines() if x.startswith("LOOPVEC_KEY")]
        self.assertTrue(kl, r.stderr[-2000:])
        _, code, dcode, check, settings = kl[-1].split()
        self.assertEqual((code, settings), (R3_CODE, R3_SETTINGS))
        from importlib.metadata import version
        if version("mlx-vlm") == "0.8.0":
            self.assertEqual((dcode, check), (PKG_DCODE, PKG_CHECK))
        else:
            self.assertTrue(all(len(x) == 12 for x in (dcode, check)))


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
