"""rev 4i (q35paged rev 3 audit M2): the paged35 gate installs ds_paged_q35_r3 (hardened engine) before global_why /
fingerprint; enter_engine refuses an uninstalled r3; the sizing preflight (ds_paged_q35_r3.sizing_problems on the
variant's decoder profile vs the step's longest prompt) falls back loudly to padded. Fake r3 modules for the gate /
enter paths (no MLX); the REAL r3 sizing arithmetic from the q35paged rev 3 tree (imports only, CPU). Imports tree_4i."""
import contextlib
import io
import os
import sys
import tempfile
import types
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
_paths.mx_cpu()
T4I = os.path.join(_paths.PATCH, "tree_4i")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T4I, p))
import loopfix as LF  # noqa: E402

R3_DIR = os.path.join(_paths.LIVE, "scripts", "decode_speed")


def fake_r3(why=None, fp="FP"):
    pq = types.ModuleType("ds_paged_q35")
    pq.global_why = lambda out: why
    pq.fingerprint = lambda: fp
    pq.entered = []

    @contextlib.contextmanager
    def paged35_engine():
        pq.entered.append(1)
        yield
    pq.paged35_engine = paged35_engine
    r3 = types.ModuleType("ds_paged_q35_r3")
    r3.PQ, r3.calls, r3.state = pq, [], dict(on=False)
    r3.install = lambda: (r3.calls.append("install"), r3.state.update(on=True))
    r3.installed = lambda: r3.state["on"]
    r3.sizing_problems = lambda kv, rows, adm, mp, **kw: [] if mp <= 1184 else [f"prompts up to {mp} > 1184"]
    return r3


class S:
    dec = dict(max_rows=12, admit_rows=2, kv_budget=180000, kv_fail_token_rows=220000)
    m = dict(on_rows=12)


class A:
    engine, f2, out_root = "paged35", "off", "/nonexistent"


class T(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("ds_paged_q35_r3", None)

    def test_imports_are_4i(self):
        self.assertTrue(LF.__file__.startswith(T4I), LF.__file__)

    def test_gate_installs_r3_first(self):
        sys.modules["ds_paged_q35_r3"] = r3 = fake_r3()
        self.assertIsNone(LF.paged35_gate(tempfile.mkdtemp()))
        self.assertEqual(r3.calls, ["install"])
        sys.modules["ds_paged_q35_r3"] = fake_r3("engine35.json was written for other paged35 code / MLX")
        self.assertIn("stale fingerprint", LF.paged35_gate(tempfile.mkdtemp()).replace("other paged35 code", "stale fingerprint"))

    def test_gate_without_r3(self):
        sys.modules["ds_paged_q35_r3"] = None                 # import fails
        self.assertIn("ds_paged_q35_r3 not importable", LF.paged35_gate(tempfile.mkdtemp()))

    def test_enter_engine_paths(self):
        sys.modules["ds_paged_q35_r3"] = r3 = fake_r3()
        olds = (LF.paged35_gate, LF.step_prompt_max)
        try:
            LF.step_prompt_max = lambda S_, a, step: 900
            LF.paged35_gate = lambda ds_out="outputs/decode_speed", mod=None: (r3.install(), None)[1]
            with contextlib.ExitStack() as st:
                self.assertEqual(LF.enter_engine(S(), A, "lean", st), "paged35")
            self.assertEqual(r3.PQ.entered, [1])
            LF.paged35_gate = lambda ds_out="outputs/decode_speed", mod=None: None    # gate "passed", r3 NOT installed
            r3.state["on"] = False
            with self.assertRaises(SystemExit):
                with contextlib.ExitStack() as st:
                    LF.enter_engine(S(), A, "lean", st)
            LF.step_prompt_max = lambda S_, a, step: 1500                            # sizing problem -> fallback
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.ExitStack() as st:
                self.assertEqual(LF.enter_engine(S(), A, "lean", st), "none")
            self.assertIn("LOOPFIX_ENGINE_FALLBACK paged35 REFUSED for lean: sizing", buf.getvalue())
        finally:
            LF.paged35_gate, LF.step_prompt_max = olds

    def test_real_r3_sizing(self):
        """The real q35paged rev 3 arithmetic on the variant's profiles: main allows prompts up to 1,184, retry 1,024."""
        os.environ.setdefault("DS_ROOT", _paths.LIVE)
        sys.path.insert(0, R3_DIR)
        import ds_paged_q35_r3 as R3
        self.assertTrue(R3.__file__.startswith(R3_DIR))
        main, retry = LF.LX.DECODER["main"], LF.LX.DECODER["retry"]
        z = R3.sizing(main["kv_budget"], main["max_rows"], main["admit_rows"])
        self.assertEqual(z["prompt_limit"], 1184)
        self.assertEqual(R3.sizing(retry["kv_budget"], retry["max_rows"], retry["admit_rows"])["prompt_limit"], 1024)
        old = LF.step_prompt_max
        try:
            for mp, n in ((1184, 0), (1185, 2)):
                LF.step_prompt_max = lambda S_, a, step, mp=mp: mp
                self.assertEqual(len(LF.paged35_sizing(S(), A, "lean", r3=R3)), n)
            class Sr(S):
                dec = dict(retry)
            LF.step_prompt_max = lambda S_, a, step: 1100
            self.assertTrue(LF.paged35_sizing(Sr(), A, "lean", r3=R3))           # retry: 1,100 > 1,024
        finally:
            LF.step_prompt_max = old


if __name__ == "__main__":
    unittest.main()
