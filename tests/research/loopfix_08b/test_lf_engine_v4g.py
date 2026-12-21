"""rev 4g: the opt-in paged35 engine for lean: the gate (q35paged pass files under the current fingerprint, + this
stage's parity file if present), the loud fallback, the refusal for any other step (never `off`), and the refusal to
mix engines within one pass. A fake ds_paged_q35 module stands in (q35paged is not in live; no MLX). Imports tree_4g."""
import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
T4G = os.path.join(_paths.PATCH, "tree_4g")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T4G, p))
import loopfix as LF  # noqa: E402


def fake(why=None, fp="FP"):
    m = types.ModuleType("ds_paged_q35")
    m.global_why = lambda out: why
    m.fingerprint = lambda: fp
    m.entered = []

    @contextlib.contextmanager
    def paged35_engine():
        m.entered.append(1)
        yield
    m.paged35_engine = paged35_engine
    return m


class A:
    engine, f2, out_root = "paged35", "off", "/nonexistent"


class T(unittest.TestCase):
    def tearDown(self):
        sys.modules.pop("ds_paged_q35", None)

    def test_imports_are_4g(self):
        self.assertTrue(LF.__file__.startswith(T4G), LF.__file__)

    def test_gate(self):
        d = tempfile.mkdtemp()
        self.assertIsNone(LF.paged35_gate(d, mod=fake()))
        self.assertEqual(LF.paged35_gate(d, mod=fake("engine35.json missing")), "engine35.json missing")
        p = os.path.join(d, "parity_paged35_loopfix_08b_qwen3.5-0.8b.json")
        json.dump(dict(fingerprint="OLD", ok=True, switch_live=True), open(p, "w"))
        self.assertIn("stale", LF.paged35_gate(d, mod=fake()))
        json.dump(dict(fingerprint="FP", ok=True, switch_live=True), open(p, "w"))
        self.assertIsNone(LF.paged35_gate(d, mod=fake()))

    def test_enter_engine(self):
        sys.modules["ds_paged_q35"] = m = fake()
        old = LF.paged35_gate
        try:
            LF.paged35_gate = lambda ds_out="outputs/decode_speed", mod=None: None
            with contextlib.ExitStack() as st:
                self.assertEqual(LF.enter_engine(None, A, "lean", st), "paged35")
            self.assertEqual(m.entered, [1])
            with self.assertRaises(SystemExit):                          # never `off` (or any other step)
                with contextlib.ExitStack() as st:
                    LF.enter_engine(None, A, "off", st)
            LF.paged35_gate = lambda ds_out="outputs/decode_speed", mod=None: "kernel35.json missing"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.ExitStack() as st:
                self.assertEqual(LF.enter_engine(None, A, "lean", st), "none")     # f2 off -> padded baseline
            self.assertIn("LOOPFIX_ENGINE_FALLBACK paged35 REFUSED for lean: kernel35.json missing", buf.getvalue())
        finally:
            LF.paged35_gate = old

    def test_engine_mix_refused(self):
        d = tempfile.mkdtemp()

        class S:
            def p(self, *parts):
                return os.path.join(d, *parts)
        os.makedirs(os.path.join(d, "gens"))
        f = os.path.join(d, "gens", "test_lf_astra_on_abc.jsonl")
        with open(f, "w") as fh:
            fh.write(json.dumps({"header": {"lf": {"ds": "f2"}}}) + "\n" + json.dumps({"id": "q", "sample": 0}) + "\n")
        LF.engine_guard(S(), "lf_astra_on", "test", "f2")                 # same engine: fine
        with self.assertRaises(SystemExit) as e:
            LF.engine_guard(S(), "lf_astra_on", "test", "paged35")
        self.assertIn("LOOPFIX_ENGINE_MIX", str(e.exception))
        with open(f, "w") as fh:                                          # header only (no rows): not a mix
            fh.write(json.dumps({"header": {"lf": {}}}) + "\n")
        LF.engine_guard(S(), "lf_astra_on", "test", "paged35")


if __name__ == "__main__":
    unittest.main()
