"""rev 4d (copy of test_lf_yield.py with the fixture fix: fake records carry n_gen, which rev 4c's rate tracking in
loopfix.chunked reads; real stored records always do). rev 2: S3 in-step yield (hold / demo signals between resumable chunks, exit 75) and S1 exact early-fail counts."""
import os
import tempfile
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
import loopfix as LF  # noqa: E402


class Store:
    def __init__(self):
        self.records = {}


class FakeS:
    def __init__(self):
        self.st = Store()
        self.calls = []

    def store(self, name, split, spec):
        return self.st, "x"

    def run_pass(self, name, split, spec, groups, ids=None, narrow=False):
        self.calls.append(list(ids))
        for q in ids:
            self.st.records[(q, 0)] = {"recs": {"on": dict(cap_hit=q.endswith("c"), think_closed=True, n_gen=100)}}
        return {q: self.st.records[(q, 0)]["recs"] for q in ids}


class A:
    chunk = 4


class T(unittest.TestCase):
    def test_fail_count(self):
        self.assertEqual(LF.fail_count(102, 0.15), 16)          # 16/102 = 0.157 > 0.15; 15/102 = 0.147 passes
        self.assertEqual(LF.fail_count(100, 0.15), 16)          # 15/100 = 0.15 is NOT > 0.15 (on_health is strict)
        self.assertEqual(LF.fail_count(4, 0.15), 1)

    def test_yield_reason_and_chunks(self):
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "logs"))
        old = os.getcwd()
        os.chdir(d)
        try:
            os.environ.pop("LF_NO_YIELD", None)
            self.assertIsNone(LF.yield_reason(d))
            S = FakeS()
            ids = [f"q{i}" for i in range(10)]
            out, stopped = LF.chunked(S, A, "n", "val", {}, None, ids[:4], True, "on")
            self.assertEqual(len(out), 4)
            open(os.path.join(d, "logs", "gpu_hold"), "w").close()
            self.assertEqual(LF.yield_reason(d), "logs/gpu_hold")
            out, _ = LF.chunked(S, A, "n", "val", {}, None, ids[:4], True, "on")   # all stored: no yield check
            with self.assertRaises(SystemExit) as e:
                LF.chunked(S, A, "n", "val", {}, None, ids, True, "on")
            self.assertEqual(e.exception.code, LF.YIELD_RC)
            os.remove(os.path.join(d, "logs", "gpu_hold"))
            open(os.path.join(d, "logs", "demo_video_rec.queued"), "w").close()
            self.assertIn("demo-video", LF.yield_reason(d))
            os.remove(os.path.join(d, "logs", "demo_video_rec.queued"))
            ids2 = ["a", "bc", "c", "d", "e", "fc", "g", "h"]
            S2 = FakeS()
            out, stopped = LF.chunked(S2, A, "n", "val", {}, None, ids2, True, "on",
                                      stop=lambda o: sum(r["cap_hit"] for r in o.values()) >= 2)
            self.assertTrue(stopped)
            self.assertEqual(S2.calls, [["a", "bc", "c", "d"]])          # stopped after the first chunk (2 capped)
        finally:
            os.chdir(old)

    def test_f2_gate_main_root_and_key(self):
        import json
        d = tempfile.mkdtemp()

        class S:
            name, dcode = "qwen3.5-0.8b-loopfix", "abc"

        class A2:
            out_root = d
        p = os.path.join(d, S.name, "gsm8k")
        os.makedirs(p)
        self.assertFalse(LF.f2_ok(S, A2))                                       # no gpu_check.json
        rep = dict(key=dict(dcode="abc"), checks=dict(f2_parity=dict(ok=True)))
        json.dump(rep, open(os.path.join(p, "gpu_check.json"), "w"))
        self.assertTrue(LF.f2_ok(S, A2))
        rep["key"]["dcode"] = "old"
        json.dump(rep, open(os.path.join(p, "gpu_check.json"), "w"))
        self.assertFalse(LF.f2_ok(S, A2))                                       # stale decode key (S2)

    def test_projection(self):
        import contextlib
        import io
        LF.PROJ.update(plan=[("p1", 4, 100), ("p2", 2, 1000)], t=10.0, tok=1000, shown=set())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            LF.project("p1", {"a": dict(n_gen=500), "b": dict(n_gen=500)}, 4)
            LF.project("p1", {"a": dict(n_gen=500)}, 4)
        out = buf.getvalue()
        self.assertIn("LOOPFIX_RATE p1 100 tok/s", out)
        self.assertEqual(out.count("LOOPFIX_PROJECTION"), 1)                    # once per pass
        self.assertIn("~0.00M tokens left", out.replace("0.003M", "0.00M"))      # 2 x 500 + 2 x 1000 = 3,000


if __name__ == "__main__":
    unittest.main()
