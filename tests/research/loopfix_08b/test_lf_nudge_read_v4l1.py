"""rev 4l.1 (audit M1): pass_grid's max_rows policy applies to GPU decodes only. A CPU read of a stored 13-row val
grid at main (12 rows) -- what nudge_select does through val_rows -> get -> read_variants -- returns the rows; a decode
at the same shape fails loudly. Fake state, no model. Imports tree_4l1."""
import os
import sys
import unittest

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
T = os.path.join(_paths.PATCH, "tree_4l1")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T, p))
import loopfix as LF   # noqa: E402
import lf_nudge as LN  # noqa: E402

G = [dict(arm="nudge", name=f"n|L{i}|raw") for i in range(12)] + [dict(arm="plain", name="plain")]
IDS = ["v0", "v1"]


class Store:
    records = {(q, 0): {"recs": {g["name"]: {"pred": "1"} for g in G}} for q in IDS}


class A:
    def __init__(self):
        self.decoder_profile = "main"


class S:
    cpu_only = False
    dec = dict(max_rows=12)
    a = A()
    ov = None

    def pass_spec(self, name, split, **kw):
        return dict(name=name, split=split, **kw)

    def store(self, name, split, spec):
        return Store(), "x"

    def run_pass(self, name, split, spec, groups, vecs=None, ids=None):
        missing = [q for q in ids if (q, 0) not in Store.records]
        if self.cpu_only and missing:
            raise SystemExit("not stored")
        return {q: Store.records[(q, 0)]["recs"] for q in ids}


class Args:
    chunk, allow_rekey = 16, False


class TT(unittest.TestCase):
    def setUp(self):
        self.saved = (LF.rekey_guard, LF.engine_guard)
        LF.rekey_guard = lambda *a, **k: None
        LF.engine_guard = lambda *a, **k: None

    def tearDown(self):
        LF.rekey_guard, LF.engine_guard = self.saved

    def test_imports(self):
        self.assertTrue(LN.__file__.startswith(T))

    def test_read_at_main_returns_rows(self):
        s = S()
        var, R = LN.read_variants(s, lambda: LN.pass_grid(s, Args(), "val", IDS, "nval_grid", G, {}), "val grid")
        self.assertEqual(set(R), set(IDS))
        self.assertEqual(len(R["v0"]), 13)
        self.assertFalse(s.cpu_only)                         # restored

    def test_decode_at_main_refused(self):
        with self.assertRaises(SystemExit) as e:
            LN.pass_grid(S(), Args(), "val", IDS, "nval_grid", G, {})
        self.assertIn("13 rows > max_rows 12", str(e.exception))


if __name__ == "__main__":
    unittest.main()
