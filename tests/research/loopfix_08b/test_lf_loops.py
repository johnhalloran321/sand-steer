"""Loop labelling == Barry's loops.py / collect.py picking (source text compared; behaviour on synthetic traces)."""
import os
import re
import unittest

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
import lf_wslp as W

EXT = os.path.join(_paths.PATCH, "ext", "repo", "src", "wslp")


def body(src, name):
    """The function's indented body (comments, docstrings and `# LF:` lines dropped)."""
    lines = src.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(f"def {name}("))
    out = []
    for l in lines[i + 1:]:
        if l.strip() and not l[0].isspace():
            break
        t = l.strip()
        if t and not t.startswith("#") and "# LF:" not in l and not t.startswith('"""'):
            out.append(t)
    return out


class T(unittest.TestCase):
    def test_source_verbatim(self):
        his = open(os.path.join(EXT, "loops.py")).read()      # read as text, never executed
        ours = open(W.__file__).read()
        self.assertIn("K, FRAC, GAP = 16, 0.8, 256", his)
        self.assertIn("K, FRAC, GAP = 16, 0.8, 256", ours)
        for fn in ("dup_mask", "onset"):
            self.assertEqual(body(his, fn), body(ours, fn), fn)
        hl = [l for l in body(his, "label")]
        ol = [l for l in body(ours, "label")]
        self.assertEqual(hl, ol)
        col = open(os.path.join(EXT, "collect.py")).read()
        self.assertIn("TAIL, MAX_FINISHED, MAX_CTX = 1024, 8192, 16384", col)
        self.assertIn("N_P, N_ON, N_DUR = 256, 64, 64", col)
        self.assertEqual((W.TAIL, W.MAX_FINISHED, W.MAX_CTX, W.N_P, W.N_ON, W.N_DUR), (1024, 8192, 16384, 256, 64, 64))

    def test_labels_synthetic(self):
        rng = np.random.default_rng(0)
        head = rng.integers(0, 50000, 900)
        cyc = rng.integers(0, 50000, 40)
        ids = np.concatenate([head, np.tile(cyc, 60)])          # loop from 900 to the end (2400 tokens)
        L = W.label(ids, cut=True)
        self.assertIsNotNone(L.onset)
        self.assertTrue(900 + 15 <= L.onset <= 900 + 40 + 16, L.onset)   # first repeated 16-window
        self.assertEqual(L.P.tolist(), list(range(L.onset - 256)))
        self.assertTrue(np.all(L.R_during >= L.onset + 64))
        self.assertEqual(L.R_onset[0], L.onset - 16)
        fin = W.label(head, cut=False)
        self.assertIsNone(fin.onset)
        self.assertEqual(len(fin.P), len(head))
        cut_noloop = W.label(head, cut=True)
        self.assertEqual(len(cut_noloop.P), 0)

    def test_pick_positions(self):
        rng = np.random.default_rng(1)
        head = rng.integers(0, 50000, 900)
        loop = np.concatenate([head, np.tile(rng.integers(0, 50000, 40), 60)])
        tr = [dict(id="a", n_prompt=50, resp=loop, cut=True), dict(id="b", n_prompt=50, resp=head[:300], cut=True),
              dict(id="c", n_prompt=50, resp=head[:400], cut=False)]
        P = W.pick_positions(tr, 0)
        self.assertEqual([p["id"] for p in P], ["a", "c"])           # b: cut without a loop -> skipped
        a = P[0]
        labs = [l for l, _ in a["pick"]]
        self.assertEqual(labs.count(1), 64)
        self.assertEqual(labs.count(2), 64)
        self.assertLessEqual(labs.count(0), 256)
        self.assertTrue(all(t < a["end"] for _, t in a["pick"]))
        self.assertEqual(a["end"], min(a["onset"] + 1024, len(loop)))
        self.assertEqual(P[1]["end"], 400)
        again = W.pick_positions(tr, 0)
        self.assertEqual(again[0]["pick"], a["pick"])                  # deterministic

    def test_heldout(self):
        tr = np.repeat(np.arange(10), 3)
        ho = W.heldout_split(tr)
        self.assertEqual(len(np.unique(tr[ho])), 2)


if __name__ == "__main__":
    unittest.main()
