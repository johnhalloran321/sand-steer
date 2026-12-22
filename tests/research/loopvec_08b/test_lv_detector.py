"""The incremental loop detector (CPU, no model): == loop_gate.flag(ids[:t], 800, 20, 3) at EVERY prefix t of random
and planted-loop streams (first fire and the per-step verdict); per-step host cost flat in the row length for the
detector and RowState (synthetic streams incl. incomplete UTF-8 byte tokens); lv_core.host_cost flags a quadratic
full-tail re-decode (the pre-rev-6 text path, re-implemented here as the negative control) and passes an O(1) path."""
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402

import lv_core as C  # noqa: E402
import loop_gate as LG  # noqa: E402


def stream(seed, n=2600, vocab=40, plant=True):
    rng = np.random.default_rng(seed)
    t = [int(x) for x in rng.integers(1, vocab, n)]
    if plant:
        for _ in range(3):                                         # loops of varied period, some broken off
            at, per, reps = int(rng.integers(0, n - 400)), int(rng.integers(3, 40)), int(rng.integers(2, 9))
            pat = [int(x) for x in rng.integers(1, vocab, per)]
            seg = (pat * reps)[:min(per * reps, n - at)]
            t[at:at + len(seg)] = seg
    return t


class Detector(unittest.TestCase):
    def test_equals_loop_gate_every_prefix(self):
        for seed in range(6):
            for vocab in (4, 40):
                t = stream(seed, n=1800, vocab=vocab)
                d = C.LoopDetector()
                for i, x in enumerate(t):
                    got = d.push(x)
                    self.assertEqual(got, LG.flag(t[:i + 1], 800, 20, 3), (seed, vocab, i))
                ref = next((i + 1 for i in range(len(t)) if LG.flag(t[:i + 1], 800, 20, 3)), None)
                self.assertEqual(d.fired_at, ref)
                self.assertEqual(C.first_fire(t), ref)

    def test_window_slides(self):
        pat = list(range(100, 107))
        t = pat * 6 + list(range(200, 1200))                           # a loop that the window later leaves
        d = C.LoopDetector()
        out = [d.push(x) for x in t]
        self.assertTrue(any(out[:42]))
        self.assertEqual(out.index(True) + 1, 2 * 7 + 20)   # fires at length (min_repeats - 1) x period + n
        self.assertFalse(any(out[900:]))
        self.assertEqual(len(d.grams), 800 - 20 + 1)


class HostCost(unittest.TestCase):
    def test_detector_rowstate_flat(self):
        a, bad = 97, 0xE2
        for cls in (C.LoopDetector, C.RowState):
            def new(n, cls=cls):
                g = [a, a, a, bad] + [a + (i % 50) for i in range(n - 4)]        # incomplete lead byte early
                if cls is C.LoopDetector:
                    d = C.LoopDetector()
                    for x in g:
                        d.push(x)
                    return d
                return C.RowState(g)
            step = (lambda r, t: r.push(t))
            r = C.host_cost(new, step, a, sizes=(500, 20000), n_steps=400)
            self.assertTrue(r["flat"], (cls.__name__, r))

    def test_host_cost_catches_quadratic_text(self):
        piece = {97: b"a", 0xE2: b"\xe2"}.get

        class NaiveText:                                    # the pre-rev-6 path: re-decode the whole undecoded tail
            def __init__(self):
                self.buf, self.done, self.text = bytearray(), 0, ""

            def append(self, t):
                self.buf += piece(t)
                tail = bytes(self.buf[self.done:])
                k = len(tail)
                while k > 0:
                    try:
                        s = tail[:k].decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        k -= 1
                else:
                    s = ""
                self.text += s
                self.done += k

        def new(n):
            x = NaiveText()
            for t in [97, 97, 0xE2] + [97] * (n - 3):
                x.append(t)
            return x
        r = C.host_cost(new, lambda x, t: x.append(t), 97, sizes=(200, 1600), n_steps=16)
        self.assertFalse(r["flat"], r)
        self.assertGreater(r["ratio"], 8)

    def test_live_inctext_status(self):
        """INFORMATIONAL: whether the LIVE bc_core.IncText is flat on the stalled-tail pattern (m08_32k rev 6). Printed,
        never asserted here: the gate is gpu_check's host_cost leg on the production engine instance."""
        sys.path.insert(0, os.path.join(_paths.STACK, "scripts", "branch_compare"))
        import bc_core as B
        piece = {97: b"a", 0xE2: b"\xe2"}.get

        def new(n):
            x = B.IncText(piece)
            for t in [97, 97, 0xE2] + [97] * (n - 3):
                x.append(t)
            return x
        t0 = time.time()
        r = C.host_cost(new, lambda x, t: x.append(t), 97, sizes=(200, 1600), n_steps=16)
        print(f"\nLIVE_INCTEXT flat {r['flat']} ratio {r['ratio']} ({time.time() - t0:.1f}s) -- "
              f"{'flat' if r['flat'] else 'quadratic outside m08_32k rev 6 exact_live_text (every loopvec engine run is inside it)'}")


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
