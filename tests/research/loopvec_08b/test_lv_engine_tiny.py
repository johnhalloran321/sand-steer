"""MLX on the CPU (float32), the tiny random mlx_vlm Qwen3.5 of tests/qwen35_gdn/_tiny35.py (no real model), the
production engine family (sm_q35's card engine: presence penalty, memory guard, bounded parks, under the paged35 switch
with the r3 hardening) + lv_mlx.hook_engine:
  1 parity: zero-vector sub == v = 0 projection == never-firing gated sub == the plain row == an UNHOOKED engine's rows
    (same batch), token for token, at the card's sampling (T 0.6, top-p 0.95, top-k 20, presence 1.5)
  2 the vector acts (sub and proj with a random v change rows)
  3 gated continuation from the prefix at the first fire == the uninterrupted gated row (exact in fp32), and the latch
    matters (the same prefix with a never-firing gate differs); with the REAL detector when the greedy tiny model loops
  4 thinking positions only: the steer is on for the forwards fed the last prompt token .. the token before `</think>`
    and off from the forward fed `</think>` on (spy on the per-forward slots)
  5 fit cut: finish loop_cut at fire + cut; unpinned cut rows under a tight budget (parks) == unparked rows
  6 LayerSteer arithmetic == lv_core.steer_np; capture_windows (chunked) == one full forward's outputs
  7 the engine's per-step host cost (synthetic incomplete-UTF-8 row) is flat under m08_32k rev 6's exact_live_text
    (and quadratic without it: the control)"""
import dataclasses
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402

_paths.need_env(None)
import test_ds_paged_q35 as T1  # noqa: E402  (live helpers: MLX on CPU, tiny model, prompts)
import ds_paged_q35_r3 as R3  # noqa: E402
import bc_mlx as M  # noqa: E402
import lv_core as C  # noqa: E402
import lv_mlx as LMX  # noqa: E402

mx = T1.mx
CARD = dict(temp=0.6, top_p=0.95, top_k=20)
NEVER = (10 ** 6,)
L0 = 5
END = -1                                         # no `</think>` in the tiny vocab (test 4 picks a real token)


def rows(n, names, seed=41, cap=40, lens=(12, 30), greedy=False):
    out = []
    for i, p in enumerate(T1.prompts(n, seed, lens)):
        for nm, lv, pinned in names:
            c = dict(CARD, temp=0.0, top_p=1.0) if greedy else CARD
            out.append(M.RowSpec(key=f"q{i}#{nm}", group=f"q{i}#{nm}", branch=0, tokens=p, n_prompt=len(p),
                                 stream="on", cap=cap, thinking=True, push=(0.0, None) if pinned else None,
                                 meta=dict(qid=f"q{i}", cfg=nm, resid=None, lv=lv), **c))
    return out


class Tiny(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ds_speedups as DS
        import sm_q35 as SQ
        R3.install()
        T1.PQ.register()
        cls.DS, cls.SQ = DS, SQ
        cls.b = T1.tiny()
        rng = np.random.default_rng(0)
        v = rng.standard_normal(64).astype(np.float32)
        cls.v = v / np.linalg.norm(v)
        z = np.zeros(64, np.float32)
        cls.cfgs = dict(zsub=dict(layer=L0, op="sub", gated=False, v=z, alpha=1.0),
                        zproj=dict(layer=L0, op="proj", gated=False, v=z, alpha=1.0),
                        gnever=dict(layer=L0, op="sub", gated=True, v=cls.v, alpha=8.0),
                        push=dict(layer=L0, op="sub", gated=False, v=cls.v, alpha=8.0),
                        proj=dict(layer=L0, op="proj", gated=False, v=cls.v, alpha=1.0),
                        gsub=dict(layer=L0, op="sub", gated=True, v=cls.v, alpha=8.0),
                        zact=dict(layer=L0, op="sub", gated=False, v=z, alpha=1.0))

    @classmethod
    def tearDownClass(cls):
        T1.PQ.unregister()
        R3.uninstall()

    def run_rows(self, rs, hook=True, fire_at=None, cut=None, stop=(T1.EOS,), end=END, cfgs=None, spy=None, **kw):
        a = dict(T1.KW, kv_budget=12000, fail_token_rows=24000)
        a.update(kw)
        with self.DS.applied(["paged35"], "qwen3.5", "qwen3.5-0.8b"):
            e = self.SQ.make_engine(self.b, T1.piece, list(stop), 7, T1.rec_fn, presence={"off": 0.0, "on": 1.5},
                                    mem_soft_gib=None, mem_hard_gib=None, **a)
            if hook:
                LMX.hook_engine(e, self.cfgs if cfgs is None else cfgs, end, C.DET, cut=cut, fire_at=fire_at)
                if spy is not None:
                    for L, s in e.pushes.items():
                        orig = s.steer_mlx

                        def rec(h, rows=None, phase=None, answer_mask=None, orig=orig, s=s):
                            spy.append((int(h.shape[1]), None if s.A is None else s.A.copy()))
                            return orig(h, rows, phase, answer_mask)
                        s.steer_mlx = rec
            R = e.run([[r] for r in rs])
        T1.clean(e)
        return e, {r["key"]: r for g in R.values() for r in g}

    def test_1_parity(self):
        names = (("plain", None, False), ("zsub", "zsub", True), ("zproj", "zproj", True), ("gnever", "gnever", True))
        rs = rows(3, names)
        _, H = self.run_rows(rs, fire_at=lambda g: False, stop=NEVER)
        _, U = self.run_rows(rs, hook=False, stop=NEVER)
        for i in range(3):
            ref = H[f"q{i}#plain"]["token_ids"]
            self.assertGreater(len(ref), 5)
            for nm, _, _ in names:
                self.assertEqual(H[f"q{i}#{nm}"]["token_ids"], ref, nm)
                self.assertEqual(U[f"q{i}#{nm}"]["token_ids"], ref, f"unhooked {nm}")

    def test_2_acts(self):
        rs = rows(3, (("plain", None, False), ("push", "push", True), ("proj", "proj", True)))
        _, H = self.run_rows(rs, stop=NEVER)
        for nm in ("push", "proj"):
            self.assertTrue(any(H[f"q{i}#{nm}"]["token_ids"] != H[f"q{i}#plain"]["token_ids"] for i in range(3)), nm)

    def cont(self, r, prefix, cap):
        return dataclasses.replace(r, tokens=list(r.tokens) + list(prefix), cap=cap,
                                   resume=dict(n_dec=len(prefix), push_k=len(prefix), n_forced=0))

    def test_3_gated_continuation_exact(self):
        at, cap = 12, 40
        fa = lambda g: len(g) == at                                        # noqa: E731
        base = rows(4, (("gsub", "gsub", True),), seed=43, cap=cap)
        _, U = self.run_rows(base, fire_at=fa, stop=NEVER)
        V_rows = [self.cont(r, U[r.key]["token_ids"][:at], cap) for r in base]
        _, V = self.run_rows(V_rows, fire_at=fa, stop=NEVER)
        for r in base:
            self.assertEqual(V[r.key]["token_ids"], U[r.key]["token_ids"], r.key)
            self.assertEqual(V[r.key]["lv_fire"], at)
            self.assertEqual((V[r.key]["finish_reason"], V[r.key]["n_gen"]), (U[r.key]["finish_reason"], cap))
        _, W = self.run_rows(V_rows, fire_at=lambda g: False, stop=NEVER)        # control: no latch -> unsteered
        self.assertTrue(any(W[r.key]["token_ids"] != U[r.key]["token_ids"] for r in base))

    def test_3b_real_detector(self):
        base = rows(4, (("gsub", "gsub", True),), seed=47, cap=160, greedy=True)
        _, U = self.run_rows(base, stop=NEVER, end=-1)
        fired = [r for r in base if U[r.key]["lv_fire"] is not None]
        for r in base:
            self.assertEqual(U[r.key]["lv_fire"], C.first_fire(U[r.key]["token_ids"], end=-1))
        if not fired:
            self.skipTest("the greedy tiny model did not loop within 160 tokens (detector consistency checked)")
        V_rows = [self.cont(r, U[r.key]["token_ids"][:U[r.key]["lv_fire"]], 160) for r in fired]
        _, V = self.run_rows(V_rows, stop=NEVER, end=-1)
        for r in fired:
            self.assertEqual(V[r.key]["token_ids"], U[r.key]["token_ids"], r.key)

    def test_4_thinking_only(self):
        rs = rows(1, (("zact", "zact", True),), seed=53, cap=30, greedy=True)
        _, P = self.run_rows(rs, cfgs={"zact": self.cfgs["zact"]}, end=-1, stop=NEVER)
        g = P[rs[0].key]["token_ids"]
        c = next(i for i in range(3, len(g)) if g[i] not in g[:i])           # a token first seen at index c
        spy = []
        _, Q = self.run_rows(rs, cfgs={"zact": self.cfgs["zact"]}, end=g[c], stop=NEVER, spy=spy)
        self.assertEqual(Q[rs[0].key]["token_ids"], g)                     # v = 0: tokens unchanged
        act = [a is not None and bool((a >= 0).any()) for t, a in spy if t == 1]     # final column + decode steps
        self.assertEqual(act[:c + 1], [True] * (c + 1))                    # final column + inputs gen[0..c-1]
        self.assertFalse(any(act[c + 1:]))                                 # from the forward fed `</think>` on

    def test_5_cut_and_parks(self):
        at, cut = 10, 5
        rs = rows(6, (("fit", None, False),), seed=59, cap=48, lens=(20, 40))
        _, A = self.run_rows(rs, fire_at=lambda g: len(g) == at, cut=cut, stop=NEVER)
        for r in rs:
            self.assertEqual((A[r.key]["finish_reason"], A[r.key]["n_gen"], A[r.key]["lv_fire"]), ("loop_cut", 15, at))
        rs2 = rows(6, (("fit", None, False),), seed=61, cap=60, lens=(60, 90))
        fa = lambda g: len(g) == 30                                        # noqa: E731
        _, U = self.run_rows(rs2, fire_at=fa, cut=20, stop=NEVER)
        e, P = self.run_rows(rs2, fire_at=fa, cut=20, stop=NEVER, kv_budget=840, fail_token_rows=1200, max_rows=6,
                             admit_rows=6, admit_margin=0, paged_pool_tokens=None)    # test_ds_paged_q35 test 4's park setup
        self.assertGreater(e.stats["parks"], 0, "the tight budget must park rows")
        for r in rs2:
            self.assertEqual((P[r.key]["token_ids"], P[r.key]["finish_reason"]),
                             (U[r.key]["token_ids"], U[r.key]["finish_reason"]), r.key)

    def test_6_arithmetic_and_capture(self):
        h = mx.array(np.random.default_rng(3).standard_normal((3, 1, 64)).astype(np.float32))
        s = LMX.LayerSteer([("proj", self.v), ("sub", self.v), ("proj", np.zeros(64, np.float32))])
        s.A, s.W = np.array([0, 1, 2]), np.array([1.0, 0.7, 1.0])
        out = np.array(s.steer_mlx(h))
        hn = np.array(h)
        np.testing.assert_allclose(out[0, 0], C.steer_np(hn[0, 0], self.v, "proj", 1), atol=1e-5)
        np.testing.assert_allclose(out[1, 0], C.steer_np(hn[1, 0], self.v, "sub", 0.7), atol=1e-5)
        np.testing.assert_array_equal(out[2, 0], hn[2, 0])
        s.A = np.array([-1, -1, -1])
        np.testing.assert_array_equal(np.array(s.steer_mlx(h)), hn)
        toks = [int(x) for x in np.random.default_rng(5).integers(1, 60, 50)]
        npr = 11
        wins = [(2, 9), (0, 3), (10, 30)]
        got, info = LMX.capture_windows(self.b, toks, npr, wins, [2, L0], chunk=7)
        ref = LMX.full_capture(self.b, toks[:npr + 30], [2, L0])
        for w in wins:
            for L in (2, L0):
                sm, n = got[w][L]
                self.assertEqual(n, w[1] - w[0])
                np.testing.assert_allclose(sm, ref[L][npr + w[0]:npr + w[1]].sum(0), rtol=1e-4, atol=1e-4)
        self.assertEqual(info["n_pos"], 9 + 20)                         # the union of the windows

    def test_7_engine_host_cost(self):
        """The per-step host cost of the production engine path on a synthetic incomplete-UTF-8 row: flat in the row
        length under m08_32k rev 6's exact_live_text (the context every loopvec engine run is in), quadratic without
        it (the pre-rev-6 bc_core.IncText: the negative control that the measurement can see the difference)."""
        if not hasattr(C.C32, "exact_live_text"):
            self.skipTest("REV6_PENDING: m32_core.exact_live_text missing (m08_32k rev 6 not on live)")
        with self.DS.applied(["paged35"], "qwen3.5", "qwen3.5-0.8b"):
            e = self.SQ.make_engine(self.b, T1.piece, [T1.EOS], 7, T1.rec_fn, presence={"off": 0.0, "on": 1.5},
                                    mem_soft_gib=None, mem_hard_gib=None, **dict(T1.KW, kv_budget=12000))
            LMX.hook_engine(e, {}, END, C.DET)
            e.piece = {1: b"a", 2: b"\xe2"}.get
            with C.C32.exact_live_text(e) as fast:
                self.assertTrue(fast)
                r = LMX.engine_host_cost(e, 64, sizes=(200, 3200), n_steps=64)
            r0 = LMX.engine_host_cost(e, 64, sizes=(200, 1600), n_steps=16)
        del e
        print(f"\nENGINE_HOSTCOST rev6 ratio {r['ratio']} flat {r['flat']}; without rev 6 ratio {r0['ratio']} flat {r0['flat']}")
        self.assertTrue(r["flat"], r)
        self.assertFalse(r0["flat"], r0)


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
