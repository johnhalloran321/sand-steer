"""lv_core (CPU, numpy; no MLX, no model): splits pinned and disjoint, labels / hard set / matched windows, the vector
math on synthetic data, the application arithmetic, the strict selection rule, derived rows (gated / forced shortcut),
paired CIs, SAND per fallback (== lf_nudge on the same rows), the report renders without text, GPU-h flagged."""
import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402

_paths.chdir_live()
import lv_core as C  # noqa: E402

E = C.THINK_END


def rec(correct=True, cap=False, closed=True, n=100, loop=False, pred="1", tokens=None):
    return dict(correct=correct, cap_hit=cap, think_closed=closed, n_gen=n, loop=loop, pred=pred,
                token_ids=tokens if tokens is not None else list(range(n)))


class Splits(unittest.TestCase):
    def test_shipped_splits_rederive_and_are_disjoint(self):
        import tasks as T
        K = C.K
        _paths.need_work(self, K.MATHTR_REL, K.MATH500_REL)
        sp = json.load(open(os.path.join(_paths.TREE, C.SPLITS_REL)))
        self.assertEqual(sp["data_sha1"], dict(K.DATA_SHA1))
        tr = T.load_items(K.TASK, K.MATHTR_REL, "fitval")
        lev = {}
        for i, line in enumerate(x for x in open(K.MATHTR_REL) if x.strip()):
            s = str(json.loads(line).get("level", "")).replace("Level", "").strip()
            lev[f"fitval:{i}"] = int(s) if s.isdigit() else None
        te = T.load_items(K.TASK, K.MATH500_REL, "test")
        probe = json.load(open(_paths.ids_file()))["probe50"]
        re_ = C.make_splits(tr, lev, [it["id"] for it in te] + list(probe), [it["question"] for it in te])
        self.assertEqual((re_["fit"], re_["val"]), (sp["fit"], sp["val"]))
        C.check_splits(sp, [it["id"] for it in te], probe)
        self.assertEqual((len(sp["fit"]), len(sp["val"])), (150, 50))
        self.assertEqual(sp["fit_per_level"], {"1": 16, "2": 40, "3": 45, "4": 49})
        self.assertTrue(all(lev[q] in (1, 2, 3, 4) for q in sp["fit"] + sp["val"]))
        bad = dict(sp, val=sp["val"][:-1] + [sp["fit"][0]])
        bad["val_sha1"] = C.K.ids_sha1(bad["val"])
        with self.assertRaises(SystemExit):
            C.check_splits(bad, [], [])


class Labels(unittest.TestCase):
    def loop_ids(self, pre=30, period=7, reps=6):
        pat = list(range(1000, 1000 + period))
        return list(range(2000, 2000 + pre)) + pat * reps

    def test_first_fire_and_labels(self):
        g = self.loop_ids()
        f = C.first_fire(g)
        self.assertIsNotNone(f)
        import loop_gate as LG
        self.assertTrue(LG.flag(g[:f], 800, 20, 3))
        self.assertFalse(LG.flag(g[:f - 1], 800, 20, 3))
        self.assertEqual(C.fit_meta(g + [E, 5], "loop_cut")["label"], C.LOOP)
        self.assertEqual(C.fit_meta([1, 2, 3, E, 4], "stop")["label"], C.CLOSE)
        self.assertEqual(C.fit_meta([1, 2, 3], "length")["label"], C.DROP)
        self.assertEqual(C.fit_meta([1, 2, 3], "stop")["label"], C.DROP)            # EOS inside thinking
        # a loop AFTER </think> is not a thinking fire
        self.assertIsNone(C.first_fire([1, 2, E] + self.loop_ids()))

    def test_rowstate_thinking_only_and_latched(self):
        g = self.loop_ids()
        st = C.RowState([])
        acts = []
        for t in g + [E] + g:
            acts.append(st.active(True))
            st.push(t)
        f = C.first_fire(g)
        self.assertEqual(st.fire, f)
        self.assertFalse(any(acts[:f]))
        self.assertTrue(all(acts[f:len(g) + 1]))       # latched from the fire through the column fed `</think>`'s input
        self.assertFalse(any(acts[len(g) + 1:]))       # after `</think>`: never
        u = C.RowState([])
        self.assertTrue(u.active(False))
        u.push(E)
        self.assertFalse(u.active(False))
        self.assertEqual(C.RowState(g[:f]).fire, f)    # rebuilt from a prefix: the gate is open at the continuation

    def test_hard_set_windows_and_plan(self):
        L = {("q1", 0): dict(lv=dict(label=C.LOOP, fire=900, close=None)),
             ("q1", 1): dict(lv=dict(label=C.CLOSE, fire=None, close=2000)),
             ("q1", 2): dict(lv=dict(label=C.CLOSE, fire=None, close=500)),
             ("q1", 3): dict(lv=dict(label=C.DROP, fire=None, close=None)),
             ("q2", 0): dict(lv=dict(label=C.LOOP, fire=50, close=None)),
             ("q2", 1): dict(lv=dict(label=C.LOOP, fire=60, close=None))}
        hs = C.hard_set(L)
        self.assertTrue(hs["q1"]["hard"])
        self.assertEqual(hs["q1"]["n_matched"], 1)                # close 2000 >= fire 900; close 500 < 900 is not
        self.assertFalse(hs["q2"]["hard"])
        self.assertEqual(C.loop_window(900, 800), (100, 900))
        self.assertEqual(C.loop_window(50, 800), (0, 50))
        self.assertEqual(C.close_window(900, 2000, 800), ((100, 900), False))
        self.assertEqual(C.close_window(900, 500, 800), ((0, 500), True))
        p = C.capture_plan(L, hs, 800)
        self.assertEqual(sorted(p["traces"]), [("q1", 0), ("q1", 1), ("q1", 2)])   # the diagnostic still captures all
        self.assertEqual(p["pairs"]["q1"]["close"], [(("q1", 0), ("q1", 1), (100, 900), False)])   # M1: matched only
        self.assertEqual(len(p["pairs_nearest"]["q1"]["close"]), 2)
        self.assertEqual(len(p["short"]), 1)
        self.assertNotIn("q2", p["pairs"])
        # a question whose only CLOSE is shorter than the fire leaves the strict hard set (still in the diagnostic)
        L2 = {("q3", 0): dict(lv=dict(label=C.LOOP, fire=900, close=None)),
              ("q3", 1): dict(lv=dict(label=C.CLOSE, fire=None, close=500))}
        h2 = C.hard_set(L2)
        self.assertEqual((h2["q3"]["hard"], h2["q3"]["hard_any"]), (False, True))
        p2 = C.capture_plan(L2, h2, 800)
        self.assertEqual((p2["pairs"], sorted(p2["pairs_nearest"])), ({}, ["q3"]))

    def test_k_extension_and_topup_rule(self):
        self.assertEqual([C.fit_stream(k) for k in range(8)][:4], list(C.FIT_STREAMS))
        L = {}
        for i in range(50):                                        # 30 matched-hard questions at K 4, 5 more at K 8
            q = f"q{i}"
            for k in range(8):
                hard = (i < 30 and k in (0, 1)) or (30 <= i < 35 and k in (5, 6))
                lab = (C.LOOP if k % 2 == 0 else C.CLOSE) if hard else C.LOOP
                L[(q, k)] = dict(lv=dict(label=lab, fire=100 if lab == C.LOOP else None,
                                         close=500 if lab == C.CLOSE else None))
        self.assertEqual(C.n_hard(L, 4), 30)
        self.assertEqual(C.effective_k(L, 4, 8, 40), (8, 30))     # 30 < 40: top up
        self.assertEqual(C.effective_k(L, 4, 8, 25), (4, 30))
        self.assertEqual(C.effective_k(L, 4, 0, 40), (4, 30))     # top-up off
        self.assertEqual(C.n_hard(L), 35)

    def test_recover(self):
        ids = ["a", "b", "c", "d"]
        R = {"a": rec(correct=True), "b": rec(correct=False), "c": rec(closed=False), "d": rec()}
        r = C.recover(R, ids, {"a": 5, "b": 9, "c": 4, "d": None}, ["a", "b"])
        self.assertEqual((r["n_fired"], r["n_recover"], r["recover_acc"], r["n_ref"], r["acc_on_ref_recoverers"]),
                         (3, 2, 0.5, 2, 0.5))


class Vector(unittest.TestCase):
    def test_fit_vectors_recovers_offset(self):
        rng = np.random.default_rng(0)
        H, true = 16, np.zeros(16)
        true[3] = 2.0
        L = {}
        sums = {}
        for qi in range(6):
            q = f"q{qi}"
            base = rng.standard_normal(H) * 5                     # question content: cancels in the contrast
            L[(q, 0)] = dict(lv=dict(label=C.LOOP, fire=400, close=None))
            L[(q, 1)] = dict(lv=dict(label=C.CLOSE, fire=None, close=900))
            for k, off in ((0, true), (1, 0.0)):
                w = (0, 400)
                x = base + off + 0.01 * rng.standard_normal(H)
                sums[(q, k)] = {w: {15: (x * 400, 400)}}
        plan = C.capture_plan(L, C.hard_set(L), 800)
        r = C.fit_vectors(sums, plan, [15])
        np.testing.assert_allclose(r["v"][15], true, atol=0.05)
        self.assertEqual(r["n_q"], 6)
        self.assertGreater(r["diag"]["15"]["mean_cos_dq_v"], 0.99)
        self.assertEqual(r["diag"]["15"]["loqo_auc"], 1.0)

    def test_pair_weighting_uneven_counts(self):
        """rev 3 (audit S5): residuals carry a DEPTH term (window start x g) and a loop offset. LOOP A (fire 900) matches
        CLOSE C1 and C2; LOOP B (fire 2,000) matches only C1 (C2 is shorter). Pairs (A, C1), (A, C2), (B, C1): the
        pair-mean d_q is exactly the loop offset; rev 2's weighting (LOOP side per trace, CLOSE side per pair) is not."""
        H = 6
        g = np.arange(1, H + 1, dtype=float) * 0.01
        off = np.zeros(H)
        off[0] = 1.0
        L = {("q", 0): dict(lv=dict(label=C.LOOP, fire=900, close=None)),
             ("q", 1): dict(lv=dict(label=C.LOOP, fire=2000, close=None)),
             ("q", 2): dict(lv=dict(label=C.CLOSE, fire=None, close=3000)),
             ("q", 3): dict(lv=dict(label=C.CLOSE, fire=None, close=1000))}
        hs = C.hard_set(L)
        p = C.capture_plan(L, hs, 800)
        self.assertEqual(len(p["pairs"]["q"]["close"]), 3)
        sums = {}
        for t, wins in p["traces"].items():
            sums[t] = {}
            for w in wins:
                x = g * w[0] + (off if L[t]["lv"]["label"] == C.LOOP else 0.0)
                sums[t][w] = {15: (x * (w[1] - w[0]), w[1] - w[0])}
        v = C.fit_vectors(sums, p, [15])["v"][15]
        np.testing.assert_allclose(v, off, atol=1e-5)
        lm = np.mean([g * 100 + off, g * 1200 + off], axis=0)                     # rev 2's formula: biased
        cm = np.mean([g * 100, g * 100, g * 1200], axis=0)
        self.assertGreater(np.abs((lm - cm) - off).max(), 1.0)

    def test_smoke_pseudo_plan(self):
        """rev 4: the smoke's pseudo pair is deterministic for the r3 smoke's labels (LOOP 4 / CLOSE 0 / DROP 2), with
        no LOOP trace at all, and with a single short trace; fit_vectors accepts it."""
        def ln(lab, fire=None, close=None, n=2048):
            return dict(lv=dict(label=lab, fire=fire, close=close, n_gen=n))
        L = {("a", 0): ln(C.LOOP, 300, None, 428), ("a", 1): ln(C.DROP), ("b", 0): ln(C.LOOP, 200, None, 328),
             ("b", 1): ln(C.LOOP, 500, None, 628), ("c", 0): ln(C.LOOP, 250, None, 378), ("c", 1): ln(C.DROP)}
        self.assertEqual(C.capture_plan(L, C.hard_set(L), 64)["pairs"], {})          # r3 failed here
        p, info = C.smoke_pseudo_plan(L, 64)
        self.assertEqual((info["base"], info["fire"], info["loop_window"], info["pseudo_close"]),
                         (["a", 0], 300, [236, 300], ["a", 1]))
        self.assertEqual(p, C.smoke_pseudo_plan(L, 64)[0])
        sums = {t: {w: {15: (np.ones(4) * (w[1] - w[0]), w[1] - w[0])} for w in ws} for t, ws in p["traces"].items()}
        self.assertEqual(C.fit_vectors(sums, p, [15])["n_q"], 1)
        p2, i2 = C.smoke_pseudo_plan({("a", 0): ln(C.DROP, n=1000), ("a", 1): ln(C.CLOSE, None, 400, 410)}, 64)
        self.assertEqual((i2["base"], i2["fire"], i2["pseudo_close"]), (["a", 0], 500, ["a", 0]))
        self.assertEqual(p2["traces"][("a", 0)], [(436, 500), (0, 64)])

    def test_alpha_and_arithmetic(self):
        import sm_core as SMC
        c = C.grid_cfgs([15], ["sub"], ["0.1"])[0]
        self.assertAlmostEqual(C.alpha_of(c, 2.0, 30.0), SMC.resid_alpha("0.1", 2.0, 30.0))
        self.assertEqual(C.alpha_of(C.grid_cfgs([15], ["sub"], ["raw"])[0], 2.0, 30.0), 1.0)
        h = np.random.default_rng(1).standard_normal((3, 8))
        v = np.random.default_rng(2).standard_normal(8)
        p = C.steer_np(h, v, "proj", 1.0)
        np.testing.assert_allclose(p @ (v / np.linalg.norm(v)), 0, atol=1e-12)
        np.testing.assert_array_equal(C.steer_np(h, np.zeros(8), "proj", 1.0), h)
        np.testing.assert_allclose(C.steer_np(h, v, "sub", 0.5), h - 0.5 * v)
        np.testing.assert_allclose(np.linalg.norm(C.alpha_of(c, np.linalg.norm(v), 30.0) * v), 3.0)

    def test_grid(self):
        self.assertEqual([x["name"] for x in C.grid_cfgs(C.GRID["layers"], C.GRID["modes"], C.GRID["strengths"])],
                         ["gproj|L15", "gsub|L15|s0.1", "gproj|L19", "gsub|L19|s0.1"])     # rev 2 default (audit)
        g = C.grid_cfgs((15, 19), C.MODES, ("0.1",))
        self.assertEqual([x["name"] for x in g], ["proj|L15", "sub|L15|s0.1", "gproj|L15", "gsub|L15|s0.1", "proj|L19",
                                                 "sub|L19|s0.1", "gproj|L19", "gsub|L19|s0.1"])
        self.assertEqual(sum(x["gated"] for x in g), 4)
        with self.assertRaises(SystemExit):
            C.grid_cfgs((15,), ("bogus",), ("0.1",))


class Selection(unittest.TestCase):
    def test_strict_rule(self):
        base = dict(acc=0.5, tokens=100, cap=0.2)
        self.assertEqual(C.select(base, {"a": dict(acc=0.5, tokens=10, cap=0.0)})["pick"], "edited_on")
        s = C.select(base, {"a": dict(acc=0.52, tokens=90, cap=0.1), "b": dict(acc=0.52, tokens=80, cap=0.3),
                            "c": dict(acc=0.48, tokens=1, cap=0.0)})
        self.assertEqual((s["pick"], s["best"]), ("b", "b"))
        self.assertEqual(C.select(base, {})["pick"], "edited_on")


class Derived(unittest.TestCase):
    def test_gated_rows_shortcut(self):
        on = {"a": rec(n=10), "b": rec(n=20, correct=False)}
        cont = {"b": rec(n=25)}
        R = C.gated_rows(on, cont, ["a", "b"], {"a": None, "b": 12})
        self.assertEqual(R["a"]["lv_src"], "reuse_on")
        self.assertEqual(R["a"]["n_gen"], 10)
        self.assertEqual((R["b"]["lv_src"], R["b"]["n_gen"]), ("cont", 25))
        with self.assertRaises(SystemExit):
            C.gated_rows(on, {}, ["a", "b"], {"a": None, "b": 12})

    def test_check_cont_and_forced(self):
        t = list(range(40))
        good = dict(token_ids=t[:12] + [E] + [7, 8], n_gen=15, think_closed=True, n_think=13)
        self.assertEqual(C.check_cont(good, C.toks_sha(t[:12]), 12, 100, forced=True), [])
        self.assertTrue(C.check_cont(dict(good, token_ids=[9] + good["token_ids"][1:]), C.toks_sha(t[:12]), 12, 100))
        self.assertTrue(C.check_cont(dict(good, n_think=12), C.toks_sha(t[:12]), 12, 100, forced=True))
        self.assertEqual(C.forced_cap(1000), 1000 + 1 + 8192)
        self.assertEqual(C.forced_cap(30000), 32768)

    def test_rates_paired_sand(self):
        import lf_nudge as LN
        ids = [f"q{i}" for i in range(20)]
        rng = np.random.default_rng(0)
        A = {q: rec(correct=bool(rng.random() < .5), pred=str(rng.integers(3)), closed=None) for q in ids}
        Bd = {q: rec(correct=bool(rng.random() < .5), pred=str(rng.integers(3)), closed=None) for q in ids}
        on = {q: rec(correct=bool(rng.random() < .6), cap=bool(rng.random() < .3)) for q in ids}
        F = {q: rec(correct=bool(rng.random() < .6)) for q in ids}
        r = C.rates(on, ids, {q: (5 if i % 2 else None) for i, q in enumerate(ids)})
        self.assertAlmostEqual(r["fire"], 0.5)
        d = C.paired(F, on, ids, 200)
        self.assertAlmostEqual(d["acc"]["diff"], np.mean([F[q]["correct"] for q in ids]) - np.mean([on[q]["correct"] for q in ids]))
        self.assertIn("cap", d)
        blk = C.sand_block(ids, A, {"B": Bd}, {"edited_on": on, "forced": F}, "edited_on", 200)
        ref = LN.sand3_summary(ids, A, {"B": Bd}, F, 200)
        self.assertEqual(blk["forced"]["sand"]["variants"]["B"]["acc"], ref["variants"]["B"]["acc"])
        self.assertEqual(blk["edited_on"]["vs_base_fallback"]["B"]["diff"], 0.0)


class Report(unittest.TestCase):
    def test_report_md_and_gpu_h(self):
        ids = [f"q{i}" for i in range(6)]
        on = {q: rec() for q in ids}
        A = {q: rec(closed=None) for q in ids}
        sand = C.sand_block(ids, A, {"B": A}, {"edited_on": on, "forced": on, "vec": on}, "edited_on", 50)
        r = C.rates(on, ids, {q: None for q in ids})
        singles = {k: dict(r, label=k, vs_edited_on=None if k == "edited_on" else C.paired(on, on, ids, 50))
                   for k in ("edited_on", "forced", "vec")}
        rv = {k: C.recover(on, ids, {q: None for q in ids}, []) for k in ("edited_on", "forced", "vec")}
        o = dict(recover=rv, ids_name="headline213", n=6, grader="g", cap=32768, card={}, vector=dict(key="k", n_q=3, window=800),
                 pick=dict(pick="edited_on", rule="r"), detector="d", protocol_note="p", singles=singles, sand=sand,
                 val=dict(rows={"edited_on": r}))
        md = C.report_md(o)
        self.assertIn("| row | acc |", md)
        self.assertNotIn("answer_text", md)
        g = C.gpu_h()
        self.assertGreater(g["total"]["hi"], 15.0)            # rev 2 (audit S2): flagged above the 10-15 h figure
        self.assertGreater(g["test"]["lo"], 4.0)              # a pick is likely: test lo decodes it
        self.assertTrue(all("basis" in v for v in g.values()))


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
