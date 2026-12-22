"""The live math500_08b / m08_32k state (CPU: tokenizer + data, no model): settings vs speedups, store keys built FROM
the stored 16k edited-on header (same card / stop ids / seed / overlay by construction), a changed stop set re-keys and
is refused on resume, rows (edited-on == SMM.on_rows_spec at cap 32,768; pinned configs; continuation resume fields;
forced rows == dart_budget's own builders, prefix + `</think>`), stop ids verified from the model's own files, and the
GPU runner reaches a gpu_hold yield before EVERY engine run with work (m08's one-call-remainder bug cannot recur)."""
import argparse
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402

_paths.need_env(None)
_paths.chdir_live()
import loopvec as LV  # noqa: E402
import lv_core as C  # noqa: E402

GENS16 = os.path.join("outputs", "math500_08b", "qwen3.5-0.8b-loopfix", "math500", "gens")   # in the work dir


def args(*extra):
    return LV.parser().parse_args(["--step", "key", *extra])


class Keys(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _paths.need_work(cls)
        cls.a = args()
        cls.S, cls.ma, cls.fr, cls.D, cls.sp = LV.state(cls.a)
        _paths.need_state(cls, cls.S)
        cls.S._lv_var = "paged35"                     # the 16k pass's engine (its header's lf.ds): no 16k store read

    def test_1_splits_and_items(self):
        S = self.S
        self.assertEqual(len(S.ids("fit")), 150)
        self.assertEqual(len(S.ids("val")), 50)
        self.assertEqual(len(S.ids("test")), 213)
        self.assertFalse(set(S.ids("fit")) & set(S.ids("test")))
        self.assertIn(S.ids("fit")[0], S.items)                    # fit / val prompts render in the plan step (CPU,
        self.assertNotIn("level", S.items[S.ids("fit")[0]])        # tokenizer load: > 500 MB, so not in this test)

    def test_2_spec_from_the_stored_16k_header(self):
        S, D, a = self.S, self.D, self.a
        _, s16 = LV.base16(S, D)
        store16 = os.path.join(GENS16, f"test_m08_astra_on_{C.K.chash(s16)}.jsonl")   # the 16k store of THIS code
        _paths.need_work(self, store16)
        with open(store16) as f:
            h16 = json.loads(f.readline())["header"]
        self.assertEqual(json.loads(C.K.canon(s16)), h16)          # the stage's edited-on settings, byte for byte
        ids = S.ids("test")[:3]                    # m08 prompt-table ids (no tokenizer load in this test)
        s = LV.spec_of(S, D, a, "eon", "val", ids)
        for k in ("sampling", "stop", "seed", "model", "suffix"):
            self.assertEqual(s[k], s16[k], k)
        self.assertEqual(s["sampling"]["on"], dict(presence_penalty=1.5, temperature=0.6, top_k=20, top_p=0.95))
        self.assertEqual(s["stop"], [248044, 248046])
        self.assertEqual(s["caps"]["on"], 32768)
        self.assertEqual(s["lv"]["det"], C.DET)
        # a changed stop set is a new key, and a sibling store under the old key refuses it
        s2 = json.loads(json.dumps(s))
        s2["stop"] = [248046]
        self.assertNotEqual(C.K.chash(s2), C.K.chash(s))
        root = tempfile.mkdtemp(prefix="lv_keys_")
        try:
            st, p = LV.open_store(root, "val", "eon", s)
            st.append([dict(id="x", sample=0, recs={})])
            with self.assertRaises(SystemExit):
                LV.open_store(root, "val", "eon", s2)
            LV.open_store(root, "val", "eon", s2, allow_rekey=True)
            # review N1: a NEW grid config whose store name shares a prefix with a stored one is not a re-key
            c1 = LV.spec_of(S, D, a, "cfg", "val", ids, cfg=dict(name="sub|L15|s0.1"))
            c2 = LV.spec_of(S, D, a, "cfg", "val", ids, cfg=dict(name="sub|L15|s0.15"))
            LV.open_store(root, "val", "cfg_sub_L15_s0.1", c1)[0].append([dict(id="x", sample=0, recs={})])
            LV.open_store(root, "val", "cfg_sub_L15_s0.15", c2)
            c1b = json.loads(json.dumps(c1))
            c1b["lv"]["code"] = "other"
            with self.assertRaises(SystemExit):
                LV.open_store(root, "val", "cfg_sub_L15_s0.1", c1b)
            self.assertNotEqual(LV.fit_code(), LV.lv_code())               # review S2: fit keys hash fit code only
            self.assertNotIn(LV.lv_code(), (LV.fit_code(), LV.eon_code()))  # audit N2: unsteered rows keyed narrowly
            e0, f0 = LV.eon_code(), LV.fit_code()                     # rev 3 (audit N7): a vector-fit change re-keys the
            saved = (LV.LC.fit_vectors, LV.LC.capture_plan)              # fit / vector, never the unsteered rows
            try:
                LV.LC.fit_vectors, LV.LC.capture_plan = LV.LC.vec_sha, LV.LC.toks_sha
                self.assertEqual(LV.eon_code(), e0)
                self.assertNotEqual(LV.fit_code(), f0)
            finally:
                LV.LC.fit_vectors, LV.LC.capture_plan = saved
            # audit S1: the fit store is K-free (K 8 reuses streams 0-3: same store, same key)
            for q in S.ids("fit"):
                S._prompts.setdefault((q, True), [1, 2, 3])
            self.assertEqual(LV.fit_spec(S, D, args())[1], LV.fit_spec(S, D, args("--k", "8"))[1])
            self.assertEqual(LV.fit_row(S, S.ids("test")[0], 6, C.CAP).stream, "lv_fit6")
            LV.stop_file(root, [248044, 248046])
            with self.assertRaises(SystemExit):
                LV.stop_file(root, [248046])
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_3_settings_vs_speedups(self):
        a = args()
        base = LV.settings_hash(a)
        self.assertEqual(LV.settings_hash(args("--chunk", "7")), base)                  # SPEEDUP: no key
        for extra in (("--strengths", "0.05,0.1"), ("--grid-layers", "15"), ("--modes", "gproj"), ("--k", "8"),
                      ("--margin", "256"), ("--window", "400"), ("--fit-layers", "15,19"), ("--extra-proj",),
                      ("--k-topup", "0"), ("--topup-below", "30"), ("--no-val-forced",)):
            self.assertNotEqual(LV.settings_hash(args(*extra)), base, extra)
        self.assertEqual(LV.lv_code(), LV.lv_code())
        self.assertEqual(len(LV.check_key(self.S, a)), 12)

    def test_4_rows(self):
        import smm as SMM
        S = self.S
        q = S.ids("test")[0]
        r = LV.eon_row(S, q, C.CAP)
        ref = SMM.on_rows_spec(S, q)[0]
        self.assertEqual(dataclasses.replace(r, cap=ref.cap, meta={k: v for k, v in r.meta.items() if k != "lv"}), ref)
        self.assertEqual((r.cap, r.stream, r.push, r.meta["lv"]), (32768, "on", None, None))
        c = LV.cfg_row(S, q, "gsub|L15|s0.1", C.CAP)
        self.assertEqual((c.push, c.meta["lv"], c.stream, c.tokens), ((0.0, None), "gsub|L15|s0.1", "on", r.tokens))
        pre = list(range(100, 140))
        k = LV.cont_row(S, q, "gsub|L15|s0.1", pre, C.CAP)
        self.assertEqual((k.tokens[k.n_prompt:], k.n_prompt, k.resume), (pre, len(r.tokens),
                                                                        dict(n_dec=40, push_k=40, n_forced=0)))
        f = LV.fit_row(S, q, 2, C.CAP)
        self.assertEqual((f.stream, f.push, f.cap), ("lv_fit2", None, 32768))
        DB = LV.dart()
        trace = list(range(500, 600))
        fr = LV.forced_row(S, q, trace, 37, C.forced_cap(37))
        ref = DB.forced_rows(S, q, DB.prefix_of(S, trace, 37), C.forced_cap(37))
        self.assertEqual(dataclasses.replace(fr, meta=ref.meta), ref)
        self.assertEqual(fr.tokens[fr.n_prompt:], trace[:37] + [C.THINK_END])
        self.assertEqual((fr.cap, fr.stream, fr.push), (37 + 1 + 8192, "dart", None))

    def test_5_stop_ids_from_model_files(self):
        d = LV.verify_stop_ids(self.S)
        self.assertEqual((d["eos_token_id"], d["stop_ids"], d["think_end"]), ([248044], [248044, 248046], 248069))
        m = self.S.m
        old = list(m["extra_stop_ids"])
        try:
            m["extra_stop_ids"] = [248046]
            with self.assertRaises(SystemExit):
                LV.verify_stop_ids(self.S)
        finally:
            m["extra_stop_ids"] = old

    def test_6_runner_yields_before_every_engine_run(self):
        calls, runs = [], []

        class FakeEngine:
            stats = dict(wall=0.0, decode_tokens=0, peak_rows=1, parks=0)

            def run(self, groups, on_group_done=None):
                runs.append(len(groups))
                for g in groups:
                    r = g[0]
                    on_group_done(r.group, [dict(n_gen=1, finish_reason="stop", token_ids=[1])], [])
                return {}

        class Store:
            def __init__(self):
                self.records, self.spec = {}, {}

            def append(self, lines):
                for o in lines:
                    self.records[(o["id"], o["sample"])] = o
        st = Store()
        a = argparse.Namespace(chunk=3)
        items = [("s", f"q{i}", 0, LV._row(self.S, self.S.ids("test")[i], "on", "on", 8)) for i in range(7)]
        import contextlib
        orig = (LV.LF.maybe_yield, LV.make_engine, LV.host_gate, LV.M32.check_overlay, LV.say_plan, LV.LP.layer_eval,
                LV.live_text)
        try:
            LV.live_text = lambda e: contextlib.nullcontext()                 # (a fake engine has no row text)
            LV.LP.layer_eval = lambda on=True: contextlib.nullcontext()       # (MLX-only; memory)
            LV.LF.maybe_yield = lambda where: calls.append(where)
            LV.make_engine = lambda *x, **k: FakeEngine()
            LV.host_gate = lambda S, e: {}
            LV.M32.check_overlay = lambda *x: None
            LV.say_plan = lambda *x: None
            LV.run_rows(self.S, a, "t", items, {"s": (st, "p")}, {}, {}, lambda sk, q, s, rec: dict(id=q, sample=s))
            self.assertEqual((len(calls), runs), (3, [3, 3, 1]))          # a yield check before each of the 3 runs
            calls.clear()
            LV.run_rows(self.S, a, "t", items, {"s": (st, "p")}, {}, {}, lambda sk, q, s, rec: dict(id=q, sample=s))
            self.assertEqual(calls, [])                                   # nothing to decode: no run, no yield
        finally:
            (LV.LF.maybe_yield, LV.make_engine, LV.host_gate, LV.M32.check_overlay, LV.say_plan, LV.LP.layer_eval,
             LV.live_text) = orig

    def test_7_requires_rev6(self):
        saved = LV.C32.exact_live_text
        try:
            del LV.C32.exact_live_text
            with self.assertRaises(SystemExit) as cm:
                LV.require_rev6()
            self.assertIn("m08_32k rev 6", str(cm.exception))
        finally:
            LV.C32.exact_live_text = saved
        LV.require_rev6()


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
