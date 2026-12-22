"""CPU DRY RUN of the GPU steps' plumbing at smoke sizes (no model, no MLX decode): the live math500_08b / m08_32k state
and stores (read only), a FAKE engine that 'decodes' every RowSpec deterministically (planted loops, closes, caps;
records built like make_rec + the hook's lv_fire), fake captures. Runs fit_sample -> fit_vec -> val_grid -> test ->
report on a TEMP out-root and checks: every store is written under its content key and read back; LOOP / CLOSE / DROP
labels and the hard set; the vector file (never overwritten on a rerun); gated / forced rows = edited-on rows where the
edited-on trace never fires, continuations (prefix kept, forced prefix + `</think>`) where it fires; the strict val
selection; the report (rows, SAND per fallback, CIs) with no answer text; a rerun decodes nothing."""
import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402

_paths.need_env(None)
_paths.chdir_live()
import loopvec as LV  # noqa: E402
import lv_core as C  # noqa: E402

E = C.THINK_END
STOP = 248046
LOOPERS: set = set()
FIT_KINDS: dict = {}                                                # rev 4: forced fit-trace kinds (the r3 smoke failure)


def rng_of(*k):
    return np.random.default_rng(int(hashlib.sha1("|".join(map(str, k)).encode()).hexdigest()[:8], 16))


def fake_gen(spec, end_cut=None):
    """A deterministic continuation of spec (prefix kept): a thinking trace that loops, closes or runs on."""
    gen = list(spec.tokens[spec.n_prompt:])
    q, st, cfg = spec.meta["qid"], spec.stream, spec.meta.get("cfg")
    r = rng_of(q, st, cfg, len(gen))
    if gen and gen[-1] == E:                                        # forced close: a short answer, then stop
        return gen + [int(x) for x in r.integers(1000, 2000, 5)], "stop"
    kind = ["loop", "close", "close", "cap", "loop"][int(r.integers(0, 5))]
    if spec.meta.get("lv"):
        kind = "close" if r.random() < 0.6 else kind
    if spec.meta.get("cfg") == "on" and q in LOOPERS:              # make val edited-on traces fire (phase 2 runs)
        kind = "loop"
    if str(spec.meta.get("cfg", "")).startswith("fit") and FIT_KINDS:
        kind = FIT_KINDS[(q, spec.stream)]
    st_ = C.RowState(gen)
    while len(gen) < spec.cap:
        if st_.closed:
            gen += [int(x) for x in r.integers(1000, 2000, 3)]
            return gen[:spec.cap], "stop" if len(gen) <= spec.cap else "length"
        if kind == "close" and len(gen) > 300 + int(r.integers(0, 200)):
            t = E
        elif kind == "loop" and len(gen) > 150:
            t = 3000 + (len(gen) % 9)
        else:
            t = int(r.integers(5000, 9000))
        gen.append(t)
        st_.push(t)
        if end_cut is not None and st_.fire is not None and len(gen) >= st_.fire + end_cut:
            return gen, "loop_cut"
    return gen, "length"


class FakeEngine:
    def __init__(self, cfgs, cut):
        self.cfgs, self.cut = cfgs, cut
        self.stats = dict(wall=1.0, decode_tokens=0, peak_rows=1, parks=0, restarts=0)
        self._m32_prefill = dict(s=0.0, tok=0)

    def run(self, groups, on_group_done=None):
        for g in groups:
            s = g[0]
            if s.meta.get("lv") is not None and s.push is None:
                raise AssertionError("steered row not pinned")
            gen, fin = fake_gen(s, self.cut)
            st = C.RowState(gen)
            c = C.think_close(gen)
            r = rng_of(s.meta["qid"], s.stream, s.meta.get("cfg"), "ans")
            rec = dict(id=s.meta["qid"], cfg=s.meta["cfg"], stream=s.stream, token_ids=gen, n_gen=len(gen),
                       finish_reason=fin, answer_text="(fake)", pred=str(int(r.integers(0, 3))) if c is not None else None,
                       correct=bool(r.random() < 0.5), cap_hit=fin == "length", think_closed=c is not None,
                       n_think=(c + 1) if c is not None else len(gen), loop=False, n_dec=len(gen),
                       lv_fire=st.fire, lv_closed=st.closed, lv_cfg=s.meta.get("lv"))
            self.stats["decode_tokens"] += len(gen)
            on_group_done(s.group, [rec], [])
        return {}


def fake_capture(b, tokens, n_prompt, windows, layers, chunk=512):
    out = {}
    for w in windows:
        out[tuple(w)] = {}
        for L in layers:
            rr = rng_of(tuple(tokens[n_prompt + w[0]:n_prompt + w[0] + 3]), w, L)
            out[tuple(w)][L] = (rr.standard_normal(8) * (w[1] - w[0]), w[1] - w[0])
    return out, dict(norm_sum={L: 10.0 * sum(w[1] - w[0] for w in windows) for L in layers},
                     n_pos=sum(w[1] - w[0] for w in windows))


class DryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _paths.need_work(cls)
        cls.root = tempfile.mkdtemp(prefix="lv_dry_")
        a = LV.parser().parse_args(["--step", "smoke", "--out-root", os.path.join(cls.root, "main"),
                                    "--smoke-out-root", os.path.join(cls.root, "smoke"), "--n-boot", "200"])
        cls.a = a
        cls.S, cls.ma, cls.fr, cls.D, cls.sp = LV.state(a)
        _paths.need_state(cls, cls.S, cls.D)
        S = cls.S
        for q in S.ids("fit") + S.ids("val"):                       # fake prompt ids (no tokenizer load in a test)
            S._prompts[(q, True)] = [151, 152, 153, int(hashlib.sha1(q.encode()).hexdigest()[:4], 16)]
        S._lv_var = "paged35"
        LOOPERS.add(S.ids("val")[0])
        a.smoke, a._main_root, a.allow_rekey = True, a.out_root, True
        cls.decoded = []
        cls.orig = (LV.make_engine, LV.host_gate, LV.M32.gpu_ctx, LV.M32.check_overlay, LV.LF.maybe_yield,
                    LV.say_plan, LV.lv_mlx().capture_windows, LV.LP.layer_eval, LV.live_text, LV.plan_pinned,
                    LV.plan_unpinned)
        LV.live_text = lambda e: contextlib.nullcontext()                    # (a fake engine has no row text)

        def make_engine(S_, p, label, cfgs, cut=None, fire_at=None):
            e = FakeEngine(cfgs, cut)
            orig_run = e.run

            def run(groups, on_group_done=None):
                cls.decoded.extend(g[0].key for g in groups)
                return orig_run(groups, on_group_done)
            e.run = run
            return e

        @contextlib.contextmanager
        def gpu_ctx(S_, D_, ma_, pm):
            S_.b = argparse.Namespace(stop_tokens={248044, STOP})
            S_.load = lambda: S_.b
            yield "paged35"
        LV.make_engine, LV.host_gate = make_engine, (lambda S_, e: {})
        LV.M32.gpu_ctx, LV.M32.check_overlay = gpu_ctx, (lambda *x: None)
        LV.LF.maybe_yield, LV.say_plan = (lambda w: None), (lambda *x: None)
        LV.lv_mlx().capture_windows = fake_capture
        LV.LP.layer_eval = lambda on=True: contextlib.nullcontext()
        LV.plan_pinned = lambda S_, ga, P, cap: dict(problems=[], max_rows=10, proof=dict(L=P + cap))
        LV.plan_unpinned = lambda S_, ga, P, cap: dict(problems=[], max_rows=32, proof=dict(L=P + cap))

    @classmethod
    def tearDownClass(cls):
        (LV.make_engine, LV.host_gate, LV.M32.gpu_ctx, LV.M32.check_overlay, LV.LF.maybe_yield, LV.say_plan,
         LV.lv_mlx().capture_windows, LV.LP.layer_eval, LV.live_text, LV.plan_pinned, LV.plan_unpinned) = cls.orig
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_pipeline(self):
        S, a, ma, fr, D = self.S, self.a, self.ma, self.fr, self.D
        root = a.smoke_out_root
        LV.step_fit_sample(S, a, ma, fr, D, root)
        lines, spec = LV.fit_lines(S, D, a, root)
        self.assertEqual(len(lines), C.SMOKE["n_fit"] * C.SMOKE["k"])
        for (q, k), o in lines.items():
            self.assertEqual(o["lv"]["label"], C.fit_meta(o["recs"]["fit"]["token_ids"], o["recs"]["fit"]["finish_reason"])["label"])
            if o["recs"]["fit"]["finish_reason"] == "loop_cut":
                self.assertEqual(o["recs"]["fit"]["n_gen"], o["lv"]["fire"] + C.SMOKE["margin"])
        LV.step_fit_vec(S, a, ma, fr, D, root)
        V = LV.load_vectors(S, D, a, root)
        self.assertEqual(sorted(V["v"]), ["15"])
        vp, _ = LV.vec_paths(root, V["key"])
        t0 = os.path.getmtime(vp)
        LV.step_fit_vec(S, a, ma, fr, D, root)                     # exists: never overwritten
        self.assertEqual(os.path.getmtime(vp), t0)
        LV.step_val_grid(S, a, ma, fr, D, root)
        val = LV.load_val(S, D, a, root)
        self.assertEqual(sorted(val["rows"]), sorted(["edited_on", "forced", "gproj|L15", "sub|L15|s0.1"]))
        self.assertIn(val["pick"]["pick"], ("edited_on", "gproj|L15", "sub|L15|s0.1"))
        if val["pick"]["pick"] != "edited_on":
            self.assertGreater(val["rows"][val["pick"]["pick"]]["acc"], val["rows"]["edited_on"]["acc"])
        # gated / forced = edited-on where the trace never fires, continuations where it fires
        ids = LV.ids_for(S, a, "val")
        stores, _ = LV.val_stores(S, D, a, root, V, LV.grid_of(a), ids)
        on = {q: stores["eon"][0].records[(q, 0)]["recs"]["on"] for q in ids}
        self.assertIsNotNone(C.first_fire(on[ids[0]]["token_ids"]))
        for q in ids:
            f = C.first_fire(on[q]["token_ids"])
            for k in ("gproj|L15", "forced"):
                o = stores[k][0].records[(q, 0)]
                if f is None:
                    self.assertEqual((o["lv"]["src"], o["recs"]["on"]["token_ids"]), ("reuse_on", on[q]["token_ids"]))
                else:
                    self.assertEqual(o["lv"]["src"], "cont")
                    self.assertEqual(o["recs"]["on"]["token_ids"][:f], on[q]["token_ids"][:f])
                    if k == "forced":
                        self.assertEqual(o["recs"]["on"]["token_ids"][f], E)
        LV.step_test(S, a, ma, fr, D, root)
        LV.step_report(S, a, ma, fr, D, root)
        d = LV.out_dir(root)
        with open(os.path.join(d, "report_smoke_loopvec.json")) as f:
            rep = json.load(f)
        self.assertEqual(sorted(rep["singles"]), ["edited_on", "forced", "vec"])
        self.assertEqual(sorted(rep["sand"]), ["edited_on", "forced", "vec"])
        with open(os.path.join(d, "report_smoke_loopvec.md")) as f:
            md = f.read()
        self.assertNotIn("(fake)", md)
        self.assertNotIn("(fake)", json.dumps(rep))
        n0 = len(self.decoded)
        LV.step_fit_sample(S, a, ma, fr, D, root)
        LV.step_val_grid(S, a, ma, fr, D, root)
        LV.step_test(S, a, ma, fr, D, root)
        self.assertEqual(len(self.decoded), n0)                    # everything stored: a rerun decodes nothing


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
