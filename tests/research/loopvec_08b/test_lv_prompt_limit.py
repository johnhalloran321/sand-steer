"""rev 5: every pass's FRESH prompts fit ds_paged_q35_r3's prompt limit (rule 3) under the main and the smoke plan.
The r4 smoke crashed in val/phase2 (DS_PAGED_FAIL: a fresh prompt of 1,121 > the limit 1,120 at budget 375,000 /
10 rows / admit 2): the forced-close row (prompt + trace[:f] + `</think>`) was a FRESH prompt. Here the phase-2 / test
continuation rows are built with the stage's own cont_items for fires deep enough that prompt + prefix > the limit; every
row must be a re-admission (resume set) or fit. FAILS on r4 (the forced row is fresh), passes on r5."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402

_paths.need_env(None)
_paths.chdir_live()
import loopvec as LV  # noqa: E402
import lv_core as C  # noqa: E402

PLAN = dict(kv_budget=375000, max_rows=10, admit_rows=2)   # plan_pinned (main AND smoke): --step plan / gpu_check memfit


class Store:
    def __init__(self):
        self.records, self.spec = {}, {}

    def append(self, lines):
        for o in lines:
            self.records[(o["id"], o["sample"])] = o


class PromptLimit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _paths.need_work(cls)
        cls.a = LV.parser().parse_args(["--step", "key"])
        cls.S, cls.ma, cls.fr, cls.D, cls.sp = LV.state(cls.a)
        _paths.need_state(cls, cls.S, cls.D)

    def test_limit_and_every_pass(self):
        import ds_paged_q35_r3 as R3
        lim = R3.sizing(PLAN["kv_budget"], PLAN["max_rows"], PLAN["admit_rows"])["prompt_limit"]
        self.assertEqual(lim, 1120)                                  # the r4 smoke's limit
        S = self.S
        ids = S.ids("test")[:4]
        # phase 1 (fresh rows): edited-on and ungated configs are prompt-only
        self.assertLessEqual(max(len(S.prompt(q, True)) for q in S.ids("test")), lim)
        cfgs = {"gsub|L15|s0.1": dict(layer=15, op="sub", gated=True, v=None, alpha=1.0),
                "gproj|L15": dict(layer=15, op="proj", gated=True, v=None, alpha=1.0)}
        fires = (500, 1200, 6000, 25000)
        on = {q: dict(token_ids=[1000 + (i % 7) for i in range(f + 50)]) for q, f in zip(ids, fires)}
        fire = dict(zip(ids, fires))
        for tail, what in ((None, "main"), (C.SMOKE["test_tail"], "smoke")):
            stores = {k: (Store(), "p") for k in list(cfgs) + ["forced"]}
            items = LV.cont_items(S, self.a, ids, on, fire, stores, cfgs, C.CAP, test_tail=tail)
            rows = [x[3] for x in items]
            self.assertEqual(len(rows), 3 * len(ids))
            self.assertTrue(any(len(r.tokens) > lim for r in rows))  # the case that crashed
            fresh = [(x[0], len(x[3].tokens)) for x in items if x[3].resume is None and len(x[3].tokens) > lim]
            self.assertEqual(fresh, [], f"{what}: fresh prompts above the limit {lim}")   # r4: forced rows, 1,250..
            self.assertEqual(LV.fresh_prompt_problems(rows, lim), [], what)
            for x in items:                                         # forced rows: prefix + </think>, a re-admission
                if x[0] == "forced":
                    r = x[3]
                    self.assertEqual(r.tokens[r.n_prompt:][-1], C.THINK_END)
                    self.assertEqual(r.resume, dict(n_dec=0, push_k=0, n_forced=len(r.tokens) - r.n_prompt))

    def test_readmit_is_token_neutral(self):
        import bc_mlx as M
        r = LV._row(self.S, self.S.ids("test")[0], "dart", "dart", 64)
        f = LV.readmit(LV.dataclasses.replace(r, tokens=list(r.tokens) + [5, 6, C.THINK_END]))
        self.assertEqual(LV.readmit(r), r)                           # no forced prefix: unchanged
        e = object.__new__(M.Engine)
        e.piece, e.seed = (lambda t: b"a"), 7
        a_, b_ = M.Engine._new_live(e, LV.dataclasses.replace(f, resume=None)), M.Engine._new_live(e, f)
        self.assertEqual((a_.gen, a_.n_dec, a_.push_k, a_.h), (b_.gen, b_.n_dec, b_.push_k, b_.h))


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=1).result
    print(f"RSS_MB {_paths.rss_mb():.0f}")
    sys.exit(0 if r.wasSuccessful() else 1)
