"""math500_08b (stage math500_08b): MATH-500 for Qwen3.5-0.8B (loopfix_08b's model, its Astra edit and its FROZEN GSM8K
nudge) at the other models' MATH-500 settings, plus one exploratory row on GSM8K.

NEW CODE ONLY. loopfix_08b (loopfix.py, lf_nudge.py, lf_plan.py, sm_loopfix.py), sand_math500_models (smm.py,
smm_core.py) and sand_math500 (smath_core.py) are imported read-only; no shared module changes. The model, its decode
key (dcode), its engines, plans, memory gate (loopfix_08b's memfit_plan.json) and cards are loopfix_08b's; the MATH data,
caps, ids, grader and the other models' table are sand_math500_models'.

Rows on MATH-500 test (300 ids decoded, all levels; headline = levels 1-4, the other models' 213 ids):
  A   base thinking-off, stream b0                   } ONE shared prefill per question (smm.pick_rows), padded, OFF card
  B   plain second sample, stream nudge (pinned)     }
  N   base thinking-off + v_hard (frozen GSM8K pick, once at the answer-start column), stream nudge
  E   Astra-edited thinking-off, stream nudge        padded, OFF card
  edited-on   Astra-edited thinking-on, stream on    paged35 (fit35 on_budget plan); SAND fallback and a table row
  vstart-on   base thinking-on + v_hard at the FIRST generated token (last prompt column, phase final), stream on:
              exploratory; paged35, cap-bound pinned plan (m08_core.steer_on_plan: no restart possible)
  base-on     base thinking-on, stream on (the other models' MATH tables have this row: smm_core.derive)
  SAND with draft 2 = B / E / N on draft 1 A, edited-on fallback (lf_nudge.sand3_summary) + the loop guard; and the
  other models' table (smm_core.derive, base-on fallback). GSM8K test: vstart-on at cap 32,768 (loopfix's settings).

Steps (each its own process; logs/queue_math500_08b.sh):
  key          CPU  M08_KEY <mcode> <dcode> <check key>
  plan         CPU  every pass's LF_PLAN line (loopfix's plans; the steered passes' cap-bound paged plan), the admission
                    preflight, the GPU-h estimate
  gpu_check    GPU  (1) zero push == unpushed, token-identical, thinking-on, paged35 AND padded; the push acts; row 6
                    thinking-off == the N row spec; (2) memfit of the steered thinking-on plans (MATH 16,384 and GSM8K
                    32,768 shapes, pinned pushed rows): no error / restart / park, peak_rows == R, footprint <= 8.0,
                    spike gate -> gpu_check.json (gates the vstart steps)
  smoke        GPU  every MATH pass + report + gsm8k_von on 4 ids at cap 2,048 on --smoke-out-root
  math_off     GPU  A / B / N (one prefill) then E; one model load, overlay toggled
  math_eon     GPU  edited thinking-on
  math_von     GPU  base thinking-on + v_hard at trace start
  math_bon     GPU  base thinking-on
  report       CPU  report.{json,md} (pending rows shown as pending); report_early = the same, queued earlier
  gsm8k_von    GPU  GSM8K test 300: base thinking-on + v_hard at trace start (its own store under --out-root)
  gsm8k_report CPU  gsm8k_vstart.{json,md}: vs base-on (loopfix's lean store), edited-on, base-off A

    python scripts/math500_08b/m08.py --step <step> [--out-root outputs/math500_08b]
Never prints dataset text: ids, counts, rates and times only.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import hashlib
import inspect
import json
import os
import sys
import time
from typing import Dict, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m08_core as M8          # noqa: E402  (sets sys.path; imports smm_core / smath_core)
import loopfix as LF           # noqa: E402  scripts/loopfix_08b/loopfix.py (read-only)
import lf_nudge as LN          # noqa: E402
import lf_plan as LP           # noqa: E402
import smm as SMM              # noqa: E402  scripts/sand_math500_models/smm.py (read-only)
import sand_models as SMD      # noqa: E402
import sm_core as SMC          # noqa: E402
import tasks as T              # noqa: E402

K, MC = M8.K, M8.MC
DECODE_VERSION = 1
MATH_IDS = ("all300", "headline213")
STEPS = ("key", "plan", "gpu_check", "smoke", "math_off", "math_eon", "math_von", "math_bon", "report", "report_early",
         "gsm8k_von", "gsm8k_report")
CPU_STEPS = ("key", "plan", "report", "report_early", "gsm8k_report")
GSM_STEPS = ("gsm8k_von", "gsm8k_report")
fail = M8.fail


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--out-root", default="outputs/math500_08b")
    ap.add_argument("--smoke-out-root", default="outputs/math500_08b_smoke")
    ap.add_argument("--lf-out-root", default=M8.LF_OUT, help="loopfix_08b's out-root: its stores, pick, frozen nudge "
                    "and memfit_plan.json gate (read only)")
    ap.add_argument("--math500", default=K.MATH500_REL)
    ap.add_argument("--math-train", default=K.MATHTR_REL)
    ap.add_argument("--ids-file", default=os.path.join(M8.LIVE, K.IDS_FILE_REL))
    ap.add_argument("--on-engine", choices=("paged35", "padded"), default="paged35", help="thinking-on passes "
                    "(loopfix_08b's per-pass rule: thinking-on paged35 at fit35, thinking-off padded); a refused paged35 "
                    "gate falls back loudly to padded (fit_f2)")
    ap.add_argument("--f2", choices=("auto", "off"), default="auto", help="loopfix's f2 decision for padded passes")
    ap.add_argument("--pass-plan", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--plan-line-gib", type=float, default=None)
    ap.add_argument("--plan-on-line-gib", type=float, default=None)
    ap.add_argument("--plan-spike-tau", type=float, default=None)
    ap.add_argument("--memfit-pass", type=float, default=8.0)
    ap.add_argument("--chunk", type=int, default=16, help="questions per resumable chunk, thinking-off passes")
    ap.add_argument("--on-chunk", type=int, default=100, help="questions per resumable chunk, thinking-on passes "
                    "(rev 1.2, audit S6: 100, was loopfix lean's 64; scheduling only: per-question keyed rows, so the "
                    "chunk size enters no key; fewer end-of-chunk drains of the pinned 10 / 19-row passes)")
    ap.add_argument("--math-ids", choices=MATH_IDS, default="all300", help="rev 1.2 (audit S1, a SETTING: in the "
                    "queue's run key): MATH-500 ids DECODED -- all300 = test300 (all levels; the brief), headline213 = "
                    "the other models' 213 pinned level 1-4 ids (smm_core). The stores are keyed by the test300 "
                    "universe and per question, so an all300 run's 213 rows are reused by a later headline213 run")
    ap.add_argument("--mem-soft-gib", type=float, default=8.5)
    ap.add_argument("--mem-hard-gib", type=float, default=9.0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--gc-items", type=int, default=4)
    ap.add_argument("--gc-tokens", type=int, default=64)
    ap.add_argument("--allow-rekey", action="store_true")
    ap.add_argument("--smoke-items", type=int, default=0, help=argparse.SUPPRESS)
    return ap


def gate_args(a, chunk: Optional[int] = None):
    """The `a` loopfix's / lf_plan's functions read: out_root = loopfix_08b's (its memfit_plan.json, memfit_*.json,
    gpu_check.json f2 leg, all under the SAME decode key as this process: tested)."""
    return argparse.Namespace(out_root=a.lf_out_root, pass_plan=a.pass_plan, plan_line_gib=a.plan_line_gib,
                              plan_on_line_gib=a.plan_on_line_gib, plan_spike_tau=a.plan_spike_tau,
                              chunk=int(chunk or a.chunk), memfit_pass=a.memfit_pass, allow_rekey=a.allow_rekey,
                              smoke=False, f2=a.f2, engine="padded", decoder_profile="fit_f2", on_engine=a.on_engine)


def lf_task_dir(a) -> str:
    return os.path.join(a.lf_out_root, M8.NAME, M8.LF_TASK)


# ------------------------------------------------------------------------------------------------------ states
def lf_args(a):
    return LF.parser().parse_args(["--step", "key", "--out-root", a.lf_out_root, "--decoder-profile", "fit_f2",
                                   "--mem-soft-gib", str(a.mem_soft_gib), "--mem-hard-gib", str(a.mem_hard_gib)])


def gsm_state(a):
    """loopfix_08b's own state (LoopfixSt, fit_f2 padded profile; overlay None), out = its out-root (reads)."""
    la = lf_args(a)
    S = LF.make_state(la, overlay=None)
    return S, la


class M08Mixin:
    """In FRONT of smm.MathMixin and loopfix's LoopfixSt: MATH-500 test300 (all levels), this stage's keys and an
    order-preserving, loopfix-compatible run_pass. make_rec / engine / _table_path / ids: MathMixin's; load / row /
    store / model_key / set_overlay / sampling: LoopfixSt's."""

    def _m08_init(self, a, out_root: str):
        self.ma = a
        sm = bool(a.smoke_items)
        self.caps = dict(off=M8.SMOKE["cap_off"] if sm else M8.CAP_OFF, on=M8.SMOKE["cap_on"] if sm else M8.CAP_ON,
                         source="sand_math500_models smm_core CAP_OFF_DEFAULT / CAP_ON_DEFAULT (every model, 8,192 / "
                                "16,384)" + (" -- SMOKE caps" if sm else ""))
        SMC.set_caps(dict(off=self.caps["off"], on=self.caps["on"]))
        if self.suffix != MC.SUFFIX:
            fail("prompt suffix differs from sand_math500's")
        if self.loop != MC.LOOP:
            fail("loop rule differs from sand_math500's")
        self.out = os.path.join(out_root, self.name, "math500")
        self._prompts, self._table_loaded = {}, False
        d = M8.math_ids(a.ids_file, a.math500)
        if K.file_sha1(a.math_train) != K.DATA_SHA1["math_train"]:
            fail(f"{a.math_train} is not the pinned MATH-train file")
        te = {it["id"]: dict(it, task=K.TASK) for it in T.load_items(K.TASK, a.math500, "test")}
        tr = {it["id"]: dict(it, task=K.TASK) for it in T.load_items(K.TASK, a.math_train, "fitval")}
        probe = d["probe"][:K.N_GC_PROBE]
        if set(probe) & set(te) or not set(probe) <= set(tr):
            fail("probe ids are not MATH-train ids disjoint from MATH-500")
        self.level_of, self.head_ids = d["level_of"], d["head"]
        self.items = {q: te[q] for q in d["test300"]}
        self.items.update({q: tr[q] for q in probe})
        self.split_ids = dict(test=d["test300"], probe=probe)        # the UNIVERSE (keys); decode ids: ids()
        self.math_ids = getattr(a, "math_ids", "all300")
        if self.math_ids not in MATH_IDS:
            fail(f"--math-ids {self.math_ids}")
        self.mcode = self._math_code_hash()

    def universe(self) -> list:
        """rev 1.2: the ids every store key covers (test300; smoke: its first --smoke-items), whatever --math-ids
        decodes: a row is defined per question (keyed RNG), so both id choices share the stores."""
        u = list(self.split_ids["test"])
        return u[:self.ma.smoke_items] if self.ma.smoke_items else u

    def ids(self, split):
        """test: the DECODED ids (--math-ids) inside the universe, in test300 order; probe: MATH-train probe ids."""
        if split != "test":
            return list(self.split_ids[split])
        u = self.universe()
        if self.math_ids == "headline213":
            h = set(self.head_ids)
            return [q for q in u if q in h]
        return u

    def _universe_prompt_sha(self) -> str:
        """St.prompt_sha over the universe (not the decoded ids), so the key is the same for both --math-ids."""
        h = hashlib.sha1()
        for q in self.universe():
            h.update(q.encode())
            for th in (False, True):
                h.update(np.asarray(self.prompt(q, th), np.int64).tobytes())
        return h.hexdigest()[:16]

    def _table_path(self):
        allids = self.universe() + list(self.split_ids["probe"])
        key = dict(code=self.mcode, model=self.model_key(), suffix=self.suffix, ids=allids)
        return self.p("prompts", f"prompts_{K.chash(key)}.json"), allids

    def _math_code_hash(self) -> str:
        """sand_models' decode key of the model (dcode: loopfix_08b's) + this stage's decode functions by source + the
        decode constants. Admission order and plans are speedups: not in it."""
        import sm_memguard as MG
        srcs = [inspect.getsource(f) for f in (SMM.MathMixin.make_rec, M08Mixin.pass_spec, M08Mixin.run_pass,
                                               SMM.MathMixin.engine, M08Mixin._table_path, SMM.pick_rows,
                                               SMM.on_rows_spec, M8.vstart_row, M8.vstart_cfg, e_row)]
        consts = dict(stage=M8.STAGE, version=M8.VERSION, caps={k: self.caps[k] for k in ("off", "on")},
                      ids=M8.TEST300_SHA1, levels="all", decode_version=DECODE_VERSION)
        return hashlib.sha1((self.dcode + "".join(srcs) + K.canon(consts)).encode() +
                            open(MG.__file__, "rb").read()).hexdigest()[:12]

    def pass_spec(self, kind, split, **kw):
        ids = self.universe() if split == "test" else self.ids(split)
        pr = self._universe_prompt_sha() if split == "test" else self.prompt_sha(split)
        return dict(stage=M8.STAGE, version=M8.VERSION, model_name=self.name, kind=kind, split=split, code=self.mcode,
                    model=self.model_key(), prompts=pr, ids=K.ids_sha1(ids), n=len(ids),
                    seed=self.seed, sampling=self.smp, caps=dict(off=self.caps["off"], on=self.caps["on"]),
                    stop=sorted(self.m["stop_ids"]), suffix=self.suffix, data=K.DATA_SHA1, loop=self.loop,
                    levels="all", smoke=self.ma.smoke_items, **kw)

    def run_pass(self, name, split, spec, groups_fn, vecs=None, ids=None, narrow=False) -> Dict[str, Dict[str, dict]]:
        """smm.MathMixin.run_pass with loopfix's signature: decode the questions of `ids` not stored yet, ADMITTED IN
        THAT ORDER (the caller's length order: smm_core.pick_order / on_order), resume per question."""
        store, path = self.store(name, split, spec)
        order = list(self.ids(split) if ids is None else ids)
        todo = [q for q in order if (q, 0) not in store.records]
        if todo and self.cpu_only:
            fail(f"pass {split}/{name}: {len(todo)} questions not stored ({os.path.basename(path)}); CPU steps never "
                 f"decode")
        if todo and not store.records and not self.ma.allow_rekey:
            import glob
            sib = [f for f in glob.glob(self.p("gens", f"{split}_{name}_*.jsonl")) if f != path and
                   sum(1 for line in open(f) if line.strip()) > 1]
            if sib:
                fail(f"pass {split}/{name}: stores under another key exist ({sorted(os.path.basename(f) for f in sib)})"
                     f" and this key has none: pass --allow-rekey to decode it anew")
        if todo:
            self.load()
            groups = groups_fn(todo)
            if len({r.top_k for g in groups for r in g}) > 1:
                fail(f"pass {split}/{name} mixes top_k values")
            nr = min(int(self.m.get("on_rows", self.dec["max_rows"])), self.dec["max_rows"])
            eng = self.engine(vecs=vecs, **(dict(max_rows=nr, admit_rows=min(nr, self.dec["admit_rows"])) if narrow
                                            else {}))
            t0, n0 = time.time(), len(store.records)

            def done(gid, recs, events):
                store.append([dict(id=gid, sample=0, recs={r["cfg"]: r for r in recs})])
                n = len(store.records) - n0
                if n % 16 == 0 or n == len(todo):
                    print(f"M08_GEN {split}/{name} {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
            meta_p = path[:-len(".jsonl")] + ".meta.json"
            partial = True
            try:
                eng.run(groups, on_group_done=done)
                partial = False
            finally:
                st = eng.stats
                meta = json.load(open(meta_p)) if os.path.exists(meta_p) else dict(runs=[])
                meta["runs"].append(dict({k: v for k, v in st.items() if isinstance(v, (int, float, str, bool))},
                                         questions=len(todo), stored=len(store.records) - n0, partial=partial,
                                         time=time.strftime("%F %T"), decoder=self.dec))
                K.write_json(meta_p, meta)
            print(f"M08_PASS {split}/{name} questions {len(todo)} wall {st['wall']:.0f}s tok/s "
                  f"{st['decode_tokens'] / max(st['wall'], 1e-9):.0f} peak_rows {st['peak_rows']} parks {st['parks']} "
                  f"restarts {st.get('restarts', 0)} restart_tokens {st.get('restart_tokens', 0)}", flush=True)
        miss = [q for q in order if (q, 0) not in store.records]
        if miss:
            fail(f"pass {split}/{name}: {len(miss)} questions missing after the run")
        return {q: store.records[(q, 0)]["recs"] for q in order}


def e_row(S, q: str):
    """E (loopfix_08b off step's row): edited thinking-off, stream nudge (loopfix.pass_off with stream "nudge")."""
    return S.row(q, "test", "off", stream="nudge")


def math_state(a, root: str):
    S, _ = gsm_state(a)
    base = type(S)
    S.__class__ = type(f"M08{base.__name__}", (M08Mixin, SMM.MathMixin, base), {})
    S._m08_init(a, root)
    return S


# ------------------------------------------------------------------------------------------------------ engines
@contextlib.contextmanager
def on_engine(S, ga, prompt_max: int, force: Optional[str] = None):
    """loopfix_08b's thinking-on engine rule (lf_nudge.on_engine: paged35 at fit35 if its gate passes, else a loud
    fallback to the step's padded fit_f2 profile with loopfix's f2 decision), with THIS pass's longest prompt for the
    r3 pool sizing. force: the gpu_check's explicit engine (paged35 refused -> fail)."""
    want = force or ga.on_engine
    old = (dict(S.dec), S.m.get("on_rows"), S.a.decoder_profile)
    try:
        if want == "paged35":
            why = LF.paged35_gate()
            if why is None:
                import ds_paged_q35_r3 as R3
                S.dec, S.m["on_rows"], S.a.decoder_profile = dict(LF.FIT35), LF.FIT_ON_ROWS["fit35"], "fit35"
                d, nr = S.dec, min(int(S.m["on_rows"]), int(S.dec["max_rows"]))
                probs = [f"{sh}: {w}" for sh, rows, adm in (("wide", int(d["max_rows"]), int(d["admit_rows"])),
                                                           ("narrow", nr, min(nr, int(d["admit_rows"]))))
                         for w in R3.sizing_problems(int(d["kv_budget"]), rows, adm, int(prompt_max))]
                if probs:
                    why = "sizing (DS_PAGED_POOL_FULL possible): " + "; ".join(probs)
            if why is None:
                if not R3.installed():
                    fail("paged35: ds_paged_q35_r3 is not installed after the gate")
                with R3.PQ.paged35_engine():
                    print(f"M08_ENGINE paged35 rows {S.dec['max_rows']} budget {S.dec['kv_budget']}", flush=True)
                    yield "paged35"
                return
            if force == "paged35":
                fail(f"paged35 refused: {why}")
            S.dec, S.m["on_rows"], S.a.decoder_profile = dict(old[0]), old[1], old[2]
            print(f"M08_ENGINE_FALLBACK paged35 REFUSED ({why}) -> padded {old[2]}", flush=True)
        with contextlib.ExitStack() as st:
            var = "none" if (S.cpu_only or force == "padded_plain") else LF.enter_f2(S, ga, st)
            yield var
    finally:
        S.dec, S.m["on_rows"], S.a.decoder_profile = old[0], old[1], old[2]


@contextlib.contextmanager
def steer_planned(S, ga, label: str, groups_fn, ids, narrow: bool, store):
    """The pushed thinking-on pass on paged35: m08_core.steer_on_plan (cap-bound, no restart / relief possible) at the
    budget / fail line lf_plan gives the SAME pass unpushed (the memfit_plan gate's on_budget plan), plus ds_paged_q35_r3's
    prompt rule; the engine at the plan's numbers with lf_plan's monitor and layer_eval (exact). Problems are fatal
    before any decode. CPU reads / complete passes: None."""
    if S.cpu_only or all((q, 0) in store.records for q in ids):
        yield None
        return
    import ds_paged_q35_r3 as R3
    sh = LP.shape_of(groups_fn(list(ids)))
    st = LF.state_tok(S)
    prof = LP.profile_of(S.dec, narrow, S.m.get("on_rows"))
    base = LP.pass_plan(S, ga, dataclasses.replace(sh, pushed=False), prof, "paged", LF.MEAS, M8.LF_TASK, st=st,
                        meas=LF.measured_peak(S, ga, prof, "paged"))
    env = LP.gate(S, ga, M8.LF_TASK).get("paged")
    p = M8.steer_on_plan(base, sh.L, sh.P, st, env)
    p["problems"] += [f"paged sizing: {w}" for w in R3.sizing_problems(p["kv_budget"], p["max_rows"], p["admit_rows"],
                                                                       sh.P)]
    if TESTED and not covered(p, TESTED):
        p["problems"].append(f"(rows {p['max_rows']}, budget {p['kv_budget']}, fail {p['kv_fail_token_rows']}, L "
                             f"{p['proof']['L']}) is not covered by a gpu_check memfit leg: re-run --step gpu_check")
    LP.say(LP.line(p, label, sh, ga.chunk) + f" steer proof {json.dumps(p['proof'])}")
    if p["problems"]:
        fail(f"steered plan {label}: " + "; ".join(p["problems"]))
    had = "engine" in S.__dict__
    orig = S.__dict__.get("engine")
    bound = orig if had else type(S).engine.__get__(S)

    def engine(vecs=None, **kw):
        kw2 = dict(kw, max_rows=p["max_rows"], admit_rows=p["admit_rows"], kv_budget=p["kv_budget"],
                   fail_token_rows=p["kv_fail_token_rows"])
        e = bound(vecs=vecs, **kw2)
        est = int((getattr(e, "d", None) or {}).get("state_tok", st) or 0)
        if est > st:
            fail(f"steered plan {label}: the engine's state_tok {est} > the plan's {st}")
        return LP.attach(e, p, label)
    S.engine = engine
    try:
        with LP.layer_eval(True):
            yield dict(plan=p, shape=sh, chunk=max(1, int(ga.chunk)))
    finally:
        if had:
            S.engine = orig
        else:
            S.__dict__.pop("engine", None)


def run_planned(S, ga, name: str, split: str, spec: dict, groups_fn, ids, narrow: bool, vecs, kind: str, var: str,
                steered: bool = False) -> Dict[str, dict]:
    """loopfix.chunked / lf_nudge.pass_grid's loop (rekey + engine guards, the pass plan, resumable chunks, yield
    checks before every chunk with work) for any pass, vecs passed through."""
    LF.rekey_guard(S, ga, name, split, spec, ids)
    if not S.cpu_only:
        LF.engine_guard(S, name, split, var)
    store, _ = S.store(name, split, spec)
    label = f"{split}/{name}"
    if steered and kind == "paged":
        ctx = steer_planned(S, ga, label, groups_fn, ids, narrow, store)
    else:
        ctx = LP.planned(S, ga, label, groups_fn, ids, narrow, store, LF.MEAS, M8.LF_TASK, kind, LF.state_tok(S),
                         meas_fn=LF.meas_for(S, ga), sizing_fn=LF.paged_sizing(S, ga))
    out = {}
    with ctx as pl:
        k = pl["chunk"] if pl else max(1, int(ga.chunk))
        for i in range(0, len(ids), k):
            ch = list(ids[i:i + k])
            if any((q, 0) not in store.records for q in ch):
                LF.maybe_yield(f"{label} {i}/{len(ids)}")
            R = S.run_pass(name, split, spec, groups_fn, vecs=vecs, ids=ch, narrow=narrow)
            out.update({q: R[q] for q in ch})
    return out


# ------------------------------------------------------------------------------------------------------ MATH passes
def frozen(a) -> dict:
    fr = M8.freeze_nudge(lf_task_dir(a))
    print(f"M08_FROZEN {fr['cfg']['name']} layer {fr['cfg']['layer']} alpha {fr['cfg']['alpha']:.6f} vec "
          f"{fr['cfg']['vec_sha']}", flush=True)
    return fr


def lf_meta(S, var: str, **kw) -> dict:
    return dict(stage=M8.STAGE, overlay=LF.ovid(S), **({"ds": var} if var != "none" else {}), **kw)


def pass_defs(S, cfg: dict) -> Dict[str, dict]:
    """key -> pass: store name, weights (overlay), card (off: loopfix's OFF_CARD), rows, spec extras, row field."""
    vc = M8.vstart_cfg(cfg)
    return {
        "abn": dict(name="m08_off_abn", ov=None, off=True, narrow=False, steered=False, push=True,
                    kw=dict(grid=[SMM.OFF_CFG, SMM.PLAIN_CFG, cfg]), rows=lambda q: SMM.pick_rows(S, q, cfg)),
        "e": dict(name="m08_off_e", ov="pick", off=True, narrow=False, steered=False, push=False,
                  kw=dict(cfg="off", stream="nudge"), rows=lambda q: [e_row(S, q)]),
        "eon": dict(name="m08_astra_on", ov="pick", off=False, narrow=True, steered=False, push=False,
                    kw=dict(cfg="on"), rows=lambda q: SMM.on_rows_spec(S, q)),
        "bon": dict(name="m08_base_on", ov=None, off=False, narrow=True, steered=False, push=False,
                    kw=dict(cfg="on"), rows=lambda q: SMM.on_rows_spec(S, q)),
        "von": dict(name="m08_vstart_on", ov=None, off=False, narrow=True, steered=True, push=True,
                    kw=dict(cfg="on", vstart=vc), rows=lambda q: [M8.vstart_row(S, q, "test", cfg, True)]),
    }


@contextlib.contextmanager
def pass_ctx(S, d: dict):
    """The pass's weights and card for the duration (spec keys hash S.smp and the overlay)."""
    S.set_overlay(LF.LX.load_pick() if d["ov"] == "pick" else None)
    try:
        with LN.off_settings(S, LF.OFF_CARD if d["off"] else None):
            yield
    finally:
        S.set_overlay(None)


def spec_of(S, d: dict, var: str) -> dict:
    """A SNAPSHOT (deep copy): pass_spec holds a reference to S.smp, which off_settings swaps back on exit."""
    return copy.deepcopy(S.pass_spec(d["name"], "test", lf=lf_meta(S, var), **d["kw"]))


def read_pass(S, d: dict, ids=None, partial: bool = False):
    """CPU read of a pass under whichever engine variant wrote it (never creates a store file) -> (variant, rows) or
    (None, None). partial: the stored subset of `ids` instead of failing on a missing question."""
    ids = list(S.ids("test") if ids is None else ids)
    for var in ("paged35", "f2", "none"):
        with pass_ctx(S, d):
            R = stored_recs(S, d["name"], spec_of(S, d, var))
        if not R:
            continue
        miss = [q for q in ids if q not in R]
        if miss and not partial:
            fail(f"pass test/{d['name']}: {len(miss)} of {len(ids)} questions not stored (engine {var})")
        return var, {q: R[q] for q in ids if q in R}
    return None, None


def decode_pass(S, a, ga, d: dict, ids, vecs, var: str, kind: str):
    with pass_ctx(S, d):
        spec = spec_of(S, d, var)
        return run_planned(S, ga, d["name"], "test", spec, lambda qs: [d["rows"](q) for q in qs], ids, d["narrow"],
                           vecs if d["push"] else None, kind, var, steered=d["steered"])


def step_math_off(S, a):
    fr = frozen(a)
    cfg = fr["cfg"]
    D = pass_defs(S, cfg)
    ids = K.pick_order(S.ids("test"), S.level_of)            # smm_core: level descending (a-priori length proxy)
    ga = gate_args(a)
    with contextlib.ExitStack() as st:
        var = LF.enter_f2(S, ga, st)                          # loopfix's off step rule: padded, f2 iff its leg passed
        for k in ("abn", "e"):
            decode_pass(S, a, ga, D[k], ids, {int(cfg["layer"]): fr["vec"]}, var, "padded")
    print(f"M08_MATH_OFF stored A / B / N + E x {len(ids)} (engine {var})", flush=True)


def gc_gate(S, a) -> None:
    """The steered thinking-on passes run only after this stage's gpu_check passed under the CURRENT check key."""
    if a.smoke_items:
        return
    p = os.path.join(a.out_root, M8.NAME, "math500", "gpu_check.json")
    if not os.path.exists(p):
        fail(f"{p} missing: run --step gpu_check first (the steered paged thinking-on pass is new)")
    d = json.load(open(p))
    if d.get("ok") is not True or d.get("check_key") != check_key(S, a):
        fail(f"{p}: not ok or written under another check key ({d.get('check_key')} != {check_key(S, a)})")
    TESTED[:] = [x["plan"] for k, x in d["checks"].items() if k.startswith("memfit_steer_")]
    if not TESTED:
        fail(f"{p}: no tested steered plan")


TESTED: list = []      # review rev 1 #2: the steered plans gpu_check's memfit legs ran (set by gc_gate)


def covered(p: dict, tested: list) -> bool:
    """The run plan is inside a TESTED memfit leg: same budget / fail line (same pool), rows <= and L <= the leg's."""
    return any(int(p["kv_budget"]) == int(t["kv_budget"]) and int(p["kv_fail_token_rows"]) == int(t["kv_fail_token_rows"])
               and int(p["max_rows"]) <= int(t["max_rows"]) and int(p["proof"]["L"]) <= int(t["proof"]["L"])
               for t in tested)


def step_math_on(S, a, which: str):
    fr = frozen(a)
    cfg = fr["cfg"]
    D = pass_defs(S, cfg)
    d = D[which]
    if d["steered"]:
        gc_gate(S, a)
    _, P = read_pass(S, D["abn"])
    if P is None:
        fail("the thinking-off pass A / B / N is not stored: run --step math_off first")
    off_len = {q: int(P[q]["off"]["n_gen"]) for q in P}
    ids = K.on_order(S.ids("test"), off_len, S.level_of)    # smm_core: longest thinking-off first (length-sorted)
    pmax = max(len(S.prompt(q, True)) for q in S.ids("test"))
    ga = gate_args(a, a.on_chunk)
    # review rev 1 #1: a steered pass runs ONLY on paged35 at the gpu_check-tested cap-bound plan (a padded fallback
    # would be lf_plan's budget-bound pushed profile: restarts); a refused gate is a loud M08_FAIL
    with on_engine(S, ga, pmax, force="paged35" if d["steered"] else None) as var:
        kind = "paged" if var == "paged35" else "padded"
        decode_pass(S, a, ga, d, ids, {int(cfg["layer"]): fr["vec"]}, var, kind)
    print(f"M08_MATH_ON {which} stored x {len(ids)} (engine {var})", flush=True)


# ------------------------------------------------------------------------------------------------------ report
def step_report(S, a):
    fr = frozen(a)
    cfg = fr["cfg"]
    D = pass_defs(S, cfg)
    ids = S.ids("test")
    eng, R = {}, {}
    for k in ("abn", "e", "eon", "bon", "von"):
        eng[k], R[k] = read_pass(S, D[k], partial=k in ("bon", "von"))
    for k in ("abn", "e", "eon"):
        if R[k] is None:
            fail(f"pass {D[k]['name']} is not stored: run the earlier steps")
    gold = {q: S.items[q]["gold"] for q in ids}
    nm = cfg["name"]
    vn = M8.vstart_cfg(cfg)["name"]
    raw = dict(A={q: R["abn"][q]["off"] for q in ids}, B={q: R["abn"][q]["plain"] for q in ids},
               N={q: R["abn"][q][nm] for q in ids}, E={q: R["e"][q]["off"] for q in ids},
               edited_on={q: R["eon"][q]["on"] for q in ids},
               base_on={q: r["on"] for q, r in (R["bon"] or {}).items()},
               vstart_on={q: r[vn] for q, r in (R["von"] or {}).items()})
    head = [q for q in ids if S.level_of[q] in M8.LEVELS_HEAD]
    secs = (("levels_1_4", head),) if S.math_ids == "headline213" else (("levels_1_4", head), ("all_levels", list(ids)))
    rep = "report" if S.math_ids == "all300" else f"report_{S.math_ids}"
    out = dict(stage=M8.STAGE, model=S.name, repo=S.m["repo"], n=len(ids), math_ids=S.math_ids, smoke=a.smoke_items,
               caps=S.caps, cards_note=CARDS_NOTE,
               sampling=dict(off=dict(LF.OFF_CARD), on=S.smp["on"]), frozen=dict(cfg=cfg, info=fr["info"]),
               engines=eng, decode_key=S.mcode, dcode=S.dcode, sections={},
               grader=dict(primary="hendrycks/math is_equiv (vendored, MIT)", secondary="scripts/think/tasks.py math500",
                           label=SMM.GRADER_LABEL),
               complete={k: (len(raw[k]) == len(ids)) for k in raw})
    for tag, sid in secs:
        if not sid:                                          # smoke: the first ids may all be level 5
            continue
        rg = {k: (M8.regrade(v, gold, [q for q in sid if q in v]) if v else {}) for k, v in raw.items()}
        sec = M8.section(sid, rg, nm, S.level_of, a.n_boot)
        if all(q in raw["base_on"] for q in sid):
            sec["other_models_table"] = M8.smm_table(sid, gold, raw["A"], raw["B"], raw["N"], raw["base_on"], nm,
                                                     a.n_boot)
        out["sections"][tag] = sec
    for f in (f"{rep}.json", f"{rep}.md"):
        SMM.archive(S.p(f))
    K.write_json(S.p(f"{rep}.json"), out)
    open(S.p(f"{rep}.md"), "w").write(report_md(out))
    h = out["sections"].get("levels_1_4") or out["sections"]["all_levels"]
    for k, r in h["singles"].items():
        if not r.get("pending"):
            print(f"M08_ROW levels_1_4 {k} acc {r['acc']:.3f} cap {r['cap']:.3f} tok {r['tokens']:.0f}", flush=True)
    for k, r in h["sand"]["variants"].items():
        print(f"M08_SAND levels_1_4 {k} acc {r['acc']:.3f} fire {r['fire']:.3f} tok {r['tokens']:.0f} guard "
              f"{h['sand_guard'][k]['acc']:.3f}", flush=True)
    print(f"M08_REPORT {S.p(rep + '.md')} pending {[k for k, c in out['complete'].items() if not c]}", flush=True)


CARDS_NOTE = ("Cards (audit S2): loopfix_08b's OFF_CARD (T 0.7, top-p 0.8, top-k 20, presence 1.5) for thinking-off and "
              "its think35 card (T 0.6, top-p 0.95, top-k 20, presence 1.5) for thinking-on: smm's rule is each model's "
              "own GSM8K SAND settings (smm.py:5-8), and this model's are loopfix_08b's (the frozen nudge was fitted and "
              "selected under OFF_CARD). This overrides the registry entry qwen3.5-0.8b's qwen3_style (presence 0, user "
              "decision 2026-12-08), which has no GSM8K SAND run; cross-model rows differ in presence penalty, as each "
              "model's own card already does.")


def _ci(d) -> str:
    return "n/a" if not d else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def report_md(o: dict) -> str:
    c = o["frozen"]["cfg"]
    L = [f"# math500_08b: Qwen3.5-0.8B on MATH-500 (decoded {o['n']}; headline levels 1-4)", "",
         f"**MATH-500 accuracy: {o['grader']['label']}.** Every cell uses the same scorer.", "",
         f"Caps: thinking-off {o['caps']['off']}, thinking-on {o['caps']['on']} ({o['caps']['source']}). Cards: "
         f"thinking-off {json.dumps(o['sampling']['off'])} (loopfix_08b OFF_CARD), thinking-on "
         f"{json.dumps(o['sampling']['on'])} (loopfix_08b registry, think35). Frozen GSM8K nudge `{c['name']}` (layer "
         f"{c['layer']}, alpha {c['alpha']:.4f}, vector {c['vec_sha']}): no refit / reselection on MATH. Engines "
         f"{json.dumps(o['engines'])}. Paired item bootstrap 95% CIs (10k, seed 0). SAND d2s: drafts agree iff the "
         "boxed strings are equal; cascaded tokens = A + draft 2 (+ fallback if fired). Loop guard: a fired question "
         "whose fallback capped or never closed takes A's answer.", "", o.get("cards_note", ""),
         f"Decoded ids: {o.get('math_ids', 'all300')}.", ""]
    for tag, s in o["sections"].items():
        L += [f"## {tag.replace('_', ' ')} (n {s['n']})", "",
              "| row | acc | cap-hit | closed | loop | mean tokens | - A | - edited-on | - base-on |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, r in s["singles"].items():
            if r.get("pending"):
                L.append(f"| {r['label']} | pending | | | | | | | |")
                continue
            cl = "" if k in ("A", "N", "E", "B") else f"{r['closed']:.3f}"
            L.append(f"| {r['label']} | {r['acc']:.3f} | {r['cap']:.3f} | {cl} | {r['loop']:.3f} | "
                     f"{r['tokens']:.0f} | {_ci(r['vs_A'])} | {_ci(r['vs_edited_on'])} | {_ci(r['vs_base_on'])} |")
        s3 = s["sand"]
        L += ["", "| SAND draft 2 (fallback edited-on) | draft acc | SAND acc | fire | cascaded tokens | SAND cap-hit | "
              "fallback cap among fired | SAND - A | SAND - edited-on | SAND - base-on | + loop guard acc (guarded) | "
              "guard - SAND |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in s3["variants"].items():
            g = s["sand_guard"][k]
            vb = (s.get("sand_vs_base_on") or {}).get(k)
            L.append(f"| {k} | {r['draft_acc']:.3f} | {r['acc']:.3f} | {r['fire']:.3f} | {r['tokens']:.0f} | "
                     f"{r['cap']:.3f} | {'n/a' if r['on_cap_fired'] is None else format(r['on_cap_fired'], '.3f')} | "
                     f"{_ci(r['vs_base_off'])} | {_ci(r['vs_edited_on'])} | {_ci(vb)} | {g['acc']:.3f} "
                     f"({g['n_guarded']}) | {_ci(g['vs_sand'])} |")
        L += ["", "Pairwise (SAND acc): " + "; ".join(f"{k} {_ci(d)}" for k, d in s3["pairwise"].items()), ""]
        lv = [k for k, r in s["singles"].items() if not r.get("pending")]
        L += ["| row | " + " | ".join(f"L{x}" for x in s["levels"]) + " |", "|---|" + "---|" * len(s["levels"])]
        for k in lv:
            r = s["singles"][k]
            L.append(f"| {k} | " + " | ".join(f"{r['by_level'][str(x)]:.3f}" for x in s["levels"]) + " |")
        if "other_models_table" in s:
            t = s["other_models_table"]
            L += ["", "Other models' table (sand_math500_models smm_core.derive; thinking-on = BASE thinking-on, the "
                  "SAND / DART-style fallback):", "", K.HDR] + [K.row_md(r) for r in t["rows"]]
            L += ["", "SAND - DART-style: " + "; ".join(f"{x['name']} {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
                                                      for x in t["sand_vs_dart"])]
        L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------ GSM8K row 6
@contextlib.contextmanager
def at_out(S, out: str):
    old = S.out
    S.out = out
    try:
        yield
    finally:
        S.out = old


def lf_on_spec(S, name: str, var: str, cap: int, **extra) -> dict:
    """loopfix.pass_on's spec (loopfix.py:335-336) exactly, + extra lf fields (none for loopfix's own stores)."""
    return copy.deepcopy(S.pass_spec(name, "test", cfg="on", lf=dict(
        stage=LF.LC.STAGE, overlay=LF.ovid(S), cap=int(cap), **({"ds": var} if var != "none" else {}), **extra)))


def lf_off_spec(S, tag: str, var: str, stream: str = "b0") -> dict:
    """loopfix.pass_off's spec (loopfix.py:350-354) exactly; call under lf_nudge.off_settings(S, OFF_CARD)."""
    return copy.deepcopy(S.pass_spec(f"lf_{tag}_off", "test", cfg="off", lf=dict(
        stage=LF.LC.STAGE, overlay=LF.ovid(S), cap=int(SMC.CAP_OFF), **({"stream": stream} if stream != "b0" else {}),
        **({"ds": var} if var != "none" else {}))))


def gsm_A(S) -> tuple:
    """loopfix_08b off step's A rows (offA_base, b0, OFF_CARD), read-only under whichever engine wrote them."""
    S.set_overlay(None)
    with LN.off_settings(S, LF.OFF_CARD):
        return any_var(S, lambda v: stored(S, "lf_offA_base_off", lf_off_spec(S, "offA_base", v), "off"))


def gsm_out(a, root: Optional[str] = None) -> str:
    return os.path.join(root or a.out_root, M8.NAME, M8.LF_TASK)


def gsm_cap(a) -> int:
    return M8.SMOKE["cap_on"] if a.smoke_items else M8.GSM_CAP_ON


def gsm_ids(S, a):
    t = S.ids("test")
    return t[:a.smoke_items] if a.smoke_items else t


def vstart_code() -> str:
    """review rev 1 #3: the row-6 row code in the GSM8K store key (loopfix's dcode covers the engine only)."""
    src = "".join(inspect.getsource(f) for f in (M8.vstart_row, M8.vstart_cfg, lf_on_spec))
    return hashlib.sha1((src + f"|decode_version={DECODE_VERSION}").encode()).hexdigest()[:12]


def vstart_spec(S, a, cfg, var):
    return lf_on_spec(S, "lf_vstart_on", var, gsm_cap(a), m08=dict(stage=M8.STAGE, vstart=M8.vstart_cfg(cfg),
                                                                   code=vstart_code()))


def step_gsm8k_von(a, root: Optional[str] = None):
    S, la = gsm_state(a)
    fr = frozen(a)
    cfg = fr["cfg"]
    if not a.smoke_items:
        gc_gate(S, a)
    ids = gsm_ids(S, a)
    if a.smoke_items:
        order = list(ids)
    else:   # longest base thinking-off first: decides the 64-question chunks (St.run_pass re-sorts each by prompt)
        _, A = gsm_A(S)
        if A is None or any(q not in A for q in ids):
            fail("loopfix_08b's GSM8K A rows (off step) are not stored")
        order = sorted(ids, key=lambda q: -int(A[q]["n_gen"]))
    pmax = max(len(S.prompt(q, True)) for q in ids)          # loads loopfix's prompt table from ITS out-root
    cap = gsm_cap(a)
    ga = gate_args(a, a.on_chunk)
    with at_out(S, gsm_out(a, root)), on_engine(S, ga, pmax, force="paged35") as var:
        S.set_overlay(None)
        kind = "paged" if var == "paged35" else "padded"
        spec = vstart_spec(S, a, cfg, var)
        run_planned(S, ga, "lf_vstart_on", "test", spec,
                    lambda qs: [[dataclasses.replace(M8.vstart_row(S, q, "test", cfg, True), cap=cap)] for q in qs],
                    order, True, {int(cfg["layer"]): fr["vec"]}, kind, var, steered=True)
    print(f"M08_GSM8K_VON stored x {len(order)} cap {cap} (engine {var})", flush=True)


def stored_recs(S, name: str, spec: dict) -> Optional[Dict[str, dict]]:
    """{qid: recs} of a pass's store, parsed READ-ONLY (never think_core.RecordStore: it rewrites a file whose last
    line is torn, which a store still being appended -- e.g. loopfix's lf_base_on -- can show; and it creates missing
    files). The header must equal the spec. None if there is no store or no record."""
    path = SMD.store_path(S, name, "test", spec)
    if not os.path.exists(path):
        return None
    out = {}
    with open(path) as f:
        try:
            head = json.loads(f.readline()).get("header")
        except (json.JSONDecodeError, AttributeError):
            return None
        if head != json.loads(K.canon(spec)):
            fail(f"{os.path.basename(path)}: stored header differs from the spec")
        lines = [x for x in f.read().split("\n") if x.strip()]
    for i, line in enumerate(lines):
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                break                                        # a torn last line of a store being appended
            fail(f"{os.path.basename(path)}: undecodable line {i + 2} (not the last)")
        if int(o.get("sample", 0)) == 0:
            out[o["id"]] = o["recs"]
    return out or None


def stored(S, name: str, spec: dict, key: str) -> Optional[Dict[str, dict]]:
    R = stored_recs(S, name, spec)
    return None if R is None else {q: r[key] for q, r in R.items()}


def any_var(S, fn):
    for var in ("paged35", "f2", "none"):
        r = fn(var)
        if r:
            return var, r
    return None, None


def step_gsm8k_report(a):
    S, la = gsm_state(a)
    fr = frozen(a)
    cfg = fr["cfg"]
    ids = S.ids("test")
    S.cpu_only = True
    off_var, A = gsm_A(S)
    if A is None or any(q not in A for q in ids):
        fail("loopfix_08b's GSM8K A rows (off step) are not stored")
    S.set_overlay(LF.LX.load_pick())
    ev, e_on = any_var(S, lambda v: stored(S, "lf_astra_on", lf_on_spec(S, "lf_astra_on", v, M8.GSM_CAP_ON), "on"))
    S.set_overlay(None)
    bv, b_on = any_var(S, lambda v: stored(S, "lf_base_on", lf_on_spec(S, "lf_base_on", v, M8.GSM_CAP_ON), "on"))
    vn = M8.vstart_cfg(cfg)["name"]
    with at_out(S, gsm_out(a)):
        vv, v_on = any_var(S, lambda v: stored(S, "lf_vstart_on", vstart_spec(S, a, cfg, v), vn))
    for nm_, R in (("edited-on", e_on), ("vstart-on", v_on)):
        if R is None or any(q not in R for q in ids):
            fail(f"GSM8K {nm_} rows incomplete ({0 if R is None else len(R)}/{len(ids)})")
    b_on = {q: r for q, r in (b_on or {}).items() if q in set(ids)}
    s = M8.gsm8k_vstart(ids, A, e_on, b_on, v_on, a.n_boot)
    out = dict(s, stage=M8.STAGE, frozen=dict(cfg=cfg, info=fr["info"]), engines=dict(off=off_var, edited_on=ev,
               base_on=bv, vstart_on=vv), cap_on=M8.GSM_CAP_ON, off_card=dict(LF.OFF_CARD), on_card=S.smp["on"])
    p = os.path.join(gsm_out(a), "gsm8k_vstart.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    for f in (p, p[:-5] + ".md"):
        SMM.archive(f)
    K.write_json(p, out)
    r = s["rows"]
    f3 = lambda x: "n/a" if x is None else f"{x['acc']:.3f} | {x['cap']:.3f} | {x['closed']:.3f} | {x['tokens']:.0f}"  # noqa: E731
    L = [f"# GSM8K test {len(ids)}: base thinking-on + v_hard at trace start (exploratory)", "",
         f"v_hard `{cfg['name']}` (layer {cfg['layer']}, alpha {cfg['alpha']:.4f}) added once at the last prompt column "
         f"of the thinking-on prompt (the first generated token). Cap {M8.GSM_CAP_ON}, thinking-on card "
         f"{json.dumps(S.smp['on'])}, stream on (paired with base thinking-on). Engines {json.dumps(out['engines'])}.",
         "", "| row | n | acc | cap-hit | closed | mean tokens |", "|---|---|---|---|---|---|",
         f"| vstart-on | {len(ids)} | {f3(r['vstart_on'])} |", f"| edited-on | {len(ids)} | {f3(r['edited_on'])} |",
         f"| base-off A | {len(ids)} | {f3(r['base_off'])} |",
         f"| base-on | {s['n_base_on']} | {f3(r['base_on'])} |",
         f"| vstart-on on base-on's ids | {s['n_base_on']} | {f3(r['vstart_on_on_base_on_ids'])} |", "",
         f"vstart - base-on {_ci(s['ci']['vstart_minus_base_on'])} (n {s['n_base_on']}); vstart - edited-on "
         f"{_ci(s['ci']['vstart_minus_edited_on'])}; vstart - base-off {_ci(s['ci']['vstart_minus_base_off'])}.", ""]
    open(p[:-5] + ".md", "w").write("\n".join(L) + "\n")
    print(f"M08_GSM8K_REPORT vstart {r['vstart_on']['acc']:.3f} cap {r['vstart_on']['cap']:.3f} base_on_n "
          f"{s['n_base_on']} -> {p[:-5]}.md", flush=True)


# ------------------------------------------------------------------------------------------------------ plan / key
def gsm8k_on_pmax(a) -> int:
    """The longest thinking-on prompt of loopfix_08b's prompt table(s) (every split: an upper bound)."""
    import glob
    best = 0
    for p in glob.glob(os.path.join(lf_task_dir(a), "prompts", "prompts_*.json")):
        t = json.load(open(p))
        best = max([best] + [len(v[1]) for v in t.values()])
    if not best:
        fail(f"no loopfix_08b prompt table under {lf_task_dir(a)}/prompts")
    return best


def steer_plan_for(S, ga, P: int, cap: int) -> dict:
    st = LF.state_tok(S)
    prof = LP.profile_of(dict(LF.FIT35), True, LF.FIT_ON_ROWS["fit35"])
    sh = LP.Shape(P=int(P), L=int(P) + int(cap), cap=int(cap), width=1, pushed=False)
    base = LP.pass_plan(S, ga, sh, prof, "paged", LF.MEAS, M8.LF_TASK, st=st, meas=LF.measured_peak(S, ga, prof, "paged"))
    p = M8.steer_on_plan(base, sh.L, sh.P, st, LP.gate(S, ga, M8.LF_TASK).get("paged"))
    import ds_paged_q35_r3 as R3
    p["problems"] += [f"paged sizing: {w}" for w in R3.sizing_problems(p["kv_budget"], p["max_rows"], p["admit_rows"],
                                                                       sh.P)]
    return p


def step_plan(S, a):
    ga = gate_args(a)
    ids = S.ids("test")
    Poff = max(len(S.prompt(q, False)) for q in ids)
    Pon = max(len(S.prompt(q, True)) for q in ids)
    co, cn = int(S.caps["off"]), int(S.caps["on"])
    on_p = LP.profile_of(dict(LF.FIT35), True, LF.FIT_ON_ROWS["fit35"])

    def sh(P, cap, w=1, pushed=False):
        return LP.Shape(P=P, L=P + cap, cap=cap, width=w, pushed=pushed, groups=len(ids))
    off_rows = [("test/m08_off_abn", sh(Poff, co, 3, True), LP.profile_of(S.dec), "padded"),
                ("test/m08_off_e", sh(Poff, co), LP.profile_of(S.dec), "padded")]
    on_rows = [("test/m08_astra_on", sh(Pon, cn), on_p, "paged"), ("test/m08_base_on", sh(Pon, cn), on_p, "paged")]
    probs, warns = [], []
    for rows, g in ((off_rows, ga), (on_rows, gate_args(a, a.on_chunk))):
        pr, w = LP.preflight(rows, S, g, LF.MEAS, M8.LF_TASK, LF.state_tok(S), meas_fn=LF.meas_for(S, g),
                             sizing_fn=LF.paged_sizing(S, g))
        probs += pr
        warns += w
    for label, P, cap in (("test/m08_vstart_on (MATH)", Pon, cn), ("gsm8k test/lf_vstart_on", gsm8k_on_pmax(a),
                                                                    M8.GSM_CAP_ON)):
        p = steer_plan_for(S, ga, P, cap)
        LP.say(LP.line(p, label, LP.Shape(P=P, L=P + cap, cap=cap, width=1, pushed=True), a.on_chunk)
               + f" steer proof {json.dumps(p['proof'])}")
        probs += [f"{label}: {x}" for x in p["problems"]]
    for k, v in M8.gpu_h().items():
        print(f"M08_GPU_H {k}: {v['lo']}-{v['hi']} h ({v['basis']})", flush=True)
    if probs:
        fail("LF_PREFLIGHT " + "; ".join(probs))
    print(f"M08_PLAN_OK warnings {len(warns)}", flush=True)


def check_key(S, a) -> str:
    """The GPU check's identity: its criteria code, the model's dcode, the stage's decode functions and the plan
    CLI (NOT the caps or the plan knobs: the run's steered plan is checked against the TESTED legs, covered())."""
    src = "".join(inspect.getsource(f) for f in (step_gpu_check, M8.steer_on_plan, M8.paged_glen, M8.vstart_row,
                                                  steer_planned, on_engine, steer_plan_for))
    cfg = dict(dcode=S.dcode, gc_items=a.gc_items, gc_tokens=a.gc_tokens, memfit_pass=a.memfit_pass, stage=M8.STAGE)
    return hashlib.sha1(src.encode() + K.canon(cfg).encode()).hexdigest()[:12]


def step_key(S, a):
    print(f"M08_KEY {S.mcode} {S.dcode} {check_key(S, a)} math_ids={S.math_ids}", flush=True)


# ------------------------------------------------------------------------------------------------------ gpu_check
def step_gpu_check(S, a):
    """(0) the memfit_plan gate is read under THIS dcode (paged section required); row 6 thinking-off == the N row
    spec; (1) parity, greedy thinking-on on the MATH-train probe prompts (never a test id), cap gc_tokens, on paged35
    AND padded: zero push (resid (L, 0.0)) == the unpushed pinned row, token-identical; the frozen push changes >= 1
    row; (2) memfit of the steered plans (MATH cap 16,384 and GSM8K cap 32,768 shapes): R pinned pushed rows of the
    plan's L tokens (prompts L - 128, cap 128, stop ids off), at the plan's numbers, under r3's prompt rule off (the
    synthetic cap-length rows, as loopfix memfit): no error, peak_rows == R, no restart / park, polled footprint <=
    --memfit-pass, spike gate. -> gpu_check.json."""
    import gc
    import bc_mlx as M
    import sm_mlx as SM
    fr = frozen(a)
    cfg, v = fr["cfg"], fr["vec"]
    L, al = int(cfg["layer"]), float(cfg["alpha"])
    ga = gate_args(a)
    rep = dict(ok=False, check_key=check_key(S, a), dcode=S.dcode, frozen=cfg, checks={})
    env = LP.gate(S, ga, M8.LF_TASK)
    rep["checks"]["gate"] = dict(kinds=sorted(env), ok="paged" in env)
    probe = S.ids("probe")[:a.gc_items]
    rep["checks"]["row6_off_eq_N"] = dict(ok=all(M8.vstart_row(S, q, "test", cfg, False) == SMD.cfg_row(S, q, "test", cfg)
                                                 for q in probe))
    b = S.load()
    mx = b.mx
    pmax = max(len(S.prompt(q, True)) for q in probe)

    def capped(r):
        return M.RowSpec(**{**r.__dict__, "cap": int(a.gc_tokens), "temp": 0.0})
    toks = {}
    for eng in ("paged35", "padded_plain"):
        with on_engine(S, ga, pmax, force=eng) as var:
            groups = [[capped(S.row(q, "test", "gc_plain", thinking=True, stream="on", pinned=True)),
                       capped(S.row(q, "test", "gc_zero", thinking=True, stream="on", resid=(L, 0.0))),
                       capped(S.row(q, "test", "gc_push", thinking=True, stream="on", resid=(L, al)))] for q in probe]
            R = S.engine(vecs={L: v}).run(groups)
            toks[var] = {q: {r["cfg"]: list(r["token_ids"]) for r in R[q]} for q in probe}
            R0 = S.engine(vecs=None).run([[g[0]] for g in groups])      # no intervention installed (base-on's engine)
            for q in probe:
                toks[var][q]["gc_novec"] = [list(r["token_ids"]) for r in R0[q]][0]
        tk = toks[var]
        same = [tk[q]["gc_zero"] == tk[q]["gc_plain"] == tk[q]["gc_novec"] for q in probe]
        diff = [tk[q]["gc_push"] != tk[q]["gc_plain"] for q in probe]
        rep["checks"][f"parity_{var}"] = dict(zero_eq_unpushed=float(np.mean(same)), push_differs=float(np.mean(diff)),
                                              ok=all(same) and any(diff))
        gc.collect()
        mx.clear_cache()
    if "paged35" in toks and "none" in toks:
        fd = [MC.first_diff(toks["paged35"][q]["gc_push"], toks["none"][q]["gc_push"]) for q in probe]
        # rev 1.2 (audit S4): a GATE. The push acts on exactly the first generated token's logits; greedy, so the
        # pushed row's FIRST token must agree on both engines for every probe (a wrong-column paged push fails here;
        # bf16 noise after it is allowed)
        rep["checks"]["paged_vs_padded_push"] = dict(first_diff=fd, rule="first token equal on every probe",
                                                     ok=all(int(x) > 0 for x in fd))
    else:
        rep["checks"]["paged_vs_padded_push"] = dict(ok=False, why="both engines are needed")
    base_tok = list(S.prompt(probe[0], True))
    for tag, P, cap in (("math", max(len(S.prompt(q, True)) for q in S.ids("test")), int(M8.CAP_ON)),
                        ("gsm8k", gsm8k_on_pmax(a), int(M8.GSM_CAP_ON))):
        with on_engine(S, ga, P, force="paged35"):
            import ds_paged_q35_r3 as R3
            p = steer_plan_for(S, ga, P, cap)
            if p["problems"]:
                fail(f"memfit {tag}: the steered plan has problems {p['problems']}")
            n, Lr = int(p["max_rows"]), int(p["proof"]["L"])
            rows = []
            for i in range(n):
                src = base_tok[i % len(base_tok):] + base_tok[:i % len(base_tok)]
                t = (src * ((Lr - 128) // len(src) + 1))[:Lr - 128]
                rows.append([M.RowSpec(key=f"mem{i}|on", group=f"mem{i}", branch=0, tokens=list(t), n_prompt=len(t),
                                       stream="on", temp=0.0, top_p=1.0, top_k=20, cap=128, push=(0.0, None),
                                       thinking=True, meta=dict(qid=probe[i % len(probe)], cfg="mem",
                                                                resid=(L, al)))])
            S._presence_off = True
            e = S.engine(vecs={L: v}, max_rows=n, admit_rows=int(p["admit_rows"]), kv_budget=int(p["kv_budget"]),
                         fail_token_rows=int(p["kv_fail_token_rows"]))
            S._presence_off = False
            e.stop = set()
            LP.attach(e, p, f"memfit/steer_{tag}")
            M.reset_peak(mx)
            err = None
            with R3.prompt_rule_off("math500_08b memfit: synthetic cap-length rows"), \
                    LF.gap_poll(SM, mx, 0.25) as fp, LP.layer_eval(True):
                try:
                    e.run(rows)
                except RuntimeError as ex:
                    err = str(ex)[:300]
            mpk = LF.mlx_peak_gib(mx)
            sfail, non, sp, med = LF.spike_gate(mpk, fp.gaps)
            st = e.stats
            failed = (["error"] if err else []) + sfail
            if fp.peak_gib is None:
                failed.append("no_footprint")
            elif fp.peak_gib > a.memfit_pass:
                failed.append(f"peak {fp.peak_gib:.2f} > {a.memfit_pass}")
            if st.get("peak_rows") != n:
                failed.append(f"peak_rows {st.get('peak_rows')} != {n}")
            if st.get("restarts", 0) or st.get("parks", 0):
                failed.append(f"restarts {st.get('restarts')} parks {st.get('parks')} (the plan allows none)")
            rep["checks"][f"memfit_steer_{tag}"] = dict(
                ok=not failed, failed=failed, error=err, rows=n, L=Lr, plan=p, peak_footprint_gib=fp.peak_gib,
                mlx_peak_gib=None if mpk is None else round(mpk, 3), spike_gib=None if sp is None else round(sp, 3),
                nonmlx_gib=round(non, 3), peak_rows=st.get("peak_rows"), restarts=st.get("restarts"),
                parks=st.get("parks"), max_token_rows=st.get("max_token_rows"))
            print(f"M08_MEMFIT steer_{tag} rows {n} x {Lr} budget {p['kv_budget']} fail {p['kv_fail_token_rows']} "
                  f"peak_gib {fp.peak_gib} mlx_peak_gib {mpk} spike {sp} ok={not failed}"
                  + (f" failed {failed}" if failed else ""), flush=True)
            del e
            gc.collect()
            mx.clear_cache()
    rep["ok"] = all(x["ok"] for x in rep["checks"].values())
    SMM.archive(S.p("gpu_check.json"))
    K.write_json(S.p("gpu_check.json"), rep)
    for k, x in rep["checks"].items():
        print(f"M08_GPU {k} ok {x['ok']}", flush=True)
    print(f"M08_GPU_DONE ok {rep['ok']}", flush=True)
    if not rep["ok"]:
        fail(f"gpu_check failed ({S.p('gpu_check.json')})")


# ------------------------------------------------------------------------------------------------------ main
def step_smoke(a):
    if os.path.abspath(a.smoke_out_root) == os.path.abspath(a.out_root):
        fail("smoke out-root must differ from the main out-root")
    a.smoke_items = a.smoke_items or M8.SMOKE["items"]
    a.allow_rekey = True                                     # smoke: its own root, its own keys
    S = math_state(a, a.smoke_out_root)
    S.cpu_only = False
    a2 = copy.copy(a)
    a2.out_root = a.smoke_out_root
    step_math_off(S, a2)
    for w in ("eon", "von", "bon"):
        step_math_on(S, a2, w)
    S.cpu_only = True
    step_report(S, a2)
    if S.b is not None:                                      # one model in memory at a time: free the MATH state's
        import gc
        mx = S.b.mx
        S.b = None
        del S
        gc.collect()
        mx.clear_cache()
    step_gsm8k_von(a2, root=a.smoke_out_root)               # after every MATH pass: a GSM8K state resets the caps
    print("M08_SMOKE_DONE", flush=True)


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.plan_line_gib is not None and a.plan_line_gib > a.memfit_pass:
        fail(f"--plan-line-gib {a.plan_line_gib} > --memfit-pass {a.memfit_pass}")
    if a.plan_on_line_gib is not None and a.plan_on_line_gib > a.memfit_pass:
        fail(f"--plan-on-line-gib {a.plan_on_line_gib} > --memfit-pass {a.memfit_pass}")
    if a.smoke_items and a.step != "smoke":
        fail("--smoke-items is for --step smoke only")
    if a.step == "smoke":
        step_smoke(a)
        return 0
    if a.step == "gsm8k_von":
        step_gsm8k_von(a)
        return 0
    if a.step == "gsm8k_report":
        step_gsm8k_report(a)
        return 0
    S = math_state(a, a.out_root)
    S.cpu_only = a.step in CPU_STEPS
    if a.step in ("math_eon", "math_von", "math_bon"):
        step_math_on(S, a, a.step.split("_")[1])
    else:
        dict(key=step_key, plan=step_plan, gpu_check=step_gpu_check, math_off=step_math_off, report=step_report,
             report_early=step_report)[a.step](S, a)
    return 0


sys.modules.setdefault("m08", sys.modules[__name__])

if __name__ == "__main__":
    sys.exit(main())
