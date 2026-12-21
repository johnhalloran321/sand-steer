"""sand_math500_models (stage sand_math500_models): the MATH-500 levels 1-4 TRANSFER test of SAND for every sand_models
small model that has finished its GSM8K SAND run (smm_core docstring). Pure transfer: the FROZEN GSM8K val SAND pick of
that model; no fitting, no selection on MATH; no gradient training; no random baselines.

The model, its card settings (sampling, presence penalty, top_k, stop ids, thinking switch), its decoder, the memory
guard and the park / restart path are sand_models' OWN state class and engine (sand_models.make_state), so every
sand_models engine fix (rev 25's bounded park path included) carries over. This module only swaps the data (MATH-500
level 1-4 prompts, MATH grading), the caps, the passes and their admission order. sand_models files imported (read
only): scripts/sand_models/sand_models.py (build_parser, make_state, the state's load / render / row / store / engine),
sm_core.py (registry, set_caps, hashing, memory_estimate), sm_mlx.py (FootprintPoll, footprint_gib, active_gb),
sm_memguard.py (MemGuardMixin: added to the one unguarded engine, Qwen3-0.6B's). sand_math500: smath_core.py (grader,
SAND / DART-style derivation; via smm_core).

Steps (each its own process; logs/queue_sand_math500_models.sh runs them per model):
    key        CPU: "SMM_KEY <model> <decode key> <check key>" (writes nothing)
    order      CPU: the models whose GSM8K SAND run is complete, earliest first ("SMM_ORDER ..."), "SMM_SKIP" others
    freeze     CPU: the frozen GSM8K nudge -> <out>/<model>/frozen.json + frozen_vec.npz (never overwritten; a changed
               GSM8K pick fails loudly); weights must already be in the HF cache (no downloads); exit 3 = SKIP
    gpu_check  GPU gate: template / stop ids, zero nudge == plain draft (identical draft => SAND == thinking-off) and
               the frozen nudge changes rows, memory probes at the run's shapes (<= SMM_GATE_GIB footprint: 10.0 GiB since rev 4.6), decode speed
               -> gpu_check.json (+ the GPU-h estimate from the measured speeds)
    smoke      test + report on --smoke-items ids, own out-root
    test       the shared-prefill pass (off, plain, nudge; level-sorted) then the thinking-on pass (sorted by each
               question's thinking-off length); resumable per question
    report     CPU: off / on / SAND / DART-style (d2s and d2e-style) rows, paired CIs vs off and vs on, SAND - DART
    aggregate  CPU: every model's report -> <out-root>/aggregate.{json,md}

    python scripts/sand_math500_models/smm.py --step <step> --model <model> [--out-root outputs/sand_math500_models]
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import smm_core as K          # noqa: E402  (sets sys.path)
import sm_core as SMC         # noqa: E402  scripts/sand_models/sm_core.py
import smath_core as MC       # noqa: E402  scripts/sand_math500/smath_core.py
import bc_core as B           # noqa: E402
import tasks as T             # noqa: E402

DECODE_VERSION = 1
GB_TO_GIB = 1e9 / 2 ** 30
STEPS = ("key", "order", "freeze", "gpu_check", "smoke", "test", "report", "aggregate")
CPU_STEPS = ("key", "order", "freeze", "report", "aggregate")
OFF_CFG = dict(arm="off", name="off")
PLAIN_CFG = dict(arm="plain", name="plain")


def fail(msg):
    K.fail(msg)


# rev 4.6 (decision 2026-12-10: swap grew once a single job passed ~9.8-10.3 GB on this 16 GB Mac): THIS stage's
# memory lines, independent of sand_models' (its MAX_GIB stays the registry's sizing line): the gpu_check gate 10.0
# GiB, the in-process guard's hard line 10.5 (BC_MEM_FAIL) and soft line 9.5; memguard (12.5 + swap rule) unchanged.
# Speedup / safety knobs only: in no data, decode or run key (only gc_max_gib reaches the gpu_check key).
SMM_GATE_GIB, SMM_HARD_GIB, SMM_SOFT_GIB = 10.0, 10.5, 9.5


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--model", default=None, choices=sorted(SMC.MODELS))
    ap.add_argument("--models", default=" ".join(K.MODELS), help="order step: the candidate models")
    ap.add_argument("--out-root", default="outputs/sand_math500_models")
    ap.add_argument("--smoke-out-root", default="outputs/sand_math500_models_smoke")
    ap.add_argument("--sm-out-root", default=K.SM_OUT, help="sand_models outputs (GSM8K completion, frozen nudge)")
    ap.add_argument("--pair-dir", default=SMC.PAIR_DIR, help="sand_models' GSM8K pair (its state class checks it)")
    ap.add_argument("--fit-data", default="data/think/gsm8k/train.jsonl")
    ap.add_argument("--test-data", default="data/think/gsm8k/test.jsonl")
    ap.add_argument("--math500", default=K.MATH500_REL)
    ap.add_argument("--math-train", default=K.MATHTR_REL)
    ap.add_argument("--ids-file", default=os.path.join(K.LIVE, K.IDS_FILE_REL))
    ap.add_argument("--allow-rekey", action="store_true")
    g = ap.add_argument_group("decoder (the model's sand_models registry profile)")
    g.add_argument("--decoder-profile", default="main", choices=("main", "retry"))
    g.add_argument("--prefill-step", type=int, default=512)
    # rev 4 (decision 2026-12-09): the guard's soft / hard lines 10.5 / 11.5 GiB (were 9.5 / 10.5); speedup knobs
    g.add_argument("--mem-soft-gib", type=float, default=SMM_SOFT_GIB)      # rev 4.6: 9.5 (rev 4: SMC.SOFT_GIB)
    g.add_argument("--mem-hard-gib", type=float, default=SMM_HARD_GIB)      # rev 4.6: 10.5 (rev 4: SMC.HARD_GIB)
    g.add_argument("--mem-every", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--smoke-items", type=int, default=0)
    gc = ap.add_argument_group("gpu_check")
    gc.add_argument("--gc-items", type=int, default=K.N_GC_PROBE)
    gc.add_argument("--gc-tokens", type=int, default=64)
    gc.add_argument("--gc-max-gib", type=float, default=SMM_GATE_GIB)      # rev 4.6: 10.0 (was SMC.MAX_GIB 11.0)
    gc.add_argument("--gc-speed-tokens", type=int, default=256)
    gc.add_argument("--gc-on-tokens", type=int, default=2048)
    gc.add_argument("--gc-on-long-tokens", type=int, default=6144)
    return ap


# ------------------------------------------------------------------------------------------------------ state
class MathMixin:
    """Mixed in FRONT of the model's sand_models state class (St / GemmaGuardSt / MiniCPMSt / Q35CardSt): MATH data,
    caps, keys, passes. load(), render(), row(), store(), renderer(), model_key(), prompt() are the class's own."""

    def _math_init(self, a, out_root: str, main_root: str):
        self.ma = a
        self.caps = K.caps_for(self.m)
        SMC.set_caps(dict(off=self.caps["off"], on=self.caps["on"]))   # read by row() and the guard's floor
        if self.suffix != MC.SUFFIX:
            fail(f"{self.name}: prompt suffix differs from sand_math500's")
        if self.loop != MC.LOOP:
            fail(f"{self.name}: loop rule differs from sand_math500's")
        self.out = os.path.join(out_root, self.name)
        self.main_out = os.path.join(main_root, self.name)
        self._prompts, self._table_loaded = {}, False
        self._load_math(a)
        self.mcode = self._math_code_hash()

    def _load_math(self, a):
        for k, p in (("math500", a.math500), ("math_train", a.math_train)):
            if not os.path.exists(p) or K.file_sha1(p) != K.DATA_SHA1[k]:
                fail(f"{p} missing or not the pinned sand_math500 file (sha1 {K.DATA_SHA1[k]})")
        if K.file_sha1(a.ids_file) != K.IDS_FILE_SHA1:
            fail(f"{a.ids_file} differs from the pinned ids_seed0.json")
        ids = json.load(open(a.ids_file))
        self.level_of = K.read_levels(a.math500)
        test = K.level_ids(ids["test300"], self.level_of)
        if len(test) != K.N_IDS or K.ids_sha1(test) != K.IDS_L14_SHA1:
            fail(f"level 1-4 ids: {len(test)} / sha {K.ids_sha1(test)} != the pinned {K.N_IDS} / {K.IDS_L14_SHA1}")
        te = {it["id"]: dict(it, task=K.TASK) for it in T.load_items(K.TASK, a.math500, "test")}
        tr = {it["id"]: dict(it, task=K.TASK) for it in T.load_items(K.TASK, a.math_train, "fitval")}
        probe = list(ids["probe50"])
        if set(probe) & set(te) or not set(probe) <= set(tr):
            fail("probe50 ids are not MATH-train ids disjoint from MATH-500")
        self.items = {q: te[q] for q in test}
        self.items.update({q: tr[q] for q in probe[:K.N_GC_PROBE]})
        self.split_ids = dict(test=test, probe=probe[:K.N_GC_PROBE])

    def ids(self, split):
        ids = list(self.split_ids[split])
        return ids[:self.ma.smoke_items] if (self.ma.smoke_items and split == "test") else ids

    def _math_code_hash(self) -> str:
        """The stage's decode key: sand_models' own decode key for this model (St._code_hash: the engine files, the
        state's decode functions, the mlx-vlm version) + this module's decode functions by source + the decode
        constants. Admission ORDER (smm_core.pick_order / on_order) and decoder budgets are speedups: not in it."""
        import inspect
        srcs = [inspect.getsource(f) for f in (MathMixin.make_rec, MathMixin.pass_spec, MathMixin.run_pass,
                                               MathMixin.engine, MathMixin._table_path, pick_rows, on_rows_spec)]
        consts = dict(stage=K.STAGE, version=K.VERSION, caps=self.caps, levels=K.LEVELS, ids=K.IDS_L14_SHA1,
                      decode_version=DECODE_VERSION)
        import sm_memguard as MG                      # the guard added to Qwen3-0.6B's engine (all models: harmless)
        guard = open(MG.__file__, "rb").read()
        return hashlib.sha1((self.dcode + "".join(srcs) + K.canon(consts)).encode() + guard).hexdigest()[:12]

    def _table_path(self):
        allids = list(self.ids("test")) + list(self.split_ids["probe"])
        key = dict(code=self.mcode, model=self.model_key(), suffix=self.suffix, ids=allids)
        return self.p("prompts", f"prompts_{K.chash(key)}.json"), allids

    def make_rec(self, live):
        s = live.spec
        tok = self.b.tokenizer
        qid = s.meta["qid"]
        it = self.items[qid]
        return B.make_record(live.gen, live.finish, lambda ids: tok.decode(ids, skip_special_tokens=True), self.style,
                             s.thinking, it["gold"], self.loop, task=K.TASK, id=qid, cfg=s.meta["cfg"],
                             stream=s.stream, mode="on" if s.thinking else "off", n_dec=live.n_dec)

    def pass_spec(self, kind, split, **kw):
        ids = self.ids(split)
        return dict(stage=K.STAGE, version=K.VERSION, model_name=self.name, kind=kind, split=split, code=self.mcode,
                    model=self.model_key(), prompts=self.prompt_sha(split), ids=K.ids_sha1(ids), n=len(ids),
                    seed=self.seed, sampling=self.smp, caps=dict(off=self.caps["off"], on=self.caps["on"]),
                    stop=sorted(self.m["stop_ids"]), suffix=self.suffix, data=K.DATA_SHA1, loop=self.loop,
                    levels=list(K.LEVELS), smoke=self.ma.smoke_items, **kw)

    def engine(self, vecs=None, **kw):
        """The model's sand_models engine (its memory guard, park / restart path, presence penalty). Qwen3-0.6B's
        sand_models engine (St) has no in-process guard: it gets sm_memguard.MemGuardMixin here (same arguments as
        sand_models' guarded models: memguard's footprint, soft / hard lines, floor = one row at the cap)."""
        import sm_memguard as MG
        import sm_mlx as SM
        import sand_models as SMD
        own = next(c.__dict__["engine"] for c in type(self).__mro__ if c is not MathMixin and "engine" in c.__dict__)
        if own is not SMD.St.engine:                  # Q35CardSt / GemmaGuardSt / MiniCPMSt: already guarded
            e = super().engine(vecs=vecs, **kw)
            if not isinstance(e, MG.MemGuardMixin):
                fail(f"{self.name}: the sand_models engine {type(e).__name__} has no memory guard")
            return e
        base = SM.engine_class(self.m["family"])      # St.engine's class (sm_mlx.make_engine), + the guard
        G = type(f"Guarded{base.__name__}", (MG.MemGuardMixin, base), {})
        st = -(-SMC.state_bytes(self.m) // SMC.kv_token_bytes(self.m)) if SMC.state_bytes(self.m) else 0
        a = dict(max_rows=self.dec["max_rows"], kv_budget=self.dec["kv_budget"], admit_rows=self.dec["admit_rows"],
                 prefill_step=self.a.prefill_step, fail_token_rows=self.dec["kv_fail_token_rows"],
                 mem_soft_gib=self.a.mem_soft_gib, mem_hard_gib=self.a.mem_hard_gib, mem_every=self.a.mem_every,
                 min_budget=SMC._cap_round(self.caps["on"] + 512) + st)
        a.update(kw)
        return G(self.b, self.piece, sorted(self.m["stop_ids"]), self.seed, self.make_rec, vecs=vecs, **a)

    def run_pass(self, name, split, spec, groups_fn, order, vecs=None, narrow=False) -> Dict[str, Dict[str, dict]]:
        """Decode the questions of `order` not stored yet, admitted IN THAT ORDER (never re-sorted by prompt length);
        resume per question. -> {qid: {cfg: record}} over self.ids(split)."""
        store, path = self.store(name, split, spec)
        ids = self.ids(split)
        if sorted(order) != sorted(ids):
            fail(f"pass {split}/{name}: the admission order is not a permutation of the split")
        todo = [q for q in order if (q, 0) not in store.records]
        if todo and self.cpu_only:
            fail(f"pass {split}/{name}: {len(todo)} questions not stored ({path}); this CPU step never decodes")
        if todo and not store.records and not self.ma.allow_rekey:
            import glob
            sib = [f for f in glob.glob(self.p("gens", f"{split}_{name}_*.jsonl")) if f != path and
                   sum(1 for line in open(f) if line.strip()) > 1]
            if sib:
                fail(f"pass {split}/{name}: stores under another key exist ({sorted(os.path.basename(f) for f in sib)}) "
                     f"and this key has none: pass --allow-rekey to decode it anew")
        if todo:
            self.load()
            groups = groups_fn(todo)
            if len({r.top_k for g in groups for r in g}) > 1:
                fail(f"pass {split}/{name} mixes top_k values (one batch needs one top_k)")
            nr = min(int(self.m.get("on_rows", self.dec["max_rows"])), self.dec["max_rows"])
            eng = self.engine(vecs=vecs, **(dict(max_rows=nr, admit_rows=min(nr, self.dec["admit_rows"])) if narrow
                                            else {}))
            t0, n0 = time.time(), len(store.records)

            def done(gid, recs, events):
                store.append([dict(id=gid, sample=0, recs={r["cfg"]: r for r in recs})])
                n = len(store.records) - n0
                if n % 16 == 0 or n == len(todo):
                    print(f"SMM_GEN {self.name} {split}/{name} {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
            meta_p = path[:-len(".jsonl")] + ".meta.json"
            partial = True
            try:
                eng.run(groups, on_group_done=done)
                partial = False
            finally:                                  # an aborted attempt's work is counted too (report "all decodes")
                st = eng.stats
                meta = json.load(open(meta_p)) if os.path.exists(meta_p) else dict(runs=[])
                meta["runs"].append(dict({k: v for k, v in st.items() if isinstance(v, (int, float, str, bool))},
                                         questions=len(todo), stored=len(store.records) - n0, partial=partial,
                                         time=time.strftime("%F %T"), decoder=self.dec,
                                         profile=self.a.decoder_profile))
                K.write_json(meta_p, meta)
            print(f"SMM_PASS {self.name} {split}/{name} questions {len(todo)} wall {st['wall']:.0f}s tok/s "
                  f"{st['decode_tokens'] / max(st['wall'], 1e-9):.0f} peak_rows {st['peak_rows']} parks {st['parks']} "
                  f"restarts {st.get('restarts', 0)} restart_tokens {st.get('restart_tokens', 0)} footprint_max_gib "
                  f"{st.get('footprint_max_gib', 'na')} mem_shrinks {st.get('mem_shrinks', 0)}", flush=True)
        miss = [q for q in ids if (q, 0) not in store.records]
        if miss:
            fail(f"pass {split}/{name}: {len(miss)} questions missing after the run")
        return {q: store.records[(q, 0)]["recs"] for q in ids}


def make_state(a, out_root: Optional[str] = None):
    """sand_models' own state for the model (sand_models.make_state: its registry class, card sampling, decoder
    profile, guard arguments), re-classed with MathMixin in front."""
    import sand_models as SMD               # scripts/sand_models/sand_models.py
    if not a.model:
        fail("--model is required for this step")
    if a.model not in K.MODELS:
        fail(f"{a.model} is not one of this stage's models {K.MODELS}")
    root = out_root or a.out_root
    argv = ["--step", "key", "--model", a.model, "--out-root", root, "--pair-dir", a.pair_dir, "--fit-data", a.fit_data,
            "--test-data", a.test_data, "--decoder-profile", a.decoder_profile, "--prefill-step", str(a.prefill_step),
            "--mem-soft-gib", str(a.mem_soft_gib), "--mem-hard-gib", str(a.mem_hard_gib), "--mem-every",
            str(a.mem_every), "--n-boot", str(a.n_boot)]
    sa = SMD.build_parser().parse_args(argv)
    S = SMD.make_state(sa, out_root=root)
    base = type(S)
    S.__class__ = type(f"Math{base.__name__}", (MathMixin, base), {})
    S._math_init(a, root, a.out_root)
    return S


# ------------------------------------------------------------------------------------------------------ nudge
def load_frozen(S) -> dict:
    """The frozen GSM8K nudge of this model (<main out>/<model>/frozen.json + frozen_vec.npz, written by `freeze`)."""
    p, pv = os.path.join(S.main_out, "frozen.json"), os.path.join(S.main_out, "frozen_vec.npz")
    if not (os.path.exists(p) and os.path.exists(pv)):
        fail(f"{p} missing: run --step freeze first")
    fr = json.load(open(p))
    v = np.asarray(np.load(pv)["v"], np.float32)
    cfg = fr["cfg"]
    if fr.get("model") != S.name or MC.vec_sha(v) != cfg["vec_sha"] or v.shape != (int(S.m["hidden"]),):
        fail(f"{pv}: vector sha {MC.vec_sha(v)} / shape {v.shape} != the frozen {cfg['vec_sha']} ({S.m['hidden']})")
    return dict(cfg=cfg, vec=v, info=fr.get("info", {}))


def step_freeze(a) -> int:
    if not a.model:
        fail("--model is required")
    try:
        f = K.gsm8k_freeze(a.sm_out_root, a.model)
    except K.NotReady as e:
        print(f"SMM_SKIP {a.model}: GSM8K SAND run not complete / not transferable: {e}", flush=True)
        return 3
    _require_cached(SMC.model(a.model)["repo"])
    od = os.path.join(a.out_root, a.model)
    p, pv = os.path.join(od, "frozen.json"), os.path.join(od, "frozen_vec.npz")
    if os.path.exists(p) or os.path.exists(pv):
        if not (os.path.exists(p) and os.path.exists(pv)):
            fail(f"{od}: half a freeze (frozen.json / frozen_vec.npz); refusing to overwrite either")
        old = json.load(open(p))
        ov = np.asarray(np.load(pv)["v"], np.float32)
        if old["cfg"] != f["cfg"] or MC.vec_sha(ov) != f["cfg"]["vec_sha"]:
            fail(f"{a.model}: the GSM8K SAND pick {f['cfg']['name']} ({f['cfg']['vec_sha']}) differs from the frozen "
                 f"{old['cfg']['name']} ({old['cfg']['vec_sha']}): never overwritten; the user decides")
        print(f"SMM_FROZEN {a.model} {f['cfg']['name']} vec {f['cfg']['vec_sha']} (unchanged)", flush=True)
        return 0
    os.makedirs(od, exist_ok=True)
    np.savez(pv + ".tmp.npz", v=f["vec"])
    os.replace(pv + ".tmp.npz", pv)
    K.write_json(p, dict(model=a.model, cfg=f["cfg"], info=f["info"], frozen_at=time.strftime("%F %T")))
    print(f"SMM_FROZEN {a.model} {f['cfg']['name']} layer {f['cfg']['layer']} alpha {f['cfg']['alpha']:.4f} vec "
          f"{f['cfg']['vec_sha']} label {f['info'].get('label')}", flush=True)
    return 0


def _require_cached(repo: str) -> None:
    """No downloads in this stage: the snapshot and every weight file must already be in the HF cache."""
    try:
        from huggingface_hub import snapshot_download
        d = snapshot_download(repo, allow_patterns=["*.json", "*.jinja", "*.safetensors"], local_files_only=True)
    except Exception as e:                  # noqa: BLE001
        fail(f"{repo} is not in the HF cache ({type(e).__name__}); this stage never downloads")
    ix = os.path.join(d, "model.safetensors.index.json")
    files = sorted(set(json.load(open(ix))["weight_map"].values())) if os.path.exists(ix) else \
        [f for f in os.listdir(d) if f.endswith(".safetensors")]
    miss = [f for f in files if not os.path.exists(os.path.join(d, f)) or os.path.getsize(os.path.join(d, f)) == 0]
    if not files or miss:
        fail(f"{repo}: weight files missing from the HF cache {miss or '(none)'}; this stage never downloads")


# ------------------------------------------------------------------------------------------------------ passes
def pick_rows(S, q: str, cfg: dict):
    """One group per question, ONE shared prefill: thinking-off (b0), the plain second off sample (stream nudge,
    pinned: v = 0) and the frozen nudge row (stream nudge, alpha * v at the pick's layer on the answer-start column)."""
    return [S.row(q, "test", "off", stream="b0"), S.row(q, "test", "plain", stream="nudge", pinned=True),
            S.row(q, "test", cfg["name"], stream="nudge", resid=(int(cfg["layer"]), float(cfg["alpha"])))]


def on_rows_spec(S, q: str):
    return [S.row(q, "test", "on", thinking=True, stream="on")]


def pick_pass(S, fr: dict):
    cfg = fr["cfg"]
    spec = S.pass_spec("pick", "test", grid=[OFF_CFG, PLAIN_CFG, cfg])
    order = K.pick_order(S.ids("test"), S.level_of)
    return S.run_pass("pick", "test", spec, lambda qids: [pick_rows(S, q, cfg) for q in qids], order,
                      vecs={int(cfg["layer"]): fr["vec"]})


def on_pass(S, P: Dict[str, Dict[str, dict]]):
    spec = S.pass_spec("base_on", "test", cfg="on")
    off_len = {q: int(P[q]["off"]["n_gen"]) for q in P}
    order = K.on_order(S.ids("test"), off_len, S.level_of)
    return S.run_pass("base_on", "test", spec, lambda qids: [on_rows_spec(S, q) for q in qids], order, narrow=True)


def step_test(S):
    fr = load_frozen(S)
    P = pick_pass(S, fr)
    on_pass(S, P)
    print(f"SMM_TEST {S.name} stored {len(S.ids('test'))} questions (pick + on)", flush=True)


# ------------------------------------------------------------------------------------------------------ report
GRADER_LABEL = ("Hendrycks is_equiv (strict); not comparable to Math-Verify / PRM800K-graded MATH-500 numbers "
                "(published MATH-500 accuracies mostly use sympy-backed equivalence)")     # = sand_math500's label


def _pass_totals(S, name: str, spec: dict) -> dict:
    p = S.store(name, "test", spec)[1][:-len(".jsonl")] + ".meta.json"
    runs = json.load(open(p))["runs"] if os.path.exists(p) else []
    return dict(runs=len(runs), partial_runs=int(sum(bool(r.get("partial")) for r in runs)), decode_tokens=int(sum(r.get("decode_tokens", 0) for r in runs)),
                restart_tokens=int(sum(r.get("restart_tokens", 0) for r in runs)),
                wall_s=round(float(sum(r.get("wall", 0.0) for r in runs)), 1),
                parks=int(sum(r.get("parks", 0) for r in runs)), restarts=int(sum(r.get("restarts", 0) for r in runs)))


def step_report(S):
    fr = load_frozen(S)
    P = pick_pass(S, fr)
    ON = on_pass(S, P)
    ids = S.ids("test")
    gold = {q: S.items[q]["gold"] for q in ids}
    d = K.derive(ids, gold, P, ON, fr["cfg"]["name"], n_boot=S.ma.n_boot)
    tot = dict(pick=_pass_totals(S, "pick", S.pass_spec("pick", "test", grid=[OFF_CFG, PLAIN_CFG, fr["cfg"]])),
               on=_pass_totals(S, "base_on", S.pass_spec("base_on", "test", cfg="on")))
    tot["all_decodes"] = tot["pick"]["decode_tokens"] + tot["on"]["decode_tokens"]
    lv = {k: sum(S.level_of[q] == k for q in ids) for k in K.LEVELS}
    out = dict(stage=K.STAGE, model=S.name, repo=S.m["repo"], n=len(ids), levels=list(K.LEVELS), level_counts=lv,
               ids_sha1=K.ids_sha1(ids), caps=S.caps, sampling=S.smp,
               settings_label=S.m.get("settings_label") or "the model card's settings (as sand_models)", frozen=dict(cfg=fr["cfg"], info=fr["info"]),
               decode_key=S.mcode, sand_models_decode_key=S.dcode, smoke=S.ma.smoke_items,
               headline=d["rows"], sand_vs_dart=d["sand_vs_dart"], graders=d["graders"], health=d["health"],
               pass_totals=tot,
               grader=dict(primary="hendrycks/math is_equiv (vendored, MIT)", secondary="scripts/think/tasks.py math500",
                           label=GRADER_LABEL))
    for f in ("sand_math500_models.json", "summary.md"):
        archive(S.p(f))
    K.write_json(S.p("sand_math500_models.json"), out)
    with open(S.p("summary.md"), "w") as f:
        f.write(summary_md(out))
    for r in d["rows"]:
        print(f"SMM_TEST_ROW {S.name} {r['name']} acc {r['acc']:.3f} vs_off {r['diff']:+.3f} vs_on "
              f"{r['vs_on']['diff']:+.3f} tok {r['tokens']['mean']:.0f}", flush=True)
    h = d["health"]
    print(f"SMM_HEALTH {S.name} thinking-on cap {S.caps['on']} on_cap_rate {h['on_cap_rate']:.3f} think_closed "
          f"{h['on_think_closed']:.3f} off_cap_rate {h['off_cap_rate']:.3f} caps_source {S.caps['source']}", flush=True)
    print(f"SMM_REPORT {S.p('summary.md')}", flush=True)


def summary_md(o: dict) -> str:
    c = o["frozen"]["cfg"]
    i = o["frozen"]["info"]
    L = [f"# sand_math500_models: {o['model']} MATH-500 levels 1-4 transfer test of SAND (n {o['n']})", "",
         f"**MATH-500 accuracy: {o['grader']['label']}.** Every cell uses the same scorer.", "",
         f"Weights `{o['repo']}`. Levels 1-4 only (level counts {json.dumps(o['level_counts'])}); level 5 is not decoded. "
         f"Frozen GSM8K val SAND pick `{c['name']}` (layer {c['layer']}, alpha {c['alpha']:.4f}, vector sha "
         f"{c['vec_sha']}; {i.get('label')}); no fitting / selection on MATH. Caps: thinking-off {o['caps']['off']}, "
         f"thinking-on {o['caps']['on']} ({o['caps']['source']}). Sampling = {o.get('settings_label')}, exactly as sand_models runs it: "
         f"{json.dumps(o['sampling'])}. Paired item bootstrap 95% CIs (10k, seed 0). d2s = the drafts agree iff the "
         "boxed strings are equal (PRIMARY); d2e-style = agree iff the checker says they are equivalent. Tokens per "
         "the cascade: thinking-off + draft (+ thinking-on where the drafts disagree); thinking-on was decoded for "
         "every question (reference row, paired SAND - on).", "", K.HDR]
    L += [K.row_md(r) for r in o["headline"]]
    L += ["", "SAND - DART-style (paired): " + "; ".join(
        f"{x['name']} {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] gains {x['gains']} losses {x['losses']}"
        for x in o["sand_vs_dart"]), "",
          f"Health: thinking-on cap-hit rate {o['health']['on_cap_rate']:.3f} at cap {o['caps']['on']}"
          + (f" (BELOW the card's recommended {o['caps']['card_caps'].get('on')}: user decision 2026-12-08)"
             if o["caps"].get("card_caps") else "") +
          f", think-closed {o['health']['on_think_closed']:.3f}, "
          f"thinking-off cap rate {o['health']['off_cap_rate']:.3f}.", "",
          f"Secondary scorer (tasks.py) acc: {json.dumps({k: round(v, 3) for k, v in o['graders']['secondary_tasks_scorer_acc'].items()})}; "
          f"grader agreement {o['graders']['grader_agreement']:.3f}.", "",
          f"All decodes (engine tokens incl. restarted work): pick pass {o['pass_totals']['pick']['decode_tokens']} "
          f"({o['pass_totals']['pick']['wall_s']:.0f} s), thinking-on pass {o['pass_totals']['on']['decode_tokens']} "
          f"({o['pass_totals']['on']['wall_s']:.0f} s); restart tokens {o['pass_totals']['pick']['restart_tokens'] + o['pass_totals']['on']['restart_tokens']}.",
          "", f"GSM8K (sand_models test, same pick): SAND acc {i.get('gsm8k_sand_acc')}, diff vs off "
          f"{i.get('gsm8k_sand_diff')}.", ""]
    return "\n".join(L)


def step_aggregate(a):
    rows = []
    for m in K.MODELS:
        p = os.path.join(a.out_root, m, "sand_math500_models.json")
        if os.path.exists(p):
            o = json.load(open(p))
            if not o.get("smoke"):
                rows.append(o)
    out = dict(models=[o["model"] for o in rows], reports=[dict(model=o["model"], n=o["n"], pick=o["frozen"]["cfg"]["name"],
                                                               headline=o["headline"], sand_vs_dart=o["sand_vs_dart"])
                                                          for o in rows])
    os.makedirs(a.out_root, exist_ok=True)
    for f in ("aggregate.json", "aggregate.md"):
        archive(os.path.join(a.out_root, f))
    K.write_json(os.path.join(a.out_root, "aggregate.json"), out)
    L = ["# sand_math500_models: MATH-500 levels 1-4, every finished model", "", K.HDR.replace("| row |", "| model / row |")]
    for o in rows:
        for r in o["headline"]:
            if r["name"].startswith(("thinking-off", "thinking-on", "SAND (d2s", "DART-style (d2s")):
                L.append(K.row_md(dict(r, name=f"{o['model']}: {r['name']}")))
    with open(os.path.join(a.out_root, "aggregate.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"SMM_AGGREGATE {os.path.join(a.out_root, 'aggregate.md')} models {out['models']}", flush=True)


def archive(path: str) -> Optional[str]:
    """Never overwrite an output: move the old file aside with its mtime stamp."""
    if not os.path.exists(path):
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(path)))
    base, ext = os.path.splitext(path)
    dst, n = f"{base}.{stamp}{ext}", 1
    while os.path.exists(dst):
        dst, n = f"{base}.{stamp}.{n}{ext}", n + 1
    os.replace(path, dst)
    return dst


# ------------------------------------------------------------------------------------------------------ gpu_check
def _probe_mem(S, name: str, rows, eng_kw=None) -> dict:
    """sand_models' memory-probe measurement (gpu_check (5)): the polled `footprint -f bytes` peak of this process,
    the MLX high-water mark plus the non-MLX overhead measured after clear_cache, and MLX peak + floor; gate = max."""
    import mlx.core as mx
    import bc_mlx as M
    import sm_mlx as SM
    mx.clear_cache()
    fb, ab = SM.footprint_gib(), SM.active_gb(mx) * GB_TO_GIB
    base = (fb - ab) if fb is not None else None
    M.reset_peak(mx)
    eng = S.engine(**(eng_kw or {}))
    eng.stop = set()               # rev 4.3: stop ids OFF on the probe engine: every row grows to its planned cap
    t0 = time.time()
    with SM.FootprintPoll(0.25) as fpp:
        eng.run([rows])
    pk = M.peak_gb(mx) * GB_TO_GIB
    terms = dict(polled_footprint_peak_gib=fpp.peak_gib, mlx_peak_plus_base_gib=(pk + base) if base is not None else None,
                 mlx_peak_plus_floor_gib=pk + SMC.MLX_FLOOR_GIB)
    gate = max(v for v in terms.values() if v is not None)
    mx.clear_cache()
    return dict(rows=len(rows), mlx_peak_gib=round(pk, 3), gate_terms={k: (None if v is None else round(v, 3))
                                                                         for k, v in terms.items()},
                gate_gib=round(gate, 3), footprint_tool_ok=fpp.peak_gib is not None and base is not None,
                max_alloc_token_rows=eng.stats.get("max_alloc_token_rows", eng.stats["max_token_rows"]),
                restarts=eng.stats.get("restarts", 0), parks=eng.stats["parks"], wall=round(time.time() - t0, 1),
                stops_off=True, guard={k: v for k, v in eng.stats.items() if k.startswith("mem_")})


def pool_tokens_of(e) -> int:
    """rev 4.6.1 (audit b): the paged pool as allocated: NB = ceil(paged_pool_tokens / block) blocks x block tokens
    (qwen3-0.6b main: ceil(46,096 / 32) x 32 = 46,112)."""
    bs = int(e.paged_bs)
    return -(-int(e.paged_pool_tokens) // bs) * bs


def profile_fits(S, pool_tokens=None) -> dict:
    """rev 4.6 (review M1 / M2): the profile that RUNS must fit this stage's gate under sand_models' calibrated model
    (SMC.mem_peak; inside decode_speed's Qwen3.5 profile switch it reads that switch). On the PAGED engine the KV is one
    preallocated pool (ds_paged: kv_budget + 2 x max_rows x block token-rows), so the bound is taken at the pool, not
    at the fail line. Uncalibrated models (no MEM_CAL entry) are recorded, not judged. A profile over the line FAILS
    gpu_check loudly (e.g. Qwen3-0.6B without DS_SPEEDUPS=paged: 10.70 GiB; a sand_models profile not yet re-sized to
    10.0: apply sand_models rev 32.3)."""
    d = dict(S.dec) if pool_tokens is None else dict(S.dec, kv_fail_token_rows=int(pool_tokens))
    pk = SMC.mem_peak(S.name, S.a.decoder_profile, d)
    return dict(units="GiB", basis="paged pool" if pool_tokens else "fail line", tokens=d["kv_fail_token_rows"],
                predicted_gib=None if pk is None else round(pk, 3), line=S.ma.gc_max_gib,
                ok=pk is None or pk <= S.ma.gc_max_gib + 1e-9)


def step_gpu_check(S):
    import bc_mlx as M
    t_start = time.time()
    b = S.load()
    fr = load_frozen(S)
    cfg, v = fr["cfg"], fr["vec"]
    L, al = int(cfg["layer"]), float(cfg["alpha"])
    rep = dict(ok=False, model=S.name, check_key=check_key(S), decoder=S.dec, profile=S.a.decoder_profile,
               caps=S.caps, estimate=SMC.memory_estimate(S.name, S.a.decoder_profile, S.dec), checks={})
    # rev 4.6.1 (audit M1): the profile must fit the gate BEFORE any probe decodes: build the engine that runs (the
    # launcher may have swapped in the paged engine), judge it, and stop loudly if it does not fit
    e0 = S.engine()
    paged = bool(getattr(e0, "paged_bs", None))
    rep["checks"]["profile_fits"] = profile_fits(S, pool_tokens_of(e0) if paged else None)
    if not rep["checks"]["profile_fits"]["ok"]:
        if hasattr(S, "p"):                            # review S2: archived like the normal path
            archive(S.p("gpu_check.json"))
            K.write_json(S.p("gpu_check.json"), rep)
        fail(f"{S.name}: profile does not fit the {S.ma.gc_max_gib} GiB gate before any probe: "
             f"{rep['checks']['profile_fits']} (re-size it: sand_models 32.3; Qwen3-0.6B needs DS_SPEEDUPS=paged)")
    if not 1 <= S.ma.gc_items <= K.N_GC_PROBE:
        fail(f"--gc-items must be 1..{K.N_GC_PROBE} (the tabled MATH-train probe prompts)")
    ids = S.ids("probe")[:S.ma.gc_items]                 # MATH-TRAIN problems: no test id is decoded here
    n = S.ma.gc_tokens
    # (0) template / stop ids of the LOADED model (the state's load() refused any mismatch; recorded)
    offp, onp = S.prompt(ids[0], False), S.prompt(ids[0], True)
    rep["checks"]["template_stop"] = dict(stop=sorted(int(x) for x in b.stop_tokens), rendered=S.rendered,
                                          off_len=len(offp), on_len=len(onp),
                                          ok=sorted(int(x) for x in b.stop_tokens) == sorted(S.m["stop_ids"])
                                          and offp != onp)
    # (1) zero nudge == the plain draft (same stream nudge, same batch: token-identical), so SAND with an identical
    # second draft IS thinking-off's answer; the frozen nudge changes at least one row (it is applied)
    def cap(r, k):                                     # greedy: a nudge effect is not hidden by sampling noise
        return M.RowSpec(**{**r.__dict__, "cap": k, "temp": 0.0})
    groups = [[cap(S.row(q, "test", "gc_plain", stream="nudge", pinned=True), n),
               cap(S.row(q, "test", "gc_zero", stream="nudge", resid=(L, 0.0)), n),
               cap(S.row(q, "test", "gc_nudge", stream="nudge", resid=(L, al)), n)] for q in ids]
    R = S.engine(vecs={L: v}).run(groups)
    tk = {q: {r["cfg"]: r["token_ids"] for r in R[q]} for q in ids}
    same = [tk[q]["gc_plain"] == tk[q]["gc_zero"] for q in ids]
    diff = [tk[q]["gc_plain"] != tk[q]["gc_nudge"] for q in ids]
    rep["checks"]["zero_nudge_eq_plain_and_nudge_applied"] = dict(identical=float(np.mean(same)),
                                                                  nudge_differs=float(np.mean(diff)),
                                                                  ok=all(same) and any(diff))
    # (2) memory probes at this run's shapes (pinned rows: no parking, the allocation is the measured one)
    st_tok = int(e0.d["state_tok"]) if hasattr(e0, "d") else 0
    fail_tr = int(S.dec["kv_fail_token_rows"])
    pr = S.prompt(ids[0], False)
    mem = {}

    def probe_rows(tag, k, length, extra):
        fill = (pr * (length // len(pr) + 1))[:length]
        out = []
        for j in range(k):
            r = S.row(ids[0], "test", f"{tag}{j}", stream=f"m{j}", pinned=True)
            out.append(M.RowSpec(**{**r.__dict__, "tokens": fill, "n_prompt": len(pr), "cap": length + extra,
                                    "key": f"m|{tag}|{j}", "group": f"m|{tag}", "meta": dict(r.meta)}))
        return out
    nr = min(int(S.m.get("on_rows", S.dec["max_rows"])), S.dec["max_rows"])
    k_on = max(1, min(nr, int(0.97 * fail_tr // (SMC._cap_round(S.caps["on"] + 256) + st_tok))))
    mem["on_rows_at_cap"] = _probe_mem(S, "on", probe_rows("on", k_on, max(16, S.caps["on"] - 64), 64),
                                       dict(max_rows=nr, admit_rows=nr))
    # rev 4.3: the growth probe is sized from the profile (smm_core.grow_plan): >= 0.75 of the fail line by construction,
    # never past it (pinned rows, RestartMixin's projected-growth restart), stop ids off (_probe_mem)
    # rev 4.5: the plan follows the allocation rule of the engine that RUNS (decode_speed's launcher may have swapped in
    # the paged KV engine: ds_paged.PagedKVMixin sets paged_bs / paged_pool_tokens)
    rule = "paged" if paged else ("q35" if S.m["family"] == "qwen3.5" else "aligned")
    try:
        plan = K.grow_plan(fail_tr, int(S.dec["max_rows"]), st_tok, n_prompt=len(pr), slot_rule=rule,
                           kv_budget=int(S.dec["kv_budget"]), block=int(getattr(e0, "paged_bs", None) or K.PAGED_BS),
                           pool_tokens=getattr(e0, "paged_pool_tokens", None))
    except ValueError as x:
        fail(f"{S.name}: growth-probe plan: {x}")
    if not plan["ok"]:
        fail(f"{S.name}: growth-probe plan passes the fail line {plan}")
    fill = (pr * (plan["fill_len"] // len(pr) + 1))[:plan["fill_len"]]
    grow = []
    for j in range(plan["rows"]):
        r = S.row(ids[0], "test", f"grow{j}", stream=f"m{j}", pinned=True)
        grow.append(M.RowSpec(**{**r.__dict__, "tokens": fill, "n_prompt": plan["n_prompt"], "cap": plan["cap"],
                                 "key": f"m|grow|{j}", "group": "m|grow", "meta": dict(r.meta)}))
    mem["max_rows_growth_at_fail_line"] = dict(_probe_mem(S, "grow", grow), plan=plan)
    reach = max(x["max_alloc_token_rows"] for x in mem.values()) / float(fail_tr)
    over = [k for k, x in mem.items() if x["max_alloc_token_rows"] > fail_tr and x["rows"] > 1]
    rep["checks"]["memory"] = dict(probes=mem, fail_line_reached=round(reach, 3), over_fail_line=over,
                                   rule=f"gate_gib <= {S.ma.gc_max_gib} GiB per probe, footprint tool readings, "
                                        f"reach >= {K.COVER_MIN} of the fail line, no multi-row allocation past it",
                                   ok=all(x["gate_gib"] <= S.ma.gc_max_gib and x["footprint_tool_ok"]
                                          for x in mem.values()) and reach >= K.COVER_MIN and not over)
    # (3) decode speed in the pass shapes -> the GPU-h estimate
    qs = (ids * 16)[:max(1, S.dec["max_rows"] // 3)]
    spd_groups = [[M.RowSpec(**{**r.__dict__, "cap": S.ma.gc_speed_tokens, "group": f"spd{j}",
                                "key": f"spd{j}|{r.meta['cfg']}"}) for r in pick_rows(S, q, cfg)]
                  for j, q in enumerate(qs)]
    eng = S.engine(vecs={L: v})
    eng.run(spd_groups)
    spd = dict(pick=dict(tok_s=eng.stats["decode_tokens"] / max(eng.stats["wall"], 1e-9), rows=3 * len(qs)))
    for nm, k, capn in (("on_rows", nr, S.ma.gc_on_tokens), ("on_1row_long", 1, S.ma.gc_on_long_tokens)):
        rows = [[M.RowSpec(**{**on_rows_spec(S, q)[0].__dict__, "cap": capn, "group": f"spdon{nm}{j}",
                              "key": f"spdon{nm}{j}"})] for j, q in enumerate((ids * 16)[:k])]
        eng = S.engine(max_rows=nr, admit_rows=nr)
        eng.run(rows)
        spd[nm] = dict(tok_s=eng.stats["decode_tokens"] / max(eng.stats["wall"], 1e-9), rows=k, cap=capn,
                       decode_tokens=eng.stats["decode_tokens"], wall=eng.stats["wall"])
    rep["checks"]["speed"] = dict(spd, ok=True)
    rep["gpu_h_estimate"] = dict(K.gpu_h(K.N_IDS, spd["pick"]["tok_s"], spd["on_rows"]["tok_s"]),
                                 basis="this gpu_check's speeds x the Qwen3-1.7B real-pass ratios; Qwen3-1.7B "
                                       "level 1-4 token means (smm_core.REF_TOK)",
                                 scope="PREDICTED hours of the model's TEST step (213 ids: pick + thinking-on pass) "
                                       "+ fixed_h 0.5 for gpu_check + smoke; NOT this gpu_check's wall clock")
    rep["gpu_check_wall_s"] = round(time.time() - t_start, 1)          # rev 4.3: the measured wall clock
    rep["ok"] = all(x["ok"] for x in rep["checks"].values())
    archive(S.p("gpu_check.json"))
    K.write_json(S.p("gpu_check.json"), rep)
    for k, x in rep["checks"].items():
        print(f"SMM_GPU {S.name} {k} ok {x['ok']}", flush=True)
    print(f"SMM_GPU_DONE {S.name} ok {rep['ok']} predicted_test_gpu_h {rep['gpu_h_estimate']['total_h']} "
          f"gpu_check_wall_h {rep['gpu_check_wall_s'] / 3600:.2f}", flush=True)
    if not rep["ok"]:
        fail(f"gpu_check failed for {S.name} ({S.p('gpu_check.json')})")


def check_key(S) -> str:
    """The identity of the GPU check: its criteria code, the decode key, the decoder profile and the check args."""
    import inspect
    src = "".join(inspect.getsource(f) for f in (step_gpu_check, _probe_mem, pick_rows, on_rows_spec, profile_fits, pool_tokens_of,
                                                  SMC.memory_estimate, K.grow_plan))
    gc = {k: v for k, v in sorted(vars(S.ma).items()) if k.startswith("gc_")}
    cfg = dict(mcode=S.mcode, dec=S.dec, on_rows=S.m.get("on_rows"), gc=gc, caps=S.caps,
               consts=dict(MAX_GIB=SMC.MAX_GIB, MLX_FLOOR_GIB=SMC.MLX_FLOOR_GIB, GROW_SLOTS=K.GROW_SLOTS,
                           COVER_MIN=K.COVER_MIN, COVER_TARGET=K.COVER_TARGET, PAGED_BS=K.PAGED_BS))
    return hashlib.sha1(src.encode() + K.canon(cfg).encode()).hexdigest()[:12]


# ------------------------------------------------------------------------------------------------------ main
def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.smoke_items and a.step != "smoke":
        fail("--smoke-items is for --step smoke only (its own out-root)")
    if a.step == "order":
        o = K.completed_order(a.sm_out_root, a.models.split())
        for m, why in o["skip"].items():
            print(f"SMM_SKIP {m}: {why}", flush=True)
        print("SMM_ORDER " + " ".join(o["order"]), flush=True)
        return 0
    if a.step == "freeze":
        return step_freeze(a)
    if a.step == "aggregate":
        step_aggregate(a)
        return 0
    if a.step == "smoke":
        if os.path.abspath(a.smoke_out_root) == os.path.abspath(a.out_root):
            fail("smoke out-root must differ from the main out-root")
        a.smoke_items = a.smoke_items or K.SMOKE_ITEMS
        S = make_state(a, out_root=a.smoke_out_root)
        S.cpu_only = False
        step_test(S)
        step_report(S)
        print(f"SMM_SMOKE_DONE {S.name}", flush=True)
        return 0
    S = make_state(a)
    if a.step == "key":
        print(f"SMM_KEY {S.name} {S.mcode} {check_key(S)}", flush=True)
        return 0
    S.cpu_only = a.step in CPU_STEPS
    {"gpu_check": step_gpu_check, "test": step_test, "report": step_report}[a.step](S)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SMC.SandFail as e:              # a sand_models state refusal: re-labelled loudly for the queue
        print(f"SMM_FAIL {e}", flush=True)
        sys.exit(1)
