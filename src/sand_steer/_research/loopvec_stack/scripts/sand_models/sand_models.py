"""sand_models (stage sand_models): SAND (steerable activation nudge decoding, "d2s") on other Qwen models -- Qwen3-4B
(main), Qwen3-0.6B (scale point), Qwen3.5-4B (if its memory probe fits) -- GSM8K, thinking OFF steered toward thinking
ON, on the Qwen3-1.7B pair's splits (sm_core docstring). Every row is decoded by ONE decoder (bc_mlx.Engine for Qwen3,
qwen35_gdn's Q35Engine for Qwen3.5; sm_mlx adds the per-row residual nudge and the pinned-row restart) with per-row keyed
RNG (seed, question, stream): b0 = thinking-off, on = thinking-on, nudge = the second thinking-off branch (every nudge
config AND the plain v = 0 branch share this stream, so they differ only by the nudge). SAND is derived on CPU from full
rows. No gradient training; no random baselines (thinking-off is the comparison, thinking-on a reference row).

Steps (each its own process; logs/queue_sand_models.sh runs them per model, in this order):
    preflight  CPU: every per-model fact vs the LOCAL snapshot (config / tokenizer / template / weights) + data / splits
               -> facts.json; SANDM_FAIL on any mismatch
    refcheck   GPU, once, on Qwen3-1.7B (--model qwen3-1.7b): nudge == think_steer.AnswerStartRowAdd bit-exact on the
               real model, zero nudge == unsteered bit-exact, seeding parity vs the STORED branch_compare d_full rows
    gpu_check  GPU gate per model: template / stop-id parity on the loaded model, one branch == plain decoding, zero
               nudge == unsteered bit-exact, nudge == AnswerStartRowAdd bit-exact, restart == uninterrupted, memory
               probes at the worst batch (<= SC.GATE_GIB, 10.0 GiB since rev 32.3), decode speed -> gpu_check.json
    smoke      step0 + fit + val + select + test + report on N items per split (--smoke-items, own out-root)
    step0      probe: thinking-off and thinking-on on val (cap 8192 both) -> step0.json; continue only if on - off >=
               --step0-margin (0.03); else SANDM_STOP (the model has no gap to bridge)
    fit        thinking-off + thinking-on on fit -> labels (hard = off wrong & on right) -> v_hard per layer from
               teacher-forced captures at the answer start -> capture.json, vectors.npz
    val        the nudge grid (layers x strengths) + the plain v = 0 row on val, one prefill per question
    select     CPU: rule 0 on the nudge alone; the best SAND row (must strictly beat plain-sample SAND) -> val.json
    test       the picks + plain on test (once), thinking-off / thinking-on base rows on test
    report     CPU: test table (paired bootstrap vs thinking-off, tokens, decode steps, fire / loop / cap rates)
    aggregate  CPU: every model's outcome in one table -> <out-root>/aggregate.{json,md}

    python scripts/sand_models/sand_models.py --model qwen3-4b --step <step> [--out-root outputs/sand_models]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sm_core as SC          # noqa: E402  (sets sys.path for bc_core / think_core / tasks / q35_*)
import bc_core as B           # noqa: E402
import tasks as T             # noqa: E402
import think_core as C        # noqa: E402

ROOT = SC.ROOT
DECODE_VERSION = 1      # bump when row() / make_rec / the passes change what is decoded or stored
GB_TO_GIB = 1e9 / 2 ** 30       # rev 8: MLX reports decimal GB; every gate term is GiB (memguard, SM_PROBE_MAX_GB)
STEPS = ("preflight", "refcheck", "gpu_check", "smoke", "step0", "fit", "val", "select", "test", "report",
         "aggregate", "key")
CPU_STEPS = ("preflight", "select", "report", "aggregate", "key")
SPLITS = ("fit", "val", "test")


def fail(msg):
    SC.fail(msg)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--model", required=True, choices=sorted(SC.MODELS))
    ap.add_argument("--out-root", default="outputs/sand_models")
    ap.add_argument("--smoke-out-root", default="outputs/sand_models_smoke")
    ap.add_argument("--pair-dir", default=SC.PAIR_DIR, help="the Qwen3-1.7B think_steer pair: splits / data / suffix")
    ap.add_argument("--ref-dir", default=SC.REF_DIR, help="branch_compare's Qwen3-1.7B outputs (refcheck)")
    ap.add_argument("--qset-dir", default=SC.QSET_DIR, help="qset_nudge's Qwen3-1.7B vectors (refcheck)")
    ap.add_argument("--fit-data", default="data/think/gsm8k/train.jsonl")
    ap.add_argument("--test-data", default="data/think/gsm8k/test.jsonl")
    ap.add_argument("--seed", type=int, default=0, help="0 = the pair's gen_seed")
    ap.add_argument("--step0-margin", type=float, default=SC.STEP0_MARGIN)
    ap.add_argument("--min-hard", type=int, default=10, help="SANDM_FAIL if the fit hard set is smaller")
    ap.add_argument("--q1-decided", action="store_true", help="the user decided the presence penalty (Q1): hold_q1 models "
                    "(Qwen3.5-4B) may run the full step0 and beyond")
    ap.add_argument("--unclosed-hard", choices=("skip", "fail"), default="skip",
                    help="Gemma fit: a hard item whose thinking-on row has no closed thought block is skipped (default; a "
                         "RESULT-CHANGING default, reported) or fails the fit (user decision pending)")
    ap.add_argument("--post-step0-ack", action="store_true", help="rev 23: the user's approval of fit / val / test "
                    "after a passing step0 (2B models; queue SM_POST_STEP0_ACK=1; in their step0 key)")
    ap.add_argument("--q35-step0-ack", action="store_true", help="rev 21: the user's approval of Qwen3.5-4B-8bit's FULL "
                    "step0 after its 24-item probe (est. 2.6-5.2 GPU-h at the 32,768 cap; queue SM_Q35_STEP0_ACK=1; in "
                    "its step0 key)")
    ap.add_argument("--mem-soft-gib", type=float, default=SC.SOFT_GIB, help="rev 21: Qwen3.5-4B-8bit memory guard soft line "
                    "(max of MLX active + cache and the process footprint, GiB): shrink the budget / park")
    ap.add_argument("--mem-hard-gib", type=float, default=SC.HARD_GIB, help="rev 21: hard line: BC_MEM_FAIL (queue "
                    "retry); rev 32.3: 10.5 GiB (soft 9.5; rev 32: 11.5 / 10.5)")
    ap.add_argument("--mem-every", type=int, default=64, help="rev 21: memory guard every N decode steps")
    ap.add_argument("--gemma-noblock-ack", action="store_true", help="rev 20: the user's ack that a released Gemma-4 "
                    "step0 HOLD on a no-block majority may continue (queue SM_GEMMA_NOBLOCK_ACK=1; in Gemma's step0 key)")
    ap.add_argument("--gemma-release", action="store_true", help="rev 13: a Gemma-4 model may run past its step0 probe "
                    "(it is probe-and-hold by default)")
    ap.add_argument("--allow-rekey", action="store_true", help="decode a pass although stores of it exist under another "
                    "key (after a deliberate decode-code / model change)")
    g = ap.add_argument_group("decoder (defaults: the model's registry profile)")
    g.add_argument("--decoder-profile", default="main", choices=("main", "retry"))
    g.add_argument("--max-rows", type=int, default=None)
    g.add_argument("--kv-budget", type=int, default=None)
    g.add_argument("--kv-fail-token-rows", type=int, default=None)
    g.add_argument("--admit-rows", type=int, default=None)
    g.add_argument("--prefill-step", type=int, default=512)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--smoke-items", type=int, default=0, help="first N ids per split (smoke out-root only)")
    gc = ap.add_argument_group("gpu_check / refcheck")
    gc.add_argument("--gc-items", type=int, default=8, help="parity checks: val questions (rev 5: 8, was 4)")
    gc.add_argument("--gc-tokens", type=int, default=64)
    gc.add_argument("--gc-min-identical", type=float, default=0.75)
    gc.add_argument("--gc-max-gib", type=float, default=SC.GATE_GIB, help="memory gate, GiB (2^30 B), as memguard "
                    "(rev 32.3: 10.0)")
    gc.add_argument("--gc-speed-tokens", type=int, default=256)
    gc.add_argument("--gc-bug-margin", type=float, default=1.0, help="one-branch batched: a divergence (at any position) "
                    "with a batch-1 logit margin >= this is a bug suspect (fails)")
    gc.add_argument("--gc-on-tokens", type=int, default=2048, help="speed check: 4 thinking-on rows to this cap")
    gc.add_argument("--gc-on-long-tokens", type=int, default=6144, help="speed check: 1 thinking-on row to this cap")
    gc.add_argument("--rc-items", type=int, default=16, help="refcheck: test questions for the seeding parity")
    gc.add_argument("--rc-k-short", type=int, default=SC.STORED_K_SHORT, help="refcheck: first-k identical (>= 0.75)")
    gc.add_argument("--rc-k-long", type=int, default=SC.STORED_K_LONG, help="refcheck: first-k identical (>= 0.375)")
    gc.add_argument("--rc-tokens", type=int, default=128, help="refcheck: tokens compared per stored row")
    return ap


# ------------------------------------------------------------------------------------------------------ state
class St:
    def __init__(self, a, out_root: Optional[str] = None):
        self.a = a
        self.name = a.model
        self.m = SC.model(a.model)
        SC.set_caps(self.m.get("caps"))          # rev 20: the model's own caps (Qwen3.5-4B-8bit); defaults otherwise
        pd = a.pair_dir
        c = json.load(open(os.path.join(pd, "config.json")))
        self.pair_cfg = c
        if c.get("task") != SC.TASK:
            fail(f"pair task {c.get('task')} != {SC.TASK}")
        for k, path in (("fit", a.fit_data), ("test", a.test_data)):
            if not os.path.exists(path):
                fail(f"data file {path} missing")
            if T.file_sha1(path) != c["data_sha1"][k]:
                fail(f"{path} sha1 differs from the pair's data_sha1.{k}")
        self.splits = json.load(open(os.path.join(pd, "splits.json")))
        for s, n in SC.SPLIT_N.items():
            if len(self.splits[s]) != n:
                fail(f"split {s} has {len(self.splits[s])} ids, expected {n}")
        self.items = {it["id"]: it for it in T.load_items(SC.TASK, a.fit_data, "fitval") +
                      T.load_items(SC.TASK, a.test_data, "test")}
        self.suffix = c["prompt_suffix"]
        self.loop = c["loop"]
        self.seed = a.seed or int(c["gen_seed"])
        self.smp = self._sampling()
        check_card_ref(self)          # rev 11: OUTSIDE the hashed decode functions (bf16 keys stay byte-identical)
        self.dec = dict(self.m["decoder"][a.decoder_profile])
        for k in ("max_rows", "kv_budget", "kv_fail_token_rows", "admit_rows"):
            if getattr(a, k) is not None:
                self.dec[k] = int(getattr(a, k))
        if not self.dec["kv_budget"] < self.dec["kv_fail_token_rows"]:
            fail(f"kv budget {self.dec['kv_budget']} must be below the fail line {self.dec['kv_fail_token_rows']}")
        self.out = os.path.join(out_root or a.out_root, self.name, SC.TASK)
        self.dcode = self._code_hash()
        self.b = None
        self._r = None
        self._table_loaded = False
        self.cpu_only = False
        self._prompts: Dict[Tuple[str, bool], List[int]] = {}

    def _sampling(self):
        """The registry's card sampling (README quotes), cross-checked with think_steer.MODEL_SAMPLING where that has
        an entry (qwen3-4b, qwen3.5-4b, qwen3-1.7b; Qwen3-0.6B has none) and, for the reference model, the pair."""
        import think_steer as TS
        out = {m: dict(self.m["sampling"][m]) for m in ("off", "on")}
        e = TS.MODEL_SAMPLING.get(self.name)
        if e is not None:
            if not e.get("verified") or e.get("repo") != self.m["repo"]:
                fail(f"think_steer MODEL_SAMPLING[{self.name}] not verified or repo differs")
            for m in ("off", "on"):
                got = {k: e[m][k] for k in ("temperature", "top_p", "top_k")}
                if got != out[m]:
                    fail(f"{m} sampling {out[m]} != think_steer's {got}")
                if float(e[m].get("repetition_penalty", 1.0)) != 1.0:
                    fail(f"{m} repetition penalty != 1.0")
            if sorted(e.get("extra_stop_ids", [])) != sorted(self.m["extra_stop_ids"]):
                fail("extra stop ids differ from think_steer's")
        if self.name == SC.REF_MODEL:
            for m in ("off", "on"):
                got = {k: self.pair_cfg["sampling"][m][k] for k in ("temperature", "top_p", "top_k")}
                if got != out[m]:
                    fail(f"{m} sampling differs from the pair's config")
        for m in ("off", "on"):
            out[m]["presence_penalty"] = 0.0          # decision Q1 (carried over): no presence penalty
        return out

    def _code_hash(self):
        """Everything that changes decoded tokens or prompts (qwen35_gdn rev 3, audit S1): the decode files, this
        module's DECODE_FUNCS by source, the constants rows read, the mlx-vlm version and DECODE_VERSION. Selection /
        report code is NOT in it, so a CPU-only fix never orphans the stores."""
        import inspect
        files = [os.path.join(HERE, "sm_mlx.py")]
        for d, f in DECODE_FILES:
            p = os.path.join(ROOT, d, f)
            files.append(p if os.path.exists(p) else os.path.join(SC.LIVE, d, f))
        files += self._extra_decode_files()             # rev 13: [] for St (keys unchanged); Gemma adds its own
        srcs = [inspect.getsource(fn).encode() for fn in decode_funcs()]
        srcs += self._extra_decode_srcs()
        srcs.append(SC.canon(decode_consts(self.name)).encode())
        try:
            from importlib.metadata import version
            vlm = version("mlx-vlm")
        except Exception:               # noqa: BLE001
            vlm = "none"
        return hashlib.sha1(b"".join(B.strip_speedup(_read(f)) for f in files) + b"".join(srcs) + vlm.encode()
                            + f"|decode_version={DECODE_VERSION}".encode()).hexdigest()[:12]

    def _extra_decode_files(self):
        return []

    def _extra_decode_srcs(self):
        return []

    def renderer(self):
        if self.b is not None:
            return self.b
        if self._r is None:
            self._r = make_renderer(self.m["repo"])
        return self._r

    def prompt_sha(self, split) -> str:
        h = hashlib.sha1()
        for q in self.ids(split):
            h.update(q.encode())
            for th in (False, True):
                h.update(np.asarray(self.prompt(q, th), np.int64).tobytes())
        return h.hexdigest()[:16]

    def ids(self, split):
        ids = list(self.splits[split])
        return ids[:self.a.smoke_items] if self.a.smoke_items else ids

    def p(self, *parts):
        return os.path.join(self.out, *parts)

    def model_key(self) -> dict:
        return model_key(self.m["repo"])

    # ---- model
    def load(self):
        if self.b is not None:
            return self.b
        from steering.backends import load_backend
        import think_steer as TS
        import bc_step0 as S0
        b = load_backend(self.m["repo"], "mlx", enable_thinking=False)
        b.stop_tokens = set(int(x) for x in b.stop_tokens) | set(int(x) for x in self.m["extra_stop_ids"])
        if sorted(b.stop_tokens) != sorted(self.m["stop_ids"]):
            fail(f"stop set {sorted(b.stop_tokens)} != the verified {self.m['stop_ids']}")
        self._check_stop_file(sorted(b.stop_tokens))
        msgs = [{"role": "user", "content": "x"}]
        with TS.prompt_mode(b, False):
            off_text = b.chat_text(msgs)
        with TS.prompt_mode(b, True):
            on_text = b.chat_text(msgs)
        if not off_text.endswith(self.m["off_suffix"]) or not on_text.endswith(self.m["on_suffix"]):
            fail("rendered thinking switch differs from the verified template endings")
        TS.check_stop_tokens(b, off_text)
        self.style = C.detect_style(off_text, on_text, b.tokenizer.convert_tokens_to_ids)
        TS.check_style_ids(b.tokenizer, self.style)
        if self.style.name != "think_tag" or bool(self.style.on_prompt_opens) != bool(self.m["on_prompt_opens"]) or \
                self.style.open_id != self.m["ids"]["<think>"] or self.style.end_id != self.m["ids"]["</think>"]:
            fail(f"unexpected thinking style {self.style}")
        self.piece = S0.load_piece(self.m["repo"])
        self.b, self.TS = b, TS
        self.rendered = dict(off_tail=off_text[-48:], on_tail=on_text[-48:])
        if not self._table_loaded:
            self._load_table()
        for (q, th), ids in list(self._prompts.items()):
            if self.render(q, th) != ids:
                fail(f"prompt ids of {q} (thinking={th}) differ between the prompt table and the loaded backend")
        return b

    def _check_stop_file(self, final):
        path = self.p("stop_tokens.json")
        if os.path.exists(path):
            old = json.load(open(path))["stop_ids"]
            if old != final:
                fail(f"stop set {final} differs from the stored {old} ({path}): refusing to resume")
        else:
            SC.write_json(path, dict(stop_ids=final))

    def render(self, qid, thinking):
        import think_steer as TS
        conv = [{"role": "user", "content": T.user_prompt(self.items[qid]["question"], self.suffix)}]
        r = self.renderer()
        with TS.prompt_mode(r, thinking):
            return list(r.chat_tokens(conv))

    def prompt(self, qid, thinking):
        k = (qid, thinking)
        if k not in self._prompts:
            if not self._table_loaded:
                self._load_table()
            if k not in self._prompts:
                self._prompts[k] = self.render(qid, thinking)
        return self._prompts[k]

    def _table_path(self):
        allids = [q for sp in SPLITS for q in self.ids(sp)]
        key = dict(code=self.dcode, model=self.model_key(), suffix=self.suffix, ids=allids)
        return self.p("prompts", f"prompts_{SC.chash(key)}.json"), allids

    def _load_table(self):
        path, allids = self._table_path()
        if os.path.exists(path):
            t = json.load(open(path))
        else:
            t = {q: [self.render(q, False), self.render(q, True)] for q in allids}
            SC.write_json(path, t)
        for q, (off, on) in t.items():
            self._prompts.setdefault((q, False), list(off))
            self._prompts.setdefault((q, True), list(on))
        self._table_loaded = True

    def make_rec(self, live):
        s = live.spec
        tok = self.b.tokenizer
        qid = s.meta["qid"]
        return B.make_record(live.gen, live.finish, lambda ids: tok.decode(ids, skip_special_tokens=True), self.style,
                             s.thinking, self.items[qid]["gold"], self.loop, id=qid, cfg=s.meta["cfg"],
                             stream=s.stream, mode="on" if s.thinking else "off", n_dec=live.n_dec)

    def row(self, qid, split, cfg, thinking=False, stream="b0", resid=None, pinned=False):
        import bc_mlx as M
        pr = self.prompt(qid, thinking)
        smp = self.smp["on" if thinking else "off"]
        gate = (SC.GATE["at"], SC.GATE["n"], SC.GATE["min_repeats"]) if (split == "val" and not thinking) else None
        cap = SC.CAP_ON if thinking else SC.CAP_OFF
        steered = resid is not None or pinned       # pinned: never parked (the plain v = 0 branch)
        return M.RowSpec(key=f"{qid}|{cfg}", group=qid, branch=0, tokens=list(pr), n_prompt=len(pr), stream=stream,
                         temp=float(smp["temperature"]), top_p=float(smp["top_p"]), top_k=int(smp["top_k"]), cap=cap,
                         push=(0.0, None) if steered else None, gate=gate, thinking=thinking,
                         meta=dict(qid=qid, cfg=cfg, resid=resid))

    def pass_spec(self, kind, split, **kw):
        return dict(stage=SC.STAGE, model_name=self.name, kind=kind, split=split, version=SC.VERSION, code=self.dcode,
                    model=self.model_key(), prompts=self.prompt_sha(split), seed=self.seed, sampling=self.smp,
                    caps=dict(off=SC.CAP_OFF, on=SC.CAP_ON), stop=sorted(self.m["stop_ids"]),
                    gate=(SC.GATE if split == "val" else None), suffix=self.suffix, data=self.pair_cfg["data_sha1"],
                    loop=self.loop, smoke=self.a.smoke_items, **kw)

    def store(self, name, split, spec):
        path = self.p("gens", f"{split}_{name}_{SC.chash(spec)}.jsonl")
        return C.RecordStore(path, spec), path

    def engine(self, vecs=None, **kw):
        import sm_mlx as SM
        a = dict(max_rows=self.dec["max_rows"], kv_budget=self.dec["kv_budget"], admit_rows=self.dec["admit_rows"],
                 prefill_step=self.a.prefill_step, fail_token_rows=self.dec["kv_fail_token_rows"])
        a.update(kw)
        return SM.make_engine(self.m["family"], self.b, self.piece, sorted(self.m["stop_ids"]), self.seed,
                              self.make_rec, vecs=vecs, **a)

    def run_pass(self, name, split, spec, groups_fn, vecs=None, ids=None, narrow=False) -> Dict[str, Dict[str, dict]]:
        """Decode the questions not stored yet; -> {qid: {cfg: record}}. groups_fn(qids) builds the row groups (only
        called if something is missing, so a complete pass never loads the model). ids: a subset of the split (the
        cascade: thinking-on on off-wrong fit items; the step0 probe); one store per pass, so a later full pass reuses
        the subset's rows. narrow: the thinking-on passes (max rows = the model's on_rows)."""
        store, path = self.store(name, split, spec)
        ids = self.ids(split) if ids is None else list(ids)
        todo = [q for q in ids if (q, 0) not in store.records]
        if todo and self.cpu_only:
            fail(f"pass {split}/{name}: {len(todo)} questions not stored ({path}); this CPU step never decodes")
        if todo and not store.records and not self.a.allow_rekey and name.startswith("base_"):
            # review rev 1 #4: a decode-file edit re-keys every store; never re-decode the (costly) base rows silently
            import glob
            sib = [f for f in glob.glob(self.p("gens", f"{split}_{name}_*.jsonl")) if f != path and
                   sum(1 for l in open(f) if l.strip()) > 1]
            if sib:
                fail(f"pass {split}/{name}: stores under another key exist ({sorted(os.path.basename(f) for f in sib)}) "
                     f"and this key has none (code / model / prompts changed?): pass --allow-rekey to decode it anew")
        if todo:
            self.load()
            groups = groups_fn(todo)
            groups.sort(key=lambda g: -max(len(r.tokens) for r in g))
            if any(len({r.top_k for r in g}) > 1 for g in groups) or len({r.top_k for g in groups for r in g}) > 1:
                fail(f"pass {split}/{name} mixes top_k values (one batch needs one top_k)")
            nr = min(int(self.m.get("on_rows", self.dec["max_rows"])), self.dec["max_rows"])
            eng = self.engine(vecs=vecs, **(dict(max_rows=nr, admit_rows=min(nr, self.dec["admit_rows"])) if narrow else {}))
            t0, n0 = time.time(), len(store.records)

            def done(gid, recs, events):
                store.append([dict(id=gid, sample=0, recs={r["cfg"]: r for r in recs})])
                n = len(store.records) - n0
                if n % 16 == 0 or n == len(todo):
                    print(f"SANDM_GEN {self.name} {split}/{name} {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
            eng.run(groups, on_group_done=done)
            st = eng.stats
            print(f"SANDM_PASS {self.name} {split}/{name} questions {len(todo)} wall {st['wall']:.0f}s tok/s "
                  f"{st['decode_tokens'] / max(st['wall'], 1e-9):.0f} useful tok/s "
                  f"{(st['decode_tokens'] - st.get('restart_tokens', 0)) / max(st['wall'], 1e-9):.0f} peak_rows {st['peak_rows']} mlx_peak_GB(1e9) "
                  f"{st['peak_gb']:.2f} parks {st['parks']} restarts {st.get('restarts', 0)} restart_tokens "
                  f"{st.get('restart_tokens', 0)} budget_warn {st['budget_warn']} max_token_rows "
                  f"{st['max_token_rows']}", flush=True)
            meta_p = path[:-len(".jsonl")] + ".meta.json"
            meta = json.load(open(meta_p)) if os.path.exists(meta_p) else dict(runs=[])
            meta["runs"].append(dict(st, questions=len(todo), time=time.strftime("%F %T"), decoder=self.dec))
            SC.write_json(meta_p, meta)
        miss = [q for q in ids if (q, 0) not in store.records]
        if miss:
            fail(f"pass {split}/{name}: {len(miss)} questions missing after the run")
        return {q: store.records[(q, 0)]["recs"] for q in ids}


class GemmaSt(St):
    """rev 13: Gemma-4 (sm_gemma docstring). Only load() (the channel thinking style, the template's <|think|> system
    turn) and engine() (GemmaEngine) differ from St; both, and sm_gemma.py, enter only THIS model's decode key."""

    def _extra_decode_files(self):
        import sm_gemma as SGM
        return SGM.files()

    def _extra_decode_srcs(self):
        import inspect
        return [inspect.getsource(GemmaSt.load).encode(), inspect.getsource(GemmaSt.engine).encode()]

    def load(self):
        if self.b is not None:
            return self.b
        from steering.backends import load_backend
        import think_steer as TS
        import bc_step0 as S0
        b = load_backend(self.m["repo"], "mlx", enable_thinking=False)
        b.stop_tokens = set(int(x) for x in b.stop_tokens) | set(int(x) for x in self.m["extra_stop_ids"])
        if sorted(b.stop_tokens) != sorted(self.m["stop_ids"]):
            fail(f"stop set {sorted(b.stop_tokens)} != the verified {self.m['stop_ids']}")
        self._check_stop_file(sorted(b.stop_tokens))
        msgs = [{"role": "user", "content": "x"}]
        with TS.prompt_mode(b, False):
            off_text = b.chat_text(msgs)
        with TS.prompt_mode(b, True):
            on_text = b.chat_text(msgs)
        if not off_text.endswith(self.m["off_suffix"]) or not on_text.endswith(self.m["on_suffix"]) or \
                self.m["think_token"] not in on_text or self.m["think_token"] in off_text:
            fail("rendered thinking switch differs from the verified Gemma-4 template (<|think|> system turn)")
        TS.check_stop_tokens(b, off_text)
        self.style = C.detect_style(off_text, on_text, b.tokenizer.convert_tokens_to_ids)
        TS.check_style_ids(b.tokenizer, self.style)
        if self.style.name != "channel" or self.style.on_prompt_opens or \
                self.style.open_id != self.m["ids"]["<|channel>"] or self.style.end_id != self.m["ids"]["<channel|>"]:
            fail(f"unexpected thinking style {self.style}")
        self.piece = S0.load_piece(self.m["repo"])
        self.b, self.TS = b, TS
        self.rendered = dict(off_tail=off_text[-48:], on_tail=on_text[-48:])
        if not self._table_loaded:
            self._load_table()
        for (q, th), ids in list(self._prompts.items()):
            if self.render(q, th) != ids:
                fail(f"prompt ids of {q} (thinking={th}) differ between the prompt table and the loaded backend")
        return b

    def engine(self, vecs=None, **kw):
        import sm_gemma as SGM
        a = dict(max_rows=self.dec["max_rows"], kv_budget=self.dec["kv_budget"], admit_rows=self.dec["admit_rows"],
                 prefill_step=self.a.prefill_step, fail_token_rows=self.dec["kv_fail_token_rows"])
        a.update(kw)
        return SGM.make_engine(self.b, self.piece, sorted(self.m["stop_ids"]), self.seed, self.make_rec, vecs=vecs, **a)


class Q35CardSt(St):
    """rev 20 (decision): Qwen3.5-4B-8bit at its model card's settings (sm_q35 docstring; README "Qwen3.5-4B card
    settings"). Only _sampling() (the card's per-mode presence penalty) and engine() (sm_q35's engine) differ from St;
    both, sm_q35.py and q35_sched.py enter only THIS model's decode key. The caps (32,768) come from the registry
    (SC.set_caps in St.__init__) and enter its key through decode_consts / pass_spec."""

    def __init__(self, a, out_root: Optional[str] = None):
        import sm_q35 as SQ
        if T.DEFAULT_PROMPT_SUFFIX != SQ.CARD_MATH_SUFFIX:
            fail("tasks.DEFAULT_PROMPT_SUFFIX differs from the Qwen3.5 card's math prompt")
        super().__init__(a, out_root=out_root)
        if self.suffix != SQ.CARD_MATH_SUFFIX:
            fail("the pair's prompt suffix differs from the Qwen3.5 card's math prompt")
        if (SC.CAP_OFF, SC.CAP_ON) != (SQ.CARD_MAX_TOKENS, SQ.CARD_MAX_TOKENS):
            fail(f"caps {SC.CAP_OFF} / {SC.CAP_ON} != the card's output length {SQ.CARD_MAX_TOKENS}")

    def _extra_decode_files(self):
        import sm_q35 as SQ
        return SQ.files()

    def _extra_decode_srcs(self):
        import inspect
        return [inspect.getsource(Q35CardSt._sampling).encode(), inspect.getsource(Q35CardSt.engine).encode()]

    def _sampling(self):
        import sm_q35 as SQ
        out = St._sampling(self)
        card_s, card_p = SQ.CARDS[self.m["upstream"]]           # rev 23: the model's own card (4B or 2B)
        for m in ("off", "on"):
            got = {k: out[m][k] for k in ("temperature", "top_p", "top_k")}
            if got != card_s[m] or self.m["card_presence"][m] != card_p[m]:
                fail(f"{m} sampling {got} / presence {self.m['card_presence'][m]} != the card's Best Practices")
            out[m]["presence_penalty"] = float(card_p[m])
        return out

    def engine(self, vecs=None, **kw):
        import sm_q35 as SQ
        a = dict(max_rows=self.dec["max_rows"], kv_budget=self.dec["kv_budget"], admit_rows=self.dec["admit_rows"],
                 prefill_step=self.a.prefill_step, fail_token_rows=self.dec["kv_fail_token_rows"],
                 # rev 26 (audit M1): during the shared GPU checks the penalty is OFF (_presence_off), so the
                 # engine-vs-reference identity (plain_greedy has no penalty) compares like with like
                 presence=({} if getattr(self, "_presence_off", False) else
                           {m: float(self.smp[m]["presence_penalty"]) for m in ("off", "on")}),
                 # rev 21 (rev 20 audit M2): qwen35_gdn rev 21's memory guard; floor = one row at the cap
                 mem_soft_gib=self.a.mem_soft_gib, mem_hard_gib=self.a.mem_hard_gib, mem_every=self.a.mem_every,
                 min_budget=SC._cap_round(SC.CAP_ON + 512) + -(-SC.state_bytes(self.m) // SC.kv_token_bytes(self.m)))
        a.update(kw)
        e = SQ.make_engine(self.b, self.piece, sorted(self.m["stop_ids"]), self.seed, self.make_rec, vecs=vecs, **a)
        if isinstance(getattr(self, "_engines", None), list):     # rev 22: step_gpu_check_q35 records every engine
            self._engines.append(e)
        return e


class Q35StyleSt(Q35CardSt):
    """rev 28 (decision 2026-12-08): a Qwen3.5 model at Qwen3-STYLE sampling (registry `qwen3_style`, today
    qwen3.5-0.8b): the sampling, presence (0) and caps (8192 / 8192) of the qwen3-0.6b registry entry, asserted equal
    to it; NOT the card's. Everything else is Q35CardSt's (its engine: GDN-aware, ParkBoundMixin with Qwen3.5's slot
    rule, the memory guard, presence {"off": 0, "on": 0} = no penalty; its gpu_check wrapper and parity). An explicit
    class: a Qwen3.5 entry is either card_settings (Q35CardSt) or qwen3_style (this), never a silent fallback to St
    (make_state refuses any other Qwen3.5 entry)."""

    def __init__(self, a, out_root: Optional[str] = None):
        St.__init__(self, a, out_root=out_root)          # NOT Q35CardSt.__init__: the card's 32,768 caps do not apply
        ref = SC.MODELS["qwen3-0.6b"]
        if self.m["sampling"] != ref["sampling"]:
            fail(f"{self.name}: Qwen3-style sampling {self.m['sampling']} != qwen3-0.6b's {ref['sampling']}")
        if (SC.CAP_OFF, SC.CAP_ON) != (SC.DEFAULT_CAPS["off"], SC.DEFAULT_CAPS["on"]) or self.m.get("caps"):
            fail(f"{self.name}: Qwen3-style caps must be qwen3-0.6b's {SC.DEFAULT_CAPS}")
        if self.m.get("card_settings") or self.m.get("card_presence"):
            fail(f"{self.name}: qwen3_style and card settings are exclusive")
        if self.suffix != T.DEFAULT_PROMPT_SUFFIX:
            fail("the pair's prompt suffix differs from the GSM8K default")

    def _extra_decode_srcs(self):
        import inspect
        return Q35CardSt._extra_decode_srcs(self) + [inspect.getsource(Q35StyleSt).encode()]

    def _sampling(self):
        out = St._sampling(self)                          # registry sampling; presence 0 in both modes
        for m in ("off", "on"):
            if out[m]["presence_penalty"] != 0.0:
                fail(f"{self.name}: Qwen3-style presence must be 0")
        return out


def _guard_kw(S: St) -> dict:
    """rev 23: the memory guard's arguments (sm_memguard; floor = one row at the cap incl. the per-row state)."""
    st = -(-SC.state_bytes(S.m) // SC.kv_token_bytes(S.m)) if SC.state_bytes(S.m) else 0
    return dict(mem_soft_gib=S.a.mem_soft_gib, mem_hard_gib=S.a.mem_hard_gib, mem_every=S.a.mem_every,
                min_budget=SC._cap_round(SC.CAP_ON + 512) + st)


class GemmaGuardSt(GemmaSt):
    """rev 23: Gemma-4-E2B = GemmaSt (every Gemma piece) + the memory guard (sm_memguard) on GemmaEngine. Its own
    class, so Gemma-4-E4B's decode / check keys stay unchanged."""

    def _extra_decode_files(self):
        import sm_gemma as SGM
        import sm_gemma_mem as SGMM          # rev 31: E2B only
        return SGM.files() + [os.path.join(HERE, "sm_memguard.py"), os.path.join(HERE, "sm_park.py")] + SGMM.files()

    def _extra_decode_srcs(self):
        import inspect
        return GemmaSt._extra_decode_srcs(self) + [inspect.getsource(GemmaGuardSt.engine).encode(),
                                                   inspect.getsource(_guard_kw).encode()]

    def engine(self, vecs=None, **kw):
        import sm_gemma as SGM
        import sm_memguard as MG
        import sm_park as PK
        import sm_gemma_mem as SGMM

        # rev 25: bounded parks; rev 31: every admission wave evaluated (no retained re-prefills) + BC_PARK_STORM
        class GemmaGuardEngine(MG.MemGuardMixin, SGMM.AdmitEvalMixin, PK.ParkBoundMixin, SGM.GemmaEngine):
            pass
        a = dict(max_rows=self.dec["max_rows"], kv_budget=self.dec["kv_budget"], admit_rows=self.dec["admit_rows"],
                 prefill_step=self.a.prefill_step, fail_token_rows=self.dec["kv_fail_token_rows"], **_guard_kw(self))
        a.update(kw)
        return GemmaGuardEngine(self.b, self.piece, sorted(self.m["stop_ids"]), self.seed, self.make_rec, vecs=vecs,
                                **a)


class MiniCPMSt(St):
    """rev 23: MiniCPM5 (LlamaForCausalLM, model_type llama; registry `minicpm`). St unchanged except: _sampling (the
    card per mode, cross-checked with think_steer.MODEL_SAMPLING[card_ref] -- whose 2B entry names the mlx-community
    conversion, so the repo is not compared, as check_card_ref) and engine (bc_mlx's generic decoder = sm_mlx's
    SandEngine, whose model(x, cache) / lm(x, cache=) calls match mlx_vlm's llama LanguageModel, + the guard)."""

    def _extra_decode_files(self):
        return [os.path.join(HERE, "sm_memguard.py")]

    def _extra_decode_srcs(self):
        import inspect
        return [inspect.getsource(MiniCPMSt._sampling).encode(), inspect.getsource(MiniCPMSt.engine).encode(),
                inspect.getsource(_guard_kw).encode()]

    def _sampling(self):
        import think_steer as TS
        out = {m: dict(self.m["sampling"][m]) for m in ("off", "on")}
        e = TS.MODEL_SAMPLING.get(self.m["card_ref"])
        if e is None or not e.get("verified"):
            fail(f"card_ref {self.m['card_ref']}: no verified think_steer.MODEL_SAMPLING entry")
        for m in ("off", "on"):
            got = {k: e[m][k] for k in ("temperature", "top_p", "top_k")}
            if got != out[m]:
                fail(f"{m} sampling {out[m]} != think_steer's {got}")
            if float(e[m].get("repetition_penalty", 1.0)) != 1.0:
                fail(f"{m} repetition penalty != 1.0")
            out[m]["presence_penalty"] = 0.0                  # the cards give none; repetition_penalty not applied
        if sorted(e.get("extra_stop_ids", [])) != sorted(self.m["extra_stop_ids"]):
            fail("extra stop ids differ from think_steer's")
        return out

    def engine(self, vecs=None, **kw):
        import sm_memguard as MG
        import sm_mlx as SM

        class MiniCPMEngine(MG.MemGuardMixin, SM.SandEngine):
            pass
        a = dict(max_rows=self.dec["max_rows"], kv_budget=self.dec["kv_budget"], admit_rows=self.dec["admit_rows"],
                 prefill_step=self.a.prefill_step, fail_token_rows=self.dec["kv_fail_token_rows"], **_guard_kw(self))
        a.update(kw)
        return MiniCPMEngine(self.b, self.piece, sorted(self.m["stop_ids"]), self.seed, self.make_rec, vecs=vecs,
                             **a)


def make_state(a, out_root: Optional[str] = None) -> St:
    """rev 13: the state class of the model's family (Gemma-4 -> GemmaSt; everything else St, unchanged); rev 20:
    Qwen3.5 card_settings -> Q35CardSt; rev 23: guarded Gemma (E2B) -> GemmaGuardSt, MiniCPM5 -> MiniCPMSt."""
    m = SC.model(a.model)
    if m.get("blocked"):
        fail(f"{a.model} is BLOCKED: {m['blocked']}")
    if m["family"] == "gemma4":
        cls = GemmaGuardSt if m.get("mem_guard") else GemmaSt
    elif m.get("minicpm"):
        cls = MiniCPMSt
    elif m["family"] == "qwen3.5" and m.get("qwen3_style"):
        cls = Q35StyleSt                                   # rev 28: Qwen3-style sampling (user decision)
    elif m["family"] == "qwen3.5" and m.get("mem_guard") and not m.get("card_settings"):
        fail(f"{a.model}: a guarded Qwen3.5 entry needs card_settings or qwen3_style (no silent fallback to St)")
    else:
        cls = Q35CardSt if m.get("card_settings") else St
    return cls(a, out_root=out_root)


def check_card_ref(S) -> None:
    """rev 10/11: an 8-bit model (registry `card_ref`) shares its card's sampling and stop ids with the bf16 entry of
    think_steer.MODEL_SAMPLING (a different checkpoint, so the repo differs). Kept out of St._sampling, which is hashed
    into the decode key: the bf16 models' keys stay byte-identical to rev 9."""
    import think_steer as TS
    ref = S.m.get("card_ref")
    if not ref:
        return
    e = TS.MODEL_SAMPLING.get(ref)
    if e is None or not e.get("verified"):
        fail(f"card_ref {ref}: no verified think_steer.MODEL_SAMPLING entry")
    for m in ("off", "on"):
        got = {k: e[m][k] for k in ("temperature", "top_p", "top_k")}
        if got != {k: S.m["sampling"][m][k] for k in got}:
            fail(f"{S.name} {m} sampling differs from its card entry {ref}")
        if float(e[m].get("repetition_penalty", 1.0)) != 1.0:
            fail(f"{m} repetition penalty != 1.0")
    if sorted(e.get("extra_stop_ids", [])) != sorted(S.m["extra_stop_ids"]):
        fail(f"{S.name} extra stop ids differ from its card entry {ref}")


def keep_old(path: str, key, what: str, companions: Sequence[str] = ()) -> None:
    """Never overwrite an older keyed output (qwen35_gdn rev 3, audit S2): archive it (with companions) first."""
    if os.path.exists(path):
        old = json.load(open(path)).get("key")
        why = "same key" if old == json.loads(SC.canon(key)) else "another key"
        for f in [path] + [c for c in companions if os.path.exists(c)]:
            dst = archive(f)
            print(f"SANDM_ARCHIVE {what} ({why}): {f} -> {dst}", flush=True)


def archive(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(os.path.getmtime(path)))
    base, ext = os.path.splitext(path)
    dst, n = f"{base}.{stamp}{ext}", 1
    while os.path.exists(dst):
        dst, n = f"{base}.{stamp}.{n}{ext}", n + 1
    os.replace(path, dst)
    return dst


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


DECODE_FILES = (("scripts/branch_compare", "bc_core.py"), ("scripts/branch_compare", "bc_mlx.py"),
                ("scripts/branch_compare", "bc_step0.py"), ("scripts/qwen35_gdn", "q35_mlx.py"),
                ("scripts/think", "think_core.py"), ("scripts/think", "tasks.py"), ("scripts/think", "think_steer.py"),
                ("src/steering/backends", "mlx_backend.py"), ("src/steering/backends", "base.py"),
                ("src/steering", "interventions.py"))


def decode_funcs():
    return [St.row, St.make_rec, St.prompt, St.render, St._load_table, St.renderer, St.prompt_sha, St.load,
            St._sampling, St.pass_spec, St.engine, St.run_pass, make_renderer, base_pass, cfg_row, cfg_pass, grid_rows]


def decode_consts(name: str) -> dict:
    m = SC.model(name)
    return dict(caps=[SC.CAP_OFF, SC.CAP_ON], gate=SC.GATE, stop=m["stop_ids"], extra=m["extra_stop_ids"],
                sampling=m["sampling"], grid=SC.grid(name), strengths=[str(x) for x in SC.STRENGTHS],
                family=m["family"])


def snapshot_dir(repo: str):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=["*.json", "*.jinja"], local_files_only=True)


def model_key(repo: str) -> dict:
    """Model identity by content: every weight file's snapshot blob name (HF etag) + size, sha1 of the config /
    tokenizer / tokenizer_config / chat template files that exist."""
    d = snapshot_dir(repo)
    out = dict(repo=repo, weights=[])           # rev 10: weight files by CONTENT (LFS blob name = sha256 of the bytes)
    for f in sorted(os.listdir(d)):
        if f.endswith(".safetensors"):
            link = os.path.join(d, f)
            blob = os.readlink(link) if os.path.islink(link) else link
            out["weights"].append([f, os.path.basename(blob), os.path.getsize(link)])
    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        if os.path.exists(os.path.join(d, f)):
            out[f] = T.file_sha1(os.path.join(d, f))
    return out


def make_renderer(repo: str):
    """Tokenizer-only MLXBackend (no weights): the backend's own chat_text / chat_tokens on transformers.AutoTokenizer
    of the local snapshot. St.load re-renders every tabled prompt with the LOADED backend and fails on any difference,
    so the first GPU step verifies this renderer."""
    from transformers import AutoTokenizer
    from steering.backends import mlx_backend as MB
    r = object.__new__(MB.MLXBackend)
    r.tokenizer = AutoTokenizer.from_pretrained(snapshot_dir(repo))
    r.enable_thinking = False
    return r


# ------------------------------------------------------------------------------------------------------ base
BASE_STREAM = dict(off="b0", on="on")


def base_pass(S: St, split: str, mode: str, ids=None) -> Dict[str, Dict[str, dict]]:
    """thinking-off (stream b0) or thinking-on (stream on) rows of a split, decoded ONCE and reused by every arm. One
    pass per mode: the modes may have different top_k (Qwen3.5-4B 40 / 20), and one batch needs one top_k. The
    thinking-on pass is the cascade's SEPARATE pass (narrow, length-sorted batches); ids = a subset (fit cascade,
    step0 probe), stored in the same store so a later full pass reuses it."""
    spec = S.pass_spec(f"base_{mode}", split, cfg=mode)

    def groups(qids):
        return [[S.row(q, split, mode, thinking=(mode == "on"), stream=BASE_STREAM[mode])] for q in qids]
    return S.run_pass(f"base_{mode}", split, spec, groups, ids=ids, narrow=(mode == "on"))


def on_rows(S: St, split: str, ids=None) -> Dict[str, dict]:
    R = base_pass(S, split, "on", ids=ids)
    return {q: SC.on_at(R[q]["on"], SC.CAP_ON, S.loop) for q in R}


def base_both(S: St, split: str):
    off = base_pass(S, split, "off")
    on = on_rows(S, split)
    return {q: dict(off=off[q]["off"], on=on[q]) for q in S.ids(split)}


# ------------------------------------------------------------------------------------------------------ step 0
def store_path(S: St, name: str, split: str, spec: dict) -> str:
    """rev 20: St.store's path WITHOUT opening the store (St.store creates the file with its header): the step0 and
    capture keys, and `--step key`, never write a store."""
    return S.p("gens", f"{split}_{name}_{SC.chash(spec)}.jsonl")


def step0_split(S: St) -> str:
    """rev 23: the split step0 decides on: "test" (the 2B models: ALL 300 test questions; those rows are the SAND test
    baselines) or "val" (every earlier model, unchanged)."""
    return S.m.get("step0_split", "val")


def step0_key(S: St) -> dict:
    sp = step0_split(S)
    return dict(base_off=store_path(S, "base_off", sp, S.pass_spec("base_off", sp, cfg="off")),
                base_on=store_path(S, "base_on", sp, S.pass_spec("base_on", sp, cfg="on")),
                margin=S.a.step0_margin, smoke=S.a.smoke_items, cap_rate_max=SC.CAP_RATE_MAX,
                closed_min=SC.CLOSED_MIN, q1_decided=bool(S.a.q1_decided) if S.m.get("hold_q1") else None,
                **({"hold_released": bool(S.a.gemma_release)} if S.m.get("hold") else {}),   # rev 13: Gemma only
                **({"step0_ack": bool(S.a.q35_step0_ack)} if S.m.get("hold_ack") else {}),     # rev 21: Qwen3.5-4B-8bit
                # rev 19 (audit): the step0 gate rule (unclosed vs no-block, rev 18) and --unclosed-hard; Gemma only, so the
                # stale rev 17 Gemma STOP is re-decided while every other model's step0 key stays as it was
                **({"gate_rule": STEP0_GATE_RULE, "unclosed_hard": S.a.unclosed_hard,
                    "noblock_ack": bool(S.a.gemma_noblock_ack)}
                   if S.m["family"] == "gemma4" else {}),
                # rev 23: the 2B protocol (full-test gap with the CI rule, pre-approved probe, post-step0 user ack)
                **({"split": sp, "gap_rule": TEST_GAP_RULE, "post_ack": bool(S.a.post_step0_ack)}
                   if S.m.get("step0_split") else {}))


TEST_GAP_RULE = "paired on-off 95% CI lo > 0 AND gap >= margin (v23)"
STEP0_GATE_RULE = "unclosed-not-no_block-v18;no_block_hold>0.5-v19"


def write_step0(S: St, g: dict):
    key = step0_key(S)
    keep_old(S.p("step0.json"), key, "step0")
    SC.write_json(S.p("step0.json"), dict(key=key, model=S.name, **g,
                                          note="val thinking-off rows carry the 800-token loop gate (gated = wrong)"))
    smk = "SMOKE_" if S.a.smoke_items else ""
    if g.get("hold"):
        print(f"SANDM_{smk}HOLD_USER {S.name} step0: {g['reason']}", flush=True)
    elif not g["cont"]:
        print(f"SANDM_{smk}STOP {S.name} step0: {g['reason']}", flush=True)


def step_step0(S: St):
    """Rev 3 (audit S2): thinking-on health first. A hold_q1 model (Qwen3.5-4B) runs a 24-item thinking-on probe; a
    healthy probe still HOLDS (SANDM_HOLD_USER) until the user decides the presence penalty (--q1-decided). The full
    step0 stops a model on runaway thinking (cap rate > 0.15 or think-closed < 0.85) or on no gap (on - off < margin)."""
    sp = step0_split(S)                     # rev 23: "test" for the 2B models (full test set), else "val"
    ids = S.ids(sp)
    hold = (S.m.get("hold_q1") or S.m.get("hold") or S.m.get("hold_ack")    # rev 13: Gemma-4 holds after its probe
            or S.m.get("preapproved"))                                     # rev 23: probe first, no hold
    # rev 21 (rev 20 audit M1): Qwen3.5-4B-8bit (hold_ack) HOLDS after its probe until the user approves the full
    # step0 (> 4 GPU-h): --q35-step0-ack (queue SM_Q35_STEP0_ACK=1), in its step0 key and logged
    released = (S.a.q1_decided if S.m.get("hold_q1") else
                bool(S.a.q35_step0_ack) if S.m.get("hold_ack") else
                True if S.m.get("preapproved") else bool(S.a.gemma_release))
    if hold and not S.a.smoke_items:
        pids = ids[:SC.PROBE_ITEMS]
        h = SC.on_health(list(on_rows(S, sp, pids).values()))
        g = dict(cont=False, probe=h, probe_items=len(pids))
        if h["stop_reasons"]:
            g.update(reason="24-item thinking-on probe: " + "; ".join(h["stop_reasons"]) + f" [{h['counts']}]")
        elif not released:
            why = ("the full step0 waits for the user's presence-penalty decision (Q1; then --q1-decided)"
                   if S.m.get("hold_q1") else
                   "the full step0 (est. 2.6-5.2 GPU-h at the 32,768 cap) waits for the user's approval "
                   "(SM_Q35_STEP0_ACK=1 / --q35-step0-ack)" if S.m.get("hold_ack") else
                   "Gemma-4 is step0-only by default (probe-and-hold); --gemma-release "
                   "(queue SM_GEMMA_RELEASE=1) runs the full step0")
            g.update(hold=True, reason=f"24-item thinking-on probe healthy (cap {h['on_cap']:.3f}, closed "
                     f"{h['on_think_closed']:.3f}; {h['counts']}); {why}")
        print(f"SANDM_STEP0_PROBE {S.name} cap {h['on_cap']:.3f} closed {h['on_think_closed']:.3f} unclosed "
              f"{h['on_unclosed']:.3f} no_block {h['on_no_block']:.3f} n {len(pids)}",
              flush=True)
        if "reason" in g:
            write_step0(S, g)
            return
        if S.m.get("hold_ack"):
            print(f"SANDM_Q35_STEP0_ACK {S.name}: the user approved the full step0 after a healthy probe "
                  f"[{h['counts']}]", flush=True)
        if S.m.get("preapproved"):
            print(f"SANDM_STEP0_PREAPPROVED {S.name}: healthy probe [{h['counts']}]; the full step0 on all "
                  f"{len(ids)} {sp} questions runs (user pre-approval)", flush=True)
    R = base_both(S, sp)
    off = [float(R[q]["off"]["correct"]) for q in ids]
    on = [float(R[q]["on"]["correct"]) for q in ids]
    g = SC.step0_gate(off, on, S.a.step0_margin, n_boot=S.a.n_boot)
    h = SC.on_health([R[q]["on"] for q in ids])
    g["off_tokens"] = float(np.mean([R[q]["off"]["n_gen"] for q in ids]))
    g["on_tokens"] = float(np.mean([R[q]["on"]["n_gen"] for q in ids]))
    g["off_loop"] = float(np.mean([bool(R[q]["off"]["loop"]) for q in ids]))
    g.update(on_cap=h["on_cap"], on_think_closed=h["on_think_closed"], on_unclosed=h["on_unclosed"],
             on_no_block=h["on_no_block"])
    why = list(h["stop_reasons"])
    if not g["cont"]:
        why.append(f"thinking-on - thinking-off = {g['gap']:+.3f} < margin {g['margin']} (no gap to bridge)")
    if S.m.get("step0_split") and g["cont"] and not g["lo"] > 0:      # rev 23: the CI must exclude 0
        why.append(f"paired on - off 95% CI [{g['lo']:+.3f}, {g['hi']:+.3f}] includes 0 (n {len(ids)} {sp})")
    g.update(split=sp, n_items=len(ids))
    hold_nb = S.m["family"] == "gemma4" and h["on_no_block"] > 0.5      # rev 19 (audit) / rev 23: every Gemma
    if hold_nb and S.a.gemma_noblock_ack:      # rev 20: the user's explicit ack releases this HOLD (logged)
        print(f"SANDM_GEMMA_NOBLOCK_ACK {S.name}: no-block majority [{h['counts']}] acknowledged by the user; "
              f"the step0 verdict stands on the gap and health rules", flush=True)
        g["noblock_ack"] = True
        hold_nb = False
    g["cont"] = not why and not hold_nb
    g["reason"] = "; ".join(why) + (f" [{h['counts']}]" if why else "")
    if hold_nb:                         # no-block majority: thinking-on is no reference; the user decides (a gap verdict
        g.update(hold=True, reason=f"more than half of the thinking-on rows answered with NO thought block "   # moot)
                 f"[{h['counts']}]: thinking-on is not a thinking reference for this model; user decision "
                 f"(SM_GEMMA_NOBLOCK_ACK=1 / --gemma-noblock-ack continues)"
                 + (f"; also: {'; '.join(why)}" if why else ""))
    if S.m.get("post_step0_ack") and g["cont"] and not S.a.post_step0_ack:   # rev 23: fit / val / test need the user
        g.update(cont=False, gate_cont=True, hold=True,
                 reason=f"step0 PASSED on {len(ids)} {sp} questions (gap {g['gap']:+.3f} [{g['lo']:+.3f}, "
                        f"{g['hi']:+.3f}]; {h['counts']}); fit / val / test need the user's approval "
                        f"(SM_POST_STEP0_ACK=1 / --post-step0-ack)")
    print(f"SANDM_STEP0 {S.name} off {g['off_acc']:.3f} on {g['on_acc']:.3f} gap {g['gap']:+.3f} "
          f"[{g['lo']:+.3f}, {g['hi']:+.3f}] margin {g['margin']} on_cap {g['on_cap']:.3f} closed "
          f"{g['on_think_closed']:.3f} off_loop {g['off_loop']:.3f} continue {g['cont']}", flush=True)
    write_step0(S, g)


def need_step0(S: St):
    """val / test / fit run only after a step0 that says continue (smoke records step0 but never gates on it)."""
    if S.a.smoke_items:
        return
    p = S.p("step0.json")
    if not os.path.exists(p):
        fail(f"{p} missing (run --step step0)")
    s = json.load(open(p))
    if s["key"] != json.loads(SC.canon(step0_key(S))):
        fail(f"{p} was made under another key: rerun --step step0")
    if not s["cont"] or s.get("hold"):
        fail(f"step0 said stop / hold for {S.name}: {s.get('reason')}")


# ------------------------------------------------------------------------------------------------------ fit
def capture_key(S: St) -> dict:
    import inspect
    import sm_mlx as SM
    fitfn = step_fit_channel if isinstance(S, GemmaSt) else step_fit      # rev 13 (Qwen keys unchanged)
    src = hashlib.sha1("".join(inspect.getsource(f) for f in (fitfn, SC.classes, SM.resid_at_last)).encode()
                       ).hexdigest()[:12]
    gem = {"unclosed_hard": S.a.unclosed_hard} if isinstance(S, GemmaSt) else {}     # rev 19: Gemma only
    return dict(code=S.dcode, capture_src=src,
                base_off=store_path(S, "base_off", "fit", S.pass_spec("base_off", "fit", cfg="off")),
                base_on=store_path(S, "base_on", "fit", S.pass_spec("base_on", "fit", cfg="on")),
                layers=SC.layers_for(S.name), smoke=S.a.smoke_items, **gem)


def load_capture(S: St):
    p = S.p("capture.json")
    if not os.path.exists(p):
        fail(f"{p} missing (run --step fit)")
    cap = json.load(open(p))
    if cap["key"] != json.loads(SC.canon(capture_key(S))):
        fail(f"{p} was made under another key (base fit stores / code): rerun --step fit")
    z = np.load(S.p("vectors.npz"))
    vecs = {L: np.asarray(z[f"v_hard_L{L}"], np.float32) for L in SC.layers_for(S.name)}
    if {str(L): SC.vec_sha(v) for L, v in vecs.items()} != cap["v_sha"]:
        fail("vectors.npz does not match capture.json shas")
    return cap, vecs


def step_fit(S: St):
    need_step0(S)
    import sm_mlx as SM
    key = capture_key(S)
    p = S.p("capture.json")
    if os.path.exists(p) and json.load(open(p)).get("key") == json.loads(SC.canon(key)):
        print(f"SANDM_FIT {S.name} already done", flush=True)
        return
    # rev 3 cascade: thinking-on only where thinking-off is wrong (all that the hard set and v_hard need)
    ids = S.ids("fit")
    OFF = base_pass(S, "fit", "off")
    wrong = [q for q in ids if not OFF[q]["off"]["correct"]]
    ON = on_rows(S, "fit", wrong) if wrong else {}
    R = {q: dict(off=OFF[q]["off"], on=ON.get(q)) for q in ids}
    cls = SC.classes({q: R[q]["off"]["correct"] for q in ids}, {q: ON[q]["correct"] for q in wrong}, ids)
    hard = [q for q in ids if cls[q] == "H"]
    smoke_fallback = False
    if len(hard) < S.a.min_hard:
        if S.a.smoke_items:
            hard = [q for q in wrong if R[q]["on"]["think_closed"]][:max(2, len(hard))]
            smoke_fallback = True
            if not hard:
                fail("smoke: no fit item closed its think block (no hard-set fallback possible)")
        else:
            fail(f"hard set has {len(hard)} items < --min-hard {S.a.min_hard}")
    keep_old(p, key, "capture", [S.p("vectors.npz")])
    b = S.load()
    layers = SC.layers_for(S.name)
    t0 = time.time()
    h_off = {q: SM.resid_at_last(b, S.prompt(q, False), layers) for q in ids}
    mean_h = {L: float(np.mean([np.linalg.norm(h_off[q][L]) for q in ids])) for L in layers}
    deltas, info = {L: [] for L in layers}, []
    for q in hard:
        seq = C.answer_start_sequences(S.prompt(q, True), R[q]["on"]["token_ids"], S.prompt(q, False), S.style)
        if seq is None:
            fail(f"hard item {q}: thinking-on block never closed")
        on_seq, off_seq, inf = seq
        if not inf["token_identity"]:
            fail(f"hard item {q}: answer-start tokens differ between on and off sequences")
        h_on = SM.resid_at_last(b, on_seq, layers)
        for L in layers:
            deltas[L].append(h_on[L].astype(np.float64) - h_off[q][L].astype(np.float64))
        info.append(dict(id=q, n_on=inf["n_on"], n_think=inf["n_think"]))
    vecs = {L: np.mean(deltas[L], axis=0).astype(np.float32) for L in layers}
    os.makedirs(S.out, exist_ok=True)
    np.savez(S.p("vectors.npz"), **{f"v_hard_L{L}": v for L, v in vecs.items()})
    counts = {k: sum(1 for v in cls.values() if v == k) for k in SC.CLASSES}
    out = dict(key=key, classes=counts, hard_ids=hard, hard_info=info, smoke_hard_fallback=smoke_fallback,
               layers=layers, mean_h_off_norm={str(L): v for L, v in mean_h.items()},
               v_norm={str(L): float(np.linalg.norm(v)) for L, v in vecs.items()},
               v_sha={str(L): SC.vec_sha(v) for L, v in vecs.items()}, wall=time.time() - t0)
    SC.write_json(p, out)
    print(f"SANDM_FIT {S.name} classes {counts} hard {len(hard)} |v|/mean|h| "
          f"{ {L: round(out['v_norm'][str(L)] / max(mean_h[L], 1e-9), 4) for L in layers} }", flush=True)


def step_fit_channel(S: St):
    """rev 13: step_fit for the Gemma-4 channel style (a copy, so step_fit's source, hashed into every existing capture
    key, stays byte-identical). The only change: the delta's two positions are sm_gemma.answer_start_pair's (ON = the
    <channel|> closing the generated thought block, OFF = the last thinking-off prompt token); they are different tokens
    by construction, so token identity is recorded, not required."""
    import sm_gemma as SGM
    need_step0(S)
    import sm_mlx as SM
    key = capture_key(S)
    p = S.p("capture.json")
    if os.path.exists(p) and json.load(open(p)).get("key") == json.loads(SC.canon(key)):
        print(f"SANDM_FIT {S.name} already done", flush=True)
        return
    # rev 3 cascade: thinking-on only where thinking-off is wrong (all that the hard set and v_hard need)
    ids = S.ids("fit")
    OFF = base_pass(S, "fit", "off")
    wrong = [q for q in ids if not OFF[q]["off"]["correct"]]
    ON = on_rows(S, "fit", wrong) if wrong else {}
    R = {q: dict(off=OFF[q]["off"], on=ON.get(q)) for q in ids}
    cls = SC.classes({q: R[q]["off"]["correct"] for q in ids}, {q: ON[q]["correct"] for q in wrong}, ids)
    hard = [q for q in ids if cls[q] == "H"]
    smoke_fallback = False
    if len(hard) < S.a.min_hard:
        if S.a.smoke_items:
            hard = [q for q in wrong if R[q]["on"]["think_closed"]][:max(2, len(hard))]
            smoke_fallback = True
            if not hard:
                fail("smoke: no fit item closed its think block (no hard-set fallback possible)")
        else:
            fail(f"hard set has {len(hard)} items < --min-hard {S.a.min_hard}")
    keep_old(p, key, "capture", [S.p("vectors.npz")])
    b = S.load()
    layers = SC.layers_for(S.name)
    t0 = time.time()
    h_off = {q: SM.resid_at_last(b, S.prompt(q, False), layers) for q in ids}
    mean_h = {L: float(np.mean([np.linalg.norm(h_off[q][L]) for q in ids])) for L in layers}
    deltas, info, skipped = {L: [] for L in layers}, [], []
    dfmt = {L: [] for L in layers}
    empty = list(b.tokenizer.encode(C.EMPTY_CHANNEL, add_special_tokens=False))   # "<|channel>thought\n<channel|>"
    for q in hard:
        seq = SGM.answer_start_pair(S.prompt(q, True), R[q]["on"]["token_ids"], S.prompt(q, False), S.style)
        if seq is None:                 # rev 14 (audit S3): a correct on row with no closed block: record and skip
            if S.a.unclosed_hard == "fail":         # rev 18: the user's choice (default skip)
                fail(f"hard item {q}: thinking-on row has no closed thought block (--unclosed-hard fail)")
            skipped.append(q)
            continue
        on_seq, off_seq, inf = seq
        h_on = SM.resid_at_last(b, on_seq, layers)
        # rev 14 (audit S5) diagnostic: the format / token control (on prompt + an EMPTY thought block, no trace) at the
        # same <channel|> position: how much of the delta is the <|think|> system turn + the <channel|> token itself
        h_fmt = SM.resid_at_last(b, list(S.prompt(q, True)) + empty, layers)
        for L in layers:
            deltas[L].append(h_on[L].astype(np.float64) - h_off[q][L].astype(np.float64))
            dfmt[L].append(h_fmt[L].astype(np.float64) - h_off[q][L].astype(np.float64))
        info.append(dict(id=q, n_on=inf["n_on"], n_think=inf["n_think"], token_identity=inf["token_identity"]))
    if len(info) < max(1, S.a.min_hard if not S.a.smoke_items else 1):
        fail(f"only {len(info)} hard items have a closed thought block (skipped {len(skipped)})")
    vecs = {L: np.mean(deltas[L], axis=0).astype(np.float32) for L in layers}
    fmt = {}
    for L in layers:
        dm = np.mean(dfmt[L], axis=0)
        vn = float(np.linalg.norm(vecs[L]))
        fmt[str(L)] = dict(cos_v_dfmt=float(np.dot(vecs[L], dm) / max(vn * float(np.linalg.norm(dm)), 1e-30)),
                           dfmt_over_v=float(np.linalg.norm(dm) / max(vn, 1e-30)))
    os.makedirs(S.out, exist_ok=True)
    np.savez(S.p("vectors.npz"), **{f"v_hard_L{L}": v for L, v in vecs.items()})
    counts = {k: sum(1 for v in cls.values() if v == k) for k in SC.CLASSES}
    out = dict(key=key, classes=counts, hard_ids=hard, hard_skipped_unclosed=skipped, fmt_diag=fmt,
               hard_info=info, smoke_hard_fallback=smoke_fallback,
               layers=layers, mean_h_off_norm={str(L): v for L, v in mean_h.items()},
               v_norm={str(L): float(np.linalg.norm(v)) for L, v in vecs.items()},
               v_sha={str(L): SC.vec_sha(v) for L, v in vecs.items()}, wall=time.time() - t0)
    SC.write_json(p, out)
    print(f"SANDM_FIT {S.name} classes {counts} hard {len(hard)} skipped_unclosed {len(skipped)} {skipped} "
          f"|v|/mean|h| "
          f"{ {L: round(out['v_norm'][str(L)] / max(mean_h[L], 1e-9), 4) for L in layers} }", flush=True)


def step_fit_smoke(S: St):
    """rev 27 (LIVE minicpm5-1b smoke 02:38: "no fit item closed its think block"): the SMOKE fit. The cascade decodes
    thinking-on only for off-wrong fit questions; with 8 smoke questions that can be one row, capped without closing
    its block, and the smoke fallback (an off-wrong question with a closed block) then had nothing to use. Here, in
    smoke only, thinking-on is decoded for EVERY smoke fit question, the hard set is the usual H class when it reaches
    --min-hard (1 in smoke), else the fallback takes questions whose block CLOSED -- off-wrong first, then off-right
    -- (smoke_hard_fallback); none closed at all -> a loud SANDM_FAIL. Same capture fields / vector rule as the main
    fit (Gemma: sm_gemma.answer_start_pair; others: think_core.answer_start_sequences), written under the same
    capture key in the SMOKE out-root. A separate function so step_fit / step_fit_channel -- hashed into every
    capture key -- stay byte-identical: no decode / check / capture key changes for any model. The main (non-smoke)
    fit is unchanged: thinking-on only for off-wrong questions; fewer than --min-hard H items -> SANDM_FAIL (it never
    falls back, so it cannot silently pick)."""
    import sm_mlx as SM
    gemma = isinstance(S, GemmaSt)
    key = capture_key(S)
    p = S.p("capture.json")
    if os.path.exists(p) and json.load(open(p)).get("key") == json.loads(SC.canon(key)):
        print(f"SANDM_FIT {S.name} already done (smoke)", flush=True)
        return
    ids = S.ids("fit")
    OFF = base_pass(S, "fit", "off")
    wrong = [q for q in ids if not OFF[q]["off"]["correct"]]
    ON = on_rows(S, "fit", ids)                              # EVERY smoke fit question (same store as the cascade)
    R = {q: dict(off=OFF[q]["off"], on=ON[q]) for q in ids}
    cls = SC.classes({q: R[q]["off"]["correct"] for q in ids}, {q: ON[q]["correct"] for q in wrong}, ids)
    hard = [q for q in ids if cls[q] == "H"]
    closed = [q for q in wrong if ON[q]["think_closed"]] + [q for q in ids if q not in wrong and ON[q]["think_closed"]]
    smoke_fallback = False
    if len(hard) < S.a.min_hard:
        hard = closed[:max(2, len(hard))]
        smoke_fallback = True
        if not hard:
            fail(f"smoke: none of the {len(ids)} smoke fit questions closed its think block in thinking-on (off-wrong "
                 f"{len(wrong)}); no hard set and no fallback")
    keep_old(p, key, "capture", [S.p("vectors.npz")])
    b = S.load()
    layers = SC.layers_for(S.name)
    t0 = time.time()
    h_off = {q: SM.resid_at_last(b, S.prompt(q, False), layers) for q in ids}
    mean_h = {L: float(np.mean([np.linalg.norm(h_off[q][L]) for q in ids])) for L in layers}
    deltas, info, skipped = {L: [] for L in layers}, [], []
    for q in hard:
        if gemma:
            import sm_gemma as SGM
            seq = SGM.answer_start_pair(S.prompt(q, True), R[q]["on"]["token_ids"], S.prompt(q, False), S.style)
        else:
            seq = C.answer_start_sequences(S.prompt(q, True), R[q]["on"]["token_ids"], S.prompt(q, False), S.style)
        if seq is None or (not gemma and not seq[2]["token_identity"]):
            skipped.append(q)
            continue
        on_seq, off_seq, inf = seq
        h_on = SM.resid_at_last(b, on_seq, layers)
        for L in layers:
            deltas[L].append(h_on[L].astype(np.float64) - h_off[q][L].astype(np.float64))
        info.append(dict(id=q, n_on=inf["n_on"], n_think=inf["n_think"], token_identity=inf["token_identity"]))
    if not info:
        fail(f"smoke: no usable hard / fallback item (skipped {skipped})")
    vecs = {L: np.mean(deltas[L], axis=0).astype(np.float32) for L in layers}
    os.makedirs(S.out, exist_ok=True)
    np.savez(S.p("vectors.npz"), **{f"v_hard_L{L}": v for L, v in vecs.items()})
    counts = {k: sum(1 for v in cls.values() if v == k) for k in SC.CLASSES}
    out = dict(key=key, classes=counts, hard_ids=[x["id"] for x in info], hard_info=info, hard_skipped=skipped,
               smoke_hard_fallback=smoke_fallback, smoke_on_all=True, layers=layers,
               mean_h_off_norm={str(L): v for L, v in mean_h.items()},
               v_norm={str(L): float(np.linalg.norm(v)) for L, v in vecs.items()},
               v_sha={str(L): SC.vec_sha(v) for L, v in vecs.items()}, wall=time.time() - t0)
    SC.write_json(p, out)
    print(f"SANDM_FIT {S.name} (smoke: thinking-on on all {len(ids)}) classes {counts} hard {len(info)} "
          f"fallback {smoke_fallback}", flush=True)


# ------------------------------------------------------------------------------------------------------ val grid
def grid_rows(S: St, cap: dict) -> List[dict]:
    G = []
    for g in SC.grid(S.name):
        g = dict(g)
        L = g["layer"]
        g["alpha"] = SC.resid_alpha(g["strength"], cap["v_norm"][str(L)], cap["mean_h_off_norm"][str(L)])
        g["vec_sha"] = cap["v_sha"][str(L)]
        G.append(g)
    return G


OFF_CFG = dict(arm="off", name="off")      # rev 3 cascade: the test thinking-off row rides in the pick group


def cfg_row(S: St, q: str, split: str, g: dict):
    if g["arm"] == "off":
        return S.row(q, split, "off", stream="b0")
    if g["arm"] == "plain":
        return S.row(q, split, "plain", stream="nudge", pinned=True)
    return S.row(q, split, g["name"], stream="nudge", resid=(g["layer"], g["alpha"]))


def cfg_pass(S: St, split: str, name: str, G: List[dict], vecs):
    spec = S.pass_spec(name, split, grid=G)
    return S.run_pass(name, split, spec, lambda qids: [[cfg_row(S, q, split, g) for g in G] for q in qids], vecs=vecs)


def step_val(S: St):
    need_step0(S)
    cap, vecs = load_capture(S)
    G = grid_rows(S, cap)
    if step0_split(S) == "test":            # rev 23: step0 decided on test, so the val baselines are decoded here
        base_both(S, "val")
    R = cfg_pass(S, "val", "grid", G + [SC.PLAIN], vecs)
    print(f"SANDM_VAL {S.name} grid {len(G)} configs + plain x {len(R)} questions stored", flush=True)


# ------------------------------------------------------------------------------------------------------ select
def select_src() -> str:
    """rev 12: the selection rule's code; part of the val.json key, so a selection-rule change forces a re-select."""
    import inspect
    return hashlib.sha1("".join(inspect.getsource(f) for f in (
        step_select, SC.select_nudge, SC.select_sand, SC.rule0_nudge, SC.rule0_sand, SC.sand_reasons, SC.picks_from,
        SC.sand_res, SC.table_row, SC.test_cfgs, SC._best)).encode()).hexdigest()[:12]


def val_key(S: St, cap: dict, G: List[dict]) -> dict:
    return dict(capture=SC.chash(cap["key"]), smoke=S.a.smoke_items, step0=step0_key(S), select_src=select_src(),
                grid=S.store("grid", "val", S.pass_spec("grid", "val", grid=list(G) + [SC.PLAIN]))[1])


def step_select(S: St):
    need_step0(S)
    cap, vecs = load_capture(S)
    G = grid_rows(S, cap)
    base = base_both(S, "val")
    R = cfg_pass(S, "val", "grid", G + [SC.PLAIN], vecs)
    ids = S.ids("val")
    n = S.a.n_boot
    offa = {q: float(base[q]["off"]["correct"]) for q in ids}
    b0 = SC.table_row("thinking-off", ids, {q: SC.single_res(base[q]["off"]) for q in ids}, offa, n_boot=n)
    nudge_rows, sand_rows = [], []
    for g in G:
        r = SC.table_row(f"nudge {g['name']}", ids, {q: SC.single_res(R[q][g["name"]]) for q in ids}, offa,
                         n_boot=n, cfg=g)
        r["rule0"] = SC.rule0_nudge(r, b0)
        r["oracle_acc"] = float(np.mean([SC.oracle_res(base[q]["off"], R[q][g["name"]])["correct"] for q in ids]))
        nudge_rows.append(r)
    plain_single = SC.table_row("plain second off sample (v=0)", ids, {q: SC.single_res(R[q]["plain"]) for q in ids},
                                offa, n_boot=n, cfg=SC.PLAIN)
    plain = SC.table_row("SAND(plain, v=0)", ids, {q: SC.sand_res(base[q]["off"], R[q]["plain"], base[q]["on"])
                                                   for q in ids}, offa, n_boot=n, cfg=SC.PLAIN)
    plain["rule0"] = SC.rule0_sand(plain, b0)
    for g in G:
        r = SC.table_row(f"SAND({g['name']})", ids, {q: SC.sand_res(base[q]["off"], R[q][g["name"]], base[q]["on"])
                                                     for q in ids}, offa, n_boot=n, cfg=g)
        r["rule0"] = SC.sand_reasons(r, b0, plain)
        sand_rows.append(r)
    npk = SC.select_nudge(nudge_rows, b0)
    spk = SC.select_sand(sand_rows, b0, plain)
    picks = SC.picks_from(npk, spk)
    on = SC.table_row("thinking-on", ids, {q: SC.single_res(base[q]["on"]) for q in ids}, offa, n_boot=n)
    key = val_key(S, cap, G)
    keep_old(S.p("val.json"), key, "val selection")
    SC.write_json(S.p("val.json"), dict(key=key, base=b0, on=on, nudge=nudge_rows, sand=sand_rows, plain=plain,
                                        plain_single=plain_single, picks=picks, grid=G))
    print(f"SANDM_SELECT {S.name} nudge pick {picks['nudge']} SAND pick {picks['sand']} ({picks['sand_label']}) "
          f"plain-SAND {plain['acc']:.3f} off {b0['acc']:.3f} on {on['acc']:.3f}", flush=True)
    for r in nudge_rows + sand_rows + [plain]:
        print(f"SANDM_VAL_ROW {S.name} {r['name']} acc {r['acc']:.3f} tok {r['tokens']['mean']:.0f} rule0 "
              f"{r['rule0']}", flush=True)


def load_val(S: St):
    p = S.p("val.json")
    if not os.path.exists(p):
        fail(f"{p} missing (run --step select)")
    v = json.load(open(p))
    cap = json.load(open(S.p("capture.json")))
    if v["key"] != json.loads(SC.canon(val_key(S, cap, v["grid"]))):
        fail(f"{p} was selected under another key: rerun --step select")
    return v


# ------------------------------------------------------------------------------------------------------ test
def test_groups(S: St, v: dict) -> List[dict]:
    """rev 23: the test pick group. Earlier models: the thinking-off row rides in it (OFF_CFG); the 2B models
    (step0 on test): their thinking-off row is step0's stored test base row, so the group holds picks + plain only."""
    G = SC.test_cfgs(v["picks"], v["grid"])
    return G if step0_split(S) == "test" else [OFF_CFG] + G


def test_baselines(S: St, P: Dict[str, Dict[str, dict]]) -> Dict[str, dict]:
    """rev 23: per test question the thinking-off row and the thinking-on row. 2B models: step0's stored test rows,
    REUSED (never re-decoded: a missing row fails loudly instead of decoding); earlier models as before."""
    ids = S.ids("test")
    if step0_split(S) != "test":
        ON = on_rows(S, "test")
        return {q: dict(off=P[q]["off"], on=ON[q]) for q in ids}
    for mode in ("off", "on"):
        spec = S.pass_spec(f"base_{mode}", "test", cfg=mode)
        path = store_path(S, f"base_{mode}", "test", spec)
        recs = C.RecordStore(path, spec).records if os.path.exists(path) else {}
        miss = [q for q in ids if (q, 0) not in recs]
        if miss:
            fail(f"step0's test base_{mode} store lacks {len(miss)} questions: the test baselines are never re-decoded")
    return base_both(S, "test")


def step_test(S: St):
    need_step0(S)
    v = load_val(S)
    cap, vecs = load_capture(S)
    G = test_groups(S, v)
    P = cfg_pass(S, "test", "pick", G, vecs)      # wide: (off +) picks + plain share one prefill per question
    test_baselines(S, P)                          # earlier models: the SEPARATE thinking-on pass; 2B: step0's rows
    print(f"SANDM_TEST {S.name} configs {[g['name'] for g in G]} stored", flush=True)


# ------------------------------------------------------------------------------------------------------ report
def step_report(S: St):
    v = load_val(S)
    cap, vecs = load_capture(S)
    ids = S.ids("test")
    G = test_groups(S, v)
    P = cfg_pass(S, "test", "pick", G, vecs)
    base = test_baselines(S, P)
    n = S.a.n_boot
    offa = {q: float(base[q]["off"]["correct"]) for q in ids}
    head = []
    off = SC.table_row("thinking-off", ids, {q: SC.single_res(base[q]["off"]) for q in ids}, offa, n_boot=n)
    off.update(note="comparison row", fire_show="n/a")
    head.append(off)
    on = SC.table_row(f"thinking-on (cap {SC.CAP_ON if S.m.get('caps') else 8192})", ids, {q: SC.single_res(base[q]["on"]) for q in ids}, offa, n_boot=n)
    on.update(note="reference", fire_show="n/a")
    head.append(on)
    pk = v["picks"]
    for g in G:
        if g["name"] in ("plain", "off"):
            continue
        roles = []
        if g["name"] == pk["nudge"]:
            roles.append("val rule-0 nudge pick")
        if g["name"] == pk["sand"]:
            roles.append(pk["sand_label"])
        lab = "; ".join(roles)
        r = SC.table_row(f"nudge alone {g['name']}", ids, {q: SC.single_res(P[q][g["name"]]) for q in ids}, offa,
                         n_boot=n)
        r["oracle_acc"] = float(np.mean([SC.oracle_res(base[q]["off"], P[q][g["name"]])["correct"] for q in ids]))
        r.update(note=lab if pk["nudge"] == g["name"] else f"{lab} (not a rule-0 nudge pick)", fire_show="n/a")
        head.append(r)
        s = SC.table_row(f"SAND({g['name']})", ids, {q: SC.sand_res(base[q]["off"], P[q][g["name"]], base[q]["on"])
                                                     for q in ids}, offa, n_boot=n)
        s["note"] = lab + "; cap rule waived, user-approved"
        head.append(s)
    if not pk["nudge"] and not pk["sand"]:
        head.append(dict(name="no nudge pick and no SAND pick on val", n=len(ids), acc=off["acc"], tokens=off["tokens"],
                         steps=off["steps"], loop_rate=off["loop_rate"], cap_rate=off["cap_rate"], fire_show="n/a",
                         note="= thinking-off"))
    pl = SC.table_row("SAND(plain, v=0)", ids, {q: SC.sand_res(base[q]["off"], P[q]["plain"], base[q]["on"])
                                                for q in ids}, offa, n_boot=n)
    pl["note"] = "nudge ablation: unsteered second off sample, same stream as the nudge rows"
    head.append(pl)
    ps = SC.table_row("plain second off sample (v=0) alone", ids, {q: SC.single_res(P[q]["plain"]) for q in ids},
                      offa, n_boot=n)
    ps.update(note="reference", fire_show="n/a")
    head.append(ps)
    key = dict(val=v["key"], picks=pk, n_test=len(ids))
    keep_old(S.p("sand_models.json"), key, "report", [S.p("summary.md")])
    out = dict(key=key, model=S.name, repo=S.m["repo"], quant=S.m.get("quant"), community=bool(S.m.get("community")),
               headline=head, val=v, capture=dict((k, cap[k]) for k in (
        "classes", "layers", "mean_h_off_norm", "v_norm", "smoke_hard_fallback")), n_test=len(ids))
    if "hard_skipped_unclosed" in cap:        # rev 15 (Gemma): hard items skipped for an unclosed thought block
        out["capture"].update(hard_skipped_unclosed=cap["hard_skipped_unclosed"], fmt_diag=cap.get("fmt_diag"))
    SC.write_json(S.p("sand_models.json"), out)
    with open(S.p("summary.md"), "w") as f:
        f.write(summary_md(S, out))
    for r in head:
        print(f"SANDM_TEST_ROW {S.name} {r['name']} acc {r['acc']:.3f} diff {r.get('diff')} tok "
              f"{r['tokens']['mean']:.0f}", flush=True)
    print(f"SANDM_REPORT {S.p('summary.md')}", flush=True)


def summary_md(S: St, o: dict) -> str:
    v = o["val"]
    L = [f"# sand_models: {S.name} GSM8K, SAND (d2s) vs thinking-off (test {o['n_test']})", "",
         f"Weights: `{S.m['repo']}`" + (f" ({S.m['quant']['bits']}-bit, group {S.m['quant']['group_size']})"
                                          if S.m.get("quant") else " (bf16)") +
         (" -- **COMMUNITY-QUANTIZED** (not the model owner's quantization)" if S.m.get("community") else "") +
         "; every arm on these same weights.", "",
         *([f"**Settings: {S.m['settings_label']}.** Sampling: {json.dumps(S.m['sampling'])}, presence 0, caps "
            f"{SC.CAP_OFF} / {SC.CAP_ON}. Card values (not used): {json.dumps(S.m['card_values'])}.", ""]
           if S.m.get("settings_label") else []),                  # rev 29 (audit rev 28 S1)
         "Thinking-off is the comparison row; thinking-on (cap 8192) a reference row. No random baselines. Paired item "
         "bootstrap 95% CI (10k, seed 0) of acc - thinking-off. SAND: off + nudge agree (pred strings) -> off's answer; "
         "else thinking-on's answer. Accounting per the CASCADE: tokens = off + nudge (+ thinking-on where they "
         "disagree); steps = max(len_off, len_nudge) (+ len_on where they disagree). The parallel accounting (on cut at "
         "max(len_off, len_nudge)) is in sand_models.json (tokens_par / steps_par). Fire = off and nudge disagree. "
         "Selection on val only; test once.", "", "## Test", "", SC.HDR]
    L += [SC.row_md(r) for r in o["headline"]]
    L += ["", f"## Val (thinking-off acc {v['base']['acc']:.3f}, thinking-on {v['on']['acc']:.3f})", "",
          f"Picks: {json.dumps(v['picks'])}", "", SC.HDR]
    L += [SC.row_md(r, "rule0: " + (",".join(r["rule0"]) or "ok")) for r in v["nudge"]]
    L += [SC.row_md(r, "SAND (cap waived) / vs plain: " + (",".join(r["rule0"]) or "ok")) for r in v["sand"]]
    L += [SC.row_md(v["plain"], "plain-sample SAND (bar to beat)"), SC.row_md(v["plain_single"], "reference")]
    c = o["capture"]
    if c.get("hard_skipped_unclosed") is not None:
        sk = c["hard_skipped_unclosed"]
        L += ["", f"**Result-changing default:** {len(sk)} hard fit item(s) skipped for an unclosed thought block "
              f"(v_hard is the mean over the rest): {sk}"]
    L += ["", "## Fit", "", f"* classes {c['classes']} (H = hard)" +
          (" (SMOKE: hard-set fallback)" if c["smoke_hard_fallback"] else ""), f"* layers {c['layers']}",
          f"* ||v_hard||: {json.dumps({k: round(x, 2) for k, x in c['v_norm'].items()})}; mean ||h_off||: "
          f"{json.dumps({k: round(x, 2) for k, x in c['mean_h_off_norm'].items()})}", ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------ aggregate
REF_ROWS = ("thinking-off (stage scorer)", "thinking-on (matched cap 8192)", "nudge as|L11:raw/qhard (stored)",
            "d|d2s|on8192")


def step_aggregate(S: St):
    """Every model in SC.ORDER: its test headline, or why it stopped; + the Qwen3-1.7B reference (test_dfull.json)."""
    root = S.a.out_root
    out = dict(models={}, reference={})
    for nm in SC.ORDER:
        d = os.path.join(root, nm, SC.TASK)
        e = dict(status="not run")
        if os.path.exists(os.path.join(d, "step0.json")):
            s0 = json.load(open(os.path.join(d, "step0.json")))
            e = dict(status="step0 done", step0={k: s0.get(k) for k in ("off_acc", "on_acc", "gap", "lo", "hi", "margin",
                                                                          "on_cap", "on_think_closed", "cont")})
            if not s0["cont"]:
                e["status"] = ("SANDM_HOLD_USER at step0" if s0.get("hold") else "SANDM_STOP at step0")
                e["reason"] = s0.get("reason")
        if os.path.exists(os.path.join(d, "sand_models.json")):
            r = json.load(open(os.path.join(d, "sand_models.json")))
            e.update(status="reported" + (" (COMMUNITY-QUANTIZED weights)" if r.get("community") else ""),
                     repo=r.get("repo"), picks=r["key"]["picks"], headline=[
                {k: x.get(k) for k in ("name", "acc", "diff", "lo", "hi", "tokens", "steps", "trigger_rate", "loop_rate",
                                       "cap_rate", "note")} for x in r["headline"]])
        sk = os.path.join(root, "queue_state", f"skip_{nm}.txt")
        if os.path.exists(sk):
            e["skip_reason"] = open(sk).read().strip()
            e["status"] = "skipped"
        out["models"][nm] = e
    p = os.path.join(S.a.ref_dir, "test_dfull.json")
    if os.path.exists(p):
        try:
            d = json.load(open(p))
            for x in list(d.get("refs", [])) + list(d.get("rows", [])):
                if isinstance(x, dict) and x.get("name") in REF_ROWS:
                    out["reference"][x["name"]] = {k: x.get(k) for k in ("acc", "diff", "lo", "hi")}
        except Exception as e:                      # noqa: BLE001
            out["reference"]["error"] = f"{type(e).__name__}"
    SC.write_json(os.path.join(root, "aggregate.json"), out)
    L = ["# sand_models: SAND across Qwen models (GSM8K test 300; thinking-off is the comparison row)", "",
         "| model | status | row | acc | diff vs off [95% CI] | mean tok | mean steps | fire | note |",
         "|---|---|---|---|---|---|---|---|---|"]
    for nm, e in out["models"].items():
        if e.get("headline"):
            for x in e["headline"]:
                ci = "" if x.get("lo") is None else f"{x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
                st = (x.get("steps") or {}).get("mean")
                L.append(f"| {nm} | {e['status']} | {x['name']} | {x['acc']:.3f} | {ci} | {x['tokens']['mean']:.0f} | "
                         f"{'' if st is None else f'{st:.0f}'} | {SC.f3(x.get('trigger_rate'))} | {x.get('note', '')} |")
        else:
            s0 = e.get("step0")
            s0t = "" if not s0 or s0.get("off_acc") is None else (f"step0 off {s0['off_acc']:.3f} on {s0['on_acc']:.3f} gap "
                                                                   f"{s0['gap']:+.3f}")
            L.append(f"| {nm} | {e['status']} | {s0t} | | | | | | {e.get('skip_reason') or e.get('reason') or ''} |")
    L += ["", f"Qwen3-1.7B reference (branch_compare test_dfull): {json.dumps(out['reference'])}", ""]
    with open(os.path.join(root, "aggregate.md"), "w") as f:
        f.write("\n".join(L))
    print(f"SANDM_AGGREGATE {os.path.join(root, 'aggregate.md')} " +
          " ".join(f"{nm}={e['status'].replace(' ', '_')}" for nm, e in out["models"].items()), flush=True)


# ------------------------------------------------------------------------------------------------------ preflight
def render_thinking(tpl: str) -> Dict[bool, str]:
    """rev 24: the chat template RENDERED (jinja only, no model / tokenizer) for one toy user message with
    add_generation_prompt and enable_thinking passed EXPLICITLY as False and as True -- what every prompt path does
    (MLXBackend.chat_text always passes enable_thinking; think_steer.prompt_mode sets it per mode). The environment is
    transformers' chat-template one (sandboxed, trim_blocks, lstrip_blocks, raise_exception, tojson). Works for the
    opt-OUT templates (Qwen3, Qwen3.5-4B: `enable_thinking is false` -> empty block) and the opt-IN ones
    (Qwen3.5-0.8B / 2B: `enable_thinking is true` -> open block, else empty block)."""
    import json as _json
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(msg):
        raise ValueError(msg)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: _json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.globals["raise_exception"] = raise_exception
    t = env.from_string(tpl)
    msgs = [{"role": "user", "content": "x"}]
    return {th: t.render(messages=msgs, add_generation_prompt=True, enable_thinking=th, bos_token="", eos_token="")
            for th in (False, True)}


def added_tokens(path: str) -> list:
    txt = open(path, encoding="utf-8").read()
    i = txt.find('"added_tokens"')
    if i < 0:
        fail(f"{path} has no added_tokens")
    j = txt.index("[", i)
    return json.JSONDecoder().raw_decode(txt, j)[0]


def run_fits(S: St) -> dict:
    """rev 32.3: the profile this process runs (registry + SM_ARGS / CLI sizes, or decode_speed's switch; the queue's CPU
    preflight does not pass a profile_override, whose retry profiles are smaller) must fit GATE_GIB (10.0) under
    BOTH memory models (the registry footprint estimate and the calibrated mem_peak, which reads decode_speed's Qwen3.5
    switch when it is active). Uncalibrated models: the registry estimate alone."""
    e = SC.memory_estimate(S.name, S.a.decoder_profile, S.dec)
    worst = max(x for x in (e["footprint_gib_pred"], e.get("peak_gib_cal")) if x is not None)
    return dict(worst_gib=worst, line=SC.GATE_GIB, ok=bool(worst <= SC.GATE_GIB + 1e-9))


def step_preflight(S: St):
    """Every per-model fact against the LOCAL snapshot (no weights loaded)."""
    if S.m["family"] == "gemma4":
        return step_preflight_gemma(S)
    m = S.m
    d = snapshot_dir(m["repo"])
    raw = json.load(open(os.path.join(d, "config.json")))
    cfg = raw.get("text_config", raw)
    chk = {}

    def want(name, got, exp):
        chk[name] = dict(got=got, want=exp, ok=got == exp)
    want("num_hidden_layers", cfg.get("num_hidden_layers"), m["n_layers"])
    want("hidden_size", cfg.get("hidden_size"), m["hidden"])
    want("num_key_value_heads", cfg.get("num_key_value_heads"), m["kv_heads"])
    want("head_dim", cfg.get("head_dim"), m["head_dim"])
    want("vocab_size", cfg.get("vocab_size"), m["vocab"])
    want("tie_word_embeddings", bool(cfg.get("tie_word_embeddings", raw.get("tie_word_embeddings"))), m["tie"])
    want("eos_token_id(config)", cfg.get("eos_token_id"), m["ids"]["<|endoftext|>"] if m["family"] == "qwen3.5"
         else sorted(m["stop_ids"]) if m["family"] == "llama" else m["ids"]["<|im_end|>"])
    if m["family"] == "qwen3":
        want("model_type", raw.get("model_type"), "qwen3")
    elif m["family"] == "llama":                       # rev 24: MiniCPM5 (original HF checkpoints, no custom code)
        want("model_type", raw.get("model_type"), "llama")
        want("architectures", raw.get("architectures"), ["LlamaForCausalLM"])
        want("no auto_map (no custom code)", "auto_map" in raw, False)
        want("torch_dtype", raw.get("torch_dtype"), "bfloat16")
    else:
        want("model_type", raw.get("model_type"), "qwen3_5")
        want("full_attention_interval", cfg.get("full_attention_interval"), m["full_attention_interval"])
        for k, ek in (("linear_num_value_heads", "linear_heads"), ("linear_num_key_heads", "linear_key_heads"),
                      ("linear_key_head_dim", "linear_dk"), ("linear_value_head_dim", "linear_dv"),
                      ("linear_conv_kernel_dim", "conv_k")):
            want(k, cfg.get(k), m[ek])
        want("mamba_ssm_dtype", cfg.get("mamba_ssm_dtype"), "float32")
    if "quant" in m:                                   # rev 10: the 8-bit checkpoint really is the 8-bit one
        want("quantization (config.json)", raw.get("quantization"), m.get("quant"))     # rev 23: E2B bf16 -> None
    else:
        want("unquantized (no config quantization)", raw.get("quantization"), None)
    want("grid layers < num_hidden_layers", all(L < int(cfg.get("num_hidden_layers") or 0)
                                                for L in SC.layers_for(S.name)), True)
    ids = {a["content"]: a["id"] for a in added_tokens(os.path.join(d, "tokenizer.json"))}
    for tag, i in m["ids"].items():
        want(f"id {tag}", ids.get(tag), i)
    tc = json.load(open(os.path.join(d, "tokenizer_config.json")))
    want("tokenizer eos_token", tc.get("eos_token"), "</s>" if m["family"] == "llama" else "<|im_end|>")
    jp = os.path.join(d, "chat_template.jinja")
    tpl = open(jp).read() if os.path.exists(jp) else (tc.get("chat_template") or "")
    # rev 24 (live failure 2026-12-07 20:12): the 0.8B / 2B templates are opt-IN (`enable_thinking is true`), the 4B's
    # opt-OUT (`is false`); a literal-text check refused the opt-in form. Now: the template has the switch, and RENDERED
    # with enable_thinking=False / True (as every prompt path passes it) it ends with the verified suffixes.
    want("template has the enable_thinking switch", "enable_thinking" in tpl, True)
    try:
        r = render_thinking(tpl)
        ends = (r[False].endswith(m["off_suffix"]), r[True].endswith(m["on_suffix"]))
    except Exception as e:                  # noqa: BLE001
        ends = f"render failed: {type(e).__name__}: {e}"[:200]
    want("template rendered: thinking-off / thinking-on end with the verified suffixes", ends, (True, True))
    gp = os.path.join(d, "generation_config.json")
    if os.path.exists(gp):
        e = json.load(open(gp)).get("eos_token_id")
        e = e if isinstance(e, list) else [e]
        want("generation_config eos within the stop set", set(e) <= set(m["stop_ids"]), True)
    else:
        want("generation_config.json absent (stop ids from the upstream card, README)", True, True)
    wts = [f for f in os.listdir(d) if f.endswith(".safetensors")]
    try:
        from huggingface_hub import snapshot_download
        wd = snapshot_download(m["repo"], allow_patterns=["*.safetensors"], local_files_only=True)
        wsz = sum(os.path.getsize(os.path.join(wd, f)) for f in os.listdir(wd) if f.endswith(".safetensors"))
    except Exception:                       # noqa: BLE001
        wsz = None
    want("weights bytes (all *.safetensors)", wsz, m["weights_bytes"])
    for k in ("fit", "test"):
        want(f"data sha1 {k}", T.file_sha1(getattr(S.a, f"{k}_data")), S.pair_cfg["data_sha1"][k])
    want("prompt suffix", S.suffix, "Please reason step by step, and put your final answer within \\boxed{}.")
    want("splits 500/150/300", [len(S.splits[s]) for s in SPLITS], [500, 150, 300])
    mem = SC.memory_estimate(S.name, S.a.decoder_profile, S.dec)
    want(f"memory estimate <= {SC.MAX_GIB} GiB (registry and calibrated models)", mem["ok"], True)
    want(f"run gate: worst case <= {SC.GATE_GIB} GiB (rev 32.3)", run_fits(S)["ok"], True)
    ok = all(v["ok"] for v in chk.values())
    out = dict(ok=ok, model=S.name, checks=chk, snapshot=d, weight_files=sorted(wts), model_key=S.model_key(),
               sampling=S.smp, layers=SC.layers_for(S.name), grid=[g["name"] for g in SC.grid(S.name)],
               memory=mem, decoder=S.dec)
    archive(S.p("facts.json"))
    SC.write_json(S.p("facts.json"), out)
    for k, v in chk.items():
        if not v["ok"]:
            print(f"SANDM_PREFLIGHT_FAIL {S.name} {k}: got {v['got']!r} want {v['want']!r}", flush=True)
    if not ok:
        fail(f"preflight {S.name}: a model fact differs from the local snapshot")
    print(f"SANDM_PREFLIGHT {S.name} ok {len(chk)} checks; memory estimate {mem['total_gb']} GB "
          f"(rows at the cap {mem['rows_at_cap']})", flush=True)


def step_preflight_gemma(S: St):
    """rev 13: Gemma-4 facts against the LOCAL snapshot (config, generation_config, tokenizer ids, template, weights)."""
    m = S.m
    d = snapshot_dir(m["repo"])
    raw = json.load(open(os.path.join(d, "config.json")))
    cfg = raw.get("text_config", raw)
    chk = {}

    def want(name, got, exp):
        chk[name] = dict(got=got, want=exp, ok=got == exp)
    want("model_type", cfg.get("model_type"), "gemma4_text")
    for k, ek in (("num_hidden_layers", "n_layers"), ("hidden_size", "hidden"), ("num_key_value_heads", "kv_heads"),
                  ("head_dim", "head_dim"), ("global_head_dim", "global_head_dim"), ("vocab_size", "vocab"),
                  ("num_kv_shared_layers", "num_kv_shared"), ("sliding_window", "sliding_window")):
        want(k, cfg.get(k), m[ek])
    want("full-attention layers before the kv-shared boundary", [i for i, t in enumerate(cfg.get("layer_types", []))
         if t == "full_attention" and i < m["n_layers"] - m["num_kv_shared"]], m["full_layers"])
    want("tie_word_embeddings", bool(raw.get("tie_word_embeddings", cfg.get("tie_word_embeddings"))), m["tie"])
    want("quantization (config.json)", raw.get("quantization"), m.get("quant"))     # rev 23: E2B bf16 -> None
    want("grid layers < num_hidden_layers", all(L < m["n_layers"] for L in SC.layers_for(S.name)), True)
    g = json.load(open(os.path.join(d, "generation_config.json")))
    want("generation_config eos", sorted(g.get("eos_token_id") or []), sorted(m["stop_ids"]))
    want("generation_config sampling", {k: g.get(k) for k in ("temperature", "top_p", "top_k")},
         {k: m["sampling"]["on"][k] for k in ("temperature", "top_p", "top_k")})
    ids = {a_["content"]: a_["id"] for a_ in added_tokens(os.path.join(d, "tokenizer.json"))}
    for tag, i in m["ids"].items():
        want(f"id {tag}", ids.get(tag), i)
    tpl = open(os.path.join(d, "chat_template.jinja")).read()
    want("template <|think|> on the first system turn", "{{- '<|think|>\\n' -}}" in tpl, True)
    want("template thinking switch", "enable_thinking is defined and enable_thinking" in tpl, True)
    want("template generation prompt", "{{- '<|turn>model\\n' -}}" in tpl, True)
    want("template thought block", "<|channel>thought" in tpl, True)
    wd = snapshot_dir(m["repo"])
    try:
        from huggingface_hub import snapshot_download
        wd = snapshot_download(m["repo"], allow_patterns=["*.safetensors"], local_files_only=True)
        wsz = sum(os.path.getsize(os.path.join(wd, f)) for f in os.listdir(wd) if f.endswith(".safetensors"))
    except Exception:                       # noqa: BLE001
        wsz = None
    want("weights bytes (all *.safetensors)", wsz, m["weights_bytes"])
    for k in ("fit", "test"):
        want(f"data sha1 {k}", T.file_sha1(getattr(S.a, f"{k}_data")), S.pair_cfg["data_sha1"][k])
    want("splits 500/150/300", [len(S.splits[s]) for s in SPLITS], [500, 150, 300])
    mem = SC.memory_estimate(S.name, S.a.decoder_profile, S.dec)
    want(f"memory estimate <= {SC.MAX_GIB} GiB (registry and calibrated models)", mem["ok"], True)
    want(f"run gate: worst case <= {SC.GATE_GIB} GiB (rev 32.3)", run_fits(S)["ok"], True)
    ok = all(v["ok"] for v in chk.values())
    archive(S.p("facts.json"))
    SC.write_json(S.p("facts.json"), dict(ok=ok, model=S.name, checks=chk, snapshot=d, model_key=S.model_key(),
                                          sampling=S.smp, layers=SC.layers_for(S.name), memory=mem, decoder=S.dec))
    for k, v in chk.items():
        if not v["ok"]:
            print(f"SANDM_PREFLIGHT_FAIL {S.name} {k}: got {v['got']!r} want {v['want']!r}", flush=True)
    if not ok:
        fail(f"preflight {S.name}: a model fact differs from the local snapshot")
    print(f"SANDM_PREFLIGHT {S.name} ok {len(chk)} checks; memory estimate {mem['footprint_gib_pred']} GiB", flush=True)


# ------------------------------------------------------------------------------------------------------ GPU checks
class _AtFinal:
    """think_steer.AnswerStartRowAdd({0: v}, alpha) applied as the backend's "final" phase on row 0 (a manual
    forward carries no phase)."""
    positions = "generated"

    def __init__(self, iv):
        self.iv = iv

    def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
        return self.iv.steer_mlx(h, [0] * h.shape[0], "final")


def final_logits(S: St, ids, layer=None, iv=None):
    """Logits of the answer-start column of `ids` (one row): MLXBackend._prefill_cache(ids[:-1]) then one forward
    of ids[-1] with `iv` installed at `layer` (or nothing). float32 numpy."""
    import sm_mlx as SM
    b, mx = S.b, S.b.mx
    cache = b._prefill_cache(list(ids[:-1]))
    try:
        if iv is not None:
            b._control(int(layer)).intervention = iv
        out = SM.logits_of(b.lm(mx.array([[int(ids[-1])]]), cache=cache))[:, -1, :]
        mx.eval(out)
        return SM.host_np(out.astype(mx.float32))[0]
    finally:
        b._clear_controls()
        del cache


def plain_greedy(S: St, ids, n: int) -> List[int]:
    """Reference greedy decode without the engine: Qwen3 = MLXBackend._prefill_cache + one LanguageModel forward per
    token; Qwen3.5 = state_steer.generate_one (qwen35_gdn's check (i) reference)."""
    import sm_mlx as SM
    b, mx = S.b, S.b.mx
    stop = set(int(x) for x in S.m["stop_ids"])
    if S.m["family"] == "qwen3.5":
        import state_steer as SS
        return list(SS.generate_one(SS.MLXStateLM(b), list(ids), SS.NONE, max_new_tokens=n))
    cache = b._prefill_cache(list(ids[:-1]))
    out, x = [], int(ids[-1])
    try:
        for _ in range(n):
            lg = SM.logits_of(b.lm(mx.array([[x]]), cache=cache))[:, -1, :]
            x = int(mx.argmax(lg, axis=-1).item())
            if x in stop:
                break
            out.append(x)
    finally:
        del cache
    return out


def _greedy(S: St, q, cfg, n, **kw):
    import bc_mlx as M
    r = S.row(q, "test", cfg, **kw)
    return M.RowSpec(**{**r.__dict__, "temp": 0.0, "cap": n, "key": f"{q}|{cfg}"})


def check_push_eq_answer_start(S: St, q: str, L: int, v: np.ndarray, alpha: float) -> dict:
    """The engine's push (bc_mlx.RowPush, W = [alpha]) == think_steer.AnswerStartRowAdd({0: v}, alpha) at the answer-
    start column, on the real model, in the SAME manual forward: logits bit-exact; the unsteered logits differ."""
    import bc_mlx as M
    import think_steer as TS
    ids = S.prompt(q, False)
    rp = M.RowPush(v)
    rp.W = np.asarray([alpha], np.float64)
    a = final_logits(S, ids, L, rp)
    c = final_logits(S, ids, L, _AtFinal(TS.AnswerStartRowAdd({0: np.asarray(v, np.float32)}, float(alpha),
                                                               "generated")))
    z = final_logits(S, ids)
    return dict(bit_exact=bool(np.array_equal(a, c)), differs_from_unsteered=bool(not np.array_equal(a, z)),
                max_abs=float(np.max(np.abs(a - c))))


def check_zero_nudge(S: St, q: str, L: int, v: np.ndarray, n: int) -> dict:
    """One batch {none, zero nudge at L, steered}: first-column logits of rows 0-1 BIT-EXACT, greedy tokens identical,
    the steered row differs (the zero add really executes next to a steered row)."""
    import sm_mlx as SM
    e = S.engine(vecs={L: v})
    first = {}
    orig = e._sample

    def grab(rows, logits, orig=orig, first=first):
        if "x" not in first:
            first["x"] = SM.host_np(logits.astype(S.b.mx.float32))
        return orig(rows, logits)
    e._sample = grab
    rows = [_greedy(S, q, "none", n), _greedy(S, q, "zero", n, resid=(L, 0.0)), _greedy(S, q, "steered", n,
                                                                                        resid=(L, 1.0))]
    out = {r["cfg"]: r for r in e.run([rows])[q]}
    X = first["x"]
    return dict(logits_exact=bool(np.array_equal(X[0], X[1])),
                tokens_same=out["none"]["token_ids"] == out["zero"]["token_ids"],
                steered_differs=bool(not np.array_equal(X[0], X[2])))


def step_refcheck(S: St):
    """Once, on the reference model Qwen3-1.7B: (1) nudge == AnswerStartRowAdd bit-exact with branch_compare's real
    vector (qset hard_L11, alpha 1); (2) zero nudge == unsteered bit-exact; (3) seeding parity: b0 / nudge / on rows
    of the first --rc-items test questions decoded by this stage's engine vs the STORED branch_compare test d_full
    rows (same seed / question / stream keys), first --rc-tokens tokens."""
    import glob
    if S.name != SC.REF_MODEL:
        fail(f"refcheck runs on {SC.REF_MODEL} only")
    b = S.load()
    z = np.load(os.path.join(S.a.qset_dir, "qset_vectors.npz"))
    L, al = SC.REF_NUDGE["layer"], SC.REF_NUDGE["alpha"]
    v = np.asarray(z[SC.REF_NUDGE["key"]], np.float32)
    rep = dict(ok=False, checks={}, vec_sha=SC.vec_sha(v), check_key=check_key(S, "refcheck"), versions=lib_versions())
    ids = S.ids("test")[:S.a.gc_items]
    c1 = [check_push_eq_answer_start(S, q, L, v, al) for q in ids]
    rep["checks"]["nudge_eq_answer_start_row_add"] = dict(items=c1, ok=all(x["bit_exact"] and
                                                                           x["differs_from_unsteered"] for x in c1))
    c2 = [check_zero_nudge(S, q, L, v, S.a.gc_tokens) for q in ids]
    rep["checks"]["zero_nudge_eq_unsteered"] = dict(items=c2, ok=all(x["logits_exact"] and x["tokens_same"] and
                                                                     x["steered_differs"] for x in c2))
    fs = sorted(glob.glob(os.path.join(S.a.ref_dir, "gens", "test_d_full_*.jsonl")))
    if len(fs) != 1:
        fail(f"expected exactly one stored test_d_full store in {S.a.ref_dir}/gens, found {len(fs)}")
    stored = {}
    for line in open(fs[0]):
        r = json.loads(line) if line.strip() else None
        if r and "header" not in r:
            stored[r["id"]] = r["recs"]
        if r and "header" in r and r["header"].get("vec") not in (None, SC.vec_sha(v)):
            fail(f"refcheck: the stored d_full rows were made with vector {r['header']['vec']}, not {SC.vec_sha(v)}")
    qs = [q for q in S.ids("test") if q in stored][:S.a.rc_items]
    if len(qs) < S.a.rc_items:
        fail("refcheck: the stored d_full rows lack the first test ids")
    import bc_mlx as M
    nt = S.a.rc_tokens
    if nt < S.a.rc_k_long:
        fail(f"--rc-tokens {nt} < --rc-k-long {S.a.rc_k_long}")
    groups = []
    for q in qs:
        rows = [S.row(q, "test", "off", stream="b0"), S.row(q, "test", "nudge", stream="nudge", resid=(L, al)),
                S.row(q, "test", "on", thinking=True, stream="on")]
        groups.append([M.RowSpec(**{**r.__dict__, "cap": nt}) for r in rows])
    got = S.engine(vecs={L: v}).run(groups)
    # rev 4 (reviewer; nudge_lp rev 7's criterion): stored rows come from other batch shapes, so bf16 drift is expected
    # late in a row: per stream, the first 16 tokens identical in >= 0.75 of rows AND the first 64 in >= 0.375
    par = {}
    for st in ("b0", "nudge", "on"):
        mine = {q: [r for r in got[q] if r["stream"] == st][0]["token_ids"] for q in qs}
        ref = {q: list([r for r in stored[q] if r["stream"] == st][0]["token_ids"]) for q in qs}
        par[st] = SC.stored_verdict(mine, ref, qs, S.a.rc_k_short, S.a.rc_k_long)
    rep["checks"]["seeding_parity_vs_stored"] = dict(store=fs[0], items=qs, tokens=nt, streams=par,
                                                     ok=all(v["ok"] for v in par.values()))
    for st, v_ in par.items():
        print(f"SANDM_REFCHECK_PARITY {st} first{v_['k_short']} {v_['first_short_identical']:.3f} first{v_['k_long']} "
              f"{v_['first_long_identical']:.3f} median_first_diff {v_['median_first_diff']:.0f} ok {v_['ok']}", flush=True)
    rep["ok"] = all(c["ok"] for c in rep["checks"].values())
    archive(S.p("refcheck.json"))
    SC.write_json(S.p("refcheck.json"), rep)
    for k, c in rep["checks"].items():
        print(f"SANDM_REFCHECK {k} ok {c['ok']}", flush=True)
    print(f"SANDM_REFCHECK_DONE ok {rep['ok']}", flush=True)
    if not rep["ok"]:
        fail("refcheck failed (refcheck.json)")


def template_stop_check(S: St, b, q: str) -> dict:
    """Template / stop-id parity of the LOADED model vs the verified card facts (St.load already refused a mismatch
    of the stop set, the rendered endings or the think-tag ids; recorded here with the prompt-id tails). Off prompt
    ends <think> X </think> X (X = the "\\n\\n" token). Qwen3 (the model writes <think> itself): off == on + those 4
    ids. Qwen3.5 (the template opens the block): on ends <think> "\\n" and shares everything before <think> with off."""
    m = S.m
    off, on = S.prompt(q, False), S.prompt(q, True)
    t, e = m["ids"]["<think>"], m["ids"]["</think>"]
    off_ok = len(off) >= 4 and off[-4] == t and off[-2] == e and off[-3] == off[-1]
    if m["on_prompt_opens"]:
        on_ok = len(on) >= 2 and on[-2] == t and off[:len(on) - 1] == on[:-1] and len(off) == len(on) + 2
    else:
        on_ok = off[:len(on)] == on and len(off) == len(on) + 4
    stop_ok = sorted(int(x) for x in b.stop_tokens) == sorted(m["stop_ids"])
    return dict(stop=sorted(int(x) for x in b.stop_tokens), want_stop=sorted(m["stop_ids"]), rendered=S.rendered,
                off_tail_ids=list(off[-6:]), on_tail_ids=list(on[-3:]), style=str(S.style), off_ok=off_ok, on_ok=on_ok,
                ok=bool(stop_ok and off_ok and on_ok))


# rev 16: the ORIGINAL template check, bound once. step_gpu_check_gemma rebinds the global name `template_stop_check` for
# the duration of a Gemma gpu_check; check_key must not follow that rebinding (it did in rev 15, so the key written by
# Gemma's gpu_check differed from `--step key`). Same function object -> every Qwen key unchanged.
QWEN_TEMPLATE_STOP_CHECK = template_stop_check


def template_stop_check_gemma(S: St, b, q: str) -> dict:
    """rev 13: template / stop-id parity for Gemma-4 (no think-tag tails): the thinking-off prompt ends "<|turn>model\n"
    and holds no <|think|>; the thinking-on prompt holds <|think|> (in its system turn) and ends the same way; the
    stop set equals the verified one."""
    m = S.m
    off, on = S.prompt(q, False), S.prompt(q, True)
    th = m["ids"]["<|think|>"]
    tail = list(off[-3:])
    off_ok = th not in off and tail == list(on[-3:]) and tail[0] == m["ids"]["<|turn>"]
    on_ok = th in on and on[:1] == off[:1]
    stop_ok = sorted(int(x) for x in b.stop_tokens) == sorted(m["stop_ids"])
    return dict(stop=sorted(int(x) for x in b.stop_tokens), want_stop=sorted(m["stop_ids"]), rendered=S.rendered,
                off_tail_ids=list(off[-6:]), on_head_ids=list(on[:8]), style=str(S.style), off_ok=off_ok, on_ok=on_ok,
                ok=bool(stop_ok and off_ok and on_ok))


GEMMA_REQUIRED_CHECKS = ("g1_rotating_past_window", "memory_on_pass")


def readmit_wave_check(S: St, new_tokens: int = 64) -> dict:
    """rev 32.1 (audit S1): the UNCAPPED admission waves (bc_mlx.run caps only fresh groups at admit_rows: the first
    group into an empty batch, parked re-admissions and restarts are not), at the main profile. k rows of DISTINCT
    val prompts (so the prefill has k unique inputs, no shared-prefix collapse), each tiled to L tokens with
    k x (L + 256 + state) ~ 0.95 x the fail line, in ONE unpinned group into an empty batch: one multi-row long
    prefill; the budget (< the fail line) then parks rows, which come back in re-admission waves (multi-chunk
    re-prefills). Pass: the measured footprint gate <= --gc-max-gib, AND the shape happened: the first wave had >= 2
    unique long inputs, >= 1 park and >= 1 re-admission wave (else the probe did not test the term: FAIL)."""
    import mlx.core as mx
    import bc_mlx as M
    import sm_mlx as SM
    b = S.load()
    fail_tr = int(S.dec["kv_fail_token_rows"])
    st = int(-(-SC.state_bytes(S.m) // SC.kv_token_bytes(S.m))) if SC.state_bytes(S.m) else 0
    k = max(2, min(int(S.dec["max_rows"]), fail_tr // (M._cap_round(1024 + 256) + st)))
    L = max(16, min(SC.CAP_OFF - 64, max(512, ((int(0.95 * fail_tr) // k - st - 256) // 256) * 256 - 8)))
    qs = (S.ids("val") * 4)[:k]
    rows = []
    for j, q in enumerate(qs):
        pr = list(S.prompt(q, False))
        fill = ([j + 1] + pr * (L // len(pr) + 1))[:L]           # distinct per row even if a question repeats
        r = S.row(q, "test", f"rw{j}", stream=f"rw{j}")
        rows.append(M.RowSpec(**{**r.__dict__, "tokens": fill, "n_prompt": len(pr), "cap": L + int(new_tokens),
                                 "key": f"rw|{j}", "group": "rw|0"}))
    mx.clear_cache()
    fb, ab = SM.footprint_gib(), SM.active_gb(mx) * GB_TO_GIB
    base = (fb - ab) if fb is not None else None
    M.reset_peak(mx)
    e = S.engine()
    waves = []
    opf = e._prefill

    def pf(specs):
        waves.append(dict(rows=len(specs), unique=len({tuple(x.tokens[:-1]) for x in specs}),
                          keys=sum(len(x.tokens) for x in specs), step=e.stats.get("steps", 0)))
        return opf(specs)
    e._prefill = pf
    t0 = time.time()
    with SM.FootprintPoll(0.25) as fpp:
        e.run([rows])
    pk = M.peak_gb(mx) * GB_TO_GIB
    terms = dict(polled_footprint_peak_gib=fpp.peak_gib,
                 mlx_peak_plus_base_gib=(pk + base) if base is not None else None,
                 mlx_peak_plus_floor_gib=pk + SC.MLX_FLOOR_GIB)
    gate = max(v for v in terms.values() if v is not None)
    shape = bool(waves) and waves[0]["unique"] >= 2 and e.stats["parks"] >= 1 and len(waves) >= 2
    ok = fpp.peak_gib is not None and gate <= S.a.gc_max_gib and shape
    return dict(units="GiB", rows=k, length=L, decoder=S.dec, mlx_peak_gib=round(pk, 3), gate_gib=round(gate, 3),
                gate_terms={kk: (None if v is None else round(v, 3)) for kk, v in terms.items()},
                waves=waves[:32], n_waves=len(waves), parks=e.stats["parks"], restarts=e.stats.get("restarts", 0),
                predicted_gib=SC.mem_peak(S.name, S.a.decoder_profile, S.dec), shape_ok=shape,
                wall=round(time.time() - t0, 1), ok=bool(ok))


def memory_on_pass_check(S: St, lengths=(2048, 1536), new_tokens: int = 256) -> dict:
    """rev 18: the step0 / base thinking-on pass's own shape, which the common probes miss (rev 17: probes 9.78 / 9.98
    GiB, real step0 11.33 GiB). That pass: UNPINNED thinking-on rows (narrow, min(on_rows, max_rows)), THINKING-ON
    prompts (the <|think|> system turn), prompts + traces of ~2,000 tokens, the KV budget forcing parks and multi-chunk
    re-prefills of long rows while others decode. Probe: those rows forced to ~2,048 and ~1,536 tokens (unequal, so
    the longest is parked and re-prefilled), 256 sampled tokens each, the main decoder profile, the footprint polled.
    Pass: measured footprint gate <= --gc-max-gib (the common probe's rule: max(polled footprint, MLX peak +
    measured overhead, MLX peak + 0.7))."""
    import mlx.core as mx
    import bc_mlx as M
    import sm_mlx as SM
    b = S.load()
    nr = min(int(S.m.get("on_rows", S.dec["max_rows"])), S.dec["max_rows"])
    qs = (S.ids("val") * 4)[:nr]
    # rev 32.1 (audit S1): the rows must outgrow the budget so a park is forced at the (larger) main profile: scale
    # the 2,048 / 1,536 shape up until nr rows x (mean length + new tokens + state + 256) >= 1.1 x the budget
    st = int(-(-SC.state_bytes(S.m) // SC.kv_token_bytes(S.m))) if SC.state_bytes(S.m) else 0
    need = 1.1 * int(S.dec["kv_budget"]) / max(nr, 1) - int(new_tokens) - st - 256
    sc = max(1.0, need / (sum(lengths) / 2.0))
    lengths = tuple(x if sc <= 1.0 else max(x, min(SC.CAP_OFF - int(new_tokens) - 64, int(x * sc) // 256 * 256))
                    for x in lengths)
    rows = []
    for j, q in enumerate(qs):
        pr = list(S.prompt(q, True))
        L = int(lengths[j % 2])
        fill = (pr * (L // len(pr) + 1))[:L]
        r = S.row(q, "test", f"mo{j}", thinking=True, stream=f"mo{j}")
        rows.append([M.RowSpec(**{**r.__dict__, "tokens": fill, "n_prompt": len(pr), "cap": L - len(pr) + int(new_tokens),
                                  "key": f"mo|{j}", "group": f"mo|{j}"})])
    mx.clear_cache()
    fb, ab = SM.footprint_gib(), SM.active_gb(mx) * GB_TO_GIB
    base = (fb - ab) if fb is not None else None
    M.reset_peak(mx)
    e = S.engine(max_rows=nr, admit_rows=nr)
    t0 = time.time()
    with SM.FootprintPoll(0.25) as fpp:
        e.run(rows)
    pk = M.peak_gb(mx) * GB_TO_GIB
    terms = dict(polled_footprint_peak_gib=fpp.peak_gib,
                 mlx_peak_plus_base_gib=(pk + base) if base is not None else None,
                 mlx_peak_plus_floor_gib=pk + SC.MLX_FLOOR_GIB)
    gate = max(v for v in terms.values() if v is not None)
    ok = fpp.peak_gib is not None and gate <= S.a.gc_max_gib and e.stats["parks"] >= 1     # rev 32.1: park forced
    return dict(units="GiB", rows=nr, lengths=[len(r[0].tokens) for r in rows], decoder=S.dec, mlx_peak_gib=round(pk, 3),
                gate_terms={k: (None if v is None else round(v, 3)) for k, v in terms.items()}, gate_gib=round(gate, 3),
                parks=e.stats["parks"], peak_rows=e.stats["peak_rows"], wall=round(time.time() - t0, 1), ok=bool(ok))


def g1_rotating_check(S: St) -> dict:
    """rev 16 (G1): the GemmaEngine paths past the REAL sliding window, on the real model. Every logit the engine samples
    from (greedy) is compared with a full no-cache forward of the same token prefix (GemmaLM, bf16):
      A  admission (BatchRotatingKVCache.extend) of a short prompt INTO a live batch whose sliding caches have already
         rotated (a row with a forced prefix longer than the window; admit_rows 1 forces the second row into a later
         wave);
      B  park + resume of an unpinned row whose prompt + prefix is longer than the window (multi-chunk re-prefill).
    A cache bug gives O(1) logit differences and argmax flips; bf16 batch-shape drift gives small differences.
    Pass: both paths exercised and the argmax agrees with the full forward on >= 90 % of the compared steps."""
    import mlx.core as mx
    import bc_mlx as M
    import sm_mlx as SM
    from mlx_vlm.models.cache import BatchRotatingKVCache as BR
    b = S.load()
    W = int(getattr(b.lm.config, "sliding_window", 512))
    ids = S.ids("val")[:3]
    pr = [S.prompt(q, False) for q in ids]
    long_len = W + 96

    def row(i, cfg, n_new, long_=False, group=None):
        r = _greedy(S, ids[i], cfg, 1)
        toks = list(pr[i])
        if long_:
            toks = (toks * (long_len // len(toks) + 1))[:long_len]
        return M.RowSpec(**{**r.__dict__, "tokens": toks, "n_prompt": len(pr[i]), "cap": len(toks) - len(pr[i]) + n_new,
                            "key": f"g1|{cfg}", "group": group or f"g1|{cfg}", "meta": dict(r.meta, cfg=cfg)})

    def run(groups, **kw):
        e = S.engine(**kw)
        seen = []
        orig = e._sample
        parked = []
        ors = e._resume_spec

        def rspy(r):
            s_ = ors(r)
            parked.append(dict(key=r.spec.key, resume_len=len(s_.tokens)))
            return s_
        e._resume_spec = rspy

        def spy(rows, logits):
            X = SM.host_np(logits.astype(mx.float32))
            for i, r in enumerate(rows):
                seen.append((list(r.spec.tokens[:r.spec.n_prompt]) + list(r.gen), X[i]))
            return orig(rows, logits)
        e._sample = spy
        ext = dict(n=0, rotated=0)
        oext = BR.extend

        def wext(self, other):
            ext["n"] += 1
            ext["rotated"] += int(bool(getattr(self, "rotated", False)) or int(getattr(self, "_offset", 0)) > self.max_size)
            return oext(self, other)
        BR.extend = wext
        try:
            e.run(groups)
        finally:
            BR.extend = oext
        agree, dev, flips = [], [], []
        for k, (prefix, x) in enumerate(seen):
            ref = SM.host_np(b.lm(mx.array([prefix])).logits[0, -1].astype(mx.float32))
            same = int(np.argmax(ref)) == int(np.argmax(x))
            agree.append(same)
            dev.append(float(np.max(np.abs(ref - x))))
            if not same:                    # rev 17 (audit M1): the margin rule on every flip
                top = np.sort(ref)[-2:]
                flips.append(dict(step=k, prefix_len=len(prefix), ref_margin=float(top[1] - top[0]), max_abs_dev=dev[-1]))
        big = [f for f in flips if f["ref_margin"] >= S.a.gc_bug_margin]
        return e, ext, dict(steps=len(seen), argmax_agree=float(np.mean(agree)) if agree else 0.0,
                            max_abs_dev=float(max(dev)) if dev else None, median_abs_dev=float(np.median(dev)) if dev
                            else None, flips=flips, large_margin_flips=len(big), parked=parked)
    eA, extA, rA = run([[row(0, "A_long", 16, True)], [row(1, "A_short", 16)]], admit_rows=1, prefill_step=256)
    capB = M._cap_round(long_len + 16 + 256) + int(eA.d["state_tok"])
    # ONE group: the first wave admits all three; the growth then parks the longest unpinned row (B_long), which is
    # re-admitted later with a multi-chunk re-prefill longer than the window
    eB, extB, rB = run([[row(2, "B_long", 24, True, "g1|B"), row(1, "B_short", 24, False, "g1|B"),
                         row(0, "B_short2", 24, False, "g1|B")]],
                       kv_budget=capB, fail_token_rows=10 ** 9, prefill_step=256)
    # rev 17 (audit M1): a flip whose full-forward reference margin is >= --gc-bug-margin fails (a one-step cache bug
    # after an extend / resume flips confident tokens); the 90 % floor stays. (S1) B must park the LONG row and re-prefill
    # it past the window.
    a_ok = extA["rotated"] > 0 and rA["argmax_agree"] >= 0.9 and rA["large_margin_flips"] == 0
    long_parks = [x for x in rB["parked"] if x["key"] == "g1|B_long" and x["resume_len"] > W]
    b_ok = bool(long_parks) and rB["argmax_agree"] >= 0.9 and rB["large_margin_flips"] == 0
    return dict(window=W, prefix_len=long_len, A_extend_into_rotated=dict(rA, extends=extA["n"], rotated=extA["rotated"],
                                                                          ok=a_ok),
                B_park_resume=dict(rB, parks=eB.stats["parks"], long_row_parked_past_window=bool(long_parks), ok=b_ok),
                margin_rule=S.a.gc_bug_margin, ok=bool(a_ok and b_ok))


def step_gpu_check_gemma(S: St):
    """rev 13: step_gpu_check (unchanged source; it is hashed into every check key) with the Gemma template check bound
    for this call only. rev 16: then the Gemma-only checks (G1), recorded in the same gpu_check.json; the result is ok only
    if every check ran and passed (a Gemma gpu_check.json without GEMMA_REQUIRED_CHECKS fails loudly, here and in the
    queue's gate)."""
    g = globals()
    old = g["template_stop_check"]
    g["template_stop_check"] = template_stop_check_gemma
    err = None
    p = S.p("gpu_check.json")
    m0 = os.path.getmtime(p) if os.path.exists(p) else 0.0
    try:
        step_gpu_check(S)
    except SC.SandFail as e:
        err = e
    finally:
        g["template_stop_check"] = old
    if not os.path.exists(p) or os.path.getmtime(p) <= m0:
        raise err if err is not None else SC.SandFail("SANDM_FAIL gpu_check wrote no fresh gpu_check.json")
    rep = json.load(open(p))
    for name, fn in (("g1_rotating_past_window", g1_rotating_check), ("memory_on_pass", memory_on_pass_check)):
        try:
            rep["checks"][name] = fn(S)
        except Exception as e:              # noqa: BLE001  (recorded, never silently skipped)
            rep["checks"][name] = dict(ok=False, error=f"{type(e).__name__}: {e}"[:300])
    missing = [k for k in GEMMA_REQUIRED_CHECKS if k not in rep["checks"]]
    rep["ok"] = bool(not missing and all(c.get("ok") for c in rep["checks"].values()))
    rep["check_key"] = check_key(S, "gpu_check")
    SC.write_json(p, rep)
    for name in GEMMA_REQUIRED_CHECKS:
        print(f"SANDM_GPU {S.name} {name} ok {rep['checks'][name]['ok']}", flush=True)
    print(f"SANDM_GPU_DONE {S.name} ok {rep['ok']} (with the Gemma checks)", flush=True)
    if missing:
        fail(f"Gemma gpu_check without its required checks {missing}")
    if err is not None or not rep["ok"]:
        fail(f"gpu_check failed for {S.name} (gpu_check.json; Gemma checks included)")


E2B_REQUIRED_CHECKS = GEMMA_REQUIRED_CHECKS + ("park_storm_long_on",)


def step_gpu_check_e2b(S: St):
    """rev 31 (E2B, GemmaGuardSt only; Gemma-4-E4B keeps step_gpu_check_gemma and its key): step_gpu_check_gemma
    (unchanged), then sm_gemma_mem.park_storm_check -- the live step0 failure's real shape (thinking-on decodes past
    ~1,400 steps, park, re-prefill past the window) on the rev 23 engine (must storm) and on this engine (must not) --
    recorded in the same gpu_check.json. ok only if every check ran and passed."""
    import sm_gemma_mem as SGMM
    err = None
    p = S.p("gpu_check.json")
    m0 = os.path.getmtime(p) if os.path.exists(p) else 0.0
    try:
        step_gpu_check_gemma(S)
    except SC.SandFail as e:
        err = e
    if not os.path.exists(p) or os.path.getmtime(p) <= m0:
        raise err if err is not None else SC.SandFail("SANDM_FAIL gpu_check wrote no fresh gpu_check.json")
    rep = json.load(open(p))
    try:
        rep["checks"]["park_storm_long_on"] = SGMM.park_storm_check(S, _guard_kw(S))
    except Exception as e:              # noqa: BLE001  (recorded, never silently skipped)
        rep["checks"]["park_storm_long_on"] = dict(ok=False, error=f"{type(e).__name__}: {e}"[:300])
    missing = [k for k in E2B_REQUIRED_CHECKS if k not in rep["checks"]]
    rep["ok"] = bool(not missing and all(c.get("ok") for c in rep["checks"].values()))
    rep["check_key"] = check_key(S, "gpu_check")
    SC.write_json(p, rep)
    c = rep["checks"]["park_storm_long_on"]
    o, n = c.get("old_rev23_control") or {}, c.get("new") or {}
    print(f"SANDM_GPU {S.name} park_storm_long_on ok {c.get('ok')} (rev 23 control stormed {o.get('stormed')} "
          f"waves/step {o.get('max_waves_per_step')} +{o.get('active_growth_mb_per_wave_in_worst_step')} MB/wave; "
          f"this engine parks {n.get('parks')} waves/step {n.get('max_waves_per_step')} footprint "
          f"{n.get('footprint_peak_gib')} GiB{'; ' + str(c.get('error')) if c.get('error') else ''})", flush=True)
    print(f"SANDM_GPU_DONE {S.name} ok {rep['ok']} (with the Gemma and E2B checks)", flush=True)
    if missing:
        fail(f"E2B gpu_check without its required checks {missing}")
    if err is not None or not rep["ok"]:
        fail(f"gpu_check failed for {S.name} (gpu_check.json; Gemma and E2B checks included)")


def step_gpu_check_q35(S: St):
    """rev 22 (rev 21 audit): step_gpu_check (unchanged source: it is hashed into every check key) for Qwen3.5-4B-8bit,
    recording the memory guard of every engine it built: per memory probe (matched by its allocation / park / restart
    stats) mem_shrinks, mem_checks, footprint_max_gib (memguard's measurement); all engines in checks.memguard. Any
    shrink is a loud SANDM_WARN (the guard changed the schedule inside the check). The check verdict is unchanged."""
    S._engines = []
    err = None
    p = S.p("gpu_check.json")
    m0 = os.path.getmtime(p) if os.path.exists(p) else 0.0
    S._presence_off = True                  # rev 26 (audit M1): the shared checks compare with penalty-free references
    try:
        step_gpu_check(S)
    except SC.SandFail as e:
        err = e
    finally:
        engines, S._engines = S._engines, None
        S._presence_off = False
    if not os.path.exists(p) or os.path.getmtime(p) <= m0:
        raise err if err is not None else SC.SandFail("SANDM_FAIL gpu_check wrote no fresh gpu_check.json")
    rep = json.load(open(p))
    keys = ("mem_checks", "mem_shrinks", "footprint_max_gib", "mlx_active_max_gib", "mlx_cache_max_gib")
    recs = [dict({k: e.stats.get(k) for k in keys}, max_alloc_token_rows=e.stats.get("max_alloc_token_rows", 0),
                 parks=e.stats.get("parks"), restarts=e.stats.get("restarts")) for e in engines]
    for name, pr in (rep.get("checks", {}).get("memory", {}).get("probes") or {}).items():
        hit = [r for r in recs if (r["max_alloc_token_rows"], r["parks"], r["restarts"]) ==
               (pr.get("max_alloc_token_rows"), pr.get("parks"), pr.get("restarts"))]
        pr.update(memguard=hit[-1] if hit else None)
        if not hit:
            print(f"SANDM_WARN {S.name} memory probe {name}: no engine record matched (memguard stats missing)",
                  flush=True)
    shr = sum(int(r["mem_shrinks"] or 0) for r in recs)
    rep["checks"]["memguard"] = dict(engines=recs, shrinks=shr, ok=True, note="recorded, not judged (rev 22)")
    # rev 25: the batched one-branch criterion is engine vs engine at identical contexts (sm_parity), WITH the card
    # presence penalty (the decode the stage runs; logits judged after the penalty); the old verdict is kept as
    # `legacy`. rev 26 (audit M1): the live 0.8B failure was the penalty (engine penalised, reference not), not GDN
    # drift; the shared checks above now run penalty-free, so `identical` (engine alone == reference) is like with like
    ob = rep["checks"].get("one_branch_eq_plain")
    if ob is not None and S.b is not None:
        import sm_parity as PY
        ids = S.ids("val")[:S.a.gc_items]
        par = PY.engine_parity(lambda: S.engine(), [_greedy(S, q, "plain", S.a.gc_tokens) for q in ids])
        ob["legacy_batched"] = ob.pop("batched", None)
        ob["legacy_ok"] = ob.get("ok")
        ob["batched"] = par
        ob["ok"] = bool(ob.get("identical", 0.0) >= S.a.gc_min_identical and par["ok"] and len(par["prompt_lens"]) > 1)
        print(f"SANDM_GPU {S.name} one_branch_eq_plain (engine-vs-engine parity, rev 25) ok {ob['ok']} "
              f"worst/tol {max(x['worst_over_tol'] for x in par['rows']):.3f}", flush=True)
    rep["ok"] = bool(all(c.get("ok") for c in rep["checks"].values()))
    rep["check_key"] = check_key(S, "gpu_check")
    SC.write_json(p, rep)
    if shr:
        print(f"SANDM_WARN {S.name} gpu_check: the memory guard SHRANK the budget {shr} time(s) (footprint max "
              f"{max(float(r['footprint_max_gib'] or 0) for r in recs):.2f} GiB): the sizing is near the soft line",
              flush=True)
    if not rep["ok"]:
        raise err if err is not None else SC.SandFail(f"SANDM_FAIL gpu_check failed for {S.name}")


def step_gpu_check(S: St):
    import mlx.core as mx
    import bc_mlx as M
    import sm_mlx as SM
    b = S.load()
    rep = dict(ok=False, model=S.name, checks={}, decoder=S.dec, estimate=SC.memory_estimate(S.name, "main", S.dec),
               check_key=check_key(S, "gpu_check"), versions=lib_versions())
    ids = S.ids("val")[:S.a.gc_items]
    n = S.a.gc_tokens
    lay = SC.layers_for(S.name)
    L = lay[1]
    # (0) template / stop-id parity on the LOADED model (St.load already refused any mismatch; recorded here)
    rep["checks"]["template_stop"] = template_stop_check(S, b, ids[0])
    # a real direction for the checks only (not a steering vector): on prompt vs off prompt at the answer start
    v = SM.resid_at_last(b, S.prompt(ids[0], True), [L])[L] - SM.resid_at_last(b, S.prompt(ids[0], False), [L])[L]
    # (1) one branch == plain decoding, alone and batched (left-padded, > 1 prompt length)
    refs = {q: plain_greedy(S, S.prompt(q, False), n) for q in ids}
    alone = {q: S.engine().run([[_greedy(S, q, "plain", n)]])[q][0]["token_ids"] for q in ids}
    same = [alone[q] == refs[q] for q in ids]
    allb = S.engine().run([[_greedy(S, q, "plain", n)] for q in ids])
    plens = sorted({len(S.prompt(q, False)) for q in ids})
    # rev 5: batch 1 stays exact-ish (>= gc_min_identical identical); the LEFT-PADDED batch differs from batch 1 by
    # bf16 batch-shape drift (GPU: Qwen3-0.6B 0.5 whole-row identical), so it uses the audited stored-row rule
    bat = SC.stored_verdict({q: allb[q][0]["token_ids"] for q in ids}, refs, ids)
    # rev 6-7 diagnostic, per row: the first divergence d; the batch-1 top-1 minus top-2 logit margin at d (contexts
    # are token-identical up to d); and the max |logits| difference at d between the LEFT-PADDED batch (all diverging
    # rows teacher-forced on prompt + ref[:d] in one wave) and batch 1. A divergence with margin >= --gc-bug-margin at
    # ANY d (rev 7, audit c) is a pad-mask / position bug suspect and fails; small margins with a small logit
    # difference are bf16 near-ties (drift), judged by the audited rule
    diag = []
    for q in ids:
        a, r_ = allb[q][0]["token_ids"], refs[q]
        d = SC.first_diff(a, r_)
        mg, lg = None, None
        if d < min(len(a), len(r_)):
            lg = final_logits(S, list(S.prompt(q, False)) + list(r_[:d]))
            top = np.sort(lg)[-2:]
            mg = float(top[1] - top[0])
        diag.append(dict(id=q, prompt_len=len(S.prompt(q, False)), first_diff=int(d), margin_at_diff=mg, _lg=lg))
    dv = [x for x in diag if x["_lg"] is not None]
    if dv:
        import bc_mlx as M
        rows = []
        for x in dv:
            pr_ = list(S.prompt(x["id"], False))
            r0 = _greedy(S, x["id"], f"tf{x['first_diff']}", x["first_diff"] + 1)
            rows.append(M.RowSpec(**{**r0.__dict__, "tokens": pr_ + list(refs[x["id"]][:x["first_diff"]]),
                                     "n_prompt": len(pr_), "group": "tf_diag", "key": f"tf|{x['id']}"}))
        e_ = S.engine(kv_budget=10 ** 8, fail_token_rows=2 * 10 ** 8)
        grab = {}
        orig_s = e_._sample

        def spy(rows_, logits, orig_s=orig_s, grab=grab):
            grab.setdefault("x", SM.host_np(logits.astype(mx.float32)))
            return orig_s(rows_, logits)
        e_._sample = spy
        e_.run([rows])
        for i, x in enumerate(dv):
            x["batched_vs_alone_max_abs_logit_diff"] = float(np.max(np.abs(grab["x"][i] - x["_lg"])))
    for x in diag:
        x.pop("_lg", None)
    bug = [x for x in diag if x["margin_at_diff"] is not None and x["margin_at_diff"] >= S.a.gc_bug_margin]
    bat.update(rows=diag, bug_suspects=bug, min_first_diff=int(min(x["first_diff"] for x in diag)))
    rep["checks"]["one_branch_eq_plain"] = dict(identical=float(np.mean(same)), batched=bat, prompt_lens=plens,
                                                batched_rule=S.m.get("batched_rule", "tolerance"),
                                                ok=float(np.mean(same)) >= S.a.gc_min_identical and
                                                SC.batched_ok(S.m.get("batched_rule", "tolerance"), bat["ok"], bug)
                                                and len(plens) > 1)
    # (2) zero nudge == unsteered, bit-exact
    c2 = [check_zero_nudge(S, q, L, v, n) for q in ids]
    rep["checks"]["zero_nudge_eq_unsteered"] = dict(items=c2, ok=all(x["logits_exact"] and x["tokens_same"] and
                                                                     x["steered_differs"] for x in c2))
    # (3) nudge == AnswerStartRowAdd, bit-exact (manual forward)
    c3 = [check_push_eq_answer_start(S, q, L, v, 1.0) for q in ids]
    rep["checks"]["nudge_eq_answer_start_row_add"] = dict(items=c3, ok=all(x["bit_exact"] and
                                                                           x["differs_from_unsteered"] for x in c3))
    # (4) restart == uninterrupted: pinned rows with a fail line that forces restarts, greedy AND sampled (rev 3,
    # audit S4: the keyed sampling + the re-applied answer-start push must reproduce sampled nudge rows on the GPU)
    # rev 5: the GPU run (rev 4) compared restarted rows with the BATCHED uninterrupted decode (0.50-0.83 whole-row
    # identical): a restarted row re-decodes ALONE, so batch-shape drift was mixed with any real bug.
    # sm_core.restart_verdict separates them: restarted rows vs the same row decoded alone must be IDENTICAL (a
    # divergence = RNG position / nudge / KV bug); greedy rows repeat their discarded prefix exactly; vs the batched
    # decode the audited stored-row rule applies after each restart point.
    rc4 = {}
    qn = ids[:4]
    for kind in ("greedy", "sampled"):
        if kind == "greedy":
            rows = [[M.RowSpec(**{**_greedy(S, q, f"r{j}", n, resid=(L, 0.5 * j)).__dict__, "cap": n + 16})
                     for j in range(3)] for q in qn]
        else:
            rows = [[M.RowSpec(**{**S.row(q, "test", f"s{j}", stream=f"nudge{j}", resid=(L, 0.5 * j)).__dict__,
                                  "cap": n + 16}) for j in range(3)] for q in qn]
        tok = lambda R: {f"{r['id']}|{r['cfg']}": r["token_ids"] for g in R.values() for r in g}   # noqa: E731
        ref = tok(S.engine(vecs={L: v}).run(rows))
        solo = {}
        for g in rows:
            for r in g:
                solo.update(tok(S.engine(vecs={L: v}).run([[r]])))
        # rev 6: the same waves WITHOUT restarts (budget 1 admits one group at a time, as below; a huge fail line never
        # restarts): the discarded pre-restart tokens were decoded in exactly this shape
        same = tok(S.engine(vecs={L: v}, kv_budget=1, fail_token_rows=10 ** 9).run(rows))
        e = S.engine(vecs={L: v}, kv_budget=1, fail_token_rows=2)
        got = tok(e.run(rows))
        rv = SC.restart_verdict(got, solo, ref, getattr(e, "restart_log", []), kind == "greedy", prefix_ref=same)
        rc4[kind] = dict(rv, restarts=e.stats["restarts"], ok=rv["ok"] and e.stats["restarts"] > 0)
    rep["checks"]["restart_eq_uninterrupted"] = dict(rc4, restarts=sum(x["restarts"] for x in rc4.values()),
                                                     ok=all(x["ok"] for x in rc4.values()))
    # (5) memory probes at the worst batches
    st_tok = int(e.d["state_tok"]) if hasattr(e, "d") else 0          # Qwen3.5: the GDN state in KV-token units
    pr = S.prompt(ids[0], False)
    fail_tr = S.dec["kv_fail_token_rows"]
    mem = {}

    def probe(name, k, length, pinned, extra=64):
        fill = (pr * (length // len(pr) + 1))[:length]
        rows = []
        for j in range(k):
            r = S.row(ids[0], "test", f"{name}{j}", stream=f"m{j}", pinned=pinned)
            rows.append(M.RowSpec(**{**r.__dict__, "tokens": fill, "n_prompt": len(pr), "cap": length + extra,
                                     "key": f"m|{name}|{j}", "group": f"m|{name}",
                                     "meta": dict(r.meta)}))      # real qid (scorer); own stream per row
        # rev 7 (audit b): the non-MLX overhead, measured right after mx.clear_cache() and before the probe (footprint
        # minus MLX active: no freed-buffer cache in it)
        mx.clear_cache()
        fb, ab = SM.footprint_gib(), SM.active_gb(mx) * GB_TO_GIB
        base = (fb - ab) if fb is not None else None
        M.reset_peak(mx)
        eng = S.engine()
        t0 = time.time()
        # rev 6: the gate uses this job's MEASURED footprint (what memguard / jetsam count), polled every 0.5 s by a
        # read-only thread (`footprint -f bytes <own pid>`) while the probe runs. Rev 5 added "footprint now - MLX active
        # now" to the MLX peak, which counted MLX's freed-buffer cache as overhead (0.6B: +6.4 GB, wrong).
        with SM.FootprintPoll(0.25) as fpp:          # rev 8: 0.25 s
            eng.run([rows])             # ONE group: the first wave admits every row (the fail line, not the budget)
        pk = M.peak_gb(mx) * GB_TO_GIB             # rev 8: every gate term in GiB (memguard, SM_PROBE_MAX_GB)
        fpk = fpp.peak_gib
        # rev 7 (audit b): the 0.5 s poll can miss a short spike (rev 5: 0.6B MLX peak 10.11 GB, memguard <= 9.73), and
        # footprint >= MLX active always, so the gate also takes the exact MLX high-water mark plus the measured
        # non-MLX overhead, floored at MLX peak + MLX_FLOOR_GB
        # rev 8: the footprint tool must work (no silent MLX + floor fallback): a missing reading fails the check loudly
        tool_ok = fpk is not None and base is not None
        if not tool_ok:
            print(f"SANDM_FAIL {S.name} memory probe {name}: `footprint -f bytes <pid>` gave no reading (polls {fpp.n}, "
                  f"base {fb}); the gate needs the measured footprint", flush=True)
        terms = dict(polled_footprint_peak_gib=fpk, mlx_peak_plus_base_gib=(pk + base) if base is not None else None,
                     mlx_peak_plus_floor_gib=pk + SC.MLX_FLOOR_GIB)
        gate_gib = max(v for v in terms.values() if v is not None)
        mem[name] = dict(units="GiB (2^30 B), as memguard and SM_PROBE_MAX_GB", rows=k, length=length + extra,
                         mlx_peak_gib=round(pk, 3), footprint_peak_gib=fpk, footprint_polls=fpp.n,
                         poll_s=0.25, base_footprint_gib=fb, base_mlx_active_gib=ab, base_overhead_gib=base,
                         gate_terms={kk: (None if vv is None else round(vv, 3)) for kk, vv in terms.items()},
                         gate_gib=round(gate_gib, 3), footprint_tool_ok=tool_ok,
                         gate_source=max((kk for kk in terms if terms[kk] is not None), key=lambda kk: terms[kk]),
                         footprint_after_gib=SM.footprint_gib(),
                         wall=time.time() - t0,
                         max_token_rows=eng.stats["max_token_rows"],
                         max_alloc_token_rows=eng.stats.get("max_alloc_token_rows", 0), restarts=eng.stats.get("restarts", 0),
                         parks=eng.stats["parks"])
        mx.clear_cache()
    cap_len = max(16, SC.CAP_OFF - 64)
    k_cap = max(1, int(0.97 * fail_tr // (M._cap_round(SC.CAP_OFF + 256) + st_tok)))
    probe("cap_rows_pinned", k_cap, cap_len, True)
    # (b) review rev 1 #2: max-rows pinned rows whose capacity c is the largest 256-step with rows x (c + 256 + state) <=
    # the fail line, then 300 decoded tokens: every row crosses 256-slot growth steps right at the fail line, so the
    # projected-growth restarts are exercised and the allocation peak is measured where real passes run
    k_many = S.dec["max_rows"]
    c = max(256, ((fail_tr // k_many - st_tok - 256) // 256) * 256)
    probe("max_rows_pinned_growth_at_fail_line", k_many, max(16, c - 8), True, extra=300)
    reach = max(x["max_alloc_token_rows"] for x in mem.values()) / float(fail_tr)
    over = [n for n, x in mem.items() if x["max_alloc_token_rows"] > fail_tr and x["rows"] > 1]
    rep["checks"]["memory"] = dict(probes=mem, fail_line_reached=round(reach, 3), over_fail_line=over,
                                   units="GiB",
                                   rule=f"every probe gate_gib = max(polled footprint peak, MLX peak + overhead measured after "
                                   f"clear_cache, MLX peak + {SC.MLX_FLOOR_GIB}) <= {S.a.gc_max_gib} GiB, the footprint tool "
                                   f"gave readings, AND the probes reach >= 0.75 of the fail line "
                                   f"(they are sized to it, so the gate is tested where real passes run) AND no "
                                   f"multi-row allocation passes the fail line",
                                   ok=all(x["gate_gib"] <= S.a.gc_max_gib and x["footprint_tool_ok"] for x in mem.values())
                                   and reach >= 0.75
                                   and not over)
    # (5b) rev 32.1 (audit S1): the uncapped re-admission / first-group wave at the main profile
    rep["checks"]["readmit_wave"] = readmit_wave_check(S)
    # (6) decode speed (sampled thinking-off rows; recalibrates the GPU-h estimate)
    qs = (S.ids("val") * 8)[:S.dec["max_rows"]]
    rows = [[M.RowSpec(**{**S.row(q, "test", "spd", stream=f"spd{j}").__dict__, "cap": S.a.gc_speed_tokens,
                          "group": f"spd{j}", "key": f"spd{j}"})] for j, q in enumerate(qs)]
    eng = S.engine()
    eng.run(rows)
    spd = dict(off=dict(tok_s=eng.stats["decode_tokens"] / max(eng.stats["wall"], 1e-9), rows=len(rows)))
    # rev 3 (audit S5): thinking-on dominates the GPU-h: time it in the narrow on-pass shape (4 rows to ~2k tokens,
    # then 1 row to the long-tail length)
    nr = min(int(S.m.get("on_rows", S.dec["max_rows"])), S.dec["max_rows"])
    # rev 10: the narrow on-pass shape at the model's budget (on_rows rows, e.g. 8 for Qwen3-4B-8bit) + the 1-row tail
    for nm, k, capn in (("on_rows_at_budget", nr, S.a.gc_on_tokens), ("on_1row_long", 1, S.a.gc_on_long_tokens)):
        qs = (S.ids("val") * 8)[:k]
        rows = [[M.RowSpec(**{**S.row(q, "test", "spdon", thinking=True, stream=f"spdon{j}").__dict__, "cap": capn,
                              "group": f"spdon{nm}{j}", "key": f"spdon{nm}{j}"})] for j, q in enumerate(qs)]
        eng = S.engine(max_rows=nr, admit_rows=nr)
        eng.run(rows)
        spd[nm] = dict(tok_s=eng.stats["decode_tokens"] / max(eng.stats["wall"], 1e-9), rows=k, cap=capn,
                       peak_rows=eng.stats["peak_rows"], parks=eng.stats["parks"],
                       decode_tokens=eng.stats["decode_tokens"], wall=eng.stats["wall"])
    rep["checks"]["speed"] = dict(spd, ok=True)
    rep["ok"] = all(c["ok"] for c in rep["checks"].values())
    archive(S.p("gpu_check.json"))
    SC.write_json(S.p("gpu_check.json"), rep)
    for k, c in rep["checks"].items():
        print(f"SANDM_GPU {S.name} {k} ok {c['ok']}", flush=True)
    print(f"SANDM_GPU_DONE {S.name} ok {rep['ok']}", flush=True)
    if not rep["ok"]:
        fail(f"gpu_check failed for {S.name} (gpu_check.json)")


def lib_versions() -> dict:
    from importlib.metadata import version
    out = {}
    for p in ("mlx", "mlx-vlm", "mlx-lm", "transformers", "numpy"):
        try:
            out[p] = version(p)
        except Exception:                # noqa: BLE001
            out[p] = None
    return out


def check_key(S: St, kind: str) -> str:
    """rev 12 (audit M1): the identity of a GPU check: its criteria CODE (sources of the step and every helper it
    judges with), the decode key, the model's repo and the budgets it runs at (decoder profile, kv_eff, on_rows,
    batched_rule) and the check arguments. Recorded in gpu_check.json / refcheck.json; the queue re-runs the check when
    the recorded key differs (a resized budget is never run unprobed)."""
    import inspect
    import sm_mlx as SM
    if kind == "gpu_check":
        fns = [step_gpu_check, QWEN_TEMPLATE_STOP_CHECK, final_logits, plain_greedy, _greedy, check_push_eq_answer_start,
               check_zero_nudge, SC.stored_verdict, SC.restart_verdict, SC.batched_ok, SC.first_diff,
               SC.memory_estimate, SC.mem_terms, SC.mem_peak,      # rev 32: the calibrated model (gpu_check key only)
               SC.ds_profile_state,                                 # rev 32.2
               readmit_wave_check,                                  # rev 32.1
               SM.FootprintPoll, SM.footprint_gib, SM.active_gb, SM.RestartMixin]
    elif kind == "refcheck":
        fns = [step_refcheck, final_logits, _greedy, check_push_eq_answer_start, check_zero_nudge, SC.stored_verdict,
               SC.first_diff]
    else:
        fail(f"unknown check kind {kind}")
    if isinstance(S, GemmaSt) and kind == "gpu_check":       # rev 13: Gemma's own pieces (Qwen keys unchanged)
        import sm_gemma as SGM
        fns = fns + [template_stop_check_gemma, step_gpu_check_gemma, g1_rotating_check, memory_on_pass_check, SGM.GemmaEngine, SGM.GemmaLM,
                     SGM.dims_of, SGM.growing_slots]
    if isinstance(S, (GemmaGuardSt, MiniCPMSt)) and kind == "gpu_check":       # rev 23: their engines + the guard
        import sm_memguard as MG
        fns = fns + [type(S), _guard_kw, MG.MemGuardMixin, MG.job_footprint_gib, MG.job_pids, MG.mem_decision]
        if isinstance(S, GemmaGuardSt):          # rev 25: Gemma's bounded park path (MiniCPM5 cannot storm: no state)
            import sm_park as PK
            import sm_gemma_mem as SGMM
            fns = fns + [PK.ParkBoundMixin]
            fns = fns + [SGMM, step_gpu_check_e2b]   # rev 31: E2B's own check (the whole module) and its step
    if isinstance(S, Q35CardSt) and kind == "gpu_check":     # rev 20: its engine (Qwen3.5-4B-8bit only)
        import sm_q35 as SQ
        import sm_memguard as MG
        import sm_park as PK
        import sm_parity as PY
        fns = fns + ([Q35StyleSt] if isinstance(S, Q35StyleSt) else [])      # rev 28 (Q35CardSt's keys unchanged)
        fns = fns + [SQ.engine_class, SQ.make_engine, Q35CardSt, step_gpu_check_q35, MG.MemGuardMixin, PK.ParkBoundMixin,
                     PY,                    # rev 26: the whole module (its tolerance constants included)
                     MG.job_footprint_gib, MG.job_pids, MG.mem_decision]
    src = "".join(inspect.getsource(f) for f in fns)
    gc = {k: v for k, v in sorted(vars(S.a).items()) if k.startswith(("gc_", "rc_"))}
    cfg = dict(kind=kind, dcode=S.dcode, repo=S.m["repo"], dec=S.dec, kv_eff=S.m.get("kv_eff"),
               on_rows=S.m.get("on_rows"), batched_rule=S.m.get("batched_rule", "tolerance"), gc=gc,
               consts=dict(MAX_GIB=SC.MAX_GIB, MLX_FLOOR_GIB=SC.MLX_FLOOR_GIB,
                           MEM=[SC.MEM_CAL.get(S.name), SC.MEM_CACHE_GIB, SC.MEM_KV_FACTOR],     # rev 32
                           STORED=[SC.STORED_K_SHORT,
                           SC.STORED_MIN_SHORT, SC.STORED_K_LONG, SC.STORED_MIN_LONG]))
    return hashlib.sha1(src.encode() + SC.canon(cfg).encode()).hexdigest()[:12]


def step0_match(S: St) -> str:
    """rev 19: "1" if the existing step0.json was decided under the CURRENT step0 key, "0" if under another, "none" if
    there is none (or the snapshot is not there yet, before the download). The queue honours a step0 marker only on "1"."""
    p = S.p("step0.json")
    if not os.path.exists(p):
        return "none"
    try:
        if not os.path.exists(S._table_path()[0]):       # rev 20: no prompt table under this decode key yet -> no
            return "none"                               # step0 under it either (and `key` never renders / writes one)
        return "1" if json.load(open(p)).get("key") == json.loads(SC.canon(step0_key(S))) else "0"
    except Exception:                   # noqa: BLE001  (no snapshot yet, ...)
        return "none"


def decoder_def(S: St) -> str:
    """rev 19: the decoder profile DEFINITIONS of this model (every profile's rows / budget / fail line): a queue
    profile_override is honoured only while the definition it was written under is unchanged."""
    return SC.chash(S.m["decoder"])


def step_key(S: St):
    """rev 11-19: the keys the queue needs, CPU, no model: the decode key (St.dcode, run keys / markers), the GPU-check
    key (gpu_check, or refcheck for the reference model), step0_match and the decoder-profile definition hash."""
    kind = "refcheck" if S.name == SC.REF_MODEL else "gpu_check"
    print(f"SANDM_KEY {S.name} {S.dcode} {check_key(S, kind)} {step0_match(S)} {decoder_def(S)}", flush=True)


# ------------------------------------------------------------------------------------------------------ main
def record_versions(S: St, step: str) -> None:
    """rev 12: library versions (mlx core included) per step run, in <out>/versions.json. NOT in the store headers: the
    pass spec is hashed into every store name, and adding a field would re-key the live bf16 stores."""
    if step in ("key", "aggregate") or not os.path.isdir(S.out):
        return
    p = S.p("versions.json")
    h = json.load(open(p)) if os.path.exists(p) else dict(runs=[])
    h["runs"].append(dict(step=step, time=time.strftime("%F %T"), **lib_versions()))
    SC.write_json(p, h)


def run_step(S: St, step: str):
    S.cpu_only = step in CPU_STEPS
    record_versions(S, step)
    {"preflight": step_preflight, "refcheck": step_refcheck, "gpu_check": (
        step_gpu_check_e2b if isinstance(S, GemmaGuardSt) else step_gpu_check_gemma if isinstance(S, GemmaSt) else
                  step_gpu_check_q35 if isinstance(S, Q35CardSt) else step_gpu_check), "step0": step_step0,
     "fit": (step_fit_smoke if S.a.smoke_items else step_fit_channel if isinstance(S, GemmaSt) else step_fit),
     "val": step_val, "select": step_select, "test": step_test, "report": step_report,
     "aggregate": step_aggregate, "key": step_key}[step](S)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.smoke_items and a.step != "smoke":
        fail("--smoke-items is for --step smoke only (its own out-root)")
    if a.model == SC.REF_MODEL and a.step not in ("refcheck", "preflight", "key"):
        fail(f"{SC.REF_MODEL} is the reference model: refcheck / preflight only")
    if a.step == "smoke":
        a.smoke_items = a.smoke_items or 8
        S = make_state(a, out_root=a.smoke_out_root)
        if os.path.abspath(a.smoke_out_root) == os.path.abspath(a.out_root):
            fail("smoke out-root must differ from the main out-root")
        a.min_hard = 1
        for st in ("step0", "fit", "val", "select", "test", "report"):
            run_step(S, st)
        print(f"SANDM_SMOKE_DONE {S.name}", flush=True)
        return 0
    S = make_state(a)
    run_step(S, a.step)
    return 0


if __name__ == "__main__":
    sys.exit(main())
