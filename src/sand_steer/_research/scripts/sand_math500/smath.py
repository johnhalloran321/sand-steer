"""sand_math500 (stage sand_math500): SAND (d2s) on MATH-500, Qwen3-1.7B (bf16, MLX), thinking OFF steered toward
thinking ON -- a PURE TRANSFER test of the frozen GSM8K checkpoint (smath_core docstring). No fitting, no selection on
MATH, no gradient training, no random baselines. Every row is decoded by branch_compare's decoder (bc_mlx.Engine + the
sand_models row scheme and pinned-row restart, smath_mlx) with per-row keyed RNG (seed, question, stream, position).

Steps (each its own process; logs/queue_sand_math500.sh runs them in this order):
    key        CPU: print the decode key and the gpu_check key (the queue's run keys)
    data       CPU: the MATH-500 / MATH-train files (verified by sha1; built from the PINNED HF revisions if absent),
               the 300-question test ids (tasks.make_splits, the GSM8K rule) == the explicit list, the 50-problem probe
               (MATH train, disjoint by id and normalised problem text), subject x level balance -> data.json
    preflight  CPU: model facts vs the LOCAL snapshot, the frozen GSM8K vector (sha), memory estimate -> facts.json
    gpu_check  GPU gate: template / stop ids, one branch == plain decoding, zero nudge == unsteered (bit-exact), nudge ==
               think_steer.AnswerStartRowAdd (bit-exact), restart == uninterrupted, seeding parity vs the STORED GSM8K
               d_full rows (frozen checkpoint reproduced), memory probes (<= 10.5 GiB), decode speed -> gpu_check.json
    probe      GPU: thinking-off + thinking-on on the 50 MATH-train probe problems -> probe.json (health only; HOLD if
               thinking-on is broken at the cap; no test question is used for any decision)
    smoke      probe + test + report on N items (--smoke-items, own out-root)
    test       GPU: ONE shared-prefill pass per test question (off #1 b0, plain off #2, nudge) + ONE thinking-on pass
    report     CPU: SAND / DART-style d2s / off / on rows (primary string rule; value-equivalence variant), the
               d_full-layout export for the paper's derived_draft() -> sand_math500.json, summary.md, export/

    python scripts/sand_math500/smath.py --step <step> [--out-root outputs/sand_math500] [--cap-on 8192] [--n-test 300]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import smath_core as SC       # noqa: E402  (sets sys.path for bc_core / think_core / tasks)
import bc_core as B           # noqa: E402
import tasks as T             # noqa: E402
import think_core as C        # noqa: E402

ROOT = SC.ROOT
DECODE_VERSION = 1
GB_TO_GIB = 1e9 / 2 ** 30
STEPS = ("key", "data", "preflight", "gpu_check", "probe", "smoke", "test", "report")
CPU_STEPS = ("key", "data", "preflight", "report")


def fail(msg):
    SC.fail(msg)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--out-root", default="outputs/sand_math500")
    ap.add_argument("--smoke-out-root", default="outputs/sand_math500_smoke")
    ap.add_argument("--data-dir", default="data/think", help="holds math500/test.jsonl and math/train.jsonl")
    ap.add_argument("--build-dir", default="data/sand_math500", help="where the data step builds the files if absent")
    ap.add_argument("--gsm8k-dir", default=SC.GSM8K_DIR, help="branch_compare's GSM8K outputs (stored d_full rows)")
    ap.add_argument("--qset-dir", default=SC.QSET_DIR, help="the frozen GSM8K vector (qset_vectors.npz)")
    ap.add_argument("--pair-dir", default=SC.PAIR_DIR, help="the GSM8K think_steer pair (parity check data)")
    ap.add_argument("--gsm8k-test", default="data/think/gsm8k/test.jsonl")
    ap.add_argument("--cap-on", type=int, default=SC.CAP_ON_DEFAULT, choices=SC.CAPS_ON,
                    help="thinking-on cap: a SETTING (run key); 16384 is opt-in")
    ap.add_argument("--n-test", type=int, default=SC.N_TEST_DEFAULT, choices=(300, 500),
                    help="test questions: a SETTING (run key); 500 = the full benchmark (opt-in)")
    ap.add_argument("--probe-ack", action="store_true", help="the user accepted an unhealthy probe: test may run")
    ap.add_argument("--allow-rekey", action="store_true")
    g = ap.add_argument_group("decoder")
    g.add_argument("--decoder-profile", default="main", choices=("main", "retry"))
    g.add_argument("--prefill-step", type=int, default=512)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--smoke-items", type=int, default=0)
    gc = ap.add_argument_group("gpu_check")
    gc.add_argument("--gc-items", type=int, default=8)
    gc.add_argument("--gc-tokens", type=int, default=64)
    gc.add_argument("--gc-min-identical", type=float, default=0.75)
    gc.add_argument("--gc-max-gib", type=float, default=SC.MAX_GIB)
    gc.add_argument("--gc-speed-tokens", type=int, default=256)
    gc.add_argument("--gc-bug-margin", type=float, default=1.0)
    gc.add_argument("--gc-on-tokens", type=int, default=2048)
    gc.add_argument("--gc-on-long-tokens", type=int, default=6144)
    gc.add_argument("--rc-items", type=int, default=16)
    gc.add_argument("--rc-tokens", type=int, default=128)
    return ap


# ------------------------------------------------------------------------------------------------------ data files
def data_paths(a) -> Tuple[str, str]:
    """(MATH-500 file, MATH-train file): data/think's if their sha1s are the pinned ones, else the built copies."""
    for d, f5, ft in ((a.data_dir, "math500/test.jsonl", "math/train.jsonl"),
                      (a.build_dir, "math500_test.jsonl", "math_train.jsonl")):
        p5, pt = os.path.join(d, f5), os.path.join(d, ft)
        if os.path.exists(p5) and os.path.exists(pt) and T.file_sha1(p5) == SC.DATA_SHA1["math500"] and \
                T.file_sha1(pt) == SC.DATA_SHA1["math_train"]:
            return p5, pt
    return "", ""


def build_data(a) -> Tuple[str, str]:
    """Download the PINNED revisions into <build-dir>/raw (HF API; data only, read as JSON / parquet, never executed)
    and write the two jsonl files exactly as scripts/think/build_data.py does (same rows, same field order, same
    json.dumps), then require the pinned sha1s."""
    from huggingface_hub import snapshot_download
    raw = os.path.join(a.build_dir, "raw")
    d5 = snapshot_download(SC.MATH500_REPO, repo_type="dataset", revision=SC.MATH500_REV,
                           allow_patterns=["test.jsonl"], local_dir=os.path.join(raw, "math500"))
    dt = snapshot_download(SC.MATHTR_REPO, repo_type="dataset", revision=SC.MATHTR_REV,
                           allow_patterns=[f"{c}/train-00000-of-00001.parquet" for c in SC.MATH_CONFIGS],
                           local_dir=os.path.join(raw, "hendrycks_math"))
    rows5 = [dict(r) for r in T.read_records(os.path.join(d5, "test.jsonl"))]
    rowst = []
    for cfg in SC.MATH_CONFIGS:
        for r in T.read_records(os.path.join(dt, cfg, "train-00000-of-00001.parquet")):
            rowst.append(dict(problem=r["problem"], solution=r["solution"], level=r["level"], type=r["type"], config=cfg))
    out = {}
    for name, rows in (("math500_test.jsonl", rows5), ("math_train.jsonl", rowst)):
        p = os.path.join(a.build_dir, name)
        os.makedirs(a.build_dir, exist_ok=True)
        with open(p + ".tmp", "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        os.replace(p + ".tmp", p)
        out[name] = p
    for name, k in (("math500_test.jsonl", "math500"), ("math_train.jsonl", "math_train")):
        got = T.file_sha1(out[name])
        if got != SC.DATA_SHA1[k]:
            fail(f"built {out[name]} sha1 {got} != the pinned {SC.DATA_SHA1[k]}")
    return out["math500_test.jsonl"], out["math_train.jsonl"]


def load_ids(n_test: int) -> dict:
    d = json.load(open(SC.IDS_FILE))
    if d["seed"] != SC.SPLIT_SEED or len(d["test300"]) != 300 or len(d["probe50"]) != SC.N_PROBE:
        fail(f"{SC.IDS_FILE} malformed")
    return d


def step_data(S: "St"):
    a = S.a
    p5, pt = data_paths(a)
    built = False
    if not p5:
        print("SMATH_DATA building from the pinned revisions (data/think copies absent or different)", flush=True)
        p5, pt = build_data(a)
        built = True
    chk = {}

    def want(name, got, exp):
        chk[name] = dict(got=got, want=exp, ok=got == exp)
    raw5 = T.read_records(p5)
    rawt = T.read_records(pt)
    want("MATH-500 rows", len(raw5), SC.DATA_ROWS["math500"])
    want("MATH train rows", len(rawt), SC.DATA_ROWS["math_train"])
    want("MATH-500 fields", sorted(raw5[0].keys()), sorted(SC.MATH500_FIELDS))
    want("MATH-500 levels 1..5 (int)", sorted({int(r["level"]) for r in raw5}), [1, 2, 3, 4, 5])
    want("MATH-500 subjects", len({r["subject"] for r in raw5}), SC.N_SUBJECTS)
    want("MATH-500 unique ids", len({r["unique_id"] for r in raw5}), SC.DATA_ROWS["math500"])
    want("MATH train fields", sorted(rawt[0].keys()), sorted(["problem", "solution", "level", "type", "config"]))
    te = T.load_items(SC.TASK, p5, "test")
    tr = T.load_items(SC.TASK, pt, "fitval")
    want("MATH train items with a boxed answer", len(tr), SC.DATA_ROWS["math_train"])
    ids = SC.make_ids(tr, te, a.n_test)
    fixed = load_ids(a.n_test)
    want("probe ids == ids_seed0.json probe50", ids["probe"], fixed["probe50"])
    if a.n_test == 300:
        want("test ids == ids_seed0.json test300", ids["test"], fixed["test300"])
    else:
        want("test ids (n 500) == every MATH-500 id", sorted(ids["test"]), sorted(r["unique_id"] for r in raw5))
        want("first 300 of the n=500 order == test300", ids["test"][:300], fixed["test300"])
    want("probe / test disjoint (ids)", ids["disjoint_ids"], True)
    want("probe / test disjoint (normalised problem text)", ids["disjoint_text"], True)
    by = {r["unique_id"]: r for r in raw5}
    bal = dict(full=SC.balance(by, list(by)), test=SC.balance(by, ids["test"]))
    ok = all(v["ok"] for v in chk.values())
    out = dict(ok=ok, checks=chk, math500=p5, math_train=pt, built=built, sha1=SC.DATA_SHA1, n_test=a.n_test,
               test=ids["test"], probe=ids["probe"], balance=bal, n_dropped_test_overlap=ids["n_dropped_test_overlap"],
               revisions={SC.MATH500_REPO: SC.MATH500_REV, SC.MATHTR_REPO: SC.MATHTR_REV})
    os.makedirs(S.out, exist_ok=True)
    SC.write_json(S.p("data.json"), out)
    for k, v in chk.items():
        if not v["ok"]:
            print(f"SMATH_DATA_FAIL {k}: got {str(v['got'])[:200]!r} want {str(v['want'])[:200]!r}", flush=True)
    if not ok:
        fail("data: a dataset fact differs (data.json)")
    print(f"SMATH_DATA ok {len(chk)} checks; test {len(ids['test'])} probe {len(ids['probe'])} built {built}", flush=True)


# ------------------------------------------------------------------------------------------------------ state
class St:
    def __init__(self, a, out_root: Optional[str] = None):
        self.a = a
        self.name = SC.MODEL
        self.dec = dict(SC.DECODER[a.decoder_profile])
        tag = f"cap{a.cap_on}_n{a.n_test}"
        self.out = os.path.join(out_root or a.out_root, self.name, tag)
        self.b = None
        self._r = None
        self.cpu_only = False
        self._prompts: Dict[Tuple[str, bool], List[int]] = {}
        self._table_loaded = False
        self.items: Dict[str, dict] = {}
        self.split_ids: Dict[str, List[str]] = {}
        self.dcode = self._code_hash()

    # ---- data (after the data step)
    def load_data(self):
        p5, pt = data_paths(self.a)
        if not p5:
            fail("MATH data files absent or not the pinned ones: run --step data")
        te = T.load_items(SC.TASK, p5, "test")
        tr = T.load_items(SC.TASK, pt, "fitval")
        ids = SC.make_ids(tr, te, self.a.n_test)
        fixed = load_ids(self.a.n_test)
        if ids["probe"] != fixed["probe50"] or (self.a.n_test == 300 and ids["test"] != fixed["test300"]) or not ids["ok"]:
            fail("ids differ from ids_seed0.json or probe / test overlap: run --step data")
        for it in te + tr:
            self.items[it["id"]] = dict(it, task=SC.TASK)
        self.split_ids = dict(test=list(ids["test"]), probe=list(ids["probe"]))
        self.data_sha = dict(SC.DATA_SHA1)

    def ids(self, split):
        if not self.split_ids:
            self.load_data()
        ids = list(self.split_ids[split])
        return ids[:self.a.smoke_items] if self.a.smoke_items else ids

    def p(self, *parts):
        return os.path.join(self.out, *parts)

    def _code_hash(self):
        import inspect
        files = [os.path.join(HERE, "smath_mlx.py")]
        for d, f in DECODE_FILES:
            p = os.path.join(ROOT, d, f)
            files.append(p if os.path.exists(p) else os.path.join(SC.LIVE, d, f))
        srcs = [inspect.getsource(fn).encode() for fn in decode_funcs()]
        srcs.append(SC.canon(decode_consts()).encode())
        try:
            from importlib.metadata import version
            vlm = version("mlx-vlm")
        except Exception:               # noqa: BLE001
            vlm = "none"
        return hashlib.sha1(b"".join(B.strip_speedup(_read(f)) for f in files) + b"".join(srcs) + vlm.encode()
                            + f"|decode_version={DECODE_VERSION}".encode()).hexdigest()[:12]

    def renderer(self):
        if self.b is not None:
            return self.b
        if self._r is None:
            self._r = make_renderer(SC.REPO)
        return self._r

    def model_key(self) -> dict:
        return model_key(SC.REPO)

    def prompt_sha(self, split) -> str:
        h = hashlib.sha1()
        for q in self.ids(split):
            h.update(q.encode())
            for th in (False, True):
                h.update(np.asarray(self.prompt(q, th), np.int64).tobytes())
        return h.hexdigest()[:16]

    # ---- model
    def load(self):
        if self.b is not None:
            return self.b
        from steering.backends import load_backend
        import think_steer as TS
        import bc_step0 as S0
        b = load_backend(SC.REPO, "mlx", enable_thinking=False)
        b.stop_tokens = set(int(x) for x in b.stop_tokens) | set(int(x) for x in SC.EXTRA_STOP_IDS)
        if sorted(b.stop_tokens) != sorted(SC.STOP_IDS):
            fail(f"stop set {sorted(b.stop_tokens)} != the verified {SC.STOP_IDS}")
        msgs = [{"role": "user", "content": "x"}]
        with TS.prompt_mode(b, False):
            off_text = b.chat_text(msgs)
        with TS.prompt_mode(b, True):
            on_text = b.chat_text(msgs)
        if not off_text.endswith(SC.OFF_SUFFIX) or not on_text.endswith(SC.ON_SUFFIX):
            fail("rendered thinking switch differs from the verified template endings")
        TS.check_stop_tokens(b, off_text)
        self.style = C.detect_style(off_text, on_text, b.tokenizer.convert_tokens_to_ids)
        TS.check_style_ids(b.tokenizer, self.style)
        if self.style.name != "think_tag" or bool(self.style.on_prompt_opens) or \
                self.style.open_id != SC.IDS["<think>"] or self.style.end_id != SC.IDS["</think>"]:
            fail(f"unexpected thinking style {self.style}")
        self.piece = S0.load_piece(SC.REPO)
        self.b, self.TS = b, TS
        self.rendered = dict(off_tail=off_text[-48:], on_tail=on_text[-48:])
        if not self._table_loaded:
            self._load_table()
        for (q, th), ids in list(self._prompts.items()):
            if self.render(q, th) != ids:
                fail(f"prompt ids of {q} (thinking={th}) differ between the prompt table and the loaded backend")
        return b

    def render(self, qid, thinking):
        import think_steer as TS
        conv = [{"role": "user", "content": T.user_prompt(self.items[qid]["question"], SC.SUFFIX)}]
        r = self.renderer()
        with TS.prompt_mode(r, thinking):
            return list(r.chat_tokens(conv))

    def prompt(self, qid, thinking):
        k = (qid, thinking)
        if k not in self._prompts:
            if not self._table_loaded and qid in self.items and self.items[qid]["task"] == SC.TASK:
                self._load_table()
            if k not in self._prompts:
                self._prompts[k] = self.render(qid, thinking)
        return self._prompts[k]

    def _table_path(self):
        allids = [q for sp in ("probe", "test") for q in self.ids(sp)]
        key = dict(code=self.dcode, model=self.model_key(), suffix=SC.SUFFIX, ids=allids)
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
        it = self.items[qid]
        return B.make_record(live.gen, live.finish, lambda ids: tok.decode(ids, skip_special_tokens=True), self.style,
                             s.thinking, it["gold"], SC.LOOP, task=it["task"], id=qid, cfg=s.meta["cfg"],
                             stream=s.stream, mode="on" if s.thinking else "off", n_dec=live.n_dec)

    def row(self, qid, cfg, thinking=False, stream="b0", resid=None, pinned=False):
        import bc_mlx as M
        pr = self.prompt(qid, thinking)
        smp = SC.SAMPLING["on" if thinking else "off"]
        cap = self.a.cap_on if thinking else SC.CAP_OFF
        steered = resid is not None or pinned
        return M.RowSpec(key=f"{qid}|{cfg}", group=qid, branch=0, tokens=list(pr), n_prompt=len(pr), stream=stream,
                         temp=float(smp["temperature"]), top_p=float(smp["top_p"]), top_k=int(smp["top_k"]), cap=cap,
                         push=(0.0, None) if steered else None, gate=None, thinking=thinking,
                         meta=dict(qid=qid, cfg=cfg, resid=resid))

    def pass_spec(self, kind, split, **kw):
        return dict(stage=SC.STAGE, model_name=self.name, kind=kind, split=split, version=SC.VERSION, code=self.dcode,
                    model=self.model_key(), prompts=self.prompt_sha(split), seed=SC.SEED, sampling=SC.SAMPLING,
                    caps=dict(off=SC.CAP_OFF, on=self.a.cap_on), stop=sorted(SC.STOP_IDS), suffix=SC.SUFFIX,
                    data=SC.DATA_SHA1, loop=SC.LOOP, n_test=self.a.n_test, smoke=self.a.smoke_items, **kw)

    def store(self, name, split, spec):
        path = self.p("gens", f"{split}_{name}_{SC.chash(spec)}.jsonl")
        return C.RecordStore(path, spec), path

    def engine(self, vecs=None, **kw):
        import smath_mlx as SM
        a = dict(max_rows=self.dec["max_rows"], kv_budget=self.dec["kv_budget"], admit_rows=self.dec["admit_rows"],
                 prefill_step=self.a.prefill_step, fail_token_rows=self.dec["kv_fail_token_rows"])
        a.update(kw)
        return SM.make_engine(self.b, self.piece, sorted(SC.STOP_IDS), SC.SEED, self.make_rec, vecs=vecs, **a)

    def run_pass(self, name, split, spec, groups_fn, vecs=None, narrow=False) -> Dict[str, Dict[str, dict]]:
        """Decode the questions not stored yet (resume per question) -> {qid: {cfg: record}}."""
        store, path = self.store(name, split, spec)
        ids = self.ids(split)
        todo = [q for q in ids if (q, 0) not in store.records]
        if todo and self.cpu_only:
            fail(f"pass {split}/{name}: {len(todo)} questions not stored ({path}); this CPU step never decodes")
        if todo and not store.records and not self.a.allow_rekey:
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
            nr = min(SC.ON_ROWS, self.dec["max_rows"])
            eng = self.engine(vecs=vecs, **(dict(max_rows=nr, admit_rows=min(nr, self.dec["admit_rows"])) if narrow else {}))
            t0, n0 = time.time(), len(store.records)

            def done(gid, recs, events):
                store.append([dict(id=gid, sample=0, recs={r["cfg"]: r for r in recs})])
                n = len(store.records) - n0
                if n % 16 == 0 or n == len(todo):
                    print(f"SMATH_GEN {split}/{name} {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
            eng.run(groups, on_group_done=done)
            st = eng.stats
            print(f"SMATH_PASS {split}/{name} questions {len(todo)} wall {st['wall']:.0f}s tok/s "
                  f"{st['decode_tokens'] / max(st['wall'], 1e-9):.0f} useful tok/s "
                  f"{(st['decode_tokens'] - st.get('restart_tokens', 0)) / max(st['wall'], 1e-9):.0f} peak_rows "
                  f"{st['peak_rows']} mlx_peak_GB(1e9) {st['peak_gb']:.2f} parks {st['parks']} restarts "
                  f"{st.get('restarts', 0)} restart_tokens {st.get('restart_tokens', 0)} max_token_rows "
                  f"{st['max_token_rows']}", flush=True)
            meta_p = path[:-len(".jsonl")] + ".meta.json"
            meta = json.load(open(meta_p)) if os.path.exists(meta_p) else dict(runs=[])
            meta["runs"].append(dict(st, questions=len(todo), time=time.strftime("%F %T"), decoder=self.dec))
            SC.write_json(meta_p, meta)
        miss = [q for q in ids if (q, 0) not in store.records]
        if miss:
            fail(f"pass {split}/{name}: {len(miss)} questions missing after the run")
        return {q: store.records[(q, 0)]["recs"] for q in ids}


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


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


DECODE_FILES = (("scripts/branch_compare", "bc_core.py"), ("scripts/branch_compare", "bc_mlx.py"),
                ("scripts/branch_compare", "bc_step0.py"), ("scripts/think", "think_core.py"),
                ("scripts/think", "tasks.py"), ("scripts/think", "think_steer.py"),
                ("src/steering/backends", "mlx_backend.py"), ("src/steering/backends", "base.py"),
                ("src/steering", "interventions.py"))


def decode_funcs():
    return [St.row, St.make_rec, St.prompt, St.render, St._load_table, St.renderer, St.prompt_sha, St.load,
            St.pass_spec, St.engine, St.run_pass, make_renderer, base_pass, test_rows, test_pass, nudge_vec]


def decode_consts() -> dict:
    return dict(caps_off=SC.CAP_OFF, stop=SC.STOP_IDS, extra=SC.EXTRA_STOP_IDS, sampling=SC.SAMPLING, seed=SC.SEED,
                loop=SC.LOOP, nudge=SC.NUDGE, suffix=SC.SUFFIX, repo=SC.REPO, on_rows=SC.ON_ROWS)


def snapshot_dir(repo: str):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=["*.json", "*.jinja"], local_files_only=True)


def model_key(repo: str) -> dict:
    d = snapshot_dir(repo)
    out = dict(repo=repo, weights=[])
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
    from transformers import AutoTokenizer
    from steering.backends import mlx_backend as MB
    r = object.__new__(MB.MLXBackend)
    r.tokenizer = AutoTokenizer.from_pretrained(snapshot_dir(repo))
    r.enable_thinking = False
    return r


# ------------------------------------------------------------------------------------------------------ the frozen nudge
def nudge_vec(a) -> np.ndarray:
    """The frozen GSM8K checkpoint: qset_vectors.npz["hard_L11"] (float32), sha pinned (SC.NUDGE)."""
    p = os.path.join(a.qset_dir, "qset_vectors.npz")
    if not os.path.exists(p):
        fail(f"{p} missing (the frozen GSM8K vector)")
    v = np.asarray(np.load(p)[SC.NUDGE["key"]], np.float32)
    if SC.vec_sha(v) != SC.NUDGE["vec_sha"] or v.shape != (SC.HIDDEN,):
        fail(f"frozen GSM8K vector sha {SC.vec_sha(v)} / shape {v.shape} != the pinned {SC.NUDGE['vec_sha']}")
    return v


# ------------------------------------------------------------------------------------------------------ passes
BASE_STREAM = dict(off="b0", on="on")
OFF_CFG = dict(arm="off", name="off")
PLAIN_CFG = dict(arm="plain", name="plain")
NUDGE_CFG = dict(arm="nudge", name=f"n|L{SC.NUDGE['layer']}|raw", layer=SC.NUDGE["layer"], alpha=SC.NUDGE["alpha"],
                 vec_sha=SC.NUDGE["vec_sha"])


def base_pass(S: St, split: str, mode: str) -> Dict[str, Dict[str, dict]]:
    """thinking-off (b0) or thinking-on (on) rows of a split. Thinking-on is its own narrow pass."""
    spec = S.pass_spec(f"base_{mode}", split, cfg=mode)

    def groups(qids):
        return [[S.row(q, mode, thinking=(mode == "on"), stream=BASE_STREAM[mode])] for q in qids]
    return S.run_pass(f"base_{mode}", split, spec, groups, narrow=(mode == "on"))


def test_rows(S: St, q: str):
    """One group per question, ONE shared prefill: off #1 (b0), the plain second off sample (stream nudge, pinned: v=0)
    and the nudge row (stream nudge, alpha * v at layer 11 on the answer-start column)."""
    return [S.row(q, "off", stream="b0"), S.row(q, "plain", stream="nudge", pinned=True),
            S.row(q, NUDGE_CFG["name"], stream="nudge", resid=(NUDGE_CFG["layer"], NUDGE_CFG["alpha"]))]


def test_pass(S: St) -> Dict[str, Dict[str, dict]]:
    v = nudge_vec(S.a)
    spec = S.pass_spec("pick", "test", grid=[OFF_CFG, PLAIN_CFG, NUDGE_CFG])
    return S.run_pass("pick", "test", spec, lambda qids: [test_rows(S, q) for q in qids],
                      vecs={NUDGE_CFG["layer"]: v})


# ------------------------------------------------------------------------------------------------------ probe
def probe_key(S: St) -> dict:
    return dict(base_off=S.store("base_off", "probe", S.pass_spec("base_off", "probe", cfg="off"))[1],
                base_on=S.store("base_on", "probe", S.pass_spec("base_on", "probe", cfg="on"))[1],
                thresholds=dict(cap_max=SC.PROBE_CAP_MAX, closed_min=SC.PROBE_CLOSED_MIN,
                                off_cap_max=SC.PROBE_OFF_CAP_MAX), smoke=S.a.smoke_items)


def step_probe(S: St):
    """Health only (no selection, no test question): thinking-off + thinking-on on the 50 MATH-train probe problems at
    the run's caps. Unhealthy -> probe.json hold=True; the queue HOLDS before the test (SMATH_HOLD_USER)."""
    ids = S.ids("probe")
    off = base_pass(S, "probe", "off")
    on = base_pass(S, "probe", "on")
    offr = [off[q]["off"] for q in ids]
    onr = [on[q]["on"] for q in ids]
    h = SC.probe_health(offr, onr)
    acc = dict(off=float(np.mean([SC.regrade(r, S.items[r["id"]]["gold"])["correct"] for r in offr])),
               on=float(np.mean([SC.regrade(r, S.items[r["id"]]["gold"])["correct"] for r in onr])))
    key = probe_key(S)
    if os.path.exists(S.p("probe.json")):
        archive(S.p("probe.json"))
    g = dict(key=key, cap_on=S.a.cap_on, n=len(ids), health=h, acc_info_only=acc, hold=not h["ok"],
             reason="; ".join(h["stop_reasons"]),
             note="MATH-train probe: health only; never used for any selection; accuracies are information only")
    SC.write_json(S.p("probe.json"), g)
    smk = "SMOKE_" if S.a.smoke_items else ""
    print(f"SMATH_PROBE on_cap {h['on_cap']:.3f} closed {h['on_think_closed']:.3f} off_cap {h['off_cap']:.3f} off_tok "
          f"mean {h['off_tokens']['mean']:.0f} p95 {h['off_tokens']['p95']:.0f} max {h['off_tokens']['max']:.0f} on_tok "
          f"mean {h['on_tokens']['mean']:.0f} n {len(ids)} ok {h['ok']}", flush=True)
    if not h["ok"]:
        print(f"SMATH_{smk}HOLD_USER probe: {g['reason']}", flush=True)


def need_probe(S: St):
    if S.a.smoke_items:
        return
    p = S.p("probe.json")
    if not os.path.exists(p):
        fail(f"{p} missing (run --step probe)")
    g = json.load(open(p))
    if g["key"] != json.loads(SC.canon(probe_key(S))):
        fail(f"{p} was made under another key: rerun --step probe")
    if g["hold"] and not S.a.probe_ack:
        fail(f"probe HOLD (thinking-on unhealthy at cap {S.a.cap_on}): {g['reason']}; the user decides "
             f"(SMATH_PROBE_ACK=1 to continue, or SMATH_CAP_ON=16384)")


def step_test(S: St):
    need_probe(S)
    test_pass(S)
    base_pass(S, "test", "on")
    print(f"SMATH_TEST stored {len(S.ids('test'))} questions (pick + on)", flush=True)


# ------------------------------------------------------------------------------------------------------ report
def derive(S: St, P: dict, ON: dict, cap: int):
    """All test rows at thinking-on cap `cap` (regraded with the PRIMARY checker). -> (ids, headline rows, per-item)."""
    ids = S.ids("test")
    n = S.a.n_boot
    G = {q: S.items[q]["gold"] for q in ids}
    off = {q: SC.regrade(P[q]["off"], G[q]) for q in ids}
    plain = {q: SC.regrade(P[q]["plain"], G[q]) for q in ids}
    nud = {q: SC.regrade(P[q][NUDGE_CFG["name"]], G[q]) for q in ids}
    on = {q: SC.regrade(SC.on_at(ON[q]["on"], cap), G[q]) for q in ids}
    offa = {q: float(off[q]["correct"]) for q in ids}
    rows, item = [], {}
    r = SC.table_row("thinking-off", ids, {q: SC.single_res(off[q]) for q in ids}, offa, n_boot=n)
    r.update(note="comparison row", fire_show="n/a")
    rows.append(r)
    r = SC.table_row(f"thinking-on (cap {cap})", ids, {q: SC.single_res(on[q]) for q in ids}, offa, n_boot=n)
    r.update(note="reference", fire_show="n/a")
    rows.append(r)
    for rule, lab in (("string", "d2s"), ("equiv", "d2e-style")):
        for dname, D in (("nudge", nud), ("plain", plain)):
            res = {q: SC.sand_res(off[q], D[q], on[q], rule) for q in ids}
            nm = (f"SAND ({lab}, GSM8K nudge draft)" if dname == "nudge" else f"DART-style ({lab}, plain draft v=0)")
            r = SC.table_row(nm, ids, res, offa, n_boot=n)
            r["note"] = ("PRIMARY" if rule == "string" else "value-equivalence variant") + \
                (" ; frozen GSM8K checkpoint L11 raw" if dname == "nudge" else " ; nudge ablation")
            rows.append(r)
            item[(rule, dname)] = {q: float(res[q]["correct"]) for q in ids}
    for dname, D, note in (("nudge alone (GSM8K L11 raw)", nud, "single pass"),
                           ("plain second off sample alone", plain, "single pass")):
        r = SC.table_row(dname, ids, {q: SC.single_res(D[q]) for q in ids}, offa, n_boot=n)
        r.update(note=note, fire_show="n/a")
        rows.append(r)
    vs = [SC.paired(f"SAND - DART-style ({lab})", ids, item[(rule, "nudge")], item[(rule, "plain")], n_boot=n)
          for rule, lab in (("string", "d2s"), ("equiv", "d2e-style"))]
    sec = dict((nm, float(np.mean([float(R[q]["correct_tasks"]) for q in ids])))
               for nm, R in (("thinking-off", off), ("thinking-on", on), ("nudge alone", nud), ("plain alone", plain)))
    # audit note: the SAND / DART-style rows under the secondary scorer too (same agreement rule, tasks.py grades)
    sw = {nm: {q: dict(R[q], correct=bool(R[q]["correct_tasks"])) for q in ids}
          for nm, R in (("off", off), ("plain", plain), ("nudge", nud), ("on", on))}
    for rule, lab in (("string", "d2s"), ("equiv", "d2e-style")):
        for dname, nm in (("nudge", "SAND"), ("plain", "DART-style")):
            sec[f"{nm} ({lab})"] = float(np.mean([float(SC.sand_res(sw["off"][q], sw[dname][q], sw["on"][q], rule)
                                                         ["correct"]) for q in ids]))
    agree = dict(grader_agreement=float(np.mean([float(R[q]["correct"] == R[q]["correct_tasks"])
                                                 for R in (off, plain, nud, on) for q in ids])))
    return ids, rows, vs, dict(secondary_tasks_scorer_acc=sec, **agree), (off, plain, nud, on)


def export_dfull(S: St, recs, cap: int, ids):
    """d_full-layout export (header line, then one group per question with recs[branch]; branch 0 = off, 1 = draft,
    2 = thinking-on at `cap`, `correct` = the PRIMARY grade): test_d_full_*.jsonl (draft = the GSM8K nudge) and
    test_plain_*.jsonl (draft = the plain sample), so the paper's build_tables.derived_draft(split, path, branch=1)
    can plug in any other draft file of this layout later (README "Export")."""
    off, plain, nud, on = recs
    ed = S.p("export", f"cap{cap}")              # one dir per cap: build_tables' one("test_d_full_*.jsonl") needs one file
    os.makedirs(ed, exist_ok=True)
    keep = ("id", "branch", "stream", "mode", "n_gen", "correct", "correct_tasks", "pred", "cap_hit", "loop",
            "think_closed", "finish_reason", "n_think")
    paths = {}
    for nm, D in (("d_full", nud), ("plain", plain)):
        hdr = dict(kind=nm, stage=SC.STAGE, model=SC.MODEL, repo=SC.REPO, seed=SC.SEED, split="test", cap_on=cap,
                   layer=SC.NUDGE["layer"], alpha=SC.NUDGE["alpha"], vec=SC.NUDGE["vec_sha"], n_test=len(ids),
                   grader="hendrycks is_equiv (primary)", draft=("GSM8K nudge" if nm == "d_full" else "plain v=0"))
        p = os.path.join(ed, f"test_{nm}_{SC.chash(hdr)}.jsonl")
        for old in [f for f in os.listdir(ed) if f.startswith(f"test_{nm}_") and f.endswith(".jsonl") and
                    f != os.path.basename(p)]:
            archive(os.path.join(ed, old))          # keep exactly one file per pattern in the dir
        with open(p + ".tmp", "w") as f:
            f.write(json.dumps(dict(header=hdr)) + "\n")
            for q in ids:
                rs = []
                for br, R in ((0, off), (1, D), (2, on)):
                    x = {k: R[q].get(k) for k in keep if k != "branch"}
                    x["branch"] = br
                    rs.append(x)
                f.write(json.dumps(dict(id=q, sample=0, recs=rs)) + "\n")
        os.replace(p + ".tmp", p)
        paths[nm] = p
    return paths


def step_report(S: St):
    P = test_pass(S)
    ON = base_pass(S, "test", "on")
    caps = [S.a.cap_on] + ([8192] if S.a.cap_on == 16384 else [])
    out = dict(model=SC.MODEL, repo=SC.REPO, nudge=SC.NUDGE, n_test=len(S.ids("test")), cap_on=S.a.cap_on, by_cap={},
               probe_ack=bool(S.a.probe_ack),
               grader=dict(primary="hendrycks/math is_equiv (vendored, MIT)", secondary="scripts/think/tasks.py math500",
                           label=GRADER_LABEL))
    for cap in caps:
        ids, rows, vs, g, recs = derive(S, P, ON, cap)
        ex = export_dfull(S, recs, cap, ids)
        out["by_cap"][str(cap)] = dict(headline=rows, sand_vs_dart=vs, graders=g, export=ex,
                                       derived_from=(None if cap == S.a.cap_on else f"cap {S.a.cap_on} rows cut "
                                                     f"at {cap} (bc_core.cap_rec)"))
    if os.path.exists(S.p("probe.json")):
        out["probe"] = json.load(open(S.p("probe.json")))
    if os.path.exists(S.p("sand_math500.json")):
        archive(S.p("sand_math500.json"))
        archive(S.p("summary.md"))
    SC.write_json(S.p("sand_math500.json"), out)
    with open(S.p("summary.md"), "w") as f:
        f.write(summary_md(S, out))
    for cap, d in out["by_cap"].items():
        for r in d["headline"]:
            print(f"SMATH_TEST_ROW cap{cap} {r['name']} acc {r['acc']:.3f} diff {r.get('diff')} tok "
                  f"{r['tokens']['mean']:.0f}", flush=True)
    print(f"SMATH_REPORT {S.p('summary.md')}", flush=True)


GRADER_LABEL = ("Hendrycks is_equiv (strict); not comparable to Math-Verify / PRM800K-graded MATH-500 numbers "
                "(published MATH-500 accuracies mostly use sympy-backed equivalence)")


def summary_md(S: St, o: dict) -> str:
    L = [f"# sand_math500: Qwen3-1.7B MATH-500 transfer test of SAND (test {o['n_test']}, thinking-on cap {o['cap_on']})",
         "", f"**MATH-500 accuracy: {GRADER_LABEL}.** Paired differences are unaffected (every cell uses the same scorer).",
         "", "Frozen GSM8K checkpoint (no fitting / selection on MATH): qset v_hard layer 11, alpha 1 (raw), vector sha "
         f"{SC.NUDGE['vec_sha']}. Grader: Hendrycks MATH is_equiv on the last \\boxed{{}} (primary); cap hits wrong. "
         "Thinking-off is the comparison row; thinking-on a reference. Paired item bootstrap 95% CI (10k, seed 0). "
         "d2s = drafts agree iff the boxed strings are equal (PRIMARY, as GSM8K); d2e-style = agree iff the checker "
         "says the two answers are equivalent. Tokens / steps per the cascade (thinking-on only where the drafts "
         "disagree).", ""]
    for cap, d in o["by_cap"].items():
        L += [f"## Test, thinking-on cap {cap}" + (f" ({d['derived_from']})" if d["derived_from"] else ""), "", SC.HDR]
        L += [SC.row_md(r) for r in d["headline"]]
        L += ["", "SAND vs DART-style (paired): " + "; ".join(
            f"{x['name']} {x['diff']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}] gains {x['gains']} losses {x['losses']}"
            for x in d["sand_vs_dart"]), "",
              f"Secondary scorer (tasks.py) acc: {json.dumps({k: round(v, 3) for k, v in d['graders']['secondary_tasks_scorer_acc'].items()})}; "
              f"grader agreement {d['graders']['grader_agreement']:.3f}", "",
              f"Export (d_full layout): {json.dumps({k: os.path.basename(v) for k, v in d['export'].items()})}", ""]
    if "probe" in o:
        h = o["probe"]["health"]
        L += ["## Health probe (50 MATH-train problems; never used for selection)", "",
              f"* thinking-on cap rate {h['on_cap']:.3f}, think-closed {h['on_think_closed']:.3f}; thinking-off cap "
              f"rate {h['off_cap']:.3f}; off tokens mean {h['off_tokens']['mean']:.0f} / p95 {h['off_tokens']['p95']:.0f}"
              f" / max {h['off_tokens']['max']:.0f}; hold {o['probe']['hold']}" +
              (" -- **the user ACKED the unhealthy probe (SMATH_PROBE_ACK=1)**" if o["probe"]["hold"] and
               o.get("probe_ack") else ""), ""]
    return "\n".join(L)


# ------------------------------------------------------------------------------------------------------ preflight
def added_tokens(path: str) -> list:
    txt = open(path, encoding="utf-8").read()
    i = txt.find('"added_tokens"')
    if i < 0:
        fail(f"{path} has no added_tokens")
    j = txt.index("[", i)
    return json.JSONDecoder().raw_decode(txt, j)[0]


def step_preflight(S: St):
    d = snapshot_dir(SC.REPO)
    raw = json.load(open(os.path.join(d, "config.json")))
    chk = {}

    def want(name, got, exp):
        chk[name] = dict(got=got, want=exp, ok=got == exp)
    want("num_hidden_layers", raw.get("num_hidden_layers"), SC.N_LAYERS)
    want("hidden_size", raw.get("hidden_size"), SC.HIDDEN)
    want("num_key_value_heads", raw.get("num_key_value_heads"), SC.KV_HEADS)
    want("head_dim", raw.get("head_dim"), SC.HEAD_DIM)
    want("vocab_size", raw.get("vocab_size"), SC.VOCAB)
    want("model_type", raw.get("model_type"), "qwen3")
    want("unquantized", raw.get("quantization"), None)
    ids = {x["content"]: x["id"] for x in added_tokens(os.path.join(d, "tokenizer.json"))}
    for tag, i in SC.IDS.items():
        want(f"id {tag}", ids.get(tag), i)
    tc = json.load(open(os.path.join(d, "tokenizer_config.json")))
    want("tokenizer eos_token", tc.get("eos_token"), "<|im_end|>")
    jp = os.path.join(d, "chat_template.jinja")
    tpl = open(jp).read() if os.path.exists(jp) else (tc.get("chat_template") or "")
    want("template thinking-off prefill", "{{- '<think>\\n\\n</think>\\n\\n' }}" in tpl, True)
    try:
        from huggingface_hub import snapshot_download
        wd = snapshot_download(SC.REPO, allow_patterns=["*.safetensors"], local_files_only=True)
        wsz = sum(os.path.getsize(os.path.join(wd, f)) for f in os.listdir(wd) if f.endswith(".safetensors"))
    except Exception:                       # noqa: BLE001
        wsz = None
    want("weights bytes", wsz, SC.WEIGHTS_BYTES)
    v = nudge_vec(S.a)
    want("frozen vector sha", SC.vec_sha(v), SC.NUDGE["vec_sha"])
    npz = os.path.join(S.a.qset_dir, "qset_vectors.npz")
    want("qset_vectors.npz sha256", hashlib.sha256(_read(npz)).hexdigest(), SC.NUDGE["npz_sha256"])
    # the GSM8K SAND rows were made with exactly this vector / layer / alpha / seed / sampling / suffix
    import glob
    fs = sorted(glob.glob(os.path.join(S.a.gsm8k_dir, "gens", "test_d_full_*.jsonl")))
    want("one stored GSM8K test d_full store", len(fs), 1)
    if len(fs) == 1:
        with open(fs[0]) as f:
            h = json.loads(f.readline())["header"]
        for k, e in (("vec", SC.NUDGE["vec_sha"]), ("layer", SC.NUDGE["layer"]), ("alpha", SC.NUDGE["alpha"]),
                     ("seed", SC.SEED), ("repo", SC.REPO), ("prompt_suffix", SC.SUFFIX), ("stop", sorted(SC.STOP_IDS))):
            want(f"GSM8K d_full header {k}", h.get(k), e)
        for m in ("off", "on"):
            want(f"GSM8K d_full sampling {m}", {k: h["sampling"][m][k] for k in ("temperature", "top_p", "top_k")},
                 SC.SAMPLING[m])
    pc = json.load(open(os.path.join(S.a.pair_dir, "config.json")))
    want("GSM8K pair loop rule", pc.get("loop"), SC.LOOP)
    want("GSM8K pair split seed", pc.get("seed"), SC.SPLIT_SEED)
    want("GSM8K test data sha1", T.file_sha1(S.a.gsm8k_test), pc["data_sha1"]["test"])
    mem = SC.memory_estimate(S.dec)
    want(f"memory estimate <= {SC.TARGET_GIB} GiB (calibrated footprint)", mem["ok"], True)
    ok = all(x["ok"] for x in chk.values())
    out = dict(ok=ok, checks=chk, snapshot=d, model_key=S.model_key(), memory=mem, decoder=S.dec)
    os.makedirs(S.out, exist_ok=True)
    archive(S.p("facts.json"))
    SC.write_json(S.p("facts.json"), out)
    for k, x in chk.items():
        if not x["ok"]:
            print(f"SMATH_PREFLIGHT_FAIL {k}: got {x['got']!r} want {x['want']!r}", flush=True)
    if not ok:
        fail("preflight: a fact differs")
    print(f"SMATH_PREFLIGHT ok {len(chk)} checks; memory estimate {mem['total_gib']} GiB", flush=True)


# ------------------------------------------------------------------------------------------------------ GPU checks
class _AtFinal:
    """think_steer.AnswerStartRowAdd({0: v}, alpha) applied as the backend's "final" phase on row 0."""
    positions = "generated"

    def __init__(self, iv):
        self.iv = iv

    def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
        return self.iv.steer_mlx(h, [0] * h.shape[0], "final")


def final_logits(S: St, ids, layer=None, iv=None):
    import smath_mlx as SM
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
    import smath_mlx as SM
    b, mx = S.b, S.b.mx
    stop = set(int(x) for x in SC.STOP_IDS)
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
    r = S.row(q, cfg, **kw)
    return M.RowSpec(**{**r.__dict__, "temp": 0.0, "cap": n, "key": f"{q}|{cfg}"})


def check_push_eq_answer_start(S: St, q: str, L: int, v: np.ndarray, alpha: float) -> dict:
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
    import smath_mlx as SM
    e = S.engine(vecs={L: v})
    first = {}
    orig = e._sample

    def grab(rows, logits, orig=orig, first=first):
        if "x" not in first:
            first["x"] = SM.host_np(logits.astype(S.b.mx.float32))
        return orig(rows, logits)
    e._sample = grab
    rows = [_greedy(S, q, "none", n), _greedy(S, q, "zero", n, resid=(L, 0.0)),
            _greedy(S, q, "steered", n, resid=(L, 1.0))]
    out = {r["cfg"]: r for r in e.run([rows])[q]}
    X = first["x"]
    return dict(logits_exact=bool(np.array_equal(X[0], X[1])),
                tokens_same=out["none"]["token_ids"] == out["zero"]["token_ids"],
                steered_differs=bool(not np.array_equal(X[0], X[2])))


def gsm8k_parity(S: St, v: np.ndarray) -> dict:
    """The frozen checkpoint as used on GSM8K: b0 / nudge (L11 raw) / on rows of the first --rc-items GSM8K test questions
    decoded by THIS stage's engine vs the STORED branch_compare test d_full rows (same seed / question / stream keys),
    first --rc-tokens tokens, per stream: sand_models' audited stored-row rule."""
    import glob
    import bc_mlx as M
    pc = json.load(open(os.path.join(S.a.pair_dir, "config.json")))
    sp = json.load(open(os.path.join(S.a.pair_dir, "splits.json")))
    if T.file_sha1(S.a.gsm8k_test) != pc["data_sha1"]["test"]:
        fail("GSM8K test data sha1 differs from the pair's")
    for it in T.load_items("gsm8k", S.a.gsm8k_test, "test"):
        S.items[it["id"]] = dict(it, task="gsm8k")
    fs = sorted(glob.glob(os.path.join(S.a.gsm8k_dir, "gens", "test_d_full_*.jsonl")))
    if len(fs) != 1:
        fail(f"expected one stored test_d_full store in {S.a.gsm8k_dir}/gens, found {len(fs)}")
    stored = {}
    for line in open(fs[0]):
        r = json.loads(line) if line.strip() else None
        if r and "header" in r and r["header"].get("vec") != SC.NUDGE["vec_sha"]:
            fail("stored d_full rows were made with another vector")
        if r and "header" not in r:
            stored[r["id"]] = r["recs"]
    qs = [q for q in sp["test"] if q in stored][:S.a.rc_items]
    L, al = SC.NUDGE["layer"], SC.NUDGE["alpha"]
    nt = S.a.rc_tokens
    groups = []
    for q in qs:
        rows = [S.row(q, "off", stream="b0"), S.row(q, "nudge", stream="nudge", resid=(L, al)),
                S.row(q, "on", thinking=True, stream="on")]
        groups.append([M.RowSpec(**{**r.__dict__, "cap": nt}) for r in rows])
    got = S.engine(vecs={L: v}).run(groups)
    par = {}
    for st in ("b0", "nudge", "on"):
        mine = {q: [r for r in got[q] if r["stream"] == st][0]["token_ids"] for q in qs}
        ref = {q: list([r for r in stored[q] if r["stream"] == st][0]["token_ids"]) for q in qs}
        par[st] = SC.stored_verdict(mine, ref, qs)
        print(f"SMATH_PARITY {st} first16 {par[st]['first_short_identical']:.3f} first64 "
              f"{par[st]['first_long_identical']:.3f} median_first_diff {par[st]['median_first_diff']:.0f}", flush=True)
    return dict(store=fs[0], items=qs, tokens=nt, streams=par, ok=len(qs) == S.a.rc_items and
                all(x["ok"] for x in par.values()))


def template_stop_check(S: St, b, q: str) -> dict:
    off, on = S.prompt(q, False), S.prompt(q, True)
    t, e = SC.IDS["<think>"], SC.IDS["</think>"]
    off_ok = len(off) >= 4 and off[-4] == t and off[-2] == e and off[-3] == off[-1]
    on_ok = off[:len(on)] == on and len(off) == len(on) + 4
    stop_ok = sorted(int(x) for x in b.stop_tokens) == sorted(SC.STOP_IDS)
    return dict(stop=sorted(int(x) for x in b.stop_tokens), rendered=S.rendered, off_tail_ids=list(off[-6:]),
                on_tail_ids=list(on[-3:]), style=str(S.style), ok=bool(stop_ok and off_ok and on_ok))


def step_gpu_check(S: St):
    """sand_models' gpu_check (audited rev 12; Qwen3 path) with the FROZEN GSM8K vector, plus its refcheck's stored-row
    seeding parity (the GSM8K SAND rows reproduced)."""
    import mlx.core as mx
    import bc_mlx as M
    import smath_mlx as SM
    b = S.load()
    rep = dict(ok=False, checks={}, decoder=S.dec, estimate=SC.memory_estimate(S.dec), check_key=check_key(S),
               versions=lib_versions())
    ids = S.ids("probe")[:S.a.gc_items]             # MATH-train probe problems: no test question is decoded here
    n = S.a.gc_tokens
    L = SC.NUDGE["layer"]
    v = nudge_vec(S.a)
    rep["checks"]["template_stop"] = template_stop_check(S, b, ids[0])
    # (1) one branch == plain decoding, alone and left-padded batched (sand_models' tolerance + margin rules)
    refs = {q: plain_greedy(S, S.prompt(q, False), n) for q in ids}
    alone = {q: S.engine().run([[_greedy(S, q, "plain", n)]])[q][0]["token_ids"] for q in ids}
    same = [alone[q] == refs[q] for q in ids]
    allb = S.engine().run([[_greedy(S, q, "plain", n)] for q in ids])
    plens = sorted({len(S.prompt(q, False)) for q in ids})
    bat = SC.stored_verdict({q: allb[q][0]["token_ids"] for q in ids}, refs, ids)
    diag = []
    for q in ids:
        a_, r_ = allb[q][0]["token_ids"], refs[q]
        d = SC.first_diff(a_, r_)
        mg = None
        if d < min(len(a_), len(r_)):
            lg = final_logits(S, list(S.prompt(q, False)) + list(r_[:d]))
            top = np.sort(lg)[-2:]
            mg = float(top[1] - top[0])
        diag.append(dict(id=q, prompt_len=len(S.prompt(q, False)), first_diff=int(d), margin_at_diff=mg))
    bug = [x for x in diag if x["margin_at_diff"] is not None and x["margin_at_diff"] >= S.a.gc_bug_margin]
    bat.update(rows=diag, bug_suspects=bug)
    rep["checks"]["one_branch_eq_plain"] = dict(identical=float(np.mean(same)), batched=bat, prompt_lens=plens,
                                                ok=float(np.mean(same)) >= S.a.gc_min_identical and bat["ok"] and
                                                not bug and len(plens) > 1)
    # (2) zero nudge == unsteered (bit-exact), with the real frozen vector
    c2 = [check_zero_nudge(S, q, L, v, n) for q in ids]
    rep["checks"]["zero_nudge_eq_unsteered"] = dict(items=c2, ok=all(x["logits_exact"] and x["tokens_same"] and
                                                                     x["steered_differs"] for x in c2))
    # (3) nudge == AnswerStartRowAdd (bit-exact), the frozen vector at alpha 1
    c3 = [check_push_eq_answer_start(S, q, L, v, SC.NUDGE["alpha"]) for q in ids]
    rep["checks"]["nudge_eq_answer_start_row_add"] = dict(items=c3, ok=all(x["bit_exact"] and
                                                                           x["differs_from_unsteered"] for x in c3))
    # (4) restart == uninterrupted (greedy and sampled pinned rows; sm_core.restart_verdict)
    rc4 = {}
    qn = ids[:4]
    tok = lambda R: {f"{r['id']}|{r['cfg']}": r["token_ids"] for g in R.values() for r in g}   # noqa: E731
    for kind in ("greedy", "sampled"):
        if kind == "greedy":
            rows = [[M.RowSpec(**{**_greedy(S, q, f"r{j}", n, resid=(L, 0.5 * j)).__dict__, "cap": n + 16})
                     for j in range(3)] for q in qn]
        else:
            rows = [[M.RowSpec(**{**S.row(q, f"s{j}", stream=f"nudge{j}", resid=(L, 0.5 * j)).__dict__,
                                  "cap": n + 16}) for j in range(3)] for q in qn]
        ref = tok(S.engine(vecs={L: v}).run(rows))
        solo = {}
        for g in rows:
            for r in g:
                solo.update(tok(S.engine(vecs={L: v}).run([[r]])))
        same_shape = tok(S.engine(vecs={L: v}, kv_budget=1, fail_token_rows=10 ** 9).run(rows))
        e = S.engine(vecs={L: v}, kv_budget=1, fail_token_rows=2)
        got = tok(e.run(rows))
        rv = SC.restart_verdict(got, solo, ref, getattr(e, "restart_log", []), kind == "greedy", prefix_ref=same_shape)
        rc4[kind] = dict(rv, restarts=e.stats["restarts"], ok=rv["ok"] and e.stats["restarts"] > 0)
    rep["checks"]["restart_eq_uninterrupted"] = dict(rc4, ok=all(x["ok"] for x in rc4.values()))
    # (5) the frozen checkpoint reproduces the stored GSM8K SAND rows
    rep["checks"]["gsm8k_seeding_parity_vs_stored"] = gsm8k_parity(S, v)
    # (6) memory probes at the worst batches (sand_models gpu_check (5): footprint-polled, GiB)
    pr = S.prompt(ids[0], False)
    fail_tr = S.dec["kv_fail_token_rows"]
    mem = {}

    def probe(name, k, length, pinned, extra=64):
        fill = (pr * (length // len(pr) + 1))[:length]
        rows = []
        for j in range(k):
            r = S.row(ids[0], f"{name}{j}", stream=f"m{j}", pinned=pinned)
            rows.append(M.RowSpec(**{**r.__dict__, "tokens": fill, "n_prompt": len(pr), "cap": length + extra,
                                     "key": f"m|{name}|{j}", "group": f"m|{name}", "meta": dict(r.meta)}))
        mx.clear_cache()
        fb, ab = SM.footprint_gib(), SM.active_gb(mx) * GB_TO_GIB
        base = (fb - ab) if fb is not None else None
        M.reset_peak(mx)
        eng = S.engine()
        t0 = time.time()
        with SM.FootprintPoll(0.25) as fpp:
            eng.run([rows])
        pk = M.peak_gb(mx) * GB_TO_GIB
        fpk = fpp.peak_gib
        tool_ok = fpk is not None and base is not None
        if not tool_ok:
            print(f"SMATH_FAIL memory probe {name}: `footprint -f bytes <pid>` gave no reading", flush=True)
        terms = dict(polled_footprint_peak_gib=fpk, mlx_peak_plus_base_gib=(pk + base) if base is not None else None,
                     mlx_peak_plus_floor_gib=pk + SC.MLX_FLOOR_GIB)
        gate_gib = max(x for x in terms.values() if x is not None)
        mem[name] = dict(units="GiB", rows=k, length=length + extra, mlx_peak_gib=round(pk, 3), footprint_peak_gib=fpk,
                         gate_terms=terms, gate_gib=round(gate_gib, 3), footprint_tool_ok=tool_ok, wall=time.time() - t0,
                         max_token_rows=eng.stats["max_token_rows"],
                         max_alloc_token_rows=eng.stats.get("max_alloc_token_rows", 0),
                         restarts=eng.stats.get("restarts", 0), parks=eng.stats["parks"])
        mx.clear_cache()
    capn = max(SC.CAP_OFF, S.a.cap_on)
    k_cap = max(1, int(0.97 * fail_tr // (M._cap_round(capn + 256))))
    probe("cap_rows_pinned", k_cap, capn - 64, True)
    k_many = S.dec["max_rows"]
    c = max(256, ((fail_tr // k_many - 256) // 256) * 256)
    probe("max_rows_pinned_growth_at_fail_line", k_many, max(16, c - 8), True, extra=300)
    reach = max(x["max_alloc_token_rows"] for x in mem.values()) / float(fail_tr)
    over = [nm for nm, x in mem.items() if x["max_alloc_token_rows"] > fail_tr and x["rows"] > 1]
    rep["checks"]["memory"] = dict(probes=mem, fail_line_reached=round(reach, 3), over_fail_line=over,
                                   ok=all(x["gate_gib"] <= S.a.gc_max_gib and x["footprint_tool_ok"] for x in mem.values())
                                   and reach >= 0.75 and not over)
    # (7) decode speed (recalibrates the GPU-h estimate)
    qs = (S.ids("probe") * 8)[:S.dec["max_rows"]]
    rows = [[M.RowSpec(**{**S.row(q, "spd", stream=f"spd{j}").__dict__, "cap": S.a.gc_speed_tokens,
                          "group": f"spd{j}", "key": f"spd{j}"})] for j, q in enumerate(qs)]
    eng = S.engine()
    eng.run(rows)
    spd = dict(off=dict(tok_s=eng.stats["decode_tokens"] / max(eng.stats["wall"], 1e-9), rows=len(rows)))
    nr = min(SC.ON_ROWS, S.dec["max_rows"])
    for nm, k, capx in (("on_rows_at_budget", nr, S.a.gc_on_tokens), ("on_1row_long", 1, S.a.gc_on_long_tokens)):
        qs = (S.ids("probe") * 8)[:k]
        rows = [[M.RowSpec(**{**S.row(q, "spdon", thinking=True, stream=f"spdon{j}").__dict__, "cap": capx,
                              "group": f"spdon{nm}{j}", "key": f"spdon{nm}{j}"})] for j, q in enumerate(qs)]
        eng = S.engine(max_rows=nr, admit_rows=nr)
        eng.run(rows)
        spd[nm] = dict(tok_s=eng.stats["decode_tokens"] / max(eng.stats["wall"], 1e-9), rows=k, cap=capx,
                       decode_tokens=eng.stats["decode_tokens"], wall=eng.stats["wall"])
    rep["checks"]["speed"] = dict(spd, ok=True)
    rep["ok"] = all(c_["ok"] for c_ in rep["checks"].values())
    archive(S.p("gpu_check.json"))
    SC.write_json(S.p("gpu_check.json"), rep)
    for k, c_ in rep["checks"].items():
        print(f"SMATH_GPU {k} ok {c_['ok']}", flush=True)
    print(f"SMATH_GPU_DONE ok {rep['ok']}", flush=True)
    if not rep["ok"]:
        fail("gpu_check failed (gpu_check.json)")


def lib_versions() -> dict:
    from importlib.metadata import version
    out = {}
    for p in ("mlx", "mlx-vlm", "mlx-lm", "transformers", "numpy"):
        try:
            out[p] = version(p)
        except Exception:                # noqa: BLE001
            out[p] = None
    return out


def check_key(S: St) -> str:
    """sand_models rev 12 M1: the gpu_check identity = its criteria code + the decode key + budgets + check args."""
    import inspect
    import smath_mlx as SM
    fns = [step_gpu_check, template_stop_check, final_logits, plain_greedy, _greedy, check_push_eq_answer_start,
           check_zero_nudge, gsm8k_parity, _AtFinal, SC.stored_verdict, SC.restart_verdict, SC.first_diff,
           SC.memory_estimate, SM.FootprintPoll, SM.footprint_gib, SM.active_gb, SM.RestartMixin]
    src = "".join(inspect.getsource(f) for f in fns)
    gc = {k: v for k, v in sorted(vars(S.a).items()) if k.startswith(("gc_", "rc_"))}
    cfg = dict(dcode=S.dcode, dec=S.dec, cap_on=S.a.cap_on, gc=gc,
               consts=dict(MAX_GIB=SC.MAX_GIB, MLX_FLOOR_GIB=SC.MLX_FLOOR_GIB, STORED=[SC.STORED_K_SHORT,
                           SC.STORED_MIN_SHORT, SC.STORED_K_LONG, SC.STORED_MIN_LONG]))
    return hashlib.sha1(src.encode() + SC.canon(cfg).encode()).hexdigest()[:12]


def step_key(S: St):
    print(f"SMATH_KEY {S.dcode} {check_key(S)}", flush=True)


# ------------------------------------------------------------------------------------------------------ main
def run_step(S: St, step: str):
    S.cpu_only = step in CPU_STEPS
    {"key": step_key, "data": step_data, "preflight": step_preflight, "gpu_check": step_gpu_check,
     "probe": step_probe, "test": step_test, "report": step_report}[step](S)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.smoke_items and a.step != "smoke":
        fail("--smoke-items is for --step smoke only (its own out-root)")
    if a.step == "smoke":
        a.smoke_items = a.smoke_items or 8
        if os.path.abspath(a.smoke_out_root) == os.path.abspath(a.out_root):
            fail("smoke out-root must differ from the main out-root")
        S = St(a, out_root=a.smoke_out_root)
        for st in ("probe", "test", "report"):
            run_step(S, st)
        print("SMATH_SMOKE_DONE", flush=True)
        return 0
    S = St(a)
    run_step(S, a.step)
    return 0


if __name__ == "__main__":
    sys.exit(main())
