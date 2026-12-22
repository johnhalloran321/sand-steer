"""m08_32k (stage m08_32k): math500_08b's Astra-edited thinking-ON rows (math_eon, Qwen3.5-0.8B, MATH-500) at a 32,768
cap -- the cap Astra's authors evaluated this edit at -- by REUSING every stored 16k row that stopped below 16,384 and
CONTINUING every capped one from its stored 16,384 tokens through the same engine (paged35), card, stop ids and
overlay.

NEW FILES ONLY. math500_08b r13 (m08.py / m08_core.py, sha256-pinned in m32_core.M08_SHA256) and everything it imports
are used read-only: the 16k rows are read with m08's own state, pass definitions and specs; nothing under its out-root
is written except the NEW report files report*_on32k.{json,md} (alongside its 16k reports).

Steps (each its own process; logs/queue_m08_32k.sh):
  key        CPU  M32_KEY <m32 code> <dcode> <check key> <32k store spec hash>
  plan       CPU  the 16k split (reuse / continue), the 32k store spec, the cap-bound NO-PARK paged plan (LF_PLAN +
                  proof), M32_MEMLINE, the GPU-h estimate
  reuse      CPU  writes every stored 16k row that stopped (< 16,384) into the NEW 32k store, unchanged (src reuse16k)
  gpu_check  GPU  (1) continuing an UNCAPPED stored row's prefix reproduces its tail and its stop; (2) a short
                  continuation == an uninterrupted run on MATH-train probes (+ a prefix-as-prompt control); (3) memfit
                  of the 32k plan at FULL length (R rows x L tokens, polled footprint, spike gate, launch line, no park /
                  restart, measured prefill / decode rates) -> gpu_check.json (gates cont)
  smoke      GPU  on --smoke-out-root: 2 capped rows continued by 256 tokens + 2 reused rows + their report
  cont       GPU  the capped rows, continued to 32,768 (one model load, one engine run by default)
  report     CPU  report_<ids>_on32k.{json,md} next to math500_08b's 16k report

    python scripts/m08_32k/m32.py --step <step>
Never prints dataset text: ids, counts, rates and times only.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import inspect
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m32_core as C32        # noqa: E402  (sets sys.path: live scripts/math500_08b, then m08_core's)
import m08 as M08S            # noqa: E402  math500_08b r13 (read-only)

M8, K, MC = C32.M8, C32.K, C32.MC
LF, LN, LP, SMM, SMD = M08S.LF, M08S.LN, M08S.LP, M08S.SMM, M08S.SMD
STEPS = ("key", "plan", "reuse", "gpu_check", "smoke", "cont", "report")
CPU_STEPS = ("key", "plan", "reuse", "report")
DECODE_VERSION = 1
fail = C32.fail


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--out-root", default="outputs/m08_32k", help="the NEW 32k store, gpu_check.json")
    ap.add_argument("--smoke-out-root", default="outputs/m08_32k_smoke")
    ap.add_argument("--m08-out-root", default=C32.M08_OUT, help="math500_08b's out-root: the 16k rows (read only); the "
                    "32k report is written next to its 16k report")
    ap.add_argument("--lf-out-root", default=M8.LF_OUT)
    ap.add_argument("--math-ids", choices=M08S.MATH_IDS, default="headline213", help="the ids math500_08b decoded "
                    "(its run used headline213); SETTING")
    ap.add_argument("--grader", default="hendrycks", help="the per-record correct hook (m32_core.register_grader); "
                    "report only")
    ap.add_argument("--grader-module", default=None, help="a python file that calls m32_core.register_grader(name, fn) "
                    "on import (fn(record, gold) -> bool; records come WITHOUT token_ids)")
    ap.add_argument("--chunk", type=int, default=0, help="SPEEDUP (no key): continued rows per engine run; 0 = all in "
                    "ONE run (one drain at the very end; a gpu_hold yield is then possible only before it)")
    ap.add_argument("--memfit-pass", type=float, default=C32.MEM["memfit_gib"])
    ap.add_argument("--mem-soft-gib", type=float, default=8.5)
    ap.add_argument("--mem-hard-gib", type=float, default=9.0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--allow-rekey", action="store_true")
    return ap


# ------------------------------------------------------------------------------------------------------ state
def m08_args(a):
    return M08S.parser().parse_args(["--step", "key", "--out-root", a.m08_out_root, "--lf-out-root", a.lf_out_root,
                                     "--math-ids", a.math_ids, "--mem-soft-gib", str(a.mem_soft_gib),
                                     "--mem-hard-gib", str(a.mem_hard_gib), "--memfit-pass", str(a.memfit_pass)])


def state(a):
    """math500_08b's MATH state (its prompts, ids, keys; out = ITS out-root for reads), CPU until a GPU step says so."""
    C32.check_m08()
    ma = m08_args(a)
    S = M08S.math_state(ma, a.m08_out_root)
    S.cpu_only = True
    fr = M08S.frozen(ma)
    D = M08S.pass_defs(S, fr["cfg"])
    return S, ma, fr, D


def out_dir(root: str) -> str:
    return os.path.join(root, C32.NAME, "math500")


def rows16(S, D) -> tuple:
    """-> (engine variant, {qid: 16k edited-on record}) over the decoded ids, read-only (m08.read_pass)."""
    var, R = M08S.read_pass(S, D["eon"])
    if R is None:
        fail("math500_08b's edited thinking-on rows (math_eon) are not stored")
    if var != "paged35":
        fail(f"the 16k rows were decoded on engine {var!r}: the continuation is paged35 only (one pass, one engine)")
    return var, {q: r["on"] for q, r in R.items()}


def m32_code() -> str:
    """This stage's decode identity: the functions that define a 32k row (continuation row, split, record checks,
    store line) by source + the constants. Admission order, rows, budgets and chunking are SPEEDUPS: not in it."""
    src = "".join(inspect.getsource(f) for f in (C32.split_rows, C32.cont_row, C32.check_continued, store_line, cont_groups))
    return hashlib.sha1((src + K.canon(dict(stage=C32.STAGE, version=C32.VERSION, cap16=C32.CAP16,
                                            decode_version=DECODE_VERSION))).encode()).hexdigest()[:12]


def spec16(S, D, var: str) -> dict:
    """The 16k pass's spec (m08.spec_of under its pass_ctx). review rev 1 MUST-FIX 1: pass_ctx's exit sets the overlay to
    None, which on a LOADED model restores the base weights; the overlay active before the call is re-applied."""
    prev = S.ov
    try:
        with M08S.pass_ctx(S, D["eon"]):
            return M08S.spec_of(S, D["eon"], var)
    finally:
        if S.ov is not prev:
            S.set_overlay(prev)


def check_overlay(S, spec: dict, where: str) -> None:
    """review rev 1 MUST-FIX 1: before every decode, the Astra overlay of the spec is the one APPLIED to the loaded
    weights (LoopfixSt.load / set_overlay -> lf_mlx.OverlayManager.current), never only recorded in the key."""
    want = (spec.get("model") or {}).get("loopfix_overlay")
    ov, ovm = getattr(S, "ov", None), getattr(S, "_ovm", None)
    cur = getattr(ovm, "current", None)
    if not want or want == "none" or ov is None or ov.get("sha") != want or cur is None or cur.get("sha") != want:
        fail(f"{where}: the applied overlay ({None if cur is None else str(cur.get('sha'))[:16]}) is not the spec's "
             f"Astra overlay ({str(want)[:16]}): refusing to decode")


def spec32(S, D, var: str, cap: int) -> dict:
    """The 32k store's header: the 16k pass spec (model incl. the Astra overlay, prompts, card, stop ids, seed, engine
    lf.ds) with kind / caps.on changed + m32 = this stage's code, the cap and the 16k source (its spec hash). SETTINGS
    only: cap, card, stop, overlay, engine variant, source rows."""
    s16 = spec16(S, D, var)
    s = copy.deepcopy(s16)
    s["kind"] = C32.STORE_NAME
    s["caps"] = dict(s16["caps"], on=int(cap))
    s["m32"] = dict(stage=C32.STAGE, version=C32.VERSION, cap_on=int(cap), code=m32_code(),
                    src=dict(name=C32.SRC_NAME, spec=K.chash(s16), engine=var, cap=C32.CAP16))
    return s


def store_path(root: str, spec: dict) -> str:
    return os.path.join(out_dir(root), "gens", f"test_{C32.STORE_NAME}_{K.chash(spec)}.jsonl")


def _n_lines(f: str) -> int:
    with open(f) as fh:
        return sum(1 for line in fh if line.strip())


def open_store(root: str, spec: dict, allow_rekey: bool = False):
    """The 32k store for writing (think_core.RecordStore: header == spec or THINK_ARM_MISMATCH). Never a 16k file (its
    name is another pass's); a 32k store under ANOTHER key holding rows blocks a new key unless --allow-rekey."""
    import glob
    import think_core as TC
    p = store_path(root, spec)
    if C32.SRC_NAME in os.path.basename(p) or not os.path.basename(p).startswith(f"test_{C32.STORE_NAME}_"):
        fail(f"refusing to open {os.path.basename(p)} for writing")
    if not os.path.exists(p) and not allow_rekey:
        sib = [f for f in glob.glob(os.path.join(os.path.dirname(p), f"test_{C32.STORE_NAME}_*.jsonl"))
               if _n_lines(f) > 1]
        if sib:
            fail(f"32k stores under another key exist ({sorted(os.path.basename(f) for f in sib)}) and this key has none:"
                 f" pass --allow-rekey to start anew")
    return TC.RecordStore(p, spec), p


def read_store(root: str, spec: dict) -> Dict[str, dict]:
    """READ-ONLY parse of a 32k store (header must equal the spec; a torn LAST line is ignored) -> {qid: line}."""
    p = store_path(root, spec)
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        lines = [x for x in f.read().split("\n") if x.strip()]
    if not lines or json.loads(lines[0]).get("header") != json.loads(K.canon(spec)):
        fail(f"{os.path.basename(p)}: header differs from the spec")
    out = {}
    for i, line in enumerate(lines[1:]):
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 2:
                break
            fail(f"{os.path.basename(p)}: undecodable line {i + 2} (not the last)")
        out[o["id"]] = o
    return out


def store_line(q: str, rec: dict, src: str, rec16: dict) -> dict:
    return dict(id=q, sample=0, recs={"on": rec}, m32=dict(src=src, n16=int(rec16["n_gen"]),
                                                           sha16=C32.toks_sha(rec16["token_ids"])))


def cont_groups(S, qs, R16: Dict[str, dict], cap: int):
    """One group per question: the 16k pass's own row (SMM.on_rows_spec) continued from its stored tokens."""
    out = []
    for q in qs:
        base = SMM.on_rows_spec(S, q)[0]
        out.append([C32.cont_row(base, R16[q], cap)])
    return out


# ------------------------------------------------------------------------------------------------------ the plan
def plan_for(S, ga, P_in: int, L: int, P_prompt: int) -> dict:
    """lf_plan's paged pass plan (memfit_plan gate: on_budget 375,000 / 379,000 for this model) -> m32_core.cont_plan's
    cap-bound no-park plan for rows of L = prompt + 32,768 tokens whose longest prefill is P_in (prompt + 16,384), +
    ds_paged_q35_r3's sizing rule on the FRESH prompts (continued rows are re-admissions: exempt)."""
    import ds_paged_q35_r3 as R3
    st = LF.state_tok(S)
    prof = LP.profile_of(dict(LF.FIT35), True, LF.FIT_ON_ROWS["fit35"])
    sh = LP.Shape(P=int(P_in), L=int(L), cap=C32.CAP32, width=1, pushed=False)
    base = LP.pass_plan(S, ga, sh, prof, "paged", LF.MEAS, M8.LF_TASK, st=st, meas=LF.measured_peak(S, ga, prof, "paged"))
    p = C32.cont_plan(base, int(L), int(P_in), st, LP.gate(S, ga, M8.LF_TASK).get("paged"))
    p["problems"] += [f"paged sizing: {w}" for w in R3.sizing_problems(p["kv_budget"], p["max_rows"], p["admit_rows"],
                                                                       int(P_prompt))]
    p["shape"] = dict(P=int(P_in), L=int(L), cap=C32.CAP32)
    return p


def shape_of(S, ids) -> tuple:
    """(longest prompt, longest prefill = prompt + 16,384, L = prompt + 32,768) over ids."""
    pm = max(len(S.prompt(q, True)) for q in ids)
    return pm, pm + C32.CAP16, pm + C32.CAP32


def ga_of(ma):
    return M08S.gate_args(ma, 1)


# ------------------------------------------------------------------------------------------------------ steps
def step_key(S, a, ma, fr, D):
    var, _ = rows16(S, D)
    print(f"M32_KEY {m32_code()} {S.dcode} {check_key(S, a)} {K.chash(spec32(S, D, var, C32.CAP32))} "
          f"math_ids={a.math_ids}", flush=True)


def step_plan(S, a, ma, fr, D):
    var, R16 = rows16(S, D)
    ids = S.ids("test")
    sp = C32.split_rows(R16, ids)
    print(f"M32_SPLIT ids {len(ids)} reuse {len(sp['reuse'])} continue {len(sp['cont'])} (16k store spec "
          f"{K.chash(spec16(S, D, var))}, engine {var})", flush=True)
    s = spec32(S, D, var, C32.CAP32)
    print(f"M32_STORE {store_path(a.out_root, s)}", flush=True)
    pm, Pin, L = shape_of(S, ids)
    p = plan_for(S, ga_of(ma), Pin, L, pm)
    LP.say(LP.line(p, "test/m32_astra_on32k", LP.Shape(P=Pin, L=L, cap=C32.CAP32, width=1, pushed=False))
           + f" proof {json.dumps(p['proof'])}")
    print(C32.memline_str(C32.memline(p)), flush=True)
    plen = {q: len(S.prompt(q, True)) for q in sp["cont"]}
    for k, v in C32.gpu_h(len(sp["cont"]), float(np.mean(list(plen.values()))) if plen else 250.0).items():
        print(f"M32_GPU_H {k}: {v['lo']}-{v['hi']} h ({v['basis']})", flush=True)
    if p["problems"]:
        fail("plan: " + "; ".join(p["problems"]))
    print(f"M32_PLAN_OK rows {p['max_rows']} L {L}", flush=True)


def step_reuse(S, a, ma, fr, D, root: Optional[str] = None, cap: int = C32.CAP32, ids: Optional[list] = None):
    var, R16 = rows16(S, D)
    sp = C32.split_rows(R16, S.ids("test"))
    use = sp["reuse"] if ids is None else [q for q in ids if q in set(sp["reuse"])]
    store, p = open_store(root or a.out_root, spec32(S, D, var, cap), a.allow_rekey)
    new = [q for q in use if (q, 0) not in store.records]
    for q in new:
        store.append([store_line(q, R16[q], "reuse16k", R16[q])])
    for q in use:
        if store.records[(q, 0)]["recs"]["on"] != R16[q]:
            fail(f"reused row {q} differs from its 16k record")
    print(f"M32_REUSE {len(use)} rows ({len(new)} new) -> {os.path.basename(p)}", flush=True)


TESTED: list = []


def gc_gate(a, S) -> None:
    p = os.path.join(out_dir(a.out_root), "gpu_check.json")
    if not os.path.exists(p):
        fail(f"{p} missing: run --step gpu_check first")
    with open(p) as f:
        d = json.load(f)
    if d.get("ok") is not True or d.get("check_key") != check_key(S, a):
        fail(f"{p}: not ok or written under another check key ({d.get('check_key')} != {check_key(S, a)})")
    TESTED[:] = [x["plan"] for k, x in d["checks"].items() if k.startswith("memfit_")]
    if not TESTED:
        fail(f"{p}: no tested plan")


@contextlib.contextmanager
def gpu_ctx(S, D, ma, pmax: int):
    """The 16k pass's weights (Astra overlay) and card, the paged35 engine (no fallback), one model load."""
    S.cpu_only = False
    with M08S.pass_ctx(S, D["eon"]):
        S.load()
        with M08S.on_engine(S, ga_of(ma), pmax, force="paged35") as var:
            if var != "paged35":
                fail(f"engine {var}: the continuation runs on paged35 only")
            yield var


def make_engine(S, p: dict, label: str, stop=None):
    e = S.engine(vecs=None, max_rows=int(p["max_rows"]), admit_rows=int(p["admit_rows"]), kv_budget=int(p["kv_budget"]),
                 fail_token_rows=int(p["kv_fail_token_rows"]),
                 min_budget=int(p["proof"]["glen"]))           # review rev 1 #5: guard floor = one row at the 32k cap
    est = int((getattr(e, "d", None) or {}).get("state_tok", 0) or 0)
    if est > int(LF.state_tok(S)):
        fail(f"{label}: the engine's state_tok {est} > the plan's {LF.state_tok(S)}")
    if stop is not None:
        e.stop = set(stop)
    LP.attach(e, p, label)
    pt = dict(s=0.0, tok=0)
    orig = e._prefill

    def timed(specs):                              # instrumentation only: the prefill's wall and tokens
        t0 = time.time()
        r = orig(specs)
        pt["s"] += time.time() - t0
        pt["tok"] += sum(len(s.tokens) for s in specs)
        return r
    e._prefill = timed
    e._m32_prefill = pt
    return e


def run_cont(S, a, ma, D, root: str, cap: int, qs: List[str], R16: Dict[str, dict], p: dict, chunk: int, spec: dict,
             allow_rekey: bool = False) -> dict:
    """Decode the continuation of every q in qs not yet in the 32k store (admitted in qs's order), one engine per chunk
    (chunk 0 = one run), yield on logs/gpu_hold before every chunk with work; every finished row is checked against its
    16k source and appended at once (a crash loses only the in-flight rows)."""
    if int(spec["caps"]["on"]) != int(cap):
        fail(f"run_cont: spec cap {spec['caps']['on']} != {cap}")
    store, path = open_store(root, spec, allow_rekey or a.allow_rekey)
    todo = [q for q in qs if (q, 0) not in store.records]
    print(f"M32_CONT {len(qs)} rows, {len(todo)} to decode -> {os.path.basename(path)}", flush=True)
    if not todo:
        return {q: store.records[(q, 0)] for q in qs}
    k = len(todo) if not chunk else int(chunk)
    label = f"test/{C32.STORE_NAME}"
    LP.say(LP.line(p, label, LP.Shape(P=p["shape"]["P"], L=p["shape"]["L"], cap=cap, width=1, pushed=False), k)
           + f" proof {json.dumps(p['proof'])}")
    meta_p = path[:-len(".jsonl")] + ".meta.json"
    for i in range(0, len(todo), k):
        ch = todo[i:i + k]
        LF.maybe_yield(f"{label} {i}/{len(todo)}")
        check_overlay(S, spec, label)
        e = make_engine(S, p, label)
        t0, n0 = time.time(), len(store.records)

        def done(gid, recs, events):
            rec = recs[0]
            bad = C32.check_continued(rec, R16[gid], cap)
            if bad:
                fail(f"continued row {gid}: {bad}")
            store.append([store_line(gid, rec, "cont16k", R16[gid])])
            n = len(store.records) - n0
            print(f"M32_GEN {n}/{len(ch)} {time.time() - t0:.0f}s q {gid} n_gen {rec['n_gen']} "
                  f"{rec['finish_reason']}", flush=True)
        partial = True
        try:
            # rev 6 SPEEDUP (exact, in no key): the rows' live text in O(new bytes) per token (m32_core.ExactIncText)
            with LP.layer_eval(True), C32.exact_live_text(e) as fast:
                print(f"M32_TEXT exact_incremental={fast}", flush=True)
                e.run(cont_groups(S, ch, R16, cap), on_group_done=done)
            partial = False
            print(f"M32_TEXT dead_texts {C32.ExactIncText.n_dead} (row texts stuck behind invalid UTF-8; each cost "
                  f"O(row length) per token before rev 6)", flush=True)
        finally:
            st = e.stats
            pt = e._m32_prefill
            meta = dict(runs=[])
            if os.path.exists(meta_p):
                with open(meta_p) as f:
                    meta = json.load(f)
            meta["runs"].append(dict({k_: v for k_, v in st.items() if isinstance(v, (int, float, str, bool))},
                                     questions=len(ch), stored=len(store.records) - n0, partial=partial,
                                     prefill_s=round(pt["s"], 1), prefill_in_tokens=pt["tok"],
                                     plan=dict(rows=p["max_rows"], budget=p["kv_budget"], fail=p["kv_fail_token_rows"],
                                               L=p["proof"]["L"]), time=time.strftime("%F %T")))
            K.write_json(meta_p, meta)
        dec_s = max(st["wall"] - pt["s"], 1e-9)
        print(f"M32_PASS {label} rows {len(ch)} wall {st['wall']:.0f}s decode_tok/s {st['decode_tokens'] / dec_s:.0f} "
              f"prefill {pt['tok']} tok in {pt['s']:.0f}s peak_rows {st['peak_rows']} parks {st['parks']} restarts "
              f"{st.get('restarts', 0)} mem_shrinks {st.get('mem_shrinks', 0)} footprint_max_gib "
              f"{st.get('footprint_max_gib')}", flush=True)
        if st["parks"] or st.get("restarts", 0):
            print(f"M32_WARN parks {st['parks']} restarts {st.get('restarts', 0)} (the plan allows none: memory guard "
                  f"shrinks {st.get('mem_shrinks', 0)}; parks are exact re-admissions, each re-prefills its row)",
                  flush=True)
    miss = [q for q in qs if (q, 0) not in store.records]
    if miss:
        fail(f"{len(miss)} continued rows missing after the run")
    return {q: store.records[(q, 0)] for q in qs}


def step_cont(S, a, ma, fr, D):
    var, R16 = rows16(S, D)
    ids = S.ids("test")
    sp = C32.split_rows(R16, ids)
    gc_gate(a, S)
    rs = read_store(a.out_root, spec32(S, D, var, C32.CAP32))
    if any(q not in rs for q in sp["reuse"]):
        fail("the reused rows are not in the 32k store: run --step reuse first")
    pm, Pin, L = shape_of(S, ids)
    plen = {q: len(S.prompt(q, True)) for q in sp["cont"]}
    order = C32.cont_order(sp["cont"], R16, plen)
    p = plan_for(S, ga_of(ma), Pin, L, pm)
    if not C32.covered(p, TESTED):
        p["problems"].append(f"(rows {p['max_rows']}, budget {p['kv_budget']}, L {p['proof']['L']}) is not covered by a "
                             f"gpu_check memfit leg: re-run --step gpu_check")
    with open(os.path.join(out_dir(a.out_root), "gpu_check.json")) as f:
        meas = json.load(f)["checks"]["memfit_32k"]
    ml = C32.memline(p, meas)
    print(C32.memline_str(ml), flush=True)
    if not ml["launch_ok"]:
        p["problems"].append(f"launch line: predicted {ml['launch_pred_gib']} > {C32.MEM['launch_gib']}")
    if p["problems"]:
        fail("plan: " + "; ".join(p["problems"]))
    if not (ml.get("memfit_ok") and ml.get("gate_ok")):
        fail(f"memory: the gpu_check leg is not under the memfit / gate lines ({ml})")
    spec = spec32(S, D, var, C32.CAP32)                      # before the model load (review rev 1 MUST-FIX 1)
    with gpu_ctx(S, D, ma, pm):
        run_cont(S, a, ma, D, a.out_root, C32.CAP32, order, R16, p, a.chunk, spec)
    print(f"M32_CONT_DONE {len(order)} continued, {len(sp['reuse'])} reused", flush=True)


# ------------------------------------------------------------------------------------------------------ gpu_check
def check_key(S, a) -> str:
    src = "".join(inspect.getsource(f) for f in (step_gpu_check, C32.cont_plan, M8.steer_on_plan, M8.paged_glen,
                                                  C32.cont_row, plan_for, make_engine, C32.memline, C32.parity_ok,
                                                  C32.parity_16k_ok, C32.tail_parity, C32.state_leg,
                                                  C32.state_gate, C32.logit_metrics, C32.spy_logits))
    cfg = dict(dcode=S.dcode, gc=C32.GC, mem=C32.MEM, memfit_pass=a.memfit_pass, stage=C32.STAGE)
    return hashlib.sha1(src.encode() + K.canon(cfg).encode()).hexdigest()[:12]


def json_bools(rep: dict) -> None:
    """audit r1 S1: every check's `ok` (and the top-level one) is a Python bool, so gpu_check.json holds JSON booleans
    (K.write_json's canon turns numpy bools into the STRINGS "True" / "False")."""
    for k, x in [("ok", rep)] + [(f"checks.{n}", c) for n, c in rep.get("checks", {}).items()]:
        if type(x.get("ok")) is not bool:
            fail(f"gpu_check {k}.ok is {type(x.get('ok')).__name__}, not bool")


def _run(e, groups) -> Dict[str, dict]:
    R = e.run(groups)
    return {r["id"]: r for g in R.values() for r in g}


def step_gpu_check(S, a, ma, fr, D):
    """(1) uncapped_stop: the GC n_uncapped SHORTEST stored rows that stopped: continue from all but their last `tail`
    tokens (cap = n_gen + tail, so a divergent row cannot run long) -> the tail and the stop reproduce; (2) probe:
    GC n_probe MATH-train probes (never a test id), uninterrupted at cap probe_cap vs continued from their first
    probe_cut tokens; control: the same prefix fed as PROMPT (presence / RNG positions not counting it) -- informational;
    (3) memfit_32k: the run plan's R rows x L tokens (synthetic re-admitted rows of L - 128 tokens, 128 decode steps
    to L, stop ids off, presence on), polled footprint <= 8.0, spike <= 9.2 - 0.3, launch <= 10.0 (measured spike +
    0.3), peak_rows == R, 0 parks / restarts; measured prefill and decode rates. -> gpu_check.json."""
    import gc
    import bc_mlx as M
    import sm_mlx as SM
    var, R16 = rows16(S, D)
    ids = S.ids("test")
    sp = C32.split_rows(R16, ids)
    ga = ga_of(ma)
    rep = dict(ok=False, check_key=check_key(S, a), dcode=S.dcode, stage=C32.STAGE, checks={})
    env = LP.gate(S, ga, M8.LF_TASK)
    rep["checks"]["gate"] = dict(kinds=sorted(env), ok=bool("paged" in env))
    pm, Pin, L = shape_of(S, ids)
    probe = S.ids("probe")[:C32.GC["n_probe"]]
    pmax = max([pm] + [len(S.prompt(q, True)) for q in probe])
    by_len = sorted(sp["reuse"], key=lambda q: (int(R16[q]["n_gen"]), q))
    unc = by_len[:C32.GC["n_uncapped"]]
    unc_long = [q for q in by_len[::-1][:C32.GC["n_long"]] if q not in unc]     # audit r1 S2: ~16k prefixes
    T = C32.GC["tail"]
    spec = spec32(S, D, var, C32.CAP32)
    p = plan_for(S, ga, Pin, L, pm)                      # the MAIN run's plan: the tail legs and the memfit leg use it
    if p["problems"]:
        fail(f"gpu_check: the 32k plan has problems {p['problems']}")
    with gpu_ctx(S, D, ma, pmax):
        check_overlay(S, spec, "gpu_check")
        mx = S.b.mx
        # (1) an uncapped stored row's prefix -> its tail and stop: the shortest rows, and (audit r1 S2 / r2 S1) the 3
        #     longest ones (~16k prefixes). Both on the MAIN run's engine (make_engine at the main plan: rows, budget,
        #     fail line, guard floor, default paged prefill / chunk settings), so the prefix is re-prefilled as cont does
        def tail_leg(qs, tag):
            G = []
            for q in qs:
                n = int(R16[q]["n_gen"])
                cut = dict(token_ids=R16[q]["token_ids"][:n - T], n_dec=n - T)
                G.append([C32.cont_row(SMM.on_rows_spec(S, q)[0], cut, n + T)])
            out = _run(make_engine(S, p, f"gpu_check/{tag}"), G)
            return [dict(C32.tail_parity(R16[q]["token_ids"][int(R16[q]["n_gen"]) - T:],
                                         out[q]["token_ids"][int(R16[q]["n_gen"]) - T:], R16[q]["finish_reason"],
                                         out[q]["finish_reason"]), id=q, n_prefix=int(R16[q]["n_gen"]) - T) for q in qs]
        rows = tail_leg(unc, "uncapped_stop")
        rep["checks"]["uncapped_stop"] = dict(rows=rows, ok=C32.parity_ok(rows, 2 / 3, min_first=2 / 3),
                                              rule="first continued token equal on >= 2/3 rows (the stored rows were "
                                                   "decoded in other batch shapes: bf16 noise); >= 2/3 exact incl. stop")
        rows_l = tail_leg(unc_long, "uncapped_stop_16k")
        rep["checks"]["uncapped_stop_16k"] = dict(
            rows=rows_l, ok=C32.parity_16k_ok(rows_l),
            exact_frac=float(np.mean([r["exact"] for r in rows_l])) if rows_l else None,
            stop_same_frac=float(np.mean([r["stop_same"] for r in rows_l])) if rows_l else None,
            rule=f"the {C32.GC['n_long']} longest stopped rows (~16k prefix): GATE = first continued token equal on "
                 f">= 2/3 rows AND >= 1 row equal on its first {C32.GC['head']} continued tokens; exact tail and the "
                 "same-position stop are informational (bf16 noise over 16k context is plausible)")
        print(f"M32_PARITY_16K rows {len(rows_l)} first_ok {[r['first_ok'] for r in rows_l]} head_ok "
              f"{[r['head_ok'] for r in rows_l]} exact {[r['exact'] for r in rows_l]} stop_same "
              f"{[r['stop_same'] for r in rows_l]} first_diff {[r['first_diff'] for r in rows_l]}", flush=True)
        gc.collect()
        mx.clear_cache()
        # (2) probes: uninterrupted vs continued (vs prefix-as-prompt control)
        Pc, Pk = C32.GC["probe_cap"], C32.GC["probe_cut"]
        base = {q: M.RowSpec(**{**SMM.on_rows_spec(S, q)[0].__dict__, "cap": Pc}) for q in probe}
        U = _run(S.engine(vecs=None), [[base[q]] for q in probe])
        long_ = [q for q in probe if int(U[q]["n_gen"]) > Pk]
        Vc = _run(S.engine(vecs=None), [[C32.cont_row(base[q], dict(token_ids=U[q]["token_ids"][:Pk], n_dec=Pk), Pc)]
                                        for q in long_]) if long_ else {}
        ctl = [[M.RowSpec(**{**base[q].__dict__, "tokens": list(base[q].tokens) + list(U[q]["token_ids"][:Pk]),
                             "n_prompt": len(base[q].tokens) + Pk, "cap": Pc - Pk})] for q in long_]
        W = _run(S.engine(vecs=None), ctl) if long_ else {}
        prow = [dict(C32.tail_parity(U[q]["token_ids"][Pk:], Vc[q]["token_ids"][Pk:], U[q]["finish_reason"],
                                     Vc[q]["finish_reason"]), id=q) for q in long_]
        cdiff = [W[q]["token_ids"] != U[q]["token_ids"][Pk:] for q in long_]
        rep["checks"]["probe_continue"] = dict(
            rows=prow, n=len(long_), presence_control_differs=float(np.mean(cdiff)) if cdiff else None,
            ok=bool(len(long_) >= 2 and C32.parity_ok(prow, 0.5, min_first=2 / 3)), gated=False,
            rule=f"INFORMATIONAL since rev 4 (sampled T 0.6: one bf16 near-tie flip changes every later token, so "
                 f"exact-to-cap cannot separate a state bug from re-prefill numerics; state_parity is the gate). "
                 f"Probes with > {Pk} tokens: first continued token on >= 2/3 rows; >= half exact to cap {Pc}")
        # (2b) rev 4: state parity, GATED: exact RNG inputs + presence history at the continuation column, and the
        #      next-token logits there vs the unbroken decode, within the measured batch-shape noise band
        gbase = {q: M.RowSpec(**{**SMM.on_rows_spec(S, q)[0].__dict__, "temp": 0.0}) for q in probe}
        sres = C32.state_leg(lambda: S.engine(vecs=None), gbase, int(S.seed),
                             cont_engine=lambda: S.engine(vecs=None, paged_prefill_tokens=1,      # the long-row path
                                                          paged_chunk_tokens=C32.SP["cont_chunk"]),  # >= 3 chunks
                             cont_chunk=C32.SP["cont_chunk"],
                             band_engine=lambda: S.engine(vecs=None, prefill_step=C32.SP["band_prefill_step"]))
        sg = C32.state_gate(sres)
        rep["checks"]["state_parity"] = dict(sres, gate=sg, ok=sg["ok"], rule=C32.STATE_RULE)
        for r in sres["rows"]:
            print(f"M32_STATE {r['id']} rng_ok {r.get('rng_ok')} presence_ok {r.get('presence_ok')} cols "
                  f"{json.dumps(r.get('cols'))} greedy_first_diff cont {r.get('greedy_first_diff_cont')} band "
                  f"{r.get('greedy_first_diff_band')}", flush=True)
        print(f"M32_STATE_GATE ok {sg['ok']} thr {sg['thr']:.4f} band {sg['band']} n_band {sg['n_band']} n_cols "
              f"{sg['n_cols']} why {sg['why']}", flush=True)
        gc.collect()
        mx.clear_cache()
        # (3) memfit of the 32k plan at full length (p: the main run's plan, above)
        n, Lr = int(p["max_rows"]), int(p["proof"]["L"])
        src = list(S.prompt(probe[0], True))
        rows_m = []
        for i in range(n):
            pr = src[i % len(src):] + src[:i % len(src)]
            t = (pr * ((Lr - 128) // len(pr) + 1))[:Lr - 128]
            b0 = SMM.on_rows_spec(S, probe[i % len(probe)])[0]
            np_ = len(b0.tokens)
            t = list(b0.tokens) + t[np_:]
            rows_m.append([M.RowSpec(**{**b0.__dict__, "key": f"mem{i}|on", "group": f"mem{i}", "tokens": t,
                                        "n_prompt": np_, "cap": Lr - np_,
                                        "resume": dict(n_dec=len(t) - np_, push_k=len(t) - np_, n_forced=0)})])
        check_overlay(S, spec, "gpu_check memfit")
        e = make_engine(S, p, "memfit/m32", stop=())
        M.reset_peak(mx)
        err = None
        with LF.gap_poll(SM, mx, 0.25) as fp, LP.layer_eval(True):
            try:
                e.run(rows_m)
            except RuntimeError as ex:
                err = str(ex)[:300]
        mpk = LF.mlx_peak_gib(mx)
        sfail, non, spk, _ = LF.spike_gate(mpk, fp.gaps)
        st = e.stats
        pt = e._m32_prefill
        dec_s = max(st["wall"] - pt["s"], 1e-9)
        meas = dict(peak_footprint_gib=fp.peak_gib, spike_gib=None if spk is None else round(spk, 3))
        ml = C32.memline(p, meas)
        failed = (["error"] if err else []) + sfail
        if fp.peak_gib is None:
            failed.append("no_footprint")
        elif fp.peak_gib > a.memfit_pass:
            failed.append(f"peak {fp.peak_gib:.2f} > {a.memfit_pass}")
        if not ml["launch_ok"]:
            failed.append(f"launch {ml['launch_pred_gib']} > {C32.MEM['launch_gib']}")
        if st.get("peak_rows") != n:
            failed.append(f"peak_rows {st.get('peak_rows')} != {n}")
        if st.get("restarts", 0) or st.get("parks", 0):
            failed.append(f"restarts {st.get('restarts')} parks {st.get('parks')} (the plan allows none)")
        rep["checks"]["memfit_32k"] = dict(
            ok=bool(not failed), failed=failed, error=err, rows=n, L=Lr, plan=p, memline=ml,
            peak_footprint_gib=fp.peak_gib, mlx_peak_gib=None if mpk is None else round(mpk, 3),
            spike_gib=meas["spike_gib"], nonmlx_gib=round(non, 3), peak_rows=st.get("peak_rows"),
            restarts=st.get("restarts"), parks=st.get("parks"), max_token_rows=st.get("max_token_rows"),
            prefill_tok_s=round(pt["tok"] / max(pt["s"], 1e-9), 1), prefill_s=round(pt["s"], 1),
            decode_tok_s=round(st["decode_tokens"] / dec_s, 1))
        print(C32.memline_str(ml), flush=True)
        print(f"M32_MEMFIT rows {n} x {Lr} budget {p['kv_budget']} fail {p['kv_fail_token_rows']} peak_gib {fp.peak_gib} "
              f"mlx_peak_gib {mpk} spike {spk} prefill_tok_s {rep['checks']['memfit_32k']['prefill_tok_s']} "
              f"decode_tok_s {rep['checks']['memfit_32k']['decode_tok_s']} ok={not failed}"
              + (f" failed {failed}" if failed else ""), flush=True)
        del e
        gc.collect()
        mx.clear_cache()
    rep["ok"] = bool(all(x["ok"] is True for x in rep["checks"].values() if x.get("gated", True)))
    json_bools(rep)                                      # audit r1 S1: every `ok` lands in the JSON as a JSON boolean
    pth = os.path.join(out_dir(a.out_root), "gpu_check.json")
    os.makedirs(os.path.dirname(pth), exist_ok=True)
    SMM.archive(pth)
    K.write_json(pth, rep)
    for k_, x in rep["checks"].items():
        print(f"M32_GPU {k_} ok {x['ok']}", flush=True)
    m = rep["checks"]["memfit_32k"]
    for k_, v in C32.gpu_h(len(sp["cont"]), rate=m["decode_tok_s"] or None, prefill_rate=m["prefill_tok_s"] or None).items():
        print(f"M32_GPU_H (measured rates) {k_}: {v['lo']}-{v['hi']} h", flush=True)
    print(f"M32_GPU_DONE ok {rep['ok']}", flush=True)
    if not rep["ok"]:
        fail(f"gpu_check failed ({pth})")


# ------------------------------------------------------------------------------------------------------ smoke
def step_smoke(S, a, ma, fr, D):
    if os.path.abspath(a.smoke_out_root) in (os.path.abspath(a.out_root), os.path.abspath(a.m08_out_root)):
        fail("smoke out-root must differ from the main and the math500_08b out-roots")
    var, R16 = rows16(S, D)
    ids = S.ids("test")
    sp = C32.split_rows(R16, ids)
    gc_gate(a, S)
    cq, rq = sorted(sp["cont"])[:C32.SMOKE["n_cont"]], sorted(sp["reuse"])[:C32.SMOKE["n_reuse"]]
    cap = C32.SMOKE["cap"]
    a.allow_rekey = True                                 # smoke: its own root, its own keys (as m08's smoke)
    step_reuse(S, a, ma, fr, D, root=a.smoke_out_root, cap=cap, ids=rq)
    pm, Pin, L = shape_of(S, ids)
    p = plan_for(S, ga_of(ma), Pin, L, pm)              # the main plan's engine numbers (tested by gpu_check)
    spec = spec32(S, D, var, cap)
    with gpu_ctx(S, D, ma, pm):
        run_cont(S, a, ma, D, a.smoke_out_root, cap, cq, R16, p, 0, spec, allow_rekey=True)
    S.cpu_only = True
    build_report(S, a, ma, fr, D, root=a.smoke_out_root, cap=cap, ids=sorted(cq + rq),
                 rep_dir=out_dir(a.smoke_out_root))
    print("M32_SMOKE_DONE", flush=True)


# ------------------------------------------------------------------------------------------------------ report
def slim(R: Dict[str, dict]) -> Dict[str, dict]:
    """{key: record} without token_ids (the report grades pred / cap_hit / think_closed / loop / n_gen only)."""
    return {k: {f: v for f, v in r.items() if f != "token_ids"} for k, r in R.items()}


def build_report(S, a, ma, fr, D, root: str, cap: int, ids: Optional[list] = None, rep_dir: Optional[str] = None):
    cfg = fr["cfg"]
    nm = cfg["name"]
    var, R16 = rows16(S, D)
    ids = list(S.ids("test") if ids is None else ids)
    R16 = {q: dict(slim({0: r})[0], sha16=C32.toks_sha(r["token_ids"])) for q, r in R16.items()}   # memory: no tokens
    st32 = read_store(root, spec32(S, D, var, cap))
    miss = [q for q in ids if q not in st32]
    if miss:
        fail(f"32k rows pending for {len(miss)} of {len(ids)} ids: run --step reuse / cont")
    src = {q: st32[q]["m32"]["src"] for q in ids}
    for q in ids:
        r32 = st32[q]["recs"]["on"]
        if src[q] == "cont16k":
            bad = C32.check_continued(r32, R16[q], cap)
            if bad:
                fail(f"32k row {q}: {bad}")
        elif dict(slim({0: r32})[0], sha16=C32.toks_sha(r32["token_ids"])) != R16[q]:
            fail(f"reused 32k row {q} differs from its 16k record")
    e32 = slim({q: st32[q]["recs"]["on"] for q in ids})  # the report never reads token ids again
    del st32
    R = {}
    for k in ("abn", "e", "bon", "von"):
        _, rk = M08S.read_pass(S, D[k], ids=ids, partial=k in ("bon", "von"))
        R[k] = None if rk is None else {q: slim(c) for q, c in rk.items()}
        del rk
    for k in ("abn", "e"):
        if R[k] is None:
            fail(f"pass {D[k]['name']} is not stored")
    gold = {q: S.items[q]["gold"] for q in ids}
    vn = M8.vstart_cfg(cfg)["name"]
    raw = dict(A={q: R["abn"][q]["off"] for q in ids}, B={q: R["abn"][q]["plain"] for q in ids},
               N={q: R["abn"][q][nm] for q in ids}, E={q: R["e"][q]["off"] for q in ids}, edited_on=e32,
               base_on={q: r["on"] for q, r in (R["bon"] or {}).items()},
               vstart_on={q: r[vn] for q, r in (R["von"] or {}).items()})
    head = [q for q in ids if S.level_of[q] in M8.LEVELS_HEAD]
    secs = (("levels_1_4", head),) if a.math_ids == "headline213" else (("levels_1_4", head), ("all_levels", ids))
    out = dict(stage=C32.STAGE, of_stage=M8.STAGE, model=S.name, repo=S.m["repo"], n=len(ids), math_ids=a.math_ids,
               caps=dict(off=S.caps["off"], edited_on=cap, base_on=S.caps["on"], vstart_on=S.caps["on"]),
               cap_note=(f"Astra-edited thinking-on at cap {cap} (Astra's authors' max_tokens 32,768, lf_astra.py:42): "
                         f"stored 16k rows that stopped are reused unchanged; capped ones continued from their 16,384 "
                         f"stored tokens. Base thinking-on and v_hard-at-trace-start stay at {S.caps['on']}."),
               sampling=dict(off=dict(LF.OFF_CARD), on=S.smp["on"]), frozen=dict(cfg=cfg, info=fr["info"]),
               grader=dict(name=a.grader, primary="hendrycks/math is_equiv (vendored, MIT)", label=SMM.GRADER_LABEL),
               store=os.path.basename(store_path(root, spec32(S, D, var, cap))), dcode=S.dcode, m32_code=m32_code(),
               complete={k: (len(v) == len(ids)) for k, v in raw.items()}, sections={},
               src_counts={s: int(sum(v == s for v in src.values())) for s in ("reuse16k", "cont16k")})
    for tag, sid in secs:
        if not sid:
            continue
        rg = {k: (C32.regrade(v, gold, [q for q in sid if q in v], a.grader) if v else {}) for k, v in raw.items()}
        on16 = C32.regrade(R16, gold, sid, a.grader)
        out["sections"][tag] = C32.section32(sid, rg, on16, nm, S.level_of, src, a.n_boot)
    rep = ("report" if a.math_ids == "all300" else f"report_{a.math_ids}") + "_on32k" + \
          ("" if a.grader == "hendrycks" else f"_{a.grader}")
    d = rep_dir or S.p("")
    os.makedirs(d, exist_ok=True)
    pj, pmd = os.path.join(d, f"{rep}.json"), os.path.join(d, f"{rep}.md")
    for f in (pj, pmd):
        SMM.archive(f)
    K.write_json(pj, out)
    open(pmd, "w").write(report_md(out))
    h = out["sections"].get("levels_1_4") or next(iter(out["sections"].values()), None)
    if h:
        for k, r in h["singles"].items():
            if not r.get("pending"):
                print(f"M32_ROW {k} acc {r['acc']:.3f} cap {r['cap']:.3f} tok {r['tokens']:.0f}", flush=True)
        for k, r in h["sand"]["variants"].items():
            print(f"M32_SAND {k} acc {r['acc']:.3f} fire {r['fire']:.3f} tok {r['tokens']:.0f} guard "
                  f"{h['sand_guard'][k]['acc']:.3f}", flush=True)
    print(f"M32_REPORT {pmd} pending {[k for k, c in out['complete'].items() if not c]}", flush=True)
    return out


def step_report(S, a, ma, fr, D):
    build_report(S, a, ma, fr, D, root=a.out_root, cap=C32.CAP32)


_ci = M08S._ci


def report_md(o: dict) -> str:
    c = o["frozen"]["cfg"]
    L = [f"# math500_08b at 32k: Qwen3.5-0.8B on MATH-500 (n {o['n']}, {o['math_ids']}), Astra-edited thinking-on at "
         f"cap {o['caps']['edited_on']}", "",
         f"**MATH-500 accuracy: grader `{o['grader']['name']}`** ({o['grader']['label']}). Every cell uses the same "
         f"scorer.", "", o["cap_note"], "",
         f"Caps: thinking-off {o['caps']['off']}; edited thinking-on **{o['caps']['edited_on']}**; base thinking-on "
         f"{o['caps']['base_on']}; vstart-on {o['caps']['vstart_on']}. Cards: thinking-off {json.dumps(o['sampling']['off'])}"
         f", thinking-on {json.dumps(o['sampling']['on'])}. Frozen GSM8K nudge `{c['name']}`. Edited-on rows: "
         f"{o['src_counts']['reuse16k']} reused (stopped below 16,384), {o['src_counts']['cont16k']} continued "
         f"(store {o['store']}). Paired item bootstrap 95% CIs (10k, seed 0). SAND d2s, fallback = edited-on at 32k; "
         "cascaded tokens = A + draft 2 (+ the 32k fallback if fired). Loop guard: a fired question whose fallback capped "
         "or never closed takes A's answer.", ""]
    for tag, s in o["sections"].items():
        x = s["edited_on_32k_vs_16k"]
        cn = x["continued"]
        L += [f"## {tag.replace('_', ' ')} (n {s['n']})", "",
              f"Edited-on 32k - 16k: {_ci(x['all'])} (gains {x['all']['gains']}, losses {x['all']['losses']}); 16k acc "
              f"{x['acc_16k']:.3f}, cap {x['rates_16k']['cap']:.3f}. Continued rows: {cn['n']} -> stopped "
              f"{cn['stopped_32k']}, closed {cn['closed_32k']}, capped at 32k {cn['capped_32k']}, correct "
              f"{cn['correct_32k']}, mean tokens "
              f"{'n/a' if cn['mean_tokens_32k'] is None else format(cn['mean_tokens_32k'], '.0f')}.", "",
              "| row | acc | cap-hit | closed | loop | mean tokens | - A | - edited-on 32k | - base-on 16k |",
              "|---|---|---|---|---|---|---|---|---|"]
        for k, r in s["singles"].items():
            if r.get("pending"):
                L.append(f"| {r['label']} | pending | | | | | | | |")
                continue
            cl = "" if k in ("A", "N", "E", "B") else f"{r['closed']:.3f}"
            L.append(f"| {r['label']} | {r['acc']:.3f} | {r['cap']:.3f} | {cl} | {r['loop']:.3f} | {r['tokens']:.0f} | "
                     f"{_ci(r['vs_A'])} | {_ci(r['vs_edited_on'])} | {_ci(r['vs_base_on'])} |")
        s3 = s["sand"]
        L += ["", "| SAND draft 2 (fallback edited-on 32k) | draft acc | SAND acc | fire | cascaded tokens | SAND cap-hit | "
              "fallback cap among fired | SAND - A | SAND - edited-on 32k | SAND - base-on 16k | + loop guard acc "
              "(guarded) | guard - SAND |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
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
        L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------ main
def load_grader_module(path: str) -> None:
    """review rev 1 #3: import a grader plugin file; on import it calls m32_core.register_grader(name, fn)."""
    import importlib.util
    if not os.path.exists(path):
        fail(f"--grader-module {path}: missing")
    sp = importlib.util.spec_from_file_location("m32_grader_plugin", path)
    if sp is None or sp.loader is None:
        fail(f"--grader-module {path}: not importable")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)


FUNCS = dict(key=step_key, plan=step_plan, reuse=step_reuse, gpu_check=step_gpu_check, smoke=step_smoke, cont=step_cont,
             report=step_report)


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.grader_module:
        load_grader_module(a.grader_module)
    if a.grader not in C32.GRADERS:
        fail(f"--grader {a.grader}: not registered ({sorted(C32.GRADERS)})")
    if a.chunk < 0:
        fail("--chunk must be >= 0")
    S, ma, fr, D = state(a)
    S.cpu_only = a.step in CPU_STEPS
    FUNCS[a.step](S, a, ma, fr, D)
    return 0


sys.modules.setdefault("m32", sys.modules[__name__])

if __name__ == "__main__":
    sys.exit(main())
