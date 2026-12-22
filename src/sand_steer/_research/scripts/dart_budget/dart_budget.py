"""dart_budget: DART (Lee et al., "DART: Draft-Agreement Routing for Training-Free Adaptive Thinking Budgets in Hybrid
Reasoning Models", EMNLP Findings 2026, arXiv:2606.23181v4; code github.com/js-lee-AI/DART @ c41aabc) replayed on the
STORED rows of our SAND cells.

DART's two drafts = A (base thinking-off) + B (the plain second sample): the rows of our plain-sample SAND. Agreement
-> A's answer. Disagreement -> the cell's stored thinking-on row (SAND's fallback) under the budget
min(gamma * f(H(q)), the cell's on cap): a trace that closed `</think>` within it stands as stored; a trace that reaches
it is cut there, `</think>` injected, and the answer decoded separately (step forced; NOT in the cache).

Steps (one process each; logs/queue_dart_budget.sh runs them in order):
  key        CPU  DART_KEY (code + constants)
  feas       CPU  every cell: what the stored rows hold, the fired / probe counts, the entropy-free bounds -> feas.*
  gpu_check  GPU  G1 entropy: chunked-cache scoring == one-chunk scoring (bf16 tolerance) + its memory peak;
                  G2 forced prefix: the engine's first greedy token after prompt + trace[:k] + `</think>` == a full
                  forward's argmax, and the record sees the forced block (n_think == k + 1, closed)
  entropy    GPU  teacher-forced full-vocabulary entropies of drafts A and B (no decoding) on the val probe questions
                  and the test fired questions -> <cell>/entropy.jsonl (content-keyed, resumable)
  calib      CPU  isotonic f on the VAL probe (never test), budgets for test, cached / forced split -> <cell>/calib.json
  forced     GPU  the primary reading's decodes only (edited thinking-on, loopfix_08b's engine + pass plan, resumable
                  content-keyed store in loopfix_08b's gens) -> <cell>/forced.json
  nbforced   GPU  r1: the "two-phase, no budget" pairs no earlier pass holds -> <cell>/forced_nbforced.json
  c16forced  GPU  r2: the 16k-clamp pairs (budgeted refit + no budget) no earlier pass holds -> forced_c16forced.json
  replay     CPU  DART per cell: acc, tokens (SAND's cascaded accounting), budget-hit rate, paired CIs (think_core
                  bootstrap, 10k, seed 0) vs SAND (each draft 2) and vs thinking-on -> <cell>/replay.{json,md}

    python scripts/dart_budget/dart_budget.py --step <step> [--cell q35_08b_gsm8k] [--out outputs/dart_budget]
Never prints dataset text: ids, counts, entropies, rates only. Long GPU steps yield between chunks (exit 75).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("SANDM_REPO", ROOT)
os.environ.setdefault("SANDM_REPO", LIVE)
sys.path.insert(0, HERE)
for _p in ("scripts/loopfix_08b", "scripts/sand_models", "scripts/think", "scripts/branch_compare", "scripts/think_edit",
           "scripts/decode_speed", "scripts/qwen35_gdn", "src"):
    for _r in (ROOT, LIVE):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)
import db_cells as DC          # noqa: E402
import db_core as D            # noqa: E402

STAGE = "dart_budget"
VERSION = 2            # (r2 keeps the v2 entropy format) r1: entropy rows carry the 1,024-row head sums + gen_sha (EntStore refuses v1 stores)
STEPS = ("key", "feas", "gpu_check", "d1024prep", "entropy", "calib", "forced", "nbforced", "c16forced", "d1024forced",
         "replay")
DRAFT_CAP = 1024       # r8 addendum (user-approved 2026-12-15): DART's drafts capped at 1,024 tokens (App. E)
D1024 = "d1024"        # variant family on the 1,024-token drafts (the r8 HEADLINE: d1024|raw)
TAG = "r9"             # r9: outputs / caches carry this tag (r6's calib / replay / gpu_check / feas are never overwritten)
R6_CODE = "3b5287208a88fa09"   # code key of r6 (tree_r6, c74098d8): its calib.json / forced*.json are read as is
CAP16 = 16384          # r2 (V1): DART's escalation thinking maximum (App. E): the 16k-clamp sensitivity rows


def cap16(cell: dict) -> int:
    """r3: the 16k clamp never exceeds the cell's own thinking-on cap (8,192-cap cells: the c16 rows == the headline)."""
    return int(min(CAP16, int(cell["on_cap"])))
PASSES = ("forced", "nbforced", "c16forced", "d1024forced")   # decode passes, queue order; each holds only NEW pairs
CPU_STEPS = ("key", "feas", "d1024prep", "calib", "replay")


def code_ok(c: Optional[str]) -> bool:
    """r8: artifacts written by this code or by r6 (whose calib / decodes r8 replays; nothing r8 changes alters them)."""
    return c in (code_key()["code"], R6_CODE)
TOKEN_READINGS = ("raw", "temp", "top20")            # per-token entropies db_mlx computes
# reading -> (entropy-sum field, scored-row-count field); raw = Eq. 3 as written (primary). r1 (audit S1): raw@1024 =
# Eq. 3 over each draft's first 1,024 scored rows (DART App. E's draft cap) -- sensitivity, never picked by result
READ_FIELDS = {"raw": ("raw", "n"), "temp": ("temp", "n"), "top20": ("top20", "n"), "raw@1024": ("raw_head", "n_head")}
READINGS = tuple(READ_FIELDS)
HEAD = 1024
HEAD_READING = "raw@1024"
PRIMARY = "raw"
YIELD_RC = 75
SMOKE = dict(n_val=6, n_test=6)


def fail(msg):
    raise SystemExit(f"DART_FAIL {msg}")


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--cell", default="q35_08b_gsm8k", choices=sorted(DC.CELLS))
    ap.add_argument("--out", default="outputs/dart_budget")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--score-chunk", type=int, default=128, help="positions per teacher-forced chunk (memory only)")
    ap.add_argument("--yield-every", type=int, default=16, help="entropy: rows between yield checks")
    # loopfix_08b pass-through (the forced step decodes through loopfix's state, engine and pass plan)
    ap.add_argument("--lf-out-root", default="outputs/loopfix_08b")
    ap.add_argument("--ref-out", default="outputs/dart_budget", help="r9 gpu_check G3: the r6 main root whose stored "
                    "decode rows are re-decoded (read only)")
    ap.add_argument("--engine", choices=("padded", "paged35"), default="padded")
    ap.add_argument("--decoder-profile", default="fit_f2", choices=("main", "retry", "fit35", "fit_f2"))
    ap.add_argument("--f2", choices=("auto", "off"), default="auto")
    ap.add_argument("--pass-plan", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--allow-rekey", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny sizes on --out <out>_smoke (GPU checks of the steps)")
    return ap


def cell_of(a) -> dict:
    return DC.CELLS[a.cell]


def odir(a, cell: Optional[str] = None) -> str:
    d = os.path.join(a.out + ("_smoke" if a.smoke else ""), cell or a.cell)
    os.makedirs(d, exist_ok=True)
    return d


def write_json(p: str, obj) -> None:
    tmp = p + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.write("\n")
    os.replace(tmp, p)


def sha(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def code_key() -> dict:
    h = hashlib.sha1()
    for f in ("db_core.py", "db_cells.py", "db_mlx.py", "dart_budget.py"):
        h.update(open(os.path.join(HERE, f), "rb").read())
    return dict(stage=STAGE, version=VERSION, code=h.hexdigest()[:16], gamma=D.GAMMA, K=D.K, answer_cap=D.ANSWER_CAP,
                primary=PRIMARY)


# ------------------------------------------------------------------------------------------------ agreement rules
def value_eq(cell: dict):
    """DART's eq (App. E.2: canonical numbers) through the scorer's own comparison value (GSM8K: bc_core.final_value).
    MATH-500 cells keep the string rule here (their equivalence grader lives in sand_math500's smath_core; flagged)."""
    if cell["task"] != "gsm8k":
        return D.agree
    import bc_core as B
    return D.make_agree_value(B.final_value)


def fired_ids(rows: Dict[str, Dict[str, dict]], eq) -> List[str]:
    A, B = rows["A"], rows["B"]
    miss = [q for q in A if q not in B]
    if miss:
        fail(f"{len(miss)} questions have draft A but no draft B")
    return [q for q in sorted(A) if not eq(A[q], B[q])]


# ------------------------------------------------------------------------------------------------ step: key
def step_key(a):
    print(f"DART_KEY {sha(code_key())}", flush=True)


# ------------------------------------------------------------------------------------------------ step: feas
def feas_cell(name: str, cell: dict) -> dict:
    t = DC.load_split(cell, "test")
    eqs = dict(string=D.agree, value=value_eq(cell))
    out = dict(cell=name, model=cell["model"], task=cell["task"], on_cap=cell["on_cap"], n_test=len(t["A"]),
               stored_logprobs=False,
               needs=["draft entropies: NOT stored (rows hold token_ids, n_gen, pred, correct only) -> GPU teacher-forced "
                      "scoring of drafts A and B (no decoding)"])
    for k, eq in eqs.items():
        f = fired_ids(t, eq)
        miss_on = [q for q in f if q not in t["on"]]
        L = [D.think_content(t["on"][q]) for q in f if q in t["on"]]
        out[f"fired_{k}"] = len(f)
        out[f"fired_{k}_no_on_row"] = len(miss_on)
        if k == "value":
            out["fired_closed"] = sum(1 for q in f if t["on"].get(q, {}).get("think_closed") is True)
            out["think_tokens_fired"] = dict(min=int(min(L)), median=float(np.median(L)), max=int(max(L))) if L else None
    src = cell.get("val") and cell
    if not src and cell.get("calib_from"):
        src = DC.CELLS[cell["calib_from"]]
        out["calibration"] = f"from {cell['calib_from']}'s val split (deviation: App. F's probe is task-matched)"
    if src:
        v = DC.load_split(src, "val")
        eq = value_eq(src)
        pf = [q for q in fired_ids(v, eq) if q in v["on"]]
        y = [D.think_content(v["on"][q]) for q in pf]
        out.update(probe_n=len(pf), probe_fired_no_on_row=len(fired_ids(v, eq)) - len(pf),
                   probe_think=dict(min=int(min(y)), median=float(np.median(y)), max=int(max(y))) if y else None)
        if y:
            # entropy-free bounds: f is a weighted mean of probe y's, so floor(1.5 * min y) <= B(q) for every q
            blo = D.clamp(int(np.floor(D.GAMMA * min(y))), cell["on_cap"])
            bhi = D.clamp(int(np.floor(D.GAMMA * max(y))), cell["on_cap"])
            f = fired_ids(t, eqs["value"])
            cls_lo = {q: D.classify(t["on"][q], blo, cell["on_cap"]) for q in f}
            cls_hi = {q: D.classify(t["on"][q], bhi, cell["on_cap"]) for q in f}
            out.update(budget_floor=blo, budget_ceiling=bhi,
                       always_cached=sum(1 for q in f if cls_lo[q] == D.CACHED),
                       always_decode=sum(1 for q in f if cls_hi[q] != D.CACHED),
                       reanswer_any=sum(1 for q in f if cls_hi[q] == D.REANSWER),
                       undetermined=sum(1 for q in f if cls_lo[q] != D.CACHED and cls_hi[q] == D.CACHED))
            ids = sorted(t["A"])
            for lab, miss in (("acc_lb_any_calibration", "wrong"), ("acc_ub_any_calibration", "right")):
                r = {q: D.dart_res(t["A"][q], t["B"][q], t["on"].get(q), blo, cell["on_cap"], missing=miss,
                                   eq=eqs["value"]) for q in ids}
                out[lab] = D.summary(r, ids)["acc"]
    else:
        out["calibration"] = "none: no val split with two drafts + thinking-on, no calib_from"
    if cell["task"] != "gsm8k":
        out["grader_note"] = ("stored `correct` = the stage scorer; the MATH-500 headline grader / agreement rule are "
                              "sand_math500's smath_core (replay of these cells must adopt them: not done here)")
    return out


def step_feas(a):
    res = {}
    for name, cell in DC.CELLS.items():
        try:
            res[name] = feas_cell(name, cell)
        except SystemExit as e:
            res[name] = dict(cell=name, error=str(e))
        print(f"DART_FEAS {name} " + json.dumps({k: v for k, v in res[name].items()
                                                if isinstance(v, (int, float, str)) and k not in ("model",)}), flush=True)
    d = a.out + ("_smoke" if a.smoke else "")
    os.makedirs(d, exist_ok=True)
    write_json(os.path.join(d, f"feas_{TAG}.json"), dict(key=code_key(), cells=res))     # r9 (S4): never r6's
    cols = ("n_test", "fired_value", "fired_string", "fired_closed", "probe_n", "budget_floor", "budget_ceiling",
            "always_cached", "always_decode", "reanswer_any", "undetermined", "acc_lb_any_calibration", "acc_ub_any_calibration")
    L = ["# DART feasibility on the stored SAND rows", "",
         "Entropies are stored nowhere: every cell needs the GPU `entropy` step (teacher-forced scoring of drafts A, B; "
         "no decoding). Bounds below hold for ANY isotonic calibration on the val probe (budget >= floor(1.5 min y)).", "",
         "| cell | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for n, r in res.items():
        L.append(f"| {n} | " + " | ".join("-" if r.get(c) is None else (f"{r[c]:.3f}" if isinstance(r[c], float) else
                                                                        str(r[c])) for c in cols) + " |")
    open(os.path.join(d, f"feas_{TAG}.md"), "w").write("\n".join(L) + "\n")
    print(f"DART_FEAS_DONE {os.path.join(d, f'feas_{TAG}.md')}", flush=True)


# ------------------------------------------------------------------------------------------------ loopfix state (GPU)
def lf_mod():
    import loopfix as LF
    return LF


def lf_state(a, overlay=None):
    """loopfix_08b's state for the 0.8B cell (its prompts table, decoder profile, engine, pass plan)."""
    LF = lf_mod()
    argv = ["--step", "key", "--out-root", a.lf_out_root, "--decoder-profile", a.decoder_profile, "--engine", a.engine,
            "--f2", a.f2, "--pass-plan", a.pass_plan, "--chunk", str(a.chunk)]
    if a.allow_rekey:
        argv.append("--allow-rekey")
    la = LF.parser().parse_args(argv)
    S = LF.make_state(la, overlay=overlay)
    S.cpu_only = False
    return S, la


def need_gpu_cell(a) -> dict:
    cell = cell_of(a)
    if cell.get("gpu") != "loopfix_08b":
        fail(f"cell {a.cell}: GPU steps are built for the loopfix_08b cell only (feasibility of the others: feas.md)")
    return cell


def guard_store(S, path: str, split: str, overlay_sha: Optional[str]) -> None:
    """A stored pass must have been decoded from the prompts and weights this state scores / continues."""
    h = DC.header(path)
    if h.get("prompts") != S.prompt_sha(split):
        fail(f"{os.path.basename(path)}: prompts {h.get('prompts')} != the state's {S.prompt_sha(split)}")
    mk = dict(S.model_key())
    if h.get("model") != json.loads(json.dumps(mk)):
        fail(f"{os.path.basename(path)}: stored model key differs from the state's (overlay {overlay_sha or 'none'})")


# ------------------------------------------------------------------------------------------------ entropy store
class EntStore:
    """Append-only JSONL, one line per scored draft, keyed by CONTENT: sha1(model key, prompt ids, draft ids). A torn
    last line is ignored on load (and rewritten away); a header mismatch refuses to resume."""

    def __init__(self, path: str, head: dict):
        self.path, self.head, self.rec = path, head, {}
        if os.path.exists(path):
            lines = open(path).read().split("\n")
            good = []
            for i, l in enumerate(lines):
                if not l.strip():
                    continue
                try:
                    o = json.loads(l)
                except json.JSONDecodeError:
                    if i >= len(lines) - 2:
                        break
                    raise
                good.append(l)
                if "header" in o:
                    if o["header"] != json.loads(json.dumps(head)):
                        fail(f"{path}: header differs (stage version / cell / model key changed): move it aside")
                else:
                    self.rec[o["key"]] = o
            with open(path, "w") as f:
                f.write("\n".join(good) + "\n")
        else:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(json.dumps(dict(header=head)) + "\n")

    def add(self, o: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(o) + "\n")
        self.rec[o["key"]] = o


def ent_key(model_key: dict, prompt, gen, stop: bool) -> str:
    h = hashlib.sha1(json.dumps(dict(model_key=model_key, stop=bool(stop)), sort_keys=True).encode())
    h.update(np.asarray(prompt, np.int64).tobytes())
    h.update(b"|")
    h.update(np.asarray(gen, np.int64).tobytes())
    return h.hexdigest()


def gen_sha(gen) -> str:
    return hashlib.sha1(np.asarray(list(gen), np.int64).tobytes()).hexdigest()


def ent_head(cell_name: str, cell: dict) -> dict:
    return dict(stage=STAGE, version=VERSION, cell=cell_name, model=cell["model"], what="teacher-forced next-token "
                "entropies of stored thinking-off drafts (sums over generated positions)", readings=list(READINGS), head=HEAD)


def score_jobs(a, cell) -> List[tuple]:
    """(split, qid, draft, store path) for the val probe questions and the test fired questions: drafts A and B of
    every question whose drafts disagree under EITHER rule (the string-fired set contains the value-fired one)."""
    jobs = []
    for split in ("val", "test"):
        rows = DC.load_split(cell, split)
        ids = fired_ids(rows, D.agree)
        if a.smoke:
            ids = ids[:SMOKE["n_val" if split == "val" else "n_test"]]
        for q in ids:
            for k in ("A", "B"):
                jobs.append((split, q, k))
    return jobs


def maybe_yield(where: str) -> None:
    lf_mod().maybe_yield(where)


def d1024_path(a, name: Optional[str] = None) -> str:
    return os.path.join(odir(a, name), f"d1024_{TAG}.json")


def step_d1024prep(a):
    """CPU (tokenizer only): every stored thinking-off draft A / B (val + test) cut to its first 1,024 generated
    tokens; a draft that already ended within 1,024 keeps its stored pred / correctness (unchanged); a longer one is
    detokenized at 1,024 and re-scored by the stage scorer (its prediction re-extracted). -> <cell>/d1024_r9.json"""
    import think_core as C
    import tasks as T
    cell = need_gpu_cell(a)
    S, _ = lf_state(a, overlay=None)
    style = C.ThinkStyle("think_tag", int(S.m["ids"]["<think>"]), int(S.m["ids"]["</think>"]), True)
    dec = None
    out, cnt = {}, dict(cut=0, kept=0)
    for sp in ("val", "test"):
        for k in ("A", "B"):
            pat, key = cell[sp][k]
            rows = DC.read_rows(DC.path_of(cell, pat), key, keep_tokens=True, max_tok=DRAFT_CAP)
            ids = sorted(rows)                                  # all drafts, smoke too (CPU, seconds)
            for q in ids:
                r = rows[q]
                n = int(r["n_gen"])
                stop = r.get("finish_reason") == "stop"
                if n <= DRAFT_CAP:                                       # unchanged draft
                    e = dict(pred=r.get("pred"), correct=bool(r["correct"]), n_gen=n, stop=stop, cut=False)
                    cnt["kept"] += 1
                else:
                    if dec is None:
                        dec = decoder(S)
                    gen = list(r["token_ids"][:DRAFT_CAP])
                    sp_ = C.split_generated(gen, style, False)
                    text = dec(sp_["answer_ids"]) if sp_["answer_ids"] is not None else None
                    sc = T.score(cell["task"], text.strip() if text is not None else None, S.items[q]["gold"])
                    e = dict(pred=sc["pred"], correct=bool(sc["correct"]), n_gen=DRAFT_CAP, stop=False, cut=True)
                    cnt["cut"] += 1
                e["gen_sha"] = gen_sha(r["token_ids"][:DRAFT_CAP])
                out.setdefault(sp, {}).setdefault(k, {})[q] = e
    write_json(d1024_path(a), dict(key=code_key(), cap=DRAFT_CAP, counts=cnt, rows=out))
    print(f"DART_D1024PREP {a.cell} {json.dumps(cnt)}", flush=True)


def load_d1024(a, name: Optional[str] = None) -> dict:
    p = d1024_path(a, name)
    if not os.path.exists(p):
        fail(f"{p} missing (run --step d1024prep)")
    d = json.load(open(p))
    if not code_ok(d["key"]["code"]) or int(d.get("cap", -1)) != DRAFT_CAP:
        fail(f"{p} was written by other code / cap: re-run --step d1024prep")
    return d


def d1024_rows(d: dict, split: str, on: Dict[str, dict]) -> Dict[str, Dict[str, dict]]:
    """The split's rows with the drafts replaced by their 1,024-token versions (pred, correct, n_gen = min(n, 1024))."""
    r = d["rows"][split]
    return {"A": {q: dict(e, id=q) for q, e in r["A"].items()}, "B": {q: dict(e, id=q) for q, e in r["B"].items()},
            "on": on}


def read_keys(path: str) -> set:
    """Content keys of an entropy store, READ-ONLY (EntStore() would rewrite the file)."""
    out = set()
    if os.path.exists(path):
        with open(path) as f:
            f.readline()
            for l in f:
                try:
                    out.add(json.loads(l)["key"])
                except (json.JSONDecodeError, KeyError):
                    continue
    return out


def step_entropy(a):
    cell = need_gpu_cell(a)
    import db_mlx as DM
    S, _ = lf_state(a, overlay=None)
    jobs = score_jobs(a, cell)
    paths = {(sp, k): DC.path_of(cell, cell[sp][k][0]) for sp in ("val", "test") for k in ("A", "B")}
    for (sp, k), p in paths.items():
        guard_store(S, p, sp, None)
    mk = S.model_key()
    head = dict(ent_head(a.cell, cell), model_key=mk)
    p6 = os.path.join(odir(a), "entropy.jsonl")
    p8 = os.path.join(odir(a), f"entropy_{D1024}_{TAG}.jsonl")
    have6, have8 = read_keys(p6), read_keys(p8)
    temp = float(DC.header(paths[("test", "A")])["sampling"]["off"]["temperature"])   # the drafts' own temperature
    # r8 addendum: questions whose 1,024-token drafts disagree (string rule: the superset) and have no full-draft row
    d = load_d1024(a)
    full = {(sp, q) for sp, q, _ in jobs}
    jobs8 = []
    for sp in ("val", "test"):
        r = d["rows"][sp]
        fired8 = [q for q in sorted(r["A"]) if q in r["B"] and not D.agree(r["A"][q], r["B"][q])]
        if a.smoke:                                     # = calib's smoke d1024 subset (its first n fired questions)
            fired8 = fired8[:SMOKE["n_val" if sp == "val" else "n_test"]]
        ids8 = [q for q in fired8 if (sp, q) not in full]
        jobs8 += [(sp, q, k) for q in ids8 for k in ("A", "B")]
    toks = {}
    for (sp, k), p in paths.items():
        need = {q for s_, q, k_ in jobs + jobs8 if s_ == sp and k_ == k}
        toks[(sp, k)] = DC.read_rows(p, cell[sp][k][1], keep_tokens=True, ids=need)
    todo = []
    for sp, q, k in jobs:
        gen = toks[(sp, k)][q]["token_ids"]
        pr = S.prompt(q, False)
        key = ent_key(mk, pr, gen, toks[(sp, k)][q].get("finish_reason") == "stop")
        if key not in have6:
            todo.append((sp, q, k, key, False))
    for sp, q, k in jobs8:                                  # the draft's first 1,024 tokens (stop only if it ended)
        r = toks[(sp, k)][q]
        gen = list(r["token_ids"][:DRAFT_CAP])
        stop = r.get("finish_reason") == "stop" and int(r["n_gen"]) <= DRAFT_CAP
        key = ent_key(mk, S.prompt(q, False), gen, stop)
        if key not in have8:
            todo.append((sp, q, k, key, True))
    ntodo = sum(min(len(toks[(s_, k_)][q_]["token_ids"]), DRAFT_CAP) if t8 else len(toks[(s_, k_)][q_]["token_ids"])
                for s_, q_, k_, _, t8 in todo)
    print(f"DART_ENTROPY jobs {len(jobs)} + d1024 {len(jobs8)} todo {len(todo)} tokens {ntodo}", flush=True)
    if not todo:
        print("DART_ENTROPY_DONE (all stored)", flush=True)
        return
    stores = {}

    def store_for(t8):
        if t8 not in stores:                                 # opened lazily: an untouched store is never rewritten
            stores[t8] = EntStore(p8 if t8 else p6, head)
        return stores[t8]
    S.load()
    S.set_overlay(None)
    t0 = time.time()
    ntok = 0
    for i, (sp, q, k, key, t8) in enumerate(todo):
        if i % max(1, a.yield_every) == 0:
            maybe_yield(f"entropy {i}/{len(todo)}")
        rr = toks[(sp, k)][q]
        gen = list(rr["token_ids"][:DRAFT_CAP]) if t8 else rr["token_ids"]
        stop = (rr.get("finish_reason") == "stop") and (not t8 or int(rr["n_gen"]) <= DRAFT_CAP)
        r = DM.entropies(S.b, S.prompt(q, False), gen, stop=stop, chunk=a.score_chunk, temp=temp, head=HEAD)
        store_for(t8).add(dict(key=key, split=sp, id=q, draft=k, n=r["n"], n_gen=r["n_gen"], stop=r["stop"],
                               raw=r["raw"], temp=r["temp"], top20=r["top20"], T=r["T"], head=r["head"],
                               n_head=r["n_head"], raw_head=r["raw_head"], temp_head=r["temp_head"],
                               top20_head=r["top20_head"], gen_sha=gen_sha(gen), trunc=DRAFT_CAP if t8 else None))
        ntok += r["n"]
        if (i + 1) % 16 == 0 or i + 1 == len(todo):
            print(f"DART_ENTROPY {i + 1}/{len(todo)} {ntok} tok {time.time() - t0:.0f}s "
                  f"({ntok / max(time.time() - t0, 1e-9):.0f} tok/s) mlx_active_gib {DM.mem_gib(S.b.mx)}", flush=True)
    print("DART_ENTROPY_DONE", flush=True)


def load_entropy(a, cell_name: str, cell: dict, check: bool = True) -> Dict[tuple, dict]:
    """{(split, id, draft): row}. r1 (audit S5): the header must be this stage version's, for this cell, with the
    model key the stored drafts were decoded under (their store header's `model`); verify_entropy then checks each
    used row's content (gen_sha, stop) against the current draft rows."""
    out = {}
    for p in (os.path.join(odir(a, cell_name), "entropy.jsonl"),
              os.path.join(odir(a, cell_name), f"entropy_{D1024}_{TAG}.jsonl")):
        if os.path.exists(p):
            _load_ent(p, cell_name, cell, check, out)
    return out


def _load_ent(p: str, cell_name: str, cell: dict, check: bool, out: Dict[tuple, dict]) -> None:
    with open(p) as f:
        head = json.loads(f.readline()).get("header", {})
        if check:
            want = DC.header(DC.path_of(cell, cell["val" if cell.get("val") else "test"]["A"][0])).get("model")
            bad = [k for k, v in (("stage", STAGE), ("version", VERSION), ("cell", cell_name), ("head", HEAD))
                   if head.get(k) != v]
            if head.get("model_key") != want:
                bad.append("model_key")
            if bad:
                fail(f"{p}: header {bad} differ from this code / cell / the drafts' model key: re-run the entropy step")
        for l in f:
            try:
                o = json.loads(l)
            except json.JSONDecodeError:
                continue
            kk = (o["split"], o["id"], o["draft"])
            if kk in out and bool(out[kk].get("trunc")) == bool(o.get("trunc")):
                pass
            elif kk in out and o.get("trunc"):
                continue                                     # a full-draft row wins (its raw_head is the 1,024 head)
            out[kk] = o


def h_of(E: Dict[tuple, dict], split: str, q: str, reading: str) -> Optional[float]:
    ra, rb = E.get((split, q, "A")), E.get((split, q, "B"))
    if ra is None or rb is None:
        return None
    fs, fn = READ_FIELDS[reading]
    return D.draft_entropy([(ra[fs], ra[fn]), (rb[fs], rb[fn])])


def verify_entropy(E: Dict[tuple, dict], cell: dict, split: str, ids) -> None:
    """r1 (audit S5): every entropy row used for `ids` must describe the CURRENT stored draft (token sha + stop)."""
    for k in ("A", "B"):
        pat, key = cell[split][k]
        rows = DC.read_rows(DC.path_of(cell, pat), key, keep_tokens=True, ids=set(ids))
        for q in ids:
            e = E.get((split, q, k))
            if e is None:
                continue
            r = rows[q]
            if e.get("trunc"):                               # r8: a 1,024-token draft row
                want = (gen_sha(r["token_ids"][:int(e["trunc"])]),
                        r.get("finish_reason") == "stop" and int(r["n_gen"]) <= int(e["trunc"]))
            else:
                want = (gen_sha(r["token_ids"]), r.get("finish_reason") == "stop")
            if e.get("gen_sha") != want[0] or bool(e.get("stop")) != bool(want[1]):
                fail(f"entropy row {split}/{q}/{k} does not match the stored draft (stale entropy store)")


# ------------------------------------------------------------------------------------------------ step: calib
def calibrate(cell: dict, E: Dict[tuple, dict], val_rows, test_rows, eq, reading: str, cap: Optional[int] = None) -> dict:
    """App. F on OUR val: the probe = val questions Stage 1 routes to Think (drafts disagree under eq), x = H(q),
    y = thinking tokens the stored thinking-on row emitted (its fallback model, uncapped up to the cell's on cap).
    r2 (V1): cap = CAP16 refits with every probe y capped at 16,384 (what DART's 16k thinking maximum would have let
    the probe emit) and clamps the budgets at 16,384."""
    cap = int(cap or cell["on_cap"])
    probe = [q for q in fired_ids(val_rows, eq) if q in val_rows["on"]]
    probe_missing_on = len(fired_ids(val_rows, eq)) - len(probe)     # r8: fired on cut drafts, no stored on row
    xs, ys, miss = [], [], []
    for q in probe:
        h = h_of(E, "val", q, reading)
        if h is None:
            miss.append(q)
            continue
        xs.append(h)
        ys.append(min(D.think_content(val_rows["on"][q]), cap))
    if miss:
        return dict(ok=False, missing_val=len(miss))
    f = D.Iso(xs, ys)
    tf = fired_ids(test_rows, eq)
    bud, cls, Hs, tmiss = {}, {}, {}, []
    for q in tf:
        h = h_of(E, "test", q, reading)
        if h is None:
            tmiss.append(q)
            continue
        Hs[q] = h
        bud[q] = D.clamp(D.budget(h, f), cap)
        cls[q] = D.classify(test_rows["on"][q], bud[q], cap)
    if tmiss:
        return dict(ok=False, missing_test=len(tmiss))
    dec = sorted(q for q in tf if cls[q] != D.CACHED)
    k = {q: D.prefix_len(test_rows["on"][q], bud[q], cap) for q in dec}
    return dict(ok=True, reading=reading, cap=cap, probe_n=len(xs), probe_missing_on=probe_missing_on, iso=f.as_dict(), H_test=Hs, budget=bud, cls=cls,
                decode=dec, k=k, counts={c: sum(1 for q in tf if cls[q] == c) for c in (D.CACHED, D.FORCED, D.REANSWER)})


def nobudget(cell: dict, test_rows, cap: Optional[int] = None) -> dict:
    """r1 (audit S3): "two-phase, no entropy budget" = Stage 1 (DART's eq) + the Think row with the budget at our on
    cap: only the two-phase rescues (closed rows whose answer the cap cut -> reanswer; unclosed cap hits -> forced at
    the cap). These rows need a decode under ANY budget; they isolate what two-phase alone changes vs SAND."""
    eq = value_eq(cell)
    cap = int(cap or cell["on_cap"])
    tf = fired_ids(test_rows, eq)
    dec = sorted(q for q in tf if D.classify(test_rows["on"][q], cap, cap) != D.CACHED)
    return dict(cap=cap, budget={q: cap for q in tf}, decode=dec,
                k={q: D.prefix_len(test_rows["on"][q], cap, cap) for q in dec},
                cls={q: D.classify(test_rows["on"][q], cap, cap) for q in dec})


def step_calib(a):
    cell = cell_of(a)
    vcell = cell if cell.get("val") else DC.CELLS.get(cell.get("calib_from") or "", None)
    if vcell is None:
        fail(f"cell {a.cell} has no calibration source")
    E = load_entropy(a, a.cell, cell)
    if vcell is not cell:
        E.update({k: v for k, v in load_entropy(a, cell["calib_from"], vcell).items() if k[0] == "val"})
    vrows = DC.load_split(vcell, "val")
    trows = DC.load_split(cell, "test")
    if a.smoke:
        keep_v = set(fired_ids(vrows, D.agree)[:SMOKE["n_val"]])
        keep_t = set(fired_ids(trows, D.agree)[:SMOKE["n_test"]])
        vrows = {k: {q: r for q, r in v.items() if q in keep_v} for k, v in vrows.items()}
        trows = {k: {q: r for q, r in v.items() if q in keep_t} for k, v in trows.items()}
    verify_entropy(E, vcell, "val", fired_ids(vrows, D.agree))          # r1 (audit S5): content keys
    verify_entropy(E, cell, "test", fired_ids(trows, D.agree))
    out = dict(key=code_key(), cell=a.cell, on_cap=cell["on_cap"], calib_from=(cell.get("calib_from") or a.cell),
               primary=dict(reading=PRIMARY, eq="value"))
    for eqn, eq in (("value", value_eq(cell)), ("string", D.agree)):
        for rd in READINGS:
            out[f"{eqn}|{rd}"] = calibrate(cell, E, vrows, trows, eq, rd)
    prim = out[f"value|{PRIMARY}"]
    if not prim["ok"]:
        fail(f"calibration incomplete (entropy step not done?): {prim}")
    out["nobudget"] = nobudget(cell, trows)
    # r2 (V1): the 16k-clamp sensitivity rows (headline stays at the cell's cap): budgeted (refit, y capped) + no budget
    out[f"value|{PRIMARY}-c16"] = calibrate(cell, E, vrows, trows, value_eq(cell), PRIMARY, cap=cap16(cell))
    out["nobudget_c16"] = nobudget(cell, trows, cap=cap16(cell))
    out["calib_sha"] = sha(dict(iso=prim["iso"], budget=prim["budget"], nb=out["nobudget"]["k"],
                                c16=out[f"value|{PRIMARY}-c16"].get("k"), nb16=out["nobudget_c16"]["k"]))
    r6p = os.path.join(odir(a), "calib.json")                # r8: the r6 decodes stay valid only if r6's calibration
    if os.path.exists(r6p) and json.load(open(r6p)).get("calib_sha") != out["calib_sha"]:      # is reproduced exactly
        fail(f"{r6p}: r8 does not reproduce r6's calibration (calib_sha differs): its decodes would not apply")
    # r8 addendum: the HEADLINE family on 1,024-token drafts: agreement on the cut drafts, entropy over their first
    # 1,024 tokens (raw@1024), isotonic refit on val, budgets / routing recomputed; 16k + no-budget on the same drafts
    d = load_d1024(a)
    vd = d1024_rows(d, "val", DC.load_split(vcell, "val")["on"])
    td = d1024_rows(d, "test", DC.load_split(cell, "test")["on"])
    if a.smoke:
        kv = set(fired_ids(vd, D.agree)[:SMOKE["n_val"]])
        kt = set(fired_ids(td, D.agree)[:SMOKE["n_test"]])
        vd = {k: {q: r for q, r in v.items() if q in kv} for k, v in vd.items()}
        td = {k: {q: r for q, r in v.items() if q in kt} for k, v in td.items()}
    verify_entropy(E, vcell, "val", fired_ids(vd, D.agree))
    verify_entropy(E, cell, "test", fired_ids(td, D.agree))
    veq = value_eq(cell)
    out[f"{D1024}|{PRIMARY}"] = calibrate(cell, E, vd, td, veq, HEAD_READING)
    if not out[f"{D1024}|{PRIMARY}"]["ok"]:
        fail(f"d1024 calibration incomplete (entropy step not run for the 1,024-token drafts?): "
             f"{ {k: v for k, v in out[f'{D1024}|{PRIMARY}'].items() if k != 'ok'} }")
    out[f"{D1024}|{PRIMARY}-c16"] = calibrate(cell, E, vd, td, veq, HEAD_READING, cap=cap16(cell))
    out[f"{D1024}|two-phase-no-budget"] = dict(nobudget(cell, td), ok=True)
    out[f"{D1024}|c16-no-budget"] = dict(nobudget(cell, td, cap=cap16(cell)), ok=True)
    out["headline"] = f"{D1024}|{PRIMARY}"
    out["d1024_sha"] = sha(d["rows"])                    # r9 (audit S5): the cut drafts this calibration used
    out["calib_sha_d1024"] = sha({v: out[v].get("k") for v in D1024_VARS} |
                                 {"budget": out[f"{D1024}|{PRIMARY}"]["budget"], "d1024": out["d1024_sha"]})
    write_json(calib_path(a), out)
    print(f"DART_CALIB probe {prim['probe_n']} knots {len(prim['iso']['x'])} counts {prim['counts']} decode "
          f"{len(prim['decode'])} prefix_tokens {sum(prim['k'][q] + 1 for q in prim['decode'])} "
          f"calib_sha {out['calib_sha']}", flush=True)


def calib_path(a, name: Optional[str] = None) -> str:
    return os.path.join(odir(a, name), f"calib_{TAG}.json")      # r8: never overwrite r6's calib.json


def load_calib(a) -> dict:
    p = calib_path(a)
    if not os.path.exists(p):
        fail(f"{p} missing (run --step calib)")
    return json.load(open(p))


# ------------------------------------------------------------------------------------------------ step: forced (GPU)
FORCED_NAME = "dart_forced"


PASS_NAMES = {"forced": ("forced", "r1024forced"), "nbforced": ("nbforced",), "c16forced": ("c16forced", "c16nbforced"),
              "d1024forced": ("d9forced", "d9nbforced", "d9c16forced", "d9c16nbforced")}   # r9: cap-8192 names


def forced_name(a, sub: str = "forced") -> str:
    """Loopfix pass name of a decode (sub-)pass. smoke rows get their own names, NOT prefix extensions: loopfix's
    rekey / engine guards glob `<split>_<name>_*.jsonl`. No name is a `<name>_` prefix of another (tested). r8: its
    own smoke prefix (r4-r6 smoke stores hold other keys); r9: dartsmoke9_."""
    return ("dartsmoke9_" if a.smoke else "dart_") + sub


def pass_pairs(cal: dict, smoke: bool = False) -> Dict[str, Dict[str, Dict[str, int]]]:
    """step -> sub-pass -> {qid: k}; every (q, k) pair is decoded ONCE, in the first pass (queue order) that needs it
    (a loopfix store holds one row per question, so pairs of one step that share a question go to separate sub-passes):
      forced      the primary reading's decodes (budget = min(B, on cap)) and, r6 (audit M1), the raw@1024 reading's
                  pairs no earlier sub-pass holds (sub-pass r1024forced)
      nbforced    r1 "two-phase, no budget" (k at the on cap)
      c16forced   r2 (V1): the 16k-clamp budgeted decodes (c16forced) and the 16k no-budget ones (c16nbforced)."""
    prim = cal[f"value|{PRIMARY}"]
    srcs = {"forced": [("forced", prim), ("r1024forced", cal.get(f"value|{HEAD_READING}") or dict(decode=[], k={}))],
            "nbforced": [("nbforced", cal["nobudget"])],
            "c16forced": [("c16forced", cal.get(f"value|{PRIMARY}-c16") or dict(decode=[], k={})),
                          ("c16nbforced", cal.get("nobudget_c16") or dict(decode=[], k={}))],
            # r8 addendum: the 1,024-token-draft variants; pairs an earlier pass holds (same qid, same prefix) are reused
            "d1024forced": [("d9forced", cal.get(f"{D1024}|{PRIMARY}") or dict(decode=[], k={})),
                            ("d9nbforced", cal.get(f"{D1024}|two-phase-no-budget") or dict(decode=[], k={})),
                            ("d9c16forced", cal.get(f"{D1024}|{PRIMARY}-c16") or dict(decode=[], k={})),
                            ("d9c16nbforced", cal.get(f"{D1024}|c16-no-budget") or dict(decode=[], k={}))]}
    seen, out = set(), {}
    for step in PASSES:
        out[step] = {}
        for sub, c in srcs[step]:
            ids = [q for q in c.get("decode", []) if (q, int(c["k"][q])) not in seen]   # r5: unseen pairs FIRST
            if smoke:                       # G3: the 2 longest prefixes of the primary pass, 1 row of every other
                ids = sorted(ids, key=lambda q: -int(c["k"][q]))[:2 if sub == "forced" else 1]
            got = {q: int(c["k"][q]) for q in ids}
            seen |= {(q, k) for q, k in got.items()}
            out[step][sub] = got
    return out


def manifest_path(a, step: str, name: Optional[str] = None) -> str:
    base = "forced.json" if step == "forced" else f"forced_{step}.json"
    if step == "d1024forced":
        base = f"forced_{step}_{TAG}.json"               # r9: never the r8 (cap 32) manifest name
    return os.path.join(odir(a, name), base)


def forced_rows(S, q: str, prefix: List[int], cap: int):
    """One decode row: the cell's thinking-on prompt + the stored trace's first k tokens + `</think>`
    (forced: tokens past n_prompt are never sampled), then at most ANSWER_CAP answer tokens; the edited model's
    thinking-on sampling (S.row, stream 'dart')."""
    r = S.row(q, "test", "dart", thinking=True, stream="dart")
    return dataclasses.replace(r, tokens=list(r.tokens) + list(prefix), cap=int(cap))


def think_end_id(S) -> int:
    """r4 fix: the thinking-end id WITHOUT a model load. sand_models St.load (sand_models.py:264-268) sets S.style from
    the rendered template and fails unless style.end_id == S.m["ids"]["</think>"] (the registry id, set in
    St.__init__); make_rec scores rows with that style (sand_models.py:325 -> think_core.split_generated). The forced
    step builds prefixes BEFORE run_pass loads the model, so S.style does not exist yet there (the r3 smoke crash):
    read the registry id, and cross-check it against S.style whenever a load has set it (G2's path)."""
    eid = int(S.m["ids"]["</think>"])
    st = getattr(S, "style", None)
    if st is not None and int(st.end_id) != eid:
        fail(f"style.end_id {st.end_id} != registry </think> id {eid}")
    return eid


def prefix_of(S, on_tokens: List[int], k: int) -> List[int]:
    """trace[:k] + `</think>`: forced rows inject it at the budget; reanswer rows (k = L) end with the trace's own
    closing token, which sits at index k."""
    end = think_end_id(S)
    pre = list(on_tokens[:int(k)])
    if len(pre) != int(k):
        fail("stored trace shorter than its prefix (classify would not have asked for a decode)")
    if end in pre:
        fail("the trace closed `</think>` inside the prefix (classify would not have asked for a decode)")
    if len(on_tokens) > k and int(on_tokens[k]) == end:
        pass                                            # reanswer: the model's own `</think>` == the injected one
    return pre + [end]


def fkey(q: str, k: int) -> str:
    return f"{q}|{int(k)}"


def plan_check(a, cell: dict, cal: dict) -> None:
    """r5 preflight (CPU, before decoding): the pairs the three decode passes will hold (pass_pairs) must be exactly
    the pairs replay's CI variants need (main), or a subset of them (smoke); names any (cell, variant, pair) gap."""
    on = DC.load_split(cell, "test")["on"]
    cap = int(cell["on_cap"])
    planned = {fkey(q, k) for st in PASSES for kk in pass_pairs(cal, a.smoke)[st].values() for q, k in kk.items()}
    need = {var: set(needed_keys(c, on, cap).values()) for var, c in variant_specs(cal) if var in REQUIRED}
    allneed = set().union(*need.values()) if need else set()
    extra = sorted(planned - allneed)
    if extra:
        fail(f"DART_PREFLIGHT {a.cell}: planned decode pairs no CI variant needs: {extra[:8]}")
    if not a.smoke:
        gap = {var: sorted(n - planned) for var, n in need.items() if n - planned}
        if gap:
            fail(f"DART_PREFLIGHT {a.cell}: CI variants need pairs no pass plans: " +
                 "; ".join(f"{v}: {g[:5]} ({len(g)})" for v, g in gap.items()))
    print(f"DART_PREFLIGHT {a.cell} ok: planned {len(planned)} of {len(allneed)} needed pairs"
          f"{' (smoke subset)' if a.smoke else ''}", flush=True)


def stored_check(a, cell: dict, cal: dict, step: str) -> None:
    """r5: after a decode step, every pair it and the earlier passes planned must be in the manifests; after the
    LAST pass (main) every CI variant's pair must be (names cell, variant, pair)."""
    frows = load_manifests(a, a.cell, cal)
    PP = pass_pairs(cal, a.smoke)
    upto = PASSES[:PASSES.index(step) + 1]
    want = {fkey(q, k) for st in upto for kk in PP[st].values() for q, k in kk.items()}
    lost = sorted(want - set(frows))
    if lost:
        fail(f"DART_STORED {a.cell} after {step}: planned pairs not in the manifests: {lost[:8]} ({len(lost)})")
    if step == PASSES[-1] and not a.smoke:
        on = DC.load_split(cell, "test")["on"]
        miss = {v: m for v, m in missing_pairs(cal, on, frows, int(cell["on_cap"])).items() if m}
        if miss:
            fail(f"DART_STORED {a.cell}: replay would lack " + "; ".join(f"{v}: {m[:5]} ({len(m)})" for v, m in miss.items()))
    print(f"DART_STORED {a.cell} after {step}: {len(want)} planned pairs stored", flush=True)


def step_forced(a):
    """Decode step `a.step` (forced | nbforced | c16forced): its sub-passes' (q, k) pairs from pass_pairs (pairs an
    earlier step holds are never decoded again). Manifest forced[_<step>].json, rows keyed `<qid>|<k>`."""
    cell = need_gpu_cell(a)
    if a.engine == "paged35":
        # r4 review: enter_engine sizes paged35's pool by lean's FRESH-prompt maximum (loopfix.py:960-989), not by
        # forced rows of up to n_prompt + 32,769 tokens, and a profile plan re-checks no sizing (lf_plan.py:548)
        fail("the decode steps run on the padded engine only (paged35 pool sizing does not cover forced prefixes)")
    LF = lf_mod()
    step = a.step
    cal = load_calib(a)
    if not code_ok(cal["key"]["code"]) and not a.allow_rekey:
        fail("calib.json was written by other code: re-run --step calib")
    plan_check(a, cell, cal)                           # r5: CPU preflight, before any GPU time
    subs = pass_pairs(cal, a.smoke)[step]
    man_p = manifest_path(a, step)
    if os.path.exists(man_p):                          # r8: a step whose planned pairs are all stored is not re-run
        try:
            # r9 review: only this pass and the earlier ones (a stale LATER manifest must not force a re-run)
            have = set(load_manifests(a, a.cell, cal, steps=PASSES[:PASSES.index(step) + 1]))
        except SystemExit as e:                        # r9 nit: say why, then decode (stored_check fails loudly later)
            print(f"DART_FORCED {step} skip check could not read the manifests: {e}", flush=True)
            have = set()
        want = {fkey(q, k) for kk in subs.values() for q, k in kk.items()}
        if want <= have:
            print(f"DART_FORCED {step} all {len(want)} planned pairs already stored (reused, no decode)", flush=True)
            stored_check(a, cell, cal, step)
            return
    if os.path.exists(man_p) and (json.load(open(man_p)).get("key") or {}).get("code") == R6_CODE:
        fail(f"DART_FORCED {step}: {os.path.basename(man_p)} is r6's (R6_CODE) and lacks planned pairs: r9 never rewrites "
             f"an r6 manifest (calib drift? check calib_r9 vs r6 calib.json)")
    allq = set().union(*[set(v) for v in subs.values()]) if subs else set()
    if not allq:
        write_json(man_p, dict(key=code_key(), calib_sha=cal["calib_sha"], calib_sha_d1024=cal.get("calib_sha_d1024"),
                               rows={}))
        print(f"DART_FORCED {step} none needed", flush=True)
        stored_check(a, cell, cal, step)
        return
    S, la = lf_state(a, overlay=None)
    S.set_overlay(LF.LX.load_pick())
    on_p = DC.path_of(cell, cell["test"]["on"][0])
    guard_store(S, on_p, "test", S.ov["sha"])
    on = DC.read_rows(on_p, cell["test"]["on"][1], keep_tokens=True, ids=allq)
    for sub, kk in subs.items():
        for q, k in kk.items():
            if not (0 <= k <= D.think_content(on[q])):
                fail(f"{q}: prefix {k} outside the stored trace")
    rows, stores = {}, {}
    with contextlib.ExitStack() as st:
        LF.DS["variant"] = LF.enter_engine(S, la, "lean", st)
        ds = LF.DS["variant"]
        for sub, kk in subs.items():
            ids = sorted(kk)
            if not ids:
                continue
            name = forced_name(a, sub)
            pre = {q: prefix_of(S, on[q]["token_ids"], kk[q]) for q in ids}
            spec = S.pass_spec(name, "test", cfg="dart",
                               lf=dict(stage=STAGE, overlay=LF.ovid(S), ans_cap=D.ANSWER_CAP, calib=cal["calib_sha"],
                                       src=os.path.basename(on_p), **({"ds": ds} if ds != "none" else {}),
                                       **({"calib_d1024": cal.get("calib_sha_d1024")} if step == "d1024forced" else {})))
            LF.rekey_guard(S, la, name, "test", spec, ids)
            LF.engine_guard(S, name, "test", ds)

            def groups(qids, pre=pre):
                return [[forced_rows(S, q, pre[q], len(pre[q]) + D.ANSWER_CAP)] for q in qids]
            out, _ = LF.chunked(S, la, name, "test", spec, groups, ids, True, "dart")
            stores[name] = os.path.basename(S.store(name, "test", spec)[1])
            for q in ids:
                r = out[q]
                rec = dict(id=q, k=kk[q], n_gen=int(r["n_gen"]), n_dec=int(r.get("n_dec", r["n_gen"])),
                           n_think=int(r["n_think"]), think_closed=r["think_closed"], correct=bool(r["correct"]),
                           cap_hit=bool(r["cap_hit"]), loop=bool(r.get("loop")), pass_name=name)
                D.check_forced(rec, kk[q])
                rows[fkey(q, kk[q])] = rec
    think_end_id(S)                                     # r4: after run_pass's load, S.style must agree with the registry id
    write_json(man_p, dict(key=code_key(), calib_sha=cal["calib_sha"], calib_sha_d1024=cal.get("calib_sha_d1024"),
                           engine=ds, stores=stores, rows=rows))
    stored_check(a, cell, cal, step)
    print(f"DART_FORCED {step} rows {len(rows)} ({ {k: len(v) for k, v in subs.items()} }) correct "
          f"{sum(r['correct'] for r in rows.values())} cap_hit {sum(r['cap_hit'] for r in rows.values())} decoded "
          f"{sum(r['n_dec'] for r in rows.values())} tok", flush=True)


# ------------------------------------------------------------------------------------------------ step: gpu_check
# r3: the raw@1024 head sum and the per-token sum are built from the SAME float64 copies of the same fp32 entropies
# (db_mlx.entropies), so they may differ only by float64 summation order: <= 1024 rows x 2.2e-16 x |sum| (<= ~1.3e4
# nats) ~ 3e-9. 1e-6 nats is 300x that and far below the bf16 logits' per-token entropy resolution (~1e-3 nats), so a
# one-row window shift (|H[1024] - H[0]|, a different token's entropy) fails it unless two rows' entropies coincide to
# 1e-6 -- recorded as `discriminating` (a warning, never a pass by itself).
HEAD_TOL = 1e-6


def head_check(raw_head: float, per_raw, head: int = 1024, tol: float = HEAD_TOL) -> dict:
    """raw@1024 bookkeeping: raw_head == sum(per_raw[:head]) within tol; the 1-row shifted windows must differ by more."""
    a = np.asarray(per_raw, np.float64)
    h = min(int(head), len(a))
    d = abs(float(raw_head) - float(a[:h].sum()))
    sh = [abs(float(raw_head) - float(a[1:h + 1].sum()))] if len(a) > h else []
    if h >= 1:
        sh.append(abs(float(raw_head) - float(a[:h - 1].sum())))
    return dict(ok=bool(d <= tol), diff=d, shift_diffs=sh, discriminating=bool(all(x > tol for x in sh)), tol=tol)


G1_MEAN_TOL, G1_TOK_TOL = 0.01, 0.5        # nats: chunked vs one-chunk scoring (bf16 prefill-shape noise)
G1B_IN_TOP, G1B_GAP = 0.90, 0.15           # aligned top-20 membership floor; its margin over the 1-shifted alignment
G1_PEAK_GIB = 7.6     # r1 (audit S2): MLX ACTIVE peak; loopfix's rule footprint ~ active + 1.3 GiB <= 8.9 (memguard 9.2)


def g3_redecode(a, S, la, cell, on_p) -> dict:
    LF = lf_mod()
    ref = os.path.join(a.ref_out, a.cell)
    man = os.path.join(ref, "forced.json")
    if not os.path.exists(man):
        return dict(ok=True, skipped=f"no r6 manifest at {man}")
    fm = json.load(open(man))
    stores = {nm: os.path.join(S.p("gens"), base) for nm, base in (fm.get("stores") or {}).items()}
    rows = sorted(fm.get("rows", {}).values(), key=lambda r: int(r.get("n_dec", r["n_gen"])))[:2]   # cheapest calls
    out = []
    with contextlib.ExitStack() as st:
        LF.DS["variant"] = LF.enter_engine(S, la, "lean", st)
        for r in rows:
            q, k = r["id"], int(r["k"])
            path = stores.get(r.get("pass_name"))
            if path is None or not os.path.exists(path):
                out.append(dict(id=q, k=k, skipped="store not found"))
                continue
            stored = None
            with open(path) as f:
                h = json.loads(f.readline()).get("header", {})
                for line in f:
                    o = json.loads(line)
                    if o.get("id") == q:
                        stored = (o.get("recs") or {}).get("dart")
            if stored is None or stored.get("token_ids") is None:
                out.append(dict(id=q, k=k, skipped="row / token_ids missing"))
                continue
            on = DC.read_rows(on_p, cell["test"]["on"][1], keep_tokens=True, ids={q}, max_tok=k + 1)[q]
            pre = prefix_of(S, on["token_ids"], k)
            spec = forced_rows(S, q, pre, len(pre) + D.ANSWER_CAP)
            got = {}
            eng = S.engine(max_rows=1, admit_rows=1)
            eng.run([[spec]], on_group_done=lambda gid, recs, ev: got.update({gid: recs[0]}))
            rec = got[q]
            a1, a2 = list(rec["token_ids"][k + 1:]), list(stored["token_ids"][k + 1:])
            same = 0
            while same < min(len(a1), len(a2)) and a1[same] == a2[same]:
                same += 1
            hl = h.get("lf") or {}
            out.append(dict(id=q, k=k, overlay_match=(LF.ovid(S) == hl.get("overlay")),       # r9 review: same model
                            ds_match=(LF.DS["variant"] == (hl.get("ds") or "none")),
                            structure_ok=bool(rec["think_closed"] is True and int(rec["n_think"]) == k + 1),
                            answer_len=(len(a1), len(a2)), common_prefix=same, identical=(a1 == a2),
                            correct=(bool(rec["correct"]), bool(stored["correct"]))))
    done = [x for x in out if "structure_ok" in x]
    return dict(ok=bool(done) and all(x["structure_ok"] and x["overlay_match"] for x in done), rows=out,
                note="token identity up to bf16 batch-shape noise is expected, not gated")


def step_gpu_check(a):
    cell = need_gpu_cell(a)
    import db_mlx as DM
    LF = lf_mod()
    S, la = lf_state(a, overlay=None)
    checks = {}
    # G1: entropy, chunked cache vs one chunk, on the 2 shortest val probe drafts (+ G1b: alignment, the realised
    # token in the row's top-20 far more often than the next token); memory / rate at the longest test draft
    v_ab = DC.load_split(cell, "val")
    vf = fired_ids(v_ab, D.agree)
    short = sorted(vf, key=lambda q: int(v_ab["A"][q]["n_gen"]))[:2]
    vA = DC.read_rows(DC.path_of(cell, cell["val"]["A"][0]), cell["val"]["A"][1], keep_tokens=True, ids=set(short))
    S.load()
    S.set_overlay(None)
    dev, align, heads = [], [], []
    for q in short:
        pr, gen, stop = S.prompt(q, False), vA[q]["token_ids"], vA[q].get("finish_reason") == "stop"
        r1 = DM.entropies(S.b, pr, gen, stop=stop, chunk=32, per_token=True)
        r2 = DM.entropies(S.b, pr, gen, stop=stop, chunk=1 << 20, per_token=True)
        heads.append(dict(head_check(r2["raw_head"], r2["per_token"]["raw"], HEAD), id=q, n=int(r2["n"])))
        for rd in TOKEN_READINGS:
            d = np.abs(r1["per_token"][rd] - r2["per_token"][rd])
            dev.append(dict(id=q, reading=rd, n=int(r1["n"]), mean_abs_diff_of_means=abs(r1[rd] - r2[rd]) / r1["n"],
                            max_abs=float(d.max())))
        it, sh = r2["per_token"]["in_top"], r2["per_token"]["in_top_shift"]
        align.append(dict(id=q, in_top=float(np.nanmean(it)), in_top_shift=float(np.nanmean(sh))))
    # r2 (N1): the raw@1024 head sum on a draft LONGER than 1,024 tokens, scored in --score-chunk pieces (so the head
    # boundary falls inside a chunk): must equal the per-token sum over its first 1,024 rows
    qh = min((q for q in vf if int(v_ab["A"][q]["n_gen"]) > HEAD), key=lambda q: int(v_ab["A"][q]["n_gen"]), default=None)
    if qh is None:
        fail("no val probe draft longer than 1,024 tokens for the raw@1024 check")
    rh = DC.read_rows(DC.path_of(cell, cell["val"]["A"][0]), cell["val"]["A"][1], keep_tokens=True, ids={qh})[qh]
    r3 = DM.entropies(S.b, S.prompt(qh, False), rh["token_ids"], stop=rh.get("finish_reason") == "stop",
                      chunk=a.score_chunk, per_token=True, head=HEAD)
    heads.append(dict(head_check(r3["raw_head"], r3["per_token"]["raw"], HEAD), id=qh, n=int(r3["n"]),
                      n_head=int(r3["n_head"]), long=True))
    # r8 addendum (G1c): a draft CUT at 1,024 tokens (the d1024 entropy jobs) scores what the full draft's raw@1024
    # head sum holds (same rows; only the last chunk's shape differs: bf16 tolerance G1_MEAN_TOL per row)
    r4 = DM.entropies(S.b, S.prompt(qh, False), list(rh["token_ids"][:DRAFT_CAP]), stop=False, chunk=a.score_chunk,
                      head=HEAD)
    dev.append(dict(id=qh, reading="d1024 cut draft == raw@1024 head", n=int(r4["n"]),
                    mean_abs_diff_of_means=abs(r4["raw"] - r3["raw_head"]) / max(1, int(r4["n"])),
                    max_abs=None))                      # not measured (sums only): gated on the mean
    if int(r4["n"]) != DRAFT_CAP:
        fail(f"G1c: the cut draft scored {r4['n']} rows, not {DRAFT_CAP}")
    if int(r3["n_head"]) != HEAD or int(r3["n"]) <= HEAD:
        fail(f"raw@1024 check: n_head {r3['n_head']} / n {r3['n']} on a draft longer than {HEAD}")
    g1 = all(x["mean_abs_diff_of_means"] <= G1_MEAN_TOL and (x["max_abs"] is None or x["max_abs"] <= G1_TOK_TOL)
             for x in dev)
    g1b = all(x["in_top"] >= G1B_IN_TOP and x["in_top"] - x["in_top_shift"] >= G1B_GAP for x in align)
    g1h = all(x["ok"] for x in heads)                    # r3: HEAD_TOL (1e-6 nats), fails a one-row window shift
    t_ab = DC.load_split(cell, "test")
    tf = fired_ids(t_ab, D.agree)
    qlong = max(tf, key=lambda q: max(int(t_ab["A"][q]["n_gen"]), int(t_ab["B"][q]["n_gen"])))
    kl = "A" if int(t_ab["A"][qlong]["n_gen"]) >= int(t_ab["B"][qlong]["n_gen"]) else "B"
    rowl = DC.read_rows(DC.path_of(cell, cell["test"][kl][0]), cell["test"][kl][1], keep_tokens=True, ids={qlong})[qlong]
    mx = S.b.mx
    try:
        mx.reset_peak_memory()
    except Exception:                    # noqa: BLE001
        pass
    t0 = time.time()
    rl = DM.entropies(S.b, S.prompt(qlong, False), rowl["token_ids"], stop=rowl.get("finish_reason") == "stop",
                      chunk=a.score_chunk)
    try:
        peak = float(mx.get_peak_memory()) / 2 ** 30
    except Exception:                    # noqa: BLE001
        peak = None
    checks["G1_entropy"] = dict(ok=bool(g1 and g1b and g1h and (peak is None or peak <= G1_PEAK_GIB)), dev=dev,
                                align=align, head=heads,
                                tol=dict(mean=G1_MEAN_TOL, tok=G1_TOK_TOL, in_top=G1B_IN_TOP, gap=G1B_GAP,
                                         peak_gib=G1_PEAK_GIB),
                                longest=dict(n=rl["n"], sec=time.time() - t0, tok_s=rl["n"] / max(time.time() - t0, 1e-9),
                                             mlx_peak_gib=peak))
    # G2: forced prefix through the engine the forced step uses == a reference forward's argmax; the record sees the
    # forced block (closed, n_think = 65) after at most 4 decoded tokens
    S.set_overlay(LF.LX.load_pick())
    on_p = DC.path_of(cell, cell["test"]["on"][0])
    guard_store(S, on_p, "test", S.ov["sha"])
    closed = [q for q in tf if t_ab["on"][q]["think_closed"] is True and D.think_content(t_ab["on"][q]) > 64][:2]
    on2 = DC.read_rows(on_p, cell["test"]["on"][1], keep_tokens=True, ids=set(closed))
    stops = {int(x) for x in S.m["stop_ids"]}
    g2 = []
    import bc_mlx as M
    with contextlib.ExitStack() as st:             # the engine the forced step will use (enter_engine, step "lean")
        LF.DS["variant"] = LF.enter_engine(S, la, "lean", st)
        for q in closed:
            pre = prefix_of(S, on2[q]["token_ids"], 64)
            r = forced_rows(S, q, pre, len(pre) + 4)
            r = M.RowSpec(**{**r.__dict__, "temp": 0.0, "key": f"{q}|dart_gc"})
            want, margin = DM.first_greedy(S.b, list(r.tokens))
            got = {}
            eng = S.engine(max_rows=1, admit_rows=1)
            eng.run([[r]], on_group_done=lambda gid, recs, ev: got.update({gid: recs[0]}))
            rec = got[q]
            first = rec["token_ids"][len(pre)] if len(rec["token_ids"]) > len(pre) else None
            eos_ok = first is None and want in stops and rec.get("finish_reason") == "stop"   # stop token not stored
            g2.append(dict(id=q, engine=LF.DS["variant"], first_ok=bool(first == want or eos_ok or margin < 0.1),
                           first_equal=(first == want), eos=eos_ok, top2_margin=margin, n_think=int(rec["n_think"]),
                           closed=rec["think_closed"], n_gen=int(rec["n_gen"]), n_dec=int(rec.get("n_dec", -1))))
    ok2 = bool(g2) and all(x["first_ok"] and x["closed"] is True and x["n_think"] == 65 and x["n_dec"] <= 4 for x in g2)
    checks["G2_forced_prefix"] = dict(ok=ok2, rows=g2)
    # r9 G3 (replaces the r8 audit's S1): re-decode 1-2 STORED r6 (qid, k) pairs at the r6 cap (8,192) with the same
    # prompt, prefix, model, settings and RNG stream; compare with the stored rows (read only). Token identity is
    # expected up to bf16 batch-shape noise (r6 decoded in larger batches): reported; the gate is the row structure.
    checks["G3_r6_redecode"] = g3_redecode(a, S, la, cell, on_p)
    S.set_overlay(None)
    out = dict(key=code_key(), checks=checks, ok=all(c["ok"] for c in checks.values()))
    write_json(os.path.join(odir(a), f"gpu_check_{TAG}.json"), out)                      # r9 (S4): never r6's
    for k, c in checks.items():
        print(f"DART_GPU {k} ok={c['ok']}", flush=True)
    if not out["ok"]:
        fail(f"gpu_check failed (gpu_check_{TAG}.json)")
    print("DART_GPU_CHECK_OK", flush=True)


# ------------------------------------------------------------------------------------------------ step: replay
def boot(x, y, n):
    import think_core as C
    return C.bootstrap_diff(x, y, n_boot=n, seed=0)


def replay_cell(a, name: str) -> dict:
    cell = DC.CELLS[name]
    t = DC.load_split(cell, "test")
    d2 = DC.load_drafts2(cell)
    ids = sorted(t["A"])
    A, B, on = t["A"], t["B"], t["on"]
    full_on = all(q in on for q in ids)
    sand = {"B": {q: D.sand_res(A[q], B[q], on.get(q)) for q in ids}}
    for k, rows in d2.items():
        sand[k] = {q: D.sand_res(A[q], rows[q], on.get(q)) for q in ids}
    ok = lambda r: [float(r[q]["correct"]) for q in ids]     # noqa: E731
    out = dict(cell=name, n=len(ids), on_cap=cell["on_cap"], key=code_key(), sand={}, dart={}, ci={})
    for k, r in sand.items():
        out["sand"][k] = dict(acc=float(np.mean(ok(r))), tokens=float(np.mean([r[q]["tokens"] for q in ids])),
                              fire=float(np.mean([r[q]["fired"] for q in ids])))
    # parity: DART with an infinite budget and SAND's string rule == plain-sample SAND, bit-exact
    inf = {q: D.dart_res(A[q], B[q], on.get(q), None, cell["on_cap"]) for q in ids}
    par = all(inf[q]["correct"] == sand["B"][q]["correct"] and inf[q]["tokens"] == sand["B"][q]["tokens"] for q in ids)
    out["parity_inf_budget_eq_sandB"] = bool(par)
    # DART's own eq (canonical numbers), Think never cut: Stage 1 alone with the cell's fallback (budget-free reference)
    veq = value_eq(cell)
    s1 = {q: D.dart_res(A[q], B[q], on.get(q), None, cell["on_cap"], eq=veq) for q in ids}
    out["dart_stage1_value_eq_inf_budget"] = D.summary(s1, ids)
    if not par:
        fail(f"{name}: DART(infinite budget) != plain-sample SAND on the stored rows")
    ref = cell.get("sand_ref")
    if ref and os.path.exists(os.path.join(DC.LIVE, ref)):
        R = json.load(open(os.path.join(DC.LIVE, ref)))["variants"]
        for k, lab in cell.get("sand_ref_keys", {}).items():
            if k in out["sand"] and lab in R:
                same = (abs(R[lab]["acc"] - out["sand"][k]["acc"]) < 1e-12 and
                        abs(R[lab]["tokens"] - out["sand"][k]["tokens"]) < 1e-9)
                out.setdefault("sand_ref_match", {})[k] = bool(same)
                if not same:
                    fail(f"{name}: our SAND({k}) differs from {ref}")
    on_ok = [float(on[q]["correct"]) for q in ids] if full_on else None
    out["edited_on" if name.startswith("q35_08b") else "thinking_on"] = (
        dict(acc=float(np.mean(on_ok)), tokens=float(np.mean([on[q]["n_gen"] for q in ids]))) if full_on else None)
    cp = calib_path(a, name)
    if not os.path.exists(cp):
        out["status"] = "pending: no calib.json (entropy + calib steps not run)"
        return out
    cal = json.load(open(cp))
    if not code_ok(cal["key"]["code"]):
        fail(f"{name}: calib.json was written by other code: re-run --step calib")
    frows = load_manifests(a, name, cal)                 # r2: one manifest per decode step, merged by (q, k)
    cap = int(cell["on_cap"])
    nb = cal["nobudget"]
    variants = variant_specs(cal)
    miss_all = missing_pairs(cal, on, frows, cap)
    out["missing_decodes"] = {v: sorted(m) for v, m in miss_all.items() if m}
    for v, m in miss_all.items():
        if m:
            print(f"DART_REPLAY_MISSING {name} {v} {len(m)} decode pairs not stored: {sorted(m)[:8]}", flush=True)
    if out["missing_decodes"] and not a.smoke:
        # r6 (audit M2): in main every REQUIRED variant must be exact: a missing pair is a loud failure, never bounds
        fail(f"{name}: required variants lack decode pairs (main run): " +
             "; ".join(f"{v}: {m[:5]} ({len(m)})" for v, m in out["missing_decodes"].items()))
    for var, c in variants:
        eqn = var.split("|")[0]
        eq = value_eq(cell) if eqn in ("value", D1024) else D.agree
        if eqn == D1024:                                 # r8 addendum: 1,024-token drafts (cost min(n, 1024) each)
            d1 = load_d1024(a, name)
            if cal.get("d1024_sha") != sha(d1["rows"]):         # r9 (audit S5): replay inputs tied to the calibration
                fail(f"{name}: d1024_{TAG}.json changed since calib (d1024_sha differs): re-run calib")
            dd = d1024_rows(d1, "test", on)
            Ad, Bd = dd["A"], dd["B"]
        else:
            Ad, Bd = A, B
        bud = {q: int(b) for q, b in c["budget"].items()}
        prim = var == f"value|{PRIMARY}"
        nk = needed_keys(c, on, cap)
        need = nk.get
        keys = list(nk.values())
        stored = sum(1 for k in keys if k in frows)
        rows = {}
        for miss in (("fail",) if stored == len(keys) else ("wrong", "right")):
            res = {}
            for q in ids:
                fk = need(q)
                res[q] = D.dart_res(Ad[q], Bd[q], on.get(q), bud.get(q), cap,
                                    forced=frows.get(fk) if fk else None, missing=miss, eq=eq)
            s = D.summary(res, ids)
            lab = {"fail": "exact", "wrong": "lower_bound(decode=wrong, 0 answer tokens)",
                   "right": "upper_bound(decode=right, ANSWER_CAP answer tokens)"}[miss]
            s.update(label=lab, decode_needed=len(keys), decode_stored=stored)
            # r1 (audit S3): the rows that need a decode under ANY budget (two-phase rescues), reported apart
            sub = [q for q in nb["decode"] if q in res]
            s["any_budget_decode_rows"] = dict(n=len(sub), correct=int(sum(res[q]["correct"] for q in sub)),
                                               stored_one_phase_correct=int(sum(bool(on[q]["correct"]) for q in sub)))
            if var in REQUIRED:
                dk = ok(res)
                ci = {f"SAND({k}) - DART": boot(ok(sand[k]), dk, a.n_boot) for k in sand}
                if on_ok is not None:
                    ci["DART - thinking-on (one-phase)"] = boot(dk, on_ok, a.n_boot)
                s["ci"] = ci
            if var == f"{D1024}|{PRIMARY}":            # r9 (audit S3): cut drafts penalised (sensitivity, CPU)
                acc_cut = [q for q in ids if not res[q]["fired"] and Ad[q].get("cut")]
                corr = [q for q in acc_cut if res[q]["correct"]]
                s["cut_draft_penalised"] = dict(
                    n_agree_with_cut_draft=sum(1 for q in ids if not res[q]["fired"] and
                                               (Ad[q].get("cut") or Bd[q].get("cut"))),
                    n_accepted_cut_draft_A=len(acc_cut), n_correct_from_cut_A=len(corr),
                    acc=s["acc"] - len(corr) / len(ids), acc_delta=-len(corr) / len(ids))
            rows[lab] = s
        out["dart"][var] = rows
    req = {v: ("exact" in out["dart"].get(v, {})) for v in REQUIRED}   # r6 review S1: a missing variant is not exact
    out["headline"] = f"{D1024}|{PRIMARY}"
    out["required_exact"] = req
    out["status"] = "exact" if req and all(req.values()) else (
        "bounds (smoke)" if a.smoke else "bounds") + ": not exact: " + ", ".join(v for v, ok_ in req.items() if not ok_)
    if not a.smoke and out["status"] != "exact":
        fail(f"{name}: required variants not exact: {out['status']}")
    return out


# the REQUIRED variants (r6 audit M1/M2): decoded, preflight-covered, exact in main, with CIs. raw@1024 mirrors DART's
# 1,024-token draft cap (App. E) -- the released code's staging -- so it is required, not a bounds-only sensitivity
CI_VARS = (f"value|{PRIMARY}", "value|two-phase-no-budget", f"value|{PRIMARY}-c16", "value|c16-no-budget",
           f"value|{HEAD_READING}")
# r8 addendum: the 1,024-token-draft family (d1024|raw = the HEADLINE); REQUIRED = r6's required + these
D1024_VARS = (f"{D1024}|{PRIMARY}", f"{D1024}|two-phase-no-budget", f"{D1024}|{PRIMARY}-c16", f"{D1024}|c16-no-budget")
REQUIRED = CI_VARS + D1024_VARS


def variant_specs(cal: dict) -> List[tuple]:
    """r5: every replay variant as (name, spec with `budget` and `decode`), ALL from calib.json. r4's replay built the
    two-phase-no-budget budgets from the FULL test fired set while its decode list came from calib (the 6-question
    smoke subset): a fired question outside the subset got a needed key no pass decodes -> the smoke replay crash."""
    v = [(k, c) for k, c in cal.items() if isinstance(c, dict) and "|" in k and c.get("ok")]
    v.append(("value|two-phase-no-budget", cal["nobudget"]))
    if cal.get("nobudget_c16"):
        v.append(("value|c16-no-budget", cal["nobudget_c16"]))
    return v


def needed_keys(c: dict, on: Dict[str, dict], cap: int) -> Dict[str, str]:
    """{qid: '<qid>|<k>'} for every question of a variant whose stored Think row needs a decode under its budget; must
    equal the variant's calib decode list (else calib and replay disagree: fail, naming the questions)."""
    out = {}
    for q, b in c["budget"].items():
        o = on.get(q)
        if o is not None and D.classify(o, int(b), cap) != D.CACHED:
            out[q] = fkey(q, D.prefix_len(o, int(b), cap))
    dec = set(c.get("decode", out))
    if set(out) != dec:
        fail(f"calib decode list != replay's needed set: only-replay {sorted(set(out) - dec)[:5]}, "
             f"only-calib {sorted(dec - set(out))[:5]}")
    return out


def missing_pairs(cal: dict, on: Dict[str, dict], frows: Dict[str, dict], cap: int) -> Dict[str, List[str]]:
    """CI variants -> the '<qid>|<k>' decode pairs they need that no manifest holds."""
    return {var: [k for k in needed_keys(c, on, cap).values() if k not in frows]
            for var, c in variant_specs(cal) if var in REQUIRED}


def load_manifests(a, name: str, cal: dict, steps=None) -> Dict[str, dict]:
    frows = {}
    for step in (PASSES if steps is None else steps):
        fm_p = manifest_path(a, step, name)
        if not os.path.exists(fm_p):
            continue
        fm = json.load(open(fm_p))
        if not code_ok((fm.get("key") or {}).get("code")):
            # r5 review: a manifest from older code (e.g. an r4 smoke) is IGNORED, loudly; its pass re-runs under the
            # current DART_KEY (queue markers) and rewrites it. Its loopfix store rows are reused by content key.
            print(f"DART_STALE_MANIFEST {name} {os.path.basename(fm_p)}: written by other code, ignored", flush=True)
            continue
        if fm.get("calib_sha") != cal["calib_sha"] or (step == "d1024forced" and fm.get("rows") and
                                                         fm.get("calib_sha_d1024") != cal.get("calib_sha_d1024")):
            fail(f"{name}: {os.path.basename(fm_p)} was decoded under another calibration")
        for k, r in fm.get("rows", {}).items():
            if k in frows:
                fail(f"{name}: decode pair {k} stored by two passes")
            frows[k] = r
    return frows


def fmt_ci(d):
    return "n/a" if d is None else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def step_replay(a):
    cells = [a.cell]
    for name in cells:
        r = replay_cell(a, name)
        d = odir(a, name)
        write_json(os.path.join(d, f"replay_{TAG}.json"), r)
        L = [f"# DART vs SAND on {name} (test n={r['n']}, stored rows)", "",
             f"Status: {r['status']}. Parity DART(infinite budget, SAND's string rule) == plain-sample SAND: "
             f"{r['parity_inf_budget_eq_sandB']}.", "", "| row | acc | mean tokens (cascaded) | fire |", "|---|---|---|---|"]
        for k, s in r["sand"].items():
            L.append(f"| SAND({k}) | {s['acc']:.3f} | {s['tokens']:.0f} | {s['fire']:.3f} |")
        ref_on = r.get("edited_on") or r.get("thinking_on")
        if ref_on:
            L.append(f"| thinking-on (fallback model, alone) | {ref_on['acc']:.3f} | {ref_on['tokens']:.0f} | - |")
        s1 = r["dart_stage1_value_eq_inf_budget"]
        L.append(f"| DART Stage 1 (value eq), Think never cut (reference, not DART) | {s1['acc']:.3f} | {s1['tokens']:.0f} | "
                 f"{s1['fire']:.3f} |")
        L += ["", "| DART reading (eq, entropy) | label | acc | mean tokens | fire | budget-hit (fired) | decodes needed / stored |",
              "|---|---|---|---|---|---|---|"]
        for var, rows in r["dart"].items():
            for lab, s in rows.items():
                L.append(f"| {var}{' (PRIMARY)' if var == 'value|' + PRIMARY else ''} | {lab} | {s['acc']:.3f} | "
                         f"{s['tokens']:.0f} | {s['fire']:.3f} | {s['budget_hit']:.3f} | {s['decode_needed']} / "
                         f"{s['decode_stored']} |")
        for var in REQUIRED:
            for lab, s in r["dart"].get(var, {}).items():
                ab = s["any_budget_decode_rows"]
                L += ["", f"{var} {lab}: rows needing a decode under ANY budget (two-phase rescues): n {ab['n']}, "
                          f"correct {ab['correct']} (stored one-phase row: {ab['stored_one_phase_correct']})"]
                if "ci" in s:
                    L += [f"Paired bootstrap (10k, seed 0): " + "; ".join(f"{k} {fmt_ci(v)}" for k, v in s["ci"].items())]
        L += ["", "DART is two-phase (Sec. 2.3); SAND and thinking-on are one-phase as published, so DART - thinking-on "
                  "compares a two-phase DART with a one-phase thinking-on (DART's own AT is two-phase, Sec. 3.3). SAND "
                  "uses its string eq, DART canonical numbers: the 'Stage 1 (value eq)' reference row isolates that."]
        open(os.path.join(d, f"replay_{TAG}.md"), "w").write("\n".join(L) + "\n")
        print(f"DART_REPLAY {name} status={r['status']} -> {os.path.join(d, f'replay_{TAG}.md')}", flush=True)


# ------------------------------------------------------------------------------------------------ r8: cut-draft decoder
def decoder(S):
    """ids -> text with the model's own tokenizer.json (the `tokenizers` library only: no model, ~300 MB), special
    tokens skipped as make_rec's tokenizer.decode(..., skip_special_tokens=True). Tests replace this."""
    import sand_models as SMD
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(SMD.snapshot_dir(S.m["repo"]), "tokenizer.json"))
    return lambda ids: tk.decode([int(x) for x in ids], skip_special_tokens=True)


FUNCS = dict(key=step_key, feas=step_feas, gpu_check=step_gpu_check, entropy=step_entropy, calib=step_calib,
             forced=step_forced, nbforced=step_forced, c16forced=step_forced, d1024forced=step_forced,
             d1024prep=step_d1024prep, replay=step_replay)


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    FUNCS[a.step](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
