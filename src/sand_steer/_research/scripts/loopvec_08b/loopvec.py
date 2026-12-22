"""loopvec_08b (stage loopvec_08b): a v_hard-style LOOP vector for the Astra-edited Qwen3.5-0.8B (math500_08b's edited
thinking-on model), fitted on its leftover thinking-on loops on MATH-train, applied on top of the edit; evaluated on
math500_08b's MATH-500 headline213 ids at the 32,768 cap, alone and as SAND's edited-on fallback.

NEW CODE ONLY. math500_08b (m08.py / m08_core.py), m08_32k (m32.py / m32_core.py), dart_budget (forced rows), loopfix_08b
(engines, plans, yields) and the shared engine stack are imported read-only; their stores are read, never written.

Steps (each its own process; logs/queue_loopvec_08b.sh):
  key        CPU  LOOPVEC_KEY <code> <dcode> <check key> <settings hash>
  plan       CPU  splits (re-derived == the pinned splits.json), stop ids from the model's own config files, the source
                  rows (16k / 32k edited-on), detector stats on them, the plans (LF_PLAN + proof), LOOPVEC_MEMLINE, GPU-h
  gpu_check  GPU  engine host cost flat (m08_32k rev 6); parity on MATH-train probes (zero vector / v = 0 projection /
                  never-firing gate == edited-on, token-identical, greedy; the vector acts; gated continuation from a
                  prefix == the uninterrupted gated row's first token; forced rows carry prefix + </think>); memfit of
                  the pinned plan at full 32k length -> gpu_check.json
  smoke      GPU  every step on --smoke-out-root at smoke sizes (a few fit / val / test ids, cap 2,048)
  fit_sample GPU  K = 4 edited thinking-on samples per fit question at 32,768, cut 512 tokens after the first fire
  fit_vec    GPU  prefill-only captures of the hard set's windows -> per-layer vectors (content-keyed npz)
  val_grid   GPU  val edited-on + the grid (ungated fresh; gated / forced = edited-on rows + continuations from the
                  first fire) -> val selection (accuracy, strict)
  test       GPU  headline213: forced close + the selected config (edited-on rows = m08_32k's 32k store, reused)
  report     CPU  report_headline213_loopvec.{json,md}: rows, SAND per fallback, paired CIs (acc, cap), val grid

    python scripts/loopvec_08b/loopvec.py --step <step>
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
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lv_core as LC          # noqa: E402  (sets sys.path: live m08_32k / math500_08b)
import m32 as M32             # noqa: E402  m08_32k (read-only)

C32, M8, K, MC = LC.C32, LC.M8, LC.K, LC.MC
M08S = M32.M08S
LF, LN, LP, SMM, SMD = M32.LF, M32.LN, M32.LP, M32.SMM, M32.SMD
STEPS = ("key", "plan", "gpu_check", "smoke", "fit_sample", "fit_vec", "val_grid", "test", "report")
CPU_STEPS = ("key", "plan", "report")
DECODE_VERSION = 1
fail = LC.fail


def csv_ints(s: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in str(s).split(",") if x.strip())


def csv_strs(s: str) -> Tuple[str, ...]:
    return tuple(x.strip() for x in str(s).split(",") if x.strip())


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", required=True, choices=STEPS)
    ap.add_argument("--out-root", default="outputs/loopvec_08b")
    ap.add_argument("--smoke-out-root", default="outputs/loopvec_08b_smoke")
    ap.add_argument("--m08-out-root", default=C32.M08_OUT, help="math500_08b's out-root (16k rows, drafts; read only)")
    ap.add_argument("--m32-out-root", default="outputs/m08_32k", help="m08_32k's out-root (the 32k edited-on rows; read only)")
    ap.add_argument("--lf-out-root", default=M8.LF_OUT)
    ap.add_argument("--math-ids", default="headline213", choices=("headline213",), help="test ids (the paper's pinned set)")
    # SETTINGS (in the queue's run key and in the store keys)
    ap.add_argument("--fit-layers", default=",".join(map(str, LC.FIT_LAYERS)), help="SETTING: comma-separated layers fitted")
    ap.add_argument("--grid-layers", default=",".join(map(str, LC.GRID["layers"])), help="SETTING: comma-separated")
    ap.add_argument("--modes", default=",".join(LC.GRID["modes"]), help="SETTING: comma-separated subset of proj,sub,gproj,gsub")
    ap.add_argument("--strengths", default=",".join(LC.GRID["strengths"]), help="SETTING: comma-separated relative "
                    "strengths s (displacement = s x mean ||h||) or raw, for sub / gsub")
    ap.add_argument("--k", type=int, default=LC.K_FIT, help="SETTING: samples per fit question (streams lv_fit0..k-1; a "
                    "larger k reuses the stored streams and samples only the new ones)")
    ap.add_argument("--k-topup", type=int, default=LC.K_TOPUP, help="SETTING (pre-declared, audit S1): if the strictly "
                    "matched hard set at --k has < --topup-below questions, sample streams k..k_topup-1 too (0 = off)")
    ap.add_argument("--topup-below", type=int, default=LC.TOPUP_BELOW, help="SETTING: the top-up threshold")
    ap.add_argument("--extra-proj", action="store_true", help="SETTING (off by default): add ONE ungated proj config at "
                    "the grid layer with the better fit-split LOQO AUC (fit data only)")
    ap.add_argument("--no-val-forced", action="store_true", help="SETTING: skip the informational val forced rows")
    ap.add_argument("--margin", type=int, default=LC.MARGIN, help="SETTING: fit traces cut this many tokens after the fire")
    ap.add_argument("--window", type=int, default=LC.WINDOW, help="SETTING: fit window (positions before the fire)")
    # SPEEDUPS (no key)
    ap.add_argument("--chunk", type=int, default=30, help="SPEEDUP: rows per engine run (a gpu_hold yield point between "
                    "runs; every finished row is stored at once)")
    ap.add_argument("--memfit-pass", type=float, default=C32.MEM["memfit_gib"])
    ap.add_argument("--mem-soft-gib", type=float, default=8.5)
    ap.add_argument("--mem-hard-gib", type=float, default=9.0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--allow-rekey", action="store_true")
    ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    return ap


def settings(a) -> dict:
    """Every result-changing setting (the stores and the run key hash it); speedups are not here."""
    sm = bool(a.smoke)
    return dict(cap=LC.SMOKE["cap"] if sm else LC.CAP, det=LC.DET, k=LC.SMOKE["k"] if sm else int(a.k),
                margin=LC.SMOKE["margin"] if sm else int(a.margin), window=LC.SMOKE["window"] if sm else int(a.window),
                fit_layers=list(LC.SMOKE["layers"] if sm else csv_ints(a.fit_layers)),
                grid=dict(layers=list(LC.SMOKE["grid_layers"] if sm else csv_ints(a.grid_layers)),
                          modes=list(LC.SMOKE["modes"] if sm else csv_strs(a.modes)),
                          strengths=list(LC.SMOKE["strengths"] if sm else csv_strs(a.strengths))),
                k_topup=0 if sm else int(a.k_topup), topup_below=int(a.topup_below), extra_proj=bool(a.extra_proj),
                val_forced=not bool(a.no_val_forced), stream_rule="lv_fit<k>", val_stream=LC.VAL_STREAM,
                answer_cap=LC.ANSWER_CAP, capture_chunk=LC.CAPTURE_CHUNK, smoke=sm)


# ------------------------------------------------------------------------------------------------------ state
class LVMixin:
    """In FRONT of math500_08b's MATH state: the fit / val MATH-train items (prompts rendered by the state's own
    renderer, St.prompt's fallback), ids("fit" / "val")."""

    def _lv_init(self, sp: dict, math_train: str):
        tr = {it["id"]: dict(it, task=K.TASK) for it in LC_T().load_items(K.TASK, math_train, "fitval")}
        for q in sp["fit"] + sp["val"]:
            if q not in tr:
                fail(f"split id {q} is not a MATH-train item")
            if q in self.items and self.items[q] != tr[q]:
                fail(f"split id {q} collides with a math500_08b item")
            self.items[q] = tr[q]
        self.lv_split = dict(fit=list(sp["fit"]), val=list(sp["val"]))

    def ids(self, split):
        if split in ("fit", "val"):
            return list(self.lv_split[split])
        return super().ids(split)


def LC_T():
    import tasks as T
    return T


def m32_args(a):
    return argparse.Namespace(m08_out_root=a.m08_out_root, lf_out_root=a.lf_out_root, math_ids=a.math_ids,
                              mem_soft_gib=a.mem_soft_gib, mem_hard_gib=a.mem_hard_gib, memfit_pass=a.memfit_pass,
                              out_root=a.m32_out_root, allow_rekey=False)


def load_splits() -> dict:
    p = os.path.join(LC.LIVE if os.path.exists(os.path.join(LC.LIVE, LC.SPLITS_REL)) else LC.ROOT, LC.SPLITS_REL)
    if not os.path.exists(p):
        p = os.path.join(HERE, "splits.json")
    with open(p) as f:
        return json.load(f)


def require_rev6() -> None:
    """m08_32k rev 6: m32_core.exact_live_text(engine) swaps bc_core.IncText for ExactIncText (O(new bytes) per token)
    in the engine's bc_core module for the duration of a run. Every engine run here is inside it (run_rows,
    gpu_check), and the per-step host cost is measured inside it (host_gate)."""
    if not (hasattr(C32, "exact_live_text") and hasattr(C32, "ExactIncText")):
        fail("m08_32k rev 6 is not on live (m32_core.exact_live_text / ExactIncText missing): the long-row decode "
             "would be CPU-bound (13 -> 0.16 steps/s); apply m08_32k rev 6 first")


@contextlib.contextmanager
def live_text(e):
    """Run `e` with m08_32k rev 6's exact O(new bytes) row text; refuse if it cannot be applied."""
    with C32.exact_live_text(e) as fast:
        if not fast:
            fail("m08_32k rev 6 exact live text could not be applied to this engine")
        yield


def state(a):
    """math500_08b's MATH state through m08_32k's (its prompts, ids, keys, 16k pass defs), + the fit / val items."""
    require_rev6()
    C32.check_m08()
    S, ma, fr, D = M32.state(m32_args(a))
    base = type(S)
    S.__class__ = type(f"LV{base.__name__}", (LVMixin, base), {})
    sp = load_splits()
    S._lv_init(sp, ma.math_train)
    S.cpu_only = True
    return S, ma, fr, D, sp


def out_dir(root: str) -> str:
    return os.path.join(root, LC.NAME, "math500")


def ids_for(S, a, split: str) -> List[str]:
    ids = S.ids(split)
    if a.smoke:
        n = dict(fit=LC.SMOKE["n_fit"], val=LC.SMOKE["n_val"]).get(split)
        return ids[:n] if n else ids
    return ids


def prompt_sha(S, ids) -> str:
    h = hashlib.sha1()
    for q in ids:
        h.update(q.encode())
        h.update(np.asarray(S.prompt(q, True), np.int64).tobytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------------ code / keys
def fit_fns():
    """What defines a FIT sample, its labels, windows and the vector (the fit store and the vector key hash these
    only, so a later fix of the application code never re-keys the ~600 fit traces)."""
    return (LC.LoopDetector, LC.RowState, LC.first_fire, LC.think_close, LC.fit_meta, LC.loop_window, LC.close_window,
            LC.capture_plan, LC.fit_vectors, lv_mlx().hook_engine, lv_mlx().capture_windows, fit_row, _row, fit_line)


def row_fns():
    return fit_fns() + (LC.forced_cap, LC.alpha_of, LC.check_cont, lv_mlx().LayerSteer, eon_row, cfg_row, cont_row,
                        forced_row, pin)


def lv_mlx():
    import lv_mlx as LMX
    return LMX


def fit_code() -> str:
    src = "".join(inspect.getsource(f) for f in fit_fns())
    return hashlib.sha1((src + K.canon(dict(stage=LC.STAGE, version=LC.VERSION, think_end=LC.THINK_END,
                                             decode_version=DECODE_VERSION))).encode()).hexdigest()[:12]


def eon_code() -> str:
    """rev 2 (audit N2): the UNSTEERED val / test rows (edited-on, forced close) hash only what defines them (the fit
    code's row / detector / hook pieces + the edited-on, pin and dart_budget forced-row builders), so a later fix of the
    steering code never re-keys them."""
    # rev 3 (audit N7): the row / detector / hook pieces only -- NOT the vector fit (windows, capture plan, fit_vectors,
    # capture), so a vector fix never re-keys the unsteered rows
    src = "".join(inspect.getsource(f) for f in (LC.LoopDetector, LC.RowState, LC.first_fire, LC.think_close,
                                                  lv_mlx().hook_engine, _row, eon_row, pin, forced_row, LC.forced_cap,
                                                  LC.check_cont))
    return hashlib.sha1((src + K.canon(dict(stage=LC.STAGE, think_end=LC.THINK_END, decode_version=DECODE_VERSION))
                         ).encode()).hexdigest()[:12]


def lv_code() -> str:
    """The stage's decode / fit identity: every function that defines a row, a label, a window or a vector, by source,
    + the constants. Admission order, chunking, plans and the engine combination of configs are SPEEDUPS."""
    src = "".join(inspect.getsource(f) for f in row_fns())
    return hashlib.sha1((src + K.canon(dict(stage=LC.STAGE, version=LC.VERSION, think_end=LC.THINK_END,
                                             decode_version=DECODE_VERSION))).encode()).hexdigest()[:12]


def base16(S, D) -> Tuple[str, dict]:
    """The stage's edited-on settings: math500_08b's 16k edited-on pass spec (model incl. the Astra overlay, card,
    stop ids, seed, prompts, engine variant) -- every store here is built FROM it (same sampling by construction)."""
    var, _ = M32.rows16(S, D) if not hasattr(S, "_lv_var") else (S._lv_var, None)
    S._lv_var = var
    return var, M32.spec16(S, D, var)


def spec_of(S, D, a, kind: str, split: str, ids: Sequence[str], code: Optional[str] = None, **extra) -> dict:
    var, s16 = base16(S, D)
    s = copy.deepcopy(s16)
    st = settings(a)
    s.update(kind=f"lv_{kind}", split=split, ids=K.ids_sha1(list(ids)), n=len(ids), prompts=prompt_sha(S, ids))
    s["caps"] = dict(s16["caps"], on=int(st["cap"]))
    s["lv"] = dict(stage=LC.STAGE, version=LC.VERSION, code=code or lv_code(), det=LC.DET, cap=int(st["cap"]),
                   smoke=bool(a.smoke), **extra)
    return s


def store_path(root: str, split: str, kind: str, spec: dict) -> str:
    return os.path.join(out_dir(root), "gens", f"{split}_lv_{kind}_{K.chash(spec)}.jsonl")


def open_store(root: str, split: str, kind: str, spec: dict, allow_rekey: bool = False):
    """A content-keyed RecordStore (header == spec or THINK_ARM_MISMATCH: a changed stop set / card / cap / code is a
    new key). A store of the same kind under ANOTHER key that holds rows blocks a new key unless --allow-rekey."""
    import glob
    import think_core as TC
    p = store_path(root, split, kind, spec)
    if not os.path.exists(p) and not allow_rekey:
        sib = [f for f in glob.glob(os.path.join(os.path.dirname(p), f"{split}_lv_{kind}_*.jsonl"))
               if M32._n_lines(f) > 1 and _kind_of(f) == _kind_key(spec)]
        if sib:
            fail(f"{split}/{kind}: stores under another key exist ({sorted(os.path.basename(f) for f in sib)}) and "
                 f"this key has none (settings / code / stop ids changed?): pass --allow-rekey to start anew")
    return TC.RecordStore(p, spec), p


def _kind_key(h: dict):
    """A store's identity for the sibling guard: its kind + its config name (a NEW grid config is a new store, not a
    re-key of a neighbour whose name shares a prefix)."""
    return (h.get("kind"), ((h.get("lv") or {}).get("cfg") or {}).get("name"))


def _kind_of(path: str):
    try:
        with open(path) as f:
            return _kind_key(json.loads(f.readline()).get("header") or {})
    except (OSError, json.JSONDecodeError):
        return None


def read_store(root: str, split: str, kind: str, spec: dict) -> Dict[Tuple[str, int], dict]:
    """READ-ONLY parse (header must equal the spec; a torn LAST line ignored) -> {(qid, sample): line}."""
    p = store_path(root, split, kind, spec)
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
        out[(o["id"], int(o.get("sample", 0)))] = o
    return out


def stop_file(root: str, stop: Sequence[int]) -> None:
    """Refuse to resume under a changed stop set (the stores' keys change too; this names it)."""
    p = os.path.join(out_dir(root), "stop_tokens.json")
    final = sorted(int(x) for x in stop)
    if os.path.exists(p):
        with open(p) as f:
            old = json.load(f)["stop_ids"]
        if old != final:
            fail(f"stop set {final} differs from the stored {old} ({p}): refusing to resume")
    else:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        K.write_json(p, dict(stop_ids=final))


def hf_snapshot(repo: str) -> Optional[str]:
    import glob
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    snaps = sorted(glob.glob(os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots", "*")))
    return snaps[-1] if snaps else None


def verify_stop_ids(S) -> dict:
    """Per-model stop ids from the model's OWN files (no model load): config.json text_config.eos_token_id ==
    extra_stop_ids; tokenizer_config eos_token == the registry's <|im_end|>; tokenizer.json's added tokens for the stop
    ids and </think> carry the registry's contents. The registry is sm_core's qwen3.5-0.8b entry."""
    snap = hf_snapshot(S.m["repo"])
    if snap is None:
        fail(f"no local snapshot of {S.m['repo']}")
    with open(os.path.join(snap, "config.json")) as f:
        cfg = json.load(f)
    eos = (cfg.get("text_config") or cfg).get("eos_token_id")
    eos = sorted(eos if isinstance(eos, list) else [eos])
    with open(os.path.join(snap, "tokenizer_config.json")) as f:
        tc = json.load(f)
    with open(os.path.join(snap, "tokenizer.json")) as f:          # only its added_tokens array (memory: no vocab)
        txt = f.read()
    i = txt.find('"added_tokens"')
    if i < 0:
        fail("tokenizer.json has no added_tokens")
    arr, _ = json.JSONDecoder().raw_decode(txt, txt.index("[", i))
    del txt
    added = {int(t["id"]): t["content"] for t in arr}
    ids = S.m["ids"]
    want = {int(ids["<|im_end|>"]): "<|im_end|>", int(ids["<|endoftext|>"]): "<|endoftext|>",
            int(ids["</think>"]): "</think>", int(ids["<think>"]): "<think>"}
    bad = [f"{i}: {added.get(i)!r} != {c!r}" for i, c in want.items() if added.get(i) != c]
    if eos != sorted(int(x) for x in S.m["extra_stop_ids"]):
        bad.append(f"config.json text_config.eos_token_id {eos} != extra_stop_ids {S.m['extra_stop_ids']}")
    if tc.get("eos_token") != "<|im_end|>":
        bad.append(f"tokenizer_config eos_token {tc.get('eos_token')!r}")
    if sorted(S.m["stop_ids"]) != sorted({int(ids['<|im_end|>'])} | set(int(x) for x in S.m["extra_stop_ids"])):
        bad.append(f"stop_ids {S.m['stop_ids']} != <|im_end|> + extra_stop_ids")
    if int(ids["</think>"]) != LC.THINK_END:
        bad.append(f"</think> {ids['</think>']} != {LC.THINK_END}")
    if bad:
        fail("stop ids: " + "; ".join(bad))
    return dict(snapshot=os.path.basename(snap), eos_token_id=eos, eos_token=tc.get("eos_token"),
                stop_ids=sorted(S.m["stop_ids"]), think_end=LC.THINK_END)


# ------------------------------------------------------------------------------------------------------ rows
def _row(S, q: str, cfg: str, stream: str, cap: int, pinned: bool = False, lv: Optional[str] = None):
    r = S.row(q, "test", cfg, thinking=True, stream=stream, pinned=pinned)
    return dataclasses.replace(r, cap=int(cap), meta=dict(r.meta, lv=lv))


def fit_row(S, q: str, k: int, cap: int):
    """Fit sample k: the edited thinking-on row (SMM.on_rows_spec's row) on its own stream lv_fit<k>; unpinned."""
    return _row(S, q, f"fit{k}", LC.fit_stream(k), cap)


def eon_row(S, q: str, cap: int):
    """Edited-on at the cap: exactly SMM.on_rows_spec(S, q) (cfg "on", stream "on") with cap = 32,768."""
    return _row(S, q, "on", LC.VAL_STREAM, cap)


def cfg_row(S, q: str, name: str, cap: int):
    """A grid config, fresh: the edited-on row (stream "on": paired draws with edited-on), pinned, config `name`."""
    return _row(S, q, name, LC.VAL_STREAM, cap, pinned=True, lv=name)


def cont_row(S, q: str, name: str, prefix: Sequence[int], cap: int):
    """A gated config continued from the edited-on trace's first fire f: tokens = prompt + the first f generated ids
    (resume state as m32_core.cont_row / bc_mlx _resume_spec: the prefix counts as GENERATED for presence, RNG
    positions and the cap), pinned; its RowState rebuilds fire = f from the prefix, so the gate is open (latched) at
    the continuation's first column -- exactly where the uninterrupted gated row switches on."""
    b = cfg_row(S, q, name, cap)
    pre = [int(x) for x in prefix]
    if len(pre) >= int(cap):
        fail(f"{q}: prefix {len(pre)} >= cap {cap}")
    return dataclasses.replace(b, tokens=list(b.tokens) + pre,
                               resume=dict(n_dec=len(pre), push_k=len(pre), n_forced=0))


def pin(r):
    """Val / test rows that carry no steer (edited-on, forced close) run PINNED under the pinned cap-bound plan: never
    parked (a park would re-prefill up to 33k tokens; steer_on_plan bounds restarts, not parks), numerically
    unchanged (the hook's _set_w steers only rows with meta lv; a pinned row's spec.push alpha is never used)."""
    return dataclasses.replace(r, push=(0.0, None))


def readmit(r):
    """rev 5: a FORCED-PREFIX row (the forced close: prompt + trace[:f] + `</think>`) enters as a RE-ADMISSION, exactly as
    m08_32k's continuations (m32_core.cont_row) and this stage's gated continuations do. ds_paged_q35_r3 rule 3 refuses a
    FRESH prompt (resume None) above the pool's prompt limit (1,120 tokens at budget 375,000 / 10 rows / admit 2: the
    r4 smoke's DS_PAGED_FAIL at 1,121); re-admissions are budget-charged at their real length and exempt, and the
    pinned plan's memfit leg measured 10 such rows of 33,394 tokens. Token-identical: resume = {n_dec 0, push_k 0,
    n_forced k + 1} gives the Live a fresh forced row has (bc_mlx _new_live: gen = tokens[n_prompt:], n_dec 0, push_k 0;
    keyed RNG and presence read gen). Not hashed into any key: it changes no token, only the admission rule."""
    pre = len(r.tokens) - int(r.n_prompt)
    return dataclasses.replace(r, resume=dict(n_dec=0, push_k=0, n_forced=pre)) if pre > 0 and r.resume is None else r


def fresh_prompt_problems(rows, limit: Optional[int]) -> List[str]:
    """rev 5 preflight: the FRESH prompts (resume None) of a run that exceed ds_paged_q35_r3's prompt limit."""
    if limit is None:
        return []
    return [f"{r.key}: fresh prompt {len(r.tokens)} > limit {limit}" for r in rows
            if r.resume is None and len(r.tokens) > int(limit)]


def dart():
    sys.path.insert(0, os.path.join(LC.LIVE, "scripts", "dart_budget"))
    import dart_budget as DB
    if int(DB.D.ANSWER_CAP) != LC.ANSWER_CAP:
        fail(f"dart_budget ANSWER_CAP {DB.D.ANSWER_CAP} != {LC.ANSWER_CAP}")
    return DB


def forced_row(S, q: str, trace: Sequence[int], f: int, cap: int):
    """The forced-close baseline row: dart_budget's own builders, unchanged -- prefix_of(S, trace, f) = trace[:f] +
    `</think>` (the registry id) and forced_rows(S, q, prefix, cap) = the edited thinking-on prompt + that prefix
    (forced: never sampled), stream "dart" -- with cap = forced_cap(f) (DART's 8,192 answer tokens, clamped by 32,768)."""
    DB = dart()
    pre = DB.prefix_of(S, list(trace), int(f))
    r = DB.forced_rows(S, q, pre, int(cap))
    return dataclasses.replace(r, meta=dict(r.meta, lv=None))


# ------------------------------------------------------------------------------------------------------ plans / engines
def pmax_all(S) -> int:
    """The longest thinking-on prompt over test, val, fit and the probes: every pinned plan (gpu_check's memfit leg,
    val_grid, test) is built at this ONE bound, so the run plans equal the tested one (covered)."""
    return max(len(S.prompt(q, True)) for sp in ("test", "val", "fit", "probe") for q in S.ids(sp))


def plan_pinned(S, ga, P: int, cap: int) -> dict:
    """math500_08b's cap-bound pinned plan (m08_core.steer_on_plan via m08.steer_plan_for: no restart / pool relief
    possible while every row runs to its cap) for rows of L = P + cap."""
    p = M08S.steer_plan_for(S, ga, int(P), int(cap))
    p["shape"] = dict(P=int(P), L=int(P) + int(cap), cap=int(cap))
    return p


def plan_unpinned(S, ga, P: int, cap: int) -> dict:
    """lf_plan's paged pass plan for UNPINNED rows (fit sampling: the same on_budget plan math500_08b's edited-on pass
    used, under loopfix_08b's memfit_plan gate; parks are exact re-admissions)."""
    import ds_paged_q35_r3 as R3
    st = LF.state_tok(S)
    prof = LP.profile_of(dict(LF.FIT35), True, LF.FIT_ON_ROWS["fit35"])
    sh = LP.Shape(P=int(P), L=int(P) + int(cap), cap=int(cap), width=1, pushed=False)
    p = LP.pass_plan(S, ga, sh, prof, "paged", LF.MEAS, M8.LF_TASK, st=st, meas=LF.measured_peak(S, ga, prof, "paged"))
    p = dict(p, problems=LP.check(p, sh, st) + [f"paged sizing: {w}" for w in R3.sizing_problems(
        p["kv_budget"], p["max_rows"], p["admit_rows"], int(P))])
    p["proof"] = dict(L=int(P) + int(cap), glen=M8.paged_glen(int(P) + int(cap), st))
    p["shape"] = dict(P=int(P), L=int(P) + int(cap), cap=int(cap))
    return p


def say_plan(p: dict, label: str, chunk: int) -> None:
    sh = p["shape"]
    LP.say(LP.line(p, label, LP.Shape(P=sh["P"], L=sh["L"], cap=sh["cap"], width=1, pushed=p.get("steer", False)), chunk)
           + f" proof {json.dumps(p.get('proof'))}")


def make_engine(S, p: dict, label: str, cfgs: Dict[str, dict], cut: Optional[int] = None, fire_at=None):
    """m08_32k's make_engine (the engine at the plan's numbers, guard floor = one row at the cap, LF monitor, prefill
    timing) + this stage's hooks. m08_32k rev 6's exact row text is applied around every run (live_text)."""
    e = M32.make_engine(S, p, label)
    return lv_mlx().hook_engine(e, cfgs, LC.THINK_END, LC.DET, cut=cut, fire_at=fire_at)


HOST: dict = {}


def host_gate(S, e) -> dict:
    """Once per process: the engine's per-step host cost must be flat in the row length (m08_32k rev 6)."""
    if HOST:
        return HOST
    with live_text(e):
        r = lv_mlx().engine_host_cost(e, int(S.m["vocab"]))
    HOST.update(r)
    print(f"LOOPVEC_HOSTCOST per_step_s {json.dumps({k: round(v, 7) for k, v in r['per_step_s'].items()})} ratio "
          f"{r['ratio']} flat {r['flat']}", flush=True)
    if not r["flat"]:
        fail(f"engine per-step host cost grows with the row length ({r}): m08_32k rev 6 (O(new tokens) text path) is "
             f"required")
    return r


def vec_cfgs(V: dict, cfgs: Sequence[dict]) -> Dict[str, dict]:
    """grid cfg dicts -> hook cfgs (layer, op, gated, v, alpha) from the fitted vectors V (v / mean_h per layer)."""
    out = {}
    for c in cfgs:
        L = int(c["layer"])
        if str(L) not in V["v"]:
            fail(f"no fitted vector at layer {L}")
        v = np.asarray(V["v"][str(L)], np.float32)
        out[c["name"]] = dict(layer=L, op=c["op"], gated=c["gated"], v=v,
                              alpha=LC.alpha_of(c, float(np.linalg.norm(v)), float(V["mean_h"][str(L)])))
    return out


def run_rows(S, a, label: str, items: List[Tuple[str, str, int, object]], stores: Dict[str, tuple], p: dict,
             cfgs: Dict[str, dict], line_fn: Callable, cut: Optional[int] = None) -> None:
    """Decode every (store key, qid, sample, RowSpec) not yet stored, in the given order (the caller's length order),
    --chunk rows per engine run with a gpu_hold yield check before every run with work (LF.maybe_yield -> exit 75);
    every finished row is checked (line_fn) and appended to its store at once (a crash or yield loses only the
    in-flight rows). One engine per run, configs of several stores in ONE run (a speedup: rows full)."""
    todo = [x for x in items if (x[1], x[2]) not in stores[x[0]][0].records]
    print(f"LOOPVEC_RUN {label} rows {len(items)} to decode {len(todo)}", flush=True)
    if not todo:
        return
    k = max(1, int(a.chunk))
    say_plan(p, label, k)
    for i in range(0, len(todo), k):
        ch = todo[i:i + k]
        LF.maybe_yield(f"{label} {i}/{len(todo)}")
        for sk in {x[0] for x in ch}:
            M32.check_overlay(S, stores[sk][0].spec, label)
        e = make_engine(S, p, label, cfgs, cut=cut)
        host_gate(S, e)
        bad = fresh_prompt_problems([x[3] for x in ch], e.__dict__.get("paged_prompt_limit"))
        if bad:                                                  # rev 5: loud BEFORE any prefill (rule 3)
            fail(f"{label}: {len(bad)} rows would hit DS_PAGED_FAIL rule 3: {bad[:3]}")
        gid = {f"{x[1]}#{x[0]}#{x[2]}": x for x in ch}
        groups = [[dataclasses.replace(x[3], group=g, key=f"{g}|{x[3].meta.get('cfg')}")] for g, x in gid.items()]
        t0, n = time.time(), [0]

        def done(g, recs, events):
            sk, q, s, _ = gid[g]
            store = stores[sk][0]
            line = line_fn(sk, q, s, recs[0])
            store.append([line])
            n[0] += 1
            print(f"LOOPVEC_GEN {label} {n[0]}/{len(ch)} {time.time() - t0:.0f}s {sk} q {q} s {s} n_gen "
                  f"{recs[0]['n_gen']} {recs[0]['finish_reason']}", flush=True)
        try:
            with LP.layer_eval(True), live_text(e):
                e.run(groups, on_group_done=done)
        finally:
            st = e.stats
            pt = getattr(e, "_m32_prefill", dict(s=0.0, tok=0))
        dec_s = max(st["wall"] - pt["s"], 1e-9)
        print(f"LOOPVEC_PASS {label} rows {len(ch)} wall {st['wall']:.0f}s decode_tok/s {st['decode_tokens'] / dec_s:.0f} "
              f"prefill {pt['tok']} tok peak_rows {st['peak_rows']} parks {st['parks']} restarts "
              f"{st.get('restarts', 0)} mem_shrinks {st.get('mem_shrinks', 0)}", flush=True)
        if st.get("restarts", 0):
            print(f"LOOPVEC_WARN {label} restarts {st.get('restarts')} (the pinned plan allows none)", flush=True)
    miss = [x for x in items if (x[1], x[2]) not in stores[x[0]][0].records]
    if miss:
        fail(f"{label}: {len(miss)} rows missing after the run")


# ------------------------------------------------------------------------------------------------------ gates
TESTED: list = []


def gc_gate(S, a) -> None:
    p = os.path.join(out_dir(a.out_root if not a.smoke else a._main_root), "gpu_check.json")
    if not os.path.exists(p):
        fail(f"{p} missing: run --step gpu_check first")
    with open(p) as f:
        d = json.load(f)
    if d.get("ok") is not True or d.get("check_key") != check_key(S, a):
        fail(f"{p}: not ok or written under another check key ({d.get('check_key')} != {check_key(S, a)})")
    TESTED[:] = [x["plan"] for k, x in d["checks"].items() if k.startswith("memfit_")]
    if not TESTED:
        fail(f"{p}: no tested plan")


def covered_or_fail(p: dict, label: str) -> None:
    if not C32.covered(p, TESTED):
        fail(f"{label}: plan (rows {p['max_rows']}, budget {p['kv_budget']}, L {p['proof']['L']}) is not covered by a "
             f"gpu_check memfit leg: re-run --step gpu_check")
    if p.get("problems"):
        fail(f"{label}: plan problems {p['problems']}")


def check_key(S, a) -> str:
    LMX = lv_mlx()
    src = "".join(inspect.getsource(f) for f in (step_gpu_check, plan_pinned, make_engine, host_gate, LMX.hook_engine,
                                                  LMX.LayerSteer, LMX.engine_host_cost, LC.host_cost, M8.steer_on_plan,
                                                  M8.paged_glen, C32.memline, live_text, C32.exact_live_text,
                                                  memfit_leg, plan_unpinned,
                                                  C32.ExactIncText))
    cfg = dict(dcode=S.dcode, mem=C32.MEM, memfit_pass=a.memfit_pass, stage=LC.STAGE, gc=GC)
    return hashlib.sha1(src.encode() + K.canon(cfg).encode()).hexdigest()[:12]


def settings_hash(a) -> str:
    return K.chash(settings(a))


# ------------------------------------------------------------------------------------------------------ fit
def fit_spec(S, D, a):
    st = settings(a)
    ids = ids_for(S, a, "fit")
    # rev 2 (audit S1): K-FREE -- one record per (question, sample k) on stream lv_fit<k>; a larger K reuses the stored
    # samples and decodes only the new streams (the stream rule is in the spec, K is not)
    return ids, spec_of(S, D, a, "fit", "fit", ids, code=fit_code(), margin=st["margin"], stream_rule=st["stream_rule"],
                        splits=dict(fit=load_splits()["fit_sha1"]))


def fit_line(sk, q, s, rec, margin):
    """A fit sample: its record (ids, finish) + the labels recomputed from its ids (must agree with the engine's)."""
    gen = list(rec["token_ids"])
    m = LC.fit_meta(gen, rec["finish_reason"])
    if rec.get("lv_fire") != m["fire"]:
        fail(f"fit {q}/{s}: engine fire {rec.get('lv_fire')} != recomputed {m['fire']}")
    if rec["finish_reason"] == "loop_cut" and (m["fire"] is None or len(gen) != m["fire"] + margin):
        fail(f"fit {q}/{s}: cut at {len(gen)} but fire {m['fire']} + {margin}")
    if m["fire"] is not None and rec["finish_reason"] not in ("loop_cut", "stop", "length"):
        fail(f"fit {q}/{s}: finish {rec['finish_reason']}")
    return dict(id=q, sample=int(s), recs={"fit": dict(rec)}, lv=m)


def step_fit_sample(S, a, ma, fr, D, root: str):
    st = settings(a)
    ids, spec = fit_spec(S, D, a)
    store, path = open_store(root, "fit", "fit", spec, a.allow_rekey)
    order = sorted(ids, key=lambda q: (-len(S.prompt(q, True)), q))      # SPEEDUP: longest prompt first
    ga = M08S.gate_args(ma, 1)
    pm = max(len(S.prompt(q, True)) for q in ids)
    p = plan_unpinned(S, ga, pmax_all(S), st["cap"])               # the bound gpu_check's unpinned memfit leg used
    if p["problems"]:
        fail(f"fit plan: {p['problems']}")
    if not a.smoke:
        gc_gate(S, a)
        covered_or_fail(p, "fit_sample")

    def sample(k0, k1, label):
        items = [("fit", q, k, fit_row(S, q, k, st["cap"])) for q in order for k in range(k0, k1)]
        run_rows(S, a, label, items, {"fit": (store, path)}, p, {},
                 lambda sk, q, s, rec: fit_line(sk, q, s, rec, st["margin"]), cut=st["margin"])
    with M32.gpu_ctx(S, D, ma, pm):
        S.load()
        stop_file(root, S.b.stop_tokens)
        sample(0, st["k"], "fit/lv_fit")
        k_eff, h = LC.effective_k(dict(store.records), st["k"], st["k_topup"], st["topup_below"])
        print(f"LOOPVEC_TOPUP strict hard set at K {st['k']}: {h} (threshold {st['topup_below']}) -> K {k_eff}"
              + (" (top-up: streams %d-%d)" % (st["k"], k_eff - 1) if k_eff > st["k"] else ""), flush=True)
        if k_eff > st["k"]:
            sample(st["k"], k_eff, "fit/lv_fit_topup")
    lines = {k_: v for k_, v in store.records.items() if k_[1] < k_eff}
    hs = LC.hard_set(lines)
    c = {lab: sum(1 for o in lines.values() if o["lv"]["label"] == lab) for lab in (LC.LOOP, LC.CLOSE, LC.DROP)}
    print(f"LOOPVEC_FIT_SAMPLE K {k_eff} traces {len(lines)} LOOP {c['LOOP']} CLOSE {c['CLOSE']} DROP {c['DROP']} hard "
          f"(matched) {sum(d['hard'] for d in hs.values())} hard_any {sum(d['hard_any'] for d in hs.values())} / "
          f"{len(hs)} -> {os.path.basename(path)}", flush=True)


def fit_lines(S, D, a, root: str) -> Tuple[dict, dict]:
    """The fit samples the vector uses: k < K_eff, K_eff = the pre-declared top-up rule on the first K samples."""
    ids, spec = fit_spec(S, D, a)
    st = settings(a)
    lines = read_store(root, "fit", "fit", spec)
    miss = [(q, k) for q in ids for k in range(st["k"]) if (q, k) not in lines]
    if miss:
        fail(f"fit samples missing: {len(miss)} (run --step fit_sample)")
    k_eff, _ = LC.effective_k({x: o for x, o in lines.items() if x[0] in set(ids)}, st["k"], st["k_topup"],
                              st["topup_below"])
    miss = [(q, k) for q in ids for k in range(k_eff) if (q, k) not in lines]
    if miss:
        fail(f"fit top-up samples missing: {len(miss)} (K {k_eff}; run --step fit_sample)")
    return {(q, k): lines[(q, k)] for q in ids for k in range(k_eff)}, spec


def vec_key(S, a, spec: dict, lines: dict) -> str:
    st = settings(a)
    h = hashlib.sha1()
    for (q, k) in sorted(lines):
        o = lines[(q, k)]
        h.update(K.canon(dict(q=q, k=k, lv=o["lv"], t=LC.toks_sha(o["recs"]["fit"]["token_ids"]))).encode())
    return K.chash(dict(fit=K.chash(spec), lines=h.hexdigest(), window=st["window"], layers=st["fit_layers"],
                        chunk=st["capture_chunk"], code=fit_code(), dcode=S.dcode))


def vec_paths(root: str, key: str) -> Tuple[str, str]:
    d = os.path.join(out_dir(root), "vectors")
    return os.path.join(d, f"vectors_{key}.npz"), os.path.join(d, f"fit_vec_{key}.json")


def _atomic_npz(path: str, arrs: dict) -> None:
    tmp = path[:-4] + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def _atomic_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    K.write_json(tmp, obj)
    os.replace(tmp, path)


def step_fit_vec(S, a, ma, fr, D, root: str):
    st = settings(a)
    lines, spec = fit_lines(S, D, a, root)
    key = vec_key(S, a, spec, lines)
    vp, jp = vec_paths(root, key)
    if os.path.exists(jp):
        print(f"LOOPVEC_FIT_VEC exists {os.path.basename(jp)} (never overwritten)", flush=True)
        return
    hs = LC.hard_set(lines)
    plan = LC.capture_plan(lines, hs, st["window"])
    smoke_pseudo = False
    if not plan["pairs"]:
        if not a.smoke:
            fail(f"strictly matched hard set empty ({len(hs)} fit questions; hard_any "
                 f"{sum(d['hard_any'] for d in hs.values())}): raise --k / --k-topup (README 'Unverified')")
        smoke_pseudo = True                                    # SMOKE ONLY (rev 4): a deterministic pseudo pair
        plan, pinfo = LC.smoke_pseudo_plan(lines, st["window"])
        print(f"LOOPVEC_SMOKE_PSEUDO labels {pinfo['labels']}: no matched pair in the smoke's traces; pseudo pair "
              f"{pinfo['how']} (fire {pinfo['fire']}) vs {pinfo['pair']} -- PLUMBING ONLY, not a loop vector", flush=True)
    cache_d = os.path.join(out_dir(root), "vectors", f"capture_{key}")
    os.makedirs(cache_d, exist_ok=True)
    layers = list(st["fit_layers"])
    traces = sorted(plan["traces"], key=lambda t: -max(w[1] for w in plan["traces"][t]))
    prim = {t for P in plan["pairs"].values() for x in P["loop"] for t in [x[0]]} | \
           {t for P in plan["pairs"].values() for x in P["close"] for t in [x[1]]}
    sums, norm, npos = {}, {int(L): 0.0 for L in layers}, 0
    pm = max(len(S.prompt(t[0], True)) for t in traces)
    with M32.gpu_ctx(S, D, ma, pm):
        S.load()
        for i, t in enumerate(traces):
            q, k = t
            cp = os.path.join(cache_d, f"{hashlib.sha1(f'{q}|{k}'.encode()).hexdigest()[:16]}.npz")
            wins = [tuple(w) for w in plan["traces"][t]]
            z = np.load(cp) if os.path.exists(cp) else None
            if z is not None and all(f"n_{w[0]}_{w[1]}_{layers[0]}" in z.files for w in wins):
                got = {w: {L: (z[f"s_{w[0]}_{w[1]}_{L}"], int(z[f"n_{w[0]}_{w[1]}_{L}"])) for L in layers} for w in wins}
                info = dict(norm_sum={L: float(z[f"norm_{L}"]) for L in layers}, n_pos=int(z["n_pos"]))
            else:
                if i % 16 == 0:
                    LF.maybe_yield(f"fit_vec capture {i}/{len(traces)}")
                M32.check_overlay(S, spec, "fit_vec")
                gen = lines[t]["recs"]["fit"]["token_ids"]
                pr = S.prompt(q, True)
                got, info = lv_mlx().capture_windows(S.b, list(pr) + list(gen), len(pr), wins, layers, st["capture_chunk"])
                arrs = {f"s_{w[0]}_{w[1]}_{L}": got[w][L][0] for w in wins for L in layers}
                arrs.update({f"n_{w[0]}_{w[1]}_{L}": np.int64(got[w][L][1]) for w in wins for L in layers})
                arrs.update({f"norm_{L}": np.float64(info["norm_sum"][L]) for L in layers})
                _atomic_npz(cp, dict(arrs, n_pos=np.int64(info["n_pos"])))
            sums[t] = got
            if t in prim:                                      # mean ||h|| over the PRIMARY vector's traces
                for L in layers:
                    norm[int(L)] += float(info["norm_sum"][L])
                npos += int(info["n_pos"])
    res = LC.fit_vectors(sums, plan, layers, "pairs")
    near = LC.fit_vectors(sums, plan, layers, "pairs_nearest")
    mean_h = {str(L): norm[int(L)] / max(npos, 1) for L in layers}
    cos_near = {str(L): round(float(res["v"][int(L)] @ near["v"][int(L)] / max(
        np.linalg.norm(res["v"][int(L)]) * np.linalg.norm(near["v"][int(L)]), 1e-12)), 4) for L in layers}
    rec_loops = [o for o in lines.values() if o["lv"]["label"] == LC.LOOP]
    n_rec = sum(o["lv"]["close"] is not None for o in rec_loops)
    n_pairs = sum(len(P["close"]) for P in plan["pairs_nearest"].values())
    meta = dict(key=key, stage=LC.STAGE, version=LC.VERSION,
                fit_store=os.path.basename(store_path(root, "fit", "fit", spec)), k=1 + max(k for _, k in lines),
                n_traces=len(lines), labels={lab: sum(1 for o in lines.values() if o["lv"]["label"] == lab)
                                             for lab in (LC.LOOP, LC.CLOSE, LC.DROP)},
                loop_then_close=dict(n=n_rec, of_loop=len(rec_loops),
                                     note="LOOP traces that closed `</think>` within the cut margin (audit S4)"),
                hard=sorted(q for q, d in hs.items() if d["hard"]), n_hard_any=sum(d["hard_any"] for d in hs.values()),
                n_q=res["n_q"], n_pairs_all=n_pairs, n_pairs_matched=sum(len(P["close"]) for P in plan["pairs"].values()),
                window=st["window"], layers=layers, mean_h=mean_h, n_pos=npos, diag=res["diag"],
                vec_sha={str(L): LC.vec_sha(res["v"][int(L)]) for L in layers}, smoke_pseudo=smoke_pseudo,
                nearest=dict(file=os.path.basename(vp).replace("vectors_", "vectors_nearest_DIAG_"), n_q=near["n_q"],
                             cos_with_primary=cos_near, short_windows=plan["short"], diag=near["diag"],
                             note="DIAGNOSTIC ONLY (rev 1's nearest-window pairing): never selection or test"),
                rule="v_L = mean over hard questions of [mean LOOP window - mean DEPTH-MATCHED CLOSE window]; LOOP window "
                     "= the W thinking positions before the first fire f; a CLOSE trace pairs only if its thinking "
                     "length c >= f (same window); a question with no matched pair leaves the hard set (audit M1)")
    # atomic, json LAST (audit N1): a json means a complete pair; a lone npz from a crash is rewritten identically
    _atomic_npz(os.path.join(os.path.dirname(vp), meta["nearest"]["file"]),
                {f"v_L{L}": near["v"][int(L)] for L in layers})
    _atomic_npz(vp, {f"v_L{L}": res["v"][int(L)] for L in layers})
    _atomic_json(jp, meta)
    for L in layers:
        d = res["diag"][str(L)]
        print(f"LOOPVEC_VEC L{L} norm {d['v_norm']:.4f} mean_h {mean_h[str(L)]:.3f} cos_dq {d['mean_cos_dq_v']} loqo_auc "
              f"{d['loqo_auc']} cos_nearest_diag {cos_near[str(L)]}", flush=True)
    print(f"LOOPVEC_FIT_VEC hard (matched) {res['n_q']} (hard_any {meta['n_hard_any']}) pairs matched "
          f"{meta['n_pairs_matched']} / {n_pairs} loop_then_close {n_rec}/{len(rec_loops)} -> {os.path.basename(vp)}",
          flush=True)


def load_vectors(S, D, a, root: str) -> dict:
    lines, spec = fit_lines(S, D, a, root)
    key = vec_key(S, a, spec, lines)
    vp, jp = vec_paths(root, key)
    if not (os.path.exists(vp) and os.path.exists(jp)):
        fail(f"vectors {key} missing: run --step fit_vec")
    z = np.load(vp)
    with open(jp) as f:
        meta = json.load(f)
    V = dict(key=key, v={str(L): np.asarray(z[f"v_L{L}"], np.float32) for L in meta["layers"]}, mean_h=meta["mean_h"],
             meta=meta)
    for L, s in meta["vec_sha"].items():
        if LC.vec_sha(V["v"][L]) != s:
            fail(f"vector L{L} sha differs from fit_vec json")
    return V


# ------------------------------------------------------------------------------------------------------ val grid
def grid_of(a, V: Optional[dict] = None) -> List[dict]:
    """The val grid (default gproj / gsub s0.1 at L15, L19: the audit's recommendation). --extra-proj adds ONE ungated
    proj at the grid layer with the better fit-split LOQO AUC (vector diagnostics: fit data only; ties -> lower layer);
    it needs the vectors (V), so without V it is left out (plan / validation)."""
    g = settings(a)["grid"]
    out = LC.grid_cfgs(g["layers"], g["modes"], g["strengths"])
    if settings(a)["extra_proj"] and V is not None:
        auc = {L: (V["meta"]["diag"].get(str(L)) or {}).get("loqo_auc") for L in g["layers"]}
        best = sorted(g["layers"], key=lambda L: (-(auc[L] if auc[L] is not None else -1.0), L))[0]
        if not any(c["name"] == LC.cfg_name("proj", best) for c in out):
            out += LC.grid_cfgs([best], ["proj"], g["strengths"])
    return out


def cfg_extra(V: dict, c: dict, hc: dict) -> dict:
    return dict(cfg=c, vec_key=V["key"], vec_sha=LC.vec_sha(hc["v"]), alpha=round(float(hc["alpha"]), 10),
                mean_h=V["mean_h"][str(c["layer"])])


def rec_line(q, s, rec, **lv):
    return dict(id=q, sample=int(s), recs={"on": dict(rec)}, lv=lv)      # as m08's stores (answer text never printed)


def fires_of(R: Dict[str, dict]) -> Dict[str, Optional[int]]:
    return {q: LC.first_fire(r["token_ids"]) for q, r in R.items()}


def val_stores(S, D, a, root, V, cfgs, ids):
    st = settings(a)
    sp_e = spec_of(S, D, a, "eon", "val", ids, code=eon_code())
    stores = {"eon": open_store(root, "val", "eon", sp_e, a.allow_rekey)}
    hcfg = vec_cfgs(V, cfgs)
    for c in cfgs:
        stores[c["name"]] = open_store(root, "val", "cfg_" + c["name"].replace("|", "_"),
                                       spec_of(S, D, a, "cfg", "val", ids, **cfg_extra(V, c, hcfg[c["name"]])),
                                       a.allow_rekey)
    if st["val_forced"]:                                     # informational only (selection never reads it)
        stores["forced"] = open_store(root, "val", "forced", spec_of(S, D, a, "forced", "val", ids, code=eon_code(),
                                                                      answer_cap=st["answer_cap"]), a.allow_rekey)
    return stores, hcfg


def derive_lines(q, src_rec, fire, kind):
    """A row that equals edited-on (no fire: gate never opens / close never forced) -> its line (src reuse_on)."""
    return dict(id=q, sample=0, recs={"on": dict(src_rec)}, lv=dict(src="reuse_on", fire=fire, kind=kind))


def cont_items(S, a, ids, on: Dict[str, dict], fire, stores, cfgs, cap, test_tail: Optional[int] = None):
    """Phase-2 rows: for every gated config and the forced close, continued rows of the firing questions (prefix =
    the edited-on trace up to the first fire); non-firing questions are written as reuse lines (exact)."""
    items = []
    for name, c in cfgs.items():
        if not c["gated"]:
            continue
        store = stores[name][0]
        for q in ids:
            f = fire[q]
            if f is None:
                if (q, 0) not in store.records:
                    store.append([derive_lines(q, on[q], None, name)])
                continue
            cp = int(cap if test_tail is None else min(cap, f + test_tail))
            items.append((name, q, 0, cont_row(S, q, name, on[q]["token_ids"][:f], cp)))
    if "forced" not in stores:
        items.sort(key=lambda x: (-len(x[3].tokens), x[0], x[1]))
        return items
    store = stores["forced"][0]
    for q in ids:
        f = fire[q]
        if f is None:
            if (q, 0) not in store.records:
                store.append([derive_lines(q, on[q], None, "forced")])
            continue
        fc = LC.forced_cap(f, cap) if test_tail is None else LC.forced_cap(f, min(cap, f + 1 + test_tail), test_tail)
        items.append(("forced", q, 0, readmit(pin(forced_row(S, q, on[q]["token_ids"], f, fc)))))
    items.sort(key=lambda x: (-len(x[3].tokens), x[0], x[1]))           # SPEEDUP: longest prefix first
    return items


def cont_check(on, fire, cap):
    def fn(sk, q, s, rec):
        f = fire[q]
        bad = LC.check_cont(rec, LC.toks_sha(on[q]["token_ids"][:f]), f, cap, forced=(sk == "forced"))
        if bad:
            fail(f"continued row {sk} {q}: {bad}")
        return rec_line(q, s, rec, src="cont", fire=f, kind=sk)
    return fn


def step_val_grid(S, a, ma, fr, D, root: str):
    st = settings(a)
    ids = ids_for(S, a, "val")
    V = load_vectors(S, D, a, root)
    cfgs = grid_of(a, V)
    stores, hcfg = val_stores(S, D, a, root, V, cfgs, ids)
    cap = st["cap"]
    ga = M08S.gate_args(ma, 1)
    pm = pmax_all(S)
    p = plan_pinned(S, ga, pm, LC.CAP)
    if not a.smoke:
        gc_gate(S, a)
        covered_or_fail(p, "val_grid")
    elif p["problems"]:
        fail(f"val plan: {p['problems']}")
    order = sorted(ids, key=lambda q: (-len(S.prompt(q, True)), q))      # SPEEDUP: longest prompt first
    ph1 = [("eon", q, 0, pin(eon_row(S, q, cap))) for q in order]
    for c in cfgs:
        if not c["gated"]:
            ph1 += [(c["name"], q, 0, cfg_row(S, q, c["name"], cap)) for q in order]

    def line1(sk, q, s, rec):
        return rec_line(q, s, rec, src="fresh", kind=sk)
    with M32.gpu_ctx(S, D, ma, pm):
        S.load()
        stop_file(root, S.b.stop_tokens)
        run_rows(S, a, "val/phase1", ph1, stores, p, hcfg, line1)
        on = {q: stores["eon"][0].records[(q, 0)]["recs"]["on"] for q in ids}
        fire = fires_of(on)
        for q in ids:
            if on[q].get("lv_fire") is not None and on[q]["lv_fire"] != fire[q]:
                fail(f"val {q}: engine fire {on[q]['lv_fire']} != recomputed {fire[q]}")
        ph2 = cont_items(S, a, ids, on, fire, stores, hcfg, cap)
        run_rows(S, a, "val/phase2", ph2, stores, p, hcfg, cont_check(on, fire, cap))
    val_summary(S, a, root, V, cfgs, stores, ids, write=True)


def regraded(S, R: Dict[str, dict], ids) -> Dict[str, dict]:
    gold = {q: S.items[q]["gold"] for q in ids}
    return C32.regrade(R, gold, ids, "hendrycks")


def val_summary(S, a, root, V, cfgs, stores, ids, write: bool = False) -> dict:
    rows = {}
    for name in ["eon"] + (["forced"] if "forced" in stores else []) + [c["name"] for c in cfgs]:
        R = {q: stores[name][0].records[(q, 0)]["recs"]["on"] for q in ids}
        rows["edited_on" if name == "eon" else name] = LC.rates(regraded(S, R, ids), ids, fires_of(R))
    grid = {c["name"]: rows[c["name"]] for c in cfgs}
    pick = LC.select(rows["edited_on"], grid)
    out = dict(stage=LC.STAGE, key=K.chash(dict(vec=V["key"], grid=[c["name"] for c in cfgs], ids=K.ids_sha1(ids),
                                                settings=settings(a))),
               vec_key=V["key"], n=len(ids), ids_sha1=K.ids_sha1(ids), rows=rows, pick=pick,
               cfgs={c["name"]: dict(c, alpha=vec_cfgs(V, [c])[c["name"]]["alpha"]) for c in cfgs},
               stores={k: os.path.basename(v[1]) for k, v in stores.items()}, settings=settings(a))
    for k, r in rows.items():
        print(f"LOOPVEC_VAL {k} acc {r['acc']:.3f} cap {r['cap']:.3f} closed {r['closed']:.3f} loop {r['loop']:.3f} "
              f"fire {r['fire']:.3f} tok {r['tokens']:.0f}", flush=True)
    print(f"LOOPVEC_PICK {pick['pick']} (best {pick['best']} {pick.get('best_acc')}, edited-on {pick.get('base_acc')})",
          flush=True)
    if write:
        p = os.path.join(out_dir(root), f"val_{out['key']}.json")
        SMM.archive(p)
        K.write_json(p, out)
        print(f"LOOPVEC_VAL_FILE {p}", flush=True)
    return out


def load_val(S, D, a, root) -> dict:
    ids = ids_for(S, a, "val")
    V = load_vectors(S, D, a, root)
    cfgs = grid_of(a, V)
    key = K.chash(dict(vec=V["key"], grid=[c["name"] for c in cfgs], ids=K.ids_sha1(ids), settings=settings(a)))
    p = os.path.join(out_dir(root), f"val_{key}.json")
    if not os.path.exists(p):
        fail(f"{p} missing: run --step val_grid")
    with open(p) as f:
        return dict(json.load(f), _V=V, _cfgs=cfgs)


# ------------------------------------------------------------------------------------------------------ test
def test_on(S, D, a, ids) -> Tuple[Dict[str, dict], str]:
    """The edited-on rows at 32,768: m08_32k's 32k store (reused 16k rows + continuations), complete, read-only. In a
    smoke, the 16k rows stand in (their first-fire prefixes are the 32k rows' prefixes)."""
    var, R16 = M32.rows16(S, D)
    if a.smoke:
        return {q: R16[q] for q in ids}, "m08_astra_on (16k; smoke)"
    spec = M32.spec32(S, D, var, LC.CAP)
    st32 = M32.read_store(a.m32_out_root, spec)
    miss = [q for q in ids if q not in st32]
    if miss:
        fail(f"m08_32k's 32k edited-on rows: {len(miss)} of {len(ids)} missing (its cont step must have finished)")
    return {q: st32[q]["recs"]["on"] for q in ids}, os.path.basename(M32.store_path(a.m32_out_root, spec))


def test_ids(S, a) -> List[str]:
    """headline213; smoke: the n_test headline ids whose stored 16k edited-on trace fires earliest."""
    ids = S.ids("test")
    if not a.smoke:
        return ids
    _, R16 = M32.rows16(S, D_GLOBAL[0])
    f = {q: LC.first_fire(R16[q]["token_ids"]) for q in ids}
    return sorted((q for q in ids if f[q] is not None), key=lambda q: (f[q], q))[:LC.SMOKE["n_test"]]


D_GLOBAL: list = [None]


def test_specs(S, D, a, V, cfg, ids, src: str):
    """{name: (split kind, spec)} of the test stores (forced; the picked config if any) + the hook cfgs."""
    st = settings(a)
    out = {"forced": ("forced", spec_of(S, D, a, "forced", "test", ids, code=eon_code(), src=src,
                                        answer_cap=st["answer_cap"]))}
    hcfg = {}
    if cfg is not None:
        hcfg = vec_cfgs(V, [cfg])
        out[cfg["name"]] = ("cfg_" + cfg["name"].replace("|", "_"),
                            spec_of(S, D, a, "cfg", "test", ids, src=src, **cfg_extra(V, cfg, hcfg[cfg["name"]])))
    return out, hcfg


def test_stores(S, D, a, root, V, cfg, ids, src: str):
    sp, hcfg = test_specs(S, D, a, V, cfg, ids, src)
    return {k: open_store(root, "test", kd, s, a.allow_rekey) for k, (kd, s) in sp.items()}, hcfg


def test_pick(a, val: dict) -> Optional[dict]:
    """The val pick (edited_on -> None: the test row IS edited-on). Smoke: the best grid row regardless (exercises the
    code path; smoke-only)."""
    name = val["pick"]["best"] if a.smoke else val["pick"]["pick"]
    if name in (None, "edited_on"):
        return None
    return next(c for c in val["_cfgs"] if c["name"] == name)


def step_test(S, a, ma, fr, D, root: str):
    D_GLOBAL[0] = D
    val = load_val(S, D, a, root)
    V = val["_V"]
    cfg = test_pick(a, val)
    ids = test_ids(S, a)
    on, src = test_on(S, D, a, ids)
    fire = fires_of(on)
    stores, hcfg = test_stores(S, D, a, root, V, cfg, ids, src)
    cap = LC.CAP
    tail = LC.SMOKE["test_tail"] if a.smoke else None
    items = []
    ga = M08S.gate_args(ma, 1)
    pm = pmax_all(S)
    p = plan_pinned(S, ga, pm, cap)
    if not a.smoke:
        gc_gate(S, a)
        covered_or_fail(p, "test")
    with M32.gpu_ctx(S, D, ma, pm):
        S.load()
        stop_file(root, S.b.stop_tokens)
        items += cont_items(S, a, ids, on, fire, stores, hcfg, cap, test_tail=tail)
        if cfg is not None and not cfg["gated"]:
            items += [(cfg["name"], q, 0, cfg_row(S, q, cfg["name"], cap if tail is None else tail)) for q in ids]

        def line(sk, q, s, rec):
            if sk == "forced" or (cfg is not None and cfg["gated"]):
                return cont_check(on, fire, cap)(sk, q, s, rec)
            return rec_line(q, s, rec, src="fresh", kind=sk)
        run_rows(S, a, "test/loopvec", items, stores, p, hcfg, line)
    print(f"LOOPVEC_TEST ids {len(ids)} fired {sum(f is not None for f in fire.values())} pick "
          f"{'edited_on' if cfg is None else cfg['name']} (src {src})", flush=True)


# ------------------------------------------------------------------------------------------------------ report
LABELS = dict(edited_on="Astra-edited thinking-on @ 32,768 (m08_32k)",
              forced="edited-on + forced </think> at the detector's first fire (dart_budget forced rows)",
              vec="edited-on + loop vector (val pick)")


def step_report(S, a, ma, fr, D, root: str):
    D_GLOBAL[0] = D
    val = load_val(S, D, a, root)
    V = val["_V"]
    cfg = test_pick(a, val)
    ids = test_ids(S, a)
    on, src = test_on(S, D, a, ids)
    fire = fires_of(on)
    specs, _ = test_specs(S, D, a, V, cfg, ids, src)              # READ-ONLY (a CPU step never creates a store)
    recs = {k: read_store(root, "test", kd, s) for k, (kd, s) in specs.items()}
    slim = lambda r: {f: v for f, v in r.items() if f != "token_ids"}           # noqa: E731
    raw = dict(edited_on={q: slim(on[q]) for q in ids})
    fires = dict(edited_on=fire)                    # the detector on each row's OWN trace (never selected on)
    for name, lab in (("forced", "forced"), (None if cfg is None else cfg["name"], "vec")):
        if name is None:
            continue
        R = recs[name]
        miss = [q for q in ids if (q, 0) not in R]
        if miss:
            fail(f"test rows {name}: {len(miss)} missing (run --step test)")
        if name == "forced" or (cfg is not None and cfg["gated"]):      # the shortcut's split matches the fires
            bad = [q for q in ids if R[(q, 0)]["lv"]["src"] != ("reuse_on" if fire[q] is None else "cont")]
            if bad:
                fail(f"test rows {name}: reuse / continuation split differs from the edited-on fires ({bad[:5]})")
        fires[lab] = fires_of({q: R[(q, 0)]["recs"]["on"] for q in ids})
        raw[lab] = {q: slim(R[(q, 0)]["recs"]["on"]) for q in ids}
    if cfg is None:
        raw["vec"], fires["vec"] = raw["edited_on"], fire
    del on
    rg = {k: regraded(S, v, ids) for k, v in raw.items()}
    singles = {}
    for k in ("edited_on", "forced", "vec"):
        r = LC.rates(rg[k], ids, fires[k])
        r.update(label=LABELS[k] + (" = edited-on (val kept edited-on)" if k == "vec" and cfg is None else
                                    (f" `{cfg['name']}`" if k == "vec" else "")),
                 vs_edited_on=None if k == "edited_on" else LC.paired(rg[k], rg["edited_on"], ids, a.n_boot))
        singles[k] = r
    ref_rec = [q for q in ids if fire[q] is not None and raw["edited_on"][q].get("think_closed") is True]
    recov = {k: LC.recover(rg[k], ids, fires[k], ref_rec) for k in ("edited_on", "forced", "vec")}
    for k, r in recov.items():
        print(f"LOOPVEC_RECOVER {k} fired {r['n_fired']} fired_then_closed {r['n_recover']} acc_among "
              f"{r['recover_acc']} acc_on_edited_on_recoverers {r['acc_on_ref_recoverers']} (n {r['n_ref']})", flush=True)
    _, Rabn = M08S.read_pass(S, D["abn"], ids=ids)
    _, Re = M08S.read_pass(S, D["e"], ids=ids)
    if Rabn is None or Re is None:
        fail("math500_08b's draft rows (A / B / N, E) are not stored")
    nm = fr["cfg"]["name"]
    gold = {q: S.items[q]["gold"] for q in ids}
    A = C32.regrade({q: slim(Rabn[q]["off"]) for q in ids}, gold, ids)
    drafts = {"B (plain second sample)": C32.regrade({q: slim(Rabn[q]["plain"]) for q in ids}, gold, ids),
              "E (Astra-edited off)": C32.regrade({q: slim(Re[q]["off"]) for q in ids}, gold, ids),
              f"N {nm}": C32.regrade({q: slim(Rabn[q][nm]) for q in ids}, gold, ids)}
    sand = LC.sand_block(ids, A, drafts, {k: rg[k] for k in ("edited_on", "forced", "vec")}, "edited_on", a.n_boot)
    out = dict(stage=LC.STAGE, model=S.name, n=len(ids), ids_name=("smoke " if a.smoke else "") + a.math_ids,
               cap=LC.CAP, card=S.smp["on"], grader="Hendrycks is_equiv on the last boxed answer (math500_08b's "
                                                     "smath_core.regrade; a cap hit is wrong)",
               detector="20-gram repeated >= 3 times in the last 800 thinking tokens (loop_gate.flag), every token",
               vector=dict(key=V["key"], n_q=V["meta"]["n_q"], window=V["meta"]["window"], diag=V["meta"]["diag"],
                           n_hard_any=V["meta"].get("n_hard_any"), k=V["meta"].get("k"),
                           loop_then_close=V["meta"].get("loop_then_close"),
                           cos_nearest_diag=(V["meta"].get("nearest") or {}).get("cos_with_primary")),
               pick=val["pick"], singles=singles, sand=sand, edited_on_src=src, recover=recov,
               val=dict(rows=val["rows"], pick=val["pick"]), settings=settings(a),
               protocol_note=("Forced close and gated configs: a question whose edited-on trace never fires IS the "
                              "edited-on row; a firing one is continued from the stored trace's first fire (the "
                              "prefix re-prefilled once; the continuation is a fresh sample after the prefix in bf16 -- "
                              "m08_32k README 'Rev 4' -- the same protocol for the baseline and the vector). "
                              f"Fired: {sum(f is not None for f in fire.values())} of {len(ids)}."))
    name = ("report_smoke" if a.smoke else f"report_{a.math_ids}") + "_loopvec"
    d = out_dir(root)
    os.makedirs(d, exist_ok=True)
    for f_ in (f"{name}.json", f"{name}.md"):
        SMM.archive(os.path.join(d, f_))
    K.write_json(os.path.join(d, f"{name}.json"), out)
    with open(os.path.join(d, f"{name}.md"), "w") as f:
        f.write(LC.report_md(out))
    for k, r in singles.items():
        v = r.get("vs_edited_on") or {}
        print(f"LOOPVEC_ROW {k} acc {r['acc']:.3f} cap {r['cap']:.3f} fire {r['fire']:.3f} tok {r['tokens']:.0f} "
              f"d_acc {LC._ci(v.get('acc'))} d_cap {LC._ci(v.get('cap'))}", flush=True)
    print(f"LOOPVEC_REPORT {os.path.join(d, name + '.md')}", flush=True)


# ------------------------------------------------------------------------------------------------------ gpu_check
GC = dict(unpinned_rows=12, n_probe=4, tokens=64, cont_at=24, cont_cap=96, forced_k=32, forced_ans=32, push_s=0.5, min_first=2 / 3)


def step_gpu_check(S, a, ma, fr, D):
    """(0) gate / stop ids / </think>; (1) the engine's host cost is flat in the row length; (2) parity, greedy, edited
    thinking-on, MATH-train probes (never a test id): plain == no-hook engine == zero-vector sub == v = 0 projection ==
    never-firing gated sub (token-identical); the vector acts (sub at s 0.5 changes >= 1 probe); gated continuation
    from the prefix at fire 24 reproduces the uninterrupted gated row's first continued token on >= 2/3 probes (bf16
    re-prefill numerics after it are logged, not gated: m08_32k README 'Rev 4'); forced rows carry prefix +
    </think> (dart_budget check_forced); (3) memfit of the pinned plan at full 32k length with the steer active on
    every row: polled footprint <= 8.0, spike gate, peak_rows == R, no park / restart, measured rates; and of the
    unpinned fit plan (12 rows at full length, parks allowed and exact; peak measured)."""
    import gc
    LMX = lv_mlx()
    var, s16 = base16(S, D)
    ga = M08S.gate_args(ma, 1)
    rep = dict(ok=False, check_key=check_key(S, a), dcode=S.dcode, stage=LC.STAGE, checks={})
    env = LP.gate(S, ga, M8.LF_TASK)
    rep["checks"]["gate"] = dict(kinds=sorted(env), ok=bool("paged" in env))
    rep["checks"]["stop_ids"] = dict(verify_stop_ids(S), ok=True)
    probe = S.ids("probe")[:GC["n_probe"]]
    pm = pmax_all(S)
    p = plan_pinned(S, ga, pm, LC.CAP)
    rep["checks"]["plan"] = dict(ok=not p["problems"], problems=p["problems"])
    spec = s16
    with M32.gpu_ctx(S, D, ma, pm):
        b = S.load()
        mx = b.mx
        if int(S.style.end_id) != LC.THINK_END:
            fail(f"style.end_id {S.style.end_id} != {LC.THINK_END}")
        H = int(b.hidden_size)
        rng = np.random.default_rng(0)
        vr = rng.standard_normal(H).astype(np.float32)
        vr /= np.linalg.norm(vr)
        z = np.zeros(H, np.float32)
        L0 = 15
        M32.check_overlay(S, spec, "gpu_check")
        # (1) host cost on the production engine instance
        e = make_engine(S, p, "gpu_check/host", {})
        with live_text(e):
            hc = LMX.engine_host_cost(e, int(S.m["vocab"]))
        rep["checks"]["host_cost"] = dict(hc, per_step_s={str(k): v for k, v in hc["per_step_s"].items()},
                                          ok=bool(hc["flat"]))
        print(f"LOOPVEC_HOSTCOST ratio {hc['ratio']} flat {hc['flat']}", flush=True)
        del e
        # (2) parity
        cfgs = dict(zsub=dict(layer=L0, op="sub", gated=False, v=z, alpha=1.0),
                    zproj=dict(layer=L0, op="proj", gated=False, v=z, alpha=1.0),
                    gnever=dict(layer=L0, op="sub", gated=True, v=vr, alpha=50.0),
                    push=dict(layer=L0, op="sub", gated=False, v=vr, alpha=50.0),
                    proj=dict(layer=L0, op="proj", gated=False, v=vr, alpha=1.0),
                    gsub=dict(layer=L0, op="sub", gated=True, v=vr, alpha=50.0))

        def gr(q, name, lv, pinned, cap=GC["tokens"]):
            r = _row(S, q, name, LC.VAL_STREAM, cap, pinned=pinned, lv=lv)
            return dataclasses.replace(r, temp=0.0)

        def run(groups, cf, fire_at=None, hooked=True):
            """One engine at the run plan; ONE lockstep group per probe holding all its variant rows (a group wider
            than admit_rows enters an empty batch alone: every variant of a probe sees the same batch at every step,
            so the comparison is free of bf16 batch-shape noise). -> {"<qid>#<cfg>": record}."""
            e = M32.make_engine(S, p, "gpu_check/parity")
            e.stop = set()                     # review S3: every row runs its full cap -> the batch never shrinks
            if hooked:
                LMX.hook_engine(e, cf, LC.THINK_END, LC.DET, fire_at=fire_at)
            with live_text(e):
                R = e.run(groups)
            return {f"{r['id']}#{r['cfg']}": r for g in R.values() for r in g}
        names = (("plain", None, False), ("zsub", "zsub", True), ("zproj", "zproj", True), ("gnever", "gnever", True),
                 ("push", "push", True), ("proj", "proj", True))
        g1 = [[dataclasses.replace(gr(q, n, lv, pin), group=q, key=f"{q}#{n}") for n, lv, pin in names] for q in probe]
        R1 = run(g1, cfgs, fire_at=lambda g: False)
        R0 = run(g1, {}, hooked=False)                                  # no hook at all, the SAME groups
        tk = lambda R, q, n: list(R[f"{q}#{n}"]["token_ids"])            # noqa: E731
        same = {n: [tk(R1, q, n) == tk(R1, q, "plain") for q in probe] for n in ("zsub", "zproj", "gnever")}
        same["novec"] = [tk(R0, q, n) == tk(R1, q, "plain") for q in probe for n in ("plain", "zsub", "gnever", "push")]
        acts = [tk(R1, q, "push") != tk(R1, q, "plain") for q in probe]
        pacts = [tk(R1, q, "proj") != tk(R1, q, "plain") for q in probe]
        rep["checks"]["parity"] = dict(same={k: float(np.mean(v)) for k, v in same.items()}, push_differs=float(np.mean(acts)),
                                       proj_differs_info=float(np.mean(pacts)),
                                       ok=bool(all(all(v) for v in same.values()) and any(acts)))
        print(f"LOOPVEC_PARITY {json.dumps(rep['checks']['parity'])}", flush=True)
        # gated continuation: fire forced at token cont_at (test hook), uninterrupted vs continued (same batch shape)
        at = GC["cont_at"]
        fa = lambda g: len(g) == at                                      # noqa: E731
        U = run([[dataclasses.replace(gr(q, "gsub", "gsub", True, GC["cont_cap"]), key=f"{q}#U")] for q in probe],
                cfgs, fire_at=fa)
        Vc = run([[dataclasses.replace(cont_row(S, q, "gsub", tk(U, q, "gsub")[:at], GC["cont_cap"]), temp=0.0,
                                       key=f"{q}#V")] for q in probe], cfgs, fire_at=fa)
        rows = [C32.tail_parity(tk(U, q, "gsub")[at:], tk(Vc, q, "gsub")[at:], U[f"{q}#gsub"]["finish_reason"],
                                Vc[f"{q}#gsub"]["finish_reason"]) for q in probe]
        first = float(np.mean([r["first_ok"] for r in rows]))
        rep["checks"]["gated_cont"] = dict(rows=rows, first_frac=first, ok=bool(first >= GC["min_first"] - 1e-9),
                                           fire_ok=bool(all(Vc[f"{q}#gsub"].get("lv_fire") == at for q in probe)),
                                           rule="first continued token equal on >= 2/3 probes; later drift logged")
        rep["checks"]["gated_cont"]["ok"] = bool(rep["checks"]["gated_cont"]["ok"] and rep["checks"]["gated_cont"]["fire_ok"])
        print(f"LOOPVEC_GATED_CONT first {first:.2f} first_diff {[r['first_diff'] for r in rows]}", flush=True)
        # forced rows: dart_budget's builders carry prefix + </think>
        DB = dart()
        kf = GC["forced_k"]
        Fr = run([[dataclasses.replace(forced_row(S, q, tk(R1, q, "plain"), kf, kf + 1 + GC["forced_ans"]),
                                       temp=0.0, key=f"{q}#F")]
                  for q in probe if len(tk(R1, q, "plain")) >= kf and LC.THINK_END not in tk(R1, q, "plain")[:kf]], {},
                 hooked=False)
        fbad = []
        for k_, r in Fr.items():
            q = k_.split("#")[0]
            try:
                DB.D.check_forced(dict(r, k=kf), kf)
            except ValueError as ex:
                fbad.append(str(ex)[:120])
            if list(r["token_ids"][:kf]) != tk(R1, q, "plain")[:kf] or r["token_ids"][kf] != LC.THINK_END:
                fbad.append(f"{q}: prefix / </think> not carried")
        rep["checks"]["forced_rows"] = dict(n=len(Fr), bad=fbad, ok=bool(Fr and not fbad))
        gc.collect()
        mx.clear_cache()
        # (3) memfit at full 32k length: the pinned plan (val / test) with the steer on every row, and the unpinned
        # fit plan (review S4: parks allowed there; its peak under parking is measured, never assumed)
        rep["checks"]["memfit_pinned"] = memfit_leg(S, a, p, probe, dict(push=dict(cfgs["push"], alpha=0.1)), "push",
                                                    pinned=True)
        rep["checks"]["memfit_unpinned"] = memfit_leg(S, a, plan_unpinned(S, ga, pm, LC.CAP), probe, {}, None,
                                                      pinned=False, n=GC["unpinned_rows"])
    rep["ok"] = bool(all(x["ok"] is True for x in rep["checks"].values()))
    M32.json_bools(rep)
    pth = os.path.join(out_dir(a.out_root), "gpu_check.json")
    os.makedirs(os.path.dirname(pth), exist_ok=True)
    SMM.archive(pth)
    K.write_json(pth, rep)
    for k_, x in rep["checks"].items():
        print(f"LOOPVEC_GPU {k_} ok {x['ok']}", flush=True)
    print(f"LOOPVEC_GPU_DONE ok {rep['ok']}", flush=True)
    if not rep["ok"]:
        fail(f"gpu_check failed ({pth})")


def memfit_leg(S, a, p: dict, probe, cfgs: Dict[str, dict], lv: Optional[str], pinned: bool,
               n: Optional[int] = None) -> dict:
    """n rows (default: the plan's R) of the plan's full L, synthetic re-admitted rows of L - 128 tokens + 128 decode
    steps, stop ids off; pinned: the loop vector active on every row, R rows must all be live (peak_rows == R), no
    park / restart; unpinned: parks allowed (exact), no error / restart. Polled footprint <= --memfit-pass, spike
    gate; measured prefill / decode rates."""
    import gc
    import bc_mlx as M
    import sm_mlx as SM
    mx = S.b.mx
    R, Lr = int(p["max_rows"]), int(p["proof"]["L"])
    n = int(n or R)
    src = list(S.prompt(probe[0], True))
    rows_m = []
    for i in range(n):
        pr = src[i % len(src):] + src[:i % len(src)]
        t = (pr * ((Lr - 128) // len(pr) + 1))[:Lr - 128]
        b0 = cfg_row(S, probe[i % len(probe)], lv, LC.CAP) if pinned else eon_row(S, probe[i % len(probe)], LC.CAP)
        np_ = len(b0.tokens)
        t = list(b0.tokens) + t[np_:]
        rows_m.append([M.RowSpec(**{**b0.__dict__, "key": f"mem{i}|on", "group": f"mem{i}", "tokens": t,
                                    "n_prompt": np_, "cap": Lr - np_,
                                    "resume": dict(n_dec=len(t) - np_, push_k=len(t) - np_, n_forced=0)})])
    label = f"memfit/loopvec_{'pinned' if pinned else 'unpinned'}"
    e = make_engine(S, p, label, cfgs)
    e.stop = set()
    M.reset_peak(mx)
    err = None
    with LF.gap_poll(SM, mx, 0.25) as fp, LP.layer_eval(True), live_text(e):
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
    if pinned and st.get("peak_rows") != R:
        failed.append(f"peak_rows {st.get('peak_rows')} != {R}")
    if st.get("restarts", 0) or (pinned and st.get("parks", 0)):
        failed.append(f"restarts {st.get('restarts')} parks {st.get('parks')} (the plan allows none)")
    out = dict(ok=bool(not failed), failed=failed, error=err, rows=n, L=Lr, plan=p, memline=ml, pinned=pinned,
               peak_footprint_gib=fp.peak_gib, mlx_peak_gib=None if mpk is None else round(mpk, 3),
               spike_gib=meas["spike_gib"], nonmlx_gib=round(non, 3), peak_rows=st.get("peak_rows"),
               restarts=st.get("restarts"), parks=st.get("parks"),
               prefill_tok_s=round(pt["tok"] / max(pt["s"], 1e-9), 1), decode_tok_s=round(st["decode_tokens"] / dec_s, 1))
    print(memline_str(ml), flush=True)
    print(f"LOOPVEC_MEMFIT {label} rows {n} x {Lr} budget {p['kv_budget']} fail {p['kv_fail_token_rows']} peak_gib "
          f"{fp.peak_gib} spike {spk} parks {st.get('parks')} decode_tok_s {out['decode_tok_s']} ok={not failed}"
          + (f" failed {failed}" if failed else ""), flush=True)
    del e
    gc.collect()
    mx.clear_cache()
    return out


def memline_str(m: dict) -> str:
    return C32.memline_str(m).replace("M32_MEMLINE", "LOOPVEC_MEMLINE", 1)


# ------------------------------------------------------------------------------------------------------ key / plan
def step_key(S, a, ma, fr, D):
    print(f"LOOPVEC_KEY {lv_code()} {S.dcode} {check_key(S, a)} {settings_hash(a)}", flush=True)


def step_plan(S, a, ma, fr, D, sp):
    """CPU: the pinned splits == a re-derivation from the data; stop ids from the model's files; the source rows; the
    detector on them (counts only); the plans; the memory line; the GPU-h estimate."""
    T = LC_T()
    tr = T.load_items(K.TASK, ma.math_train, "fitval")
    lev = {}
    with open(ma.math_train) as f:
        for i, line in enumerate(x for x in f if x.strip()):
            r = json.loads(line)
            s = str(r.get("level", "")).replace("Level", "").strip()
            lev[f"fitval:{i}"] = int(s) if s.isdigit() else None
    te = T.load_items(K.TASK, ma.math500, "test")
    with open(ma.ids_file) as f:
        probe = json.load(f)["probe50"]
    re_ = LC.make_splits(tr, lev, [it["id"] for it in te] + list(probe), [it["question"] for it in te])
    if re_["fit"] != sp["fit"] or re_["val"] != sp["val"]:
        fail("splits.json differs from its re-derivation from the pinned data")
    LC.check_splits(sp, [it["id"] for it in te], probe)
    print(f"LOOPVEC_SPLITS fit {len(sp['fit'])} {sp['fit_sha1'][:12]} val {len(sp['val'])} {sp['val_sha1'][:12]} "
          f"(disjoint from MATH-500 and probe50; level mix {sp['fit_per_level']} / {sp['val_per_level']})", flush=True)
    print(f"LOOPVEC_STOP {json.dumps(verify_stop_ids(S))}", flush=True)
    var, R16 = M32.rows16(S, D)
    ids = S.ids("test")
    f16 = {q: LC.first_fire(R16[q]["token_ids"]) for q in ids}
    fd = sorted(f for f in f16.values() if f is not None)
    print(f"LOOPVEC_SRC16 ids {len(ids)} fired {len(fd)} median_fire {fd[len(fd) // 2] if fd else None} closed "
          f"{sum(R16[q].get('think_closed') is True for q in ids)} capped {sum(bool(R16[q].get('cap_hit')) for q in ids)}",
          flush=True)
    del R16
    try:
        spec = M32.spec32(S, D, var, LC.CAP)
        st32 = M32.read_store(a.m32_out_root, spec)
        print(f"LOOPVEC_SRC32 {len([q for q in ids if q in st32])}/{len(ids)} rows in "
              f"{os.path.basename(M32.store_path(a.m32_out_root, spec))} (test needs all)", flush=True)
    except SystemExit as ex:
        print(f"LOOPVEC_SRC32 unreadable: {ex}", flush=True)
    ga = M08S.gate_args(ma, 1)
    st = settings(a)
    pu = plan_unpinned(S, ga, pmax_all(S), st["cap"])
    say_plan(pu, "fit/lv_fit (unpinned)", a.chunk)
    pp = plan_pinned(S, ga, pmax_all(S), LC.CAP)
    say_plan(pp, "val+test (pinned)", a.chunk)
    print(memline_str(C32.memline(pp)), flush=True)
    cf = grid_of(a)
    nf = sum(not c["gated"] for c in cf) + (1 if st["extra_proj"] else 0)
    for k, v in LC.gpu_h(n_grid_full=nf, n_grid_gated=sum(c["gated"] for c in cf), topup=bool(st["k_topup"]),
                         val_forced=st["val_forced"]).items():
        print(f"LOOPVEC_GPU_H {k}: {v['lo']}-{v['hi']} h ({v['basis']})", flush=True)
    probs = [f"fit plan: {x}" for x in pu["problems"]] + [f"pinned plan: {x}" for x in pp["problems"]]
    if probs:
        fail("plan: " + "; ".join(probs))
    print(f"LOOPVEC_PLAN_OK grid {[c['name'] for c in cf]}" + (" + proj at the better-LOQO layer (chosen at fit_vec)"
                                                               if st["extra_proj"] else "")
          + f" K {st['k']} (top-up to {st['k_topup']} if the matched hard set < {st['topup_below']})", flush=True)


# ------------------------------------------------------------------------------------------------------ smoke / main
def step_smoke(S, a, ma, fr, D, sp):
    if os.path.abspath(a.smoke_out_root) in (os.path.abspath(a.out_root), os.path.abspath(a.m08_out_root),
                                             os.path.abspath(a.m32_out_root)):
        fail("smoke out-root must differ from the main, math500_08b and m08_32k out-roots")
    a._main_root = a.out_root
    gc_gate(S, a)
    a.smoke = True
    a.allow_rekey = True                                   # smoke: its own root, its own keys (as m08 / m08_32k)
    root = a.smoke_out_root
    step_fit_sample(S, a, ma, fr, D, root)
    step_fit_vec(S, a, ma, fr, D, root)
    step_val_grid(S, a, ma, fr, D, root)
    step_test(S, a, ma, fr, D, root)
    step_report(S, a, ma, fr, D, root)
    print("LOOPVEC_SMOKE_DONE", flush=True)


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    for f_, fn in (("--fit-layers", csv_ints), ("--grid-layers", csv_ints), ("--modes", csv_strs),
                   ("--strengths", csv_strs)):
        if not fn(getattr(a, f_[2:].replace("-", "_"))):
            fail(f"{f_} is empty")
    if not set(csv_ints(a.grid_layers)) <= set(csv_ints(a.fit_layers)):
        fail("--grid-layers must be fitted (a subset of --fit-layers)")
    grid_of(a)
    if a.smoke and a.step != "smoke":
        fail("--smoke is internal to --step smoke")
    S, ma, fr, D, sp = state(a)
    D_GLOBAL[0] = D
    S.cpu_only = a.step in CPU_STEPS
    if a.step == "key":
        step_key(S, a, ma, fr, D)
    elif a.step == "plan":
        step_plan(S, a, ma, fr, D, sp)
    elif a.step == "smoke":
        step_smoke(S, a, ma, fr, D, sp)
    elif a.step == "gpu_check":
        step_gpu_check(S, a, ma, fr, D)
    else:
        a._main_root = a.out_root
        dict(fit_sample=step_fit_sample, fit_vec=step_fit_vec, val_grid=step_val_grid, test=step_test,
             report=step_report)[a.step](S, a, ma, fr, D, a.out_root)
    return 0


sys.modules.setdefault("loopvec", sys.modules[__name__])

if __name__ == "__main__":
    sys.exit(main())
