"""Length-ordered, per-chunk-batched thinking-off generation for think_steer.run_arm (stage `length_batching`; OPT-IN,
default OFF: with no --length-batch-* flag run_arm never imports this module and behaves byte-identically).

Why: an MLX batch KV cache holds every active row at the longest active row's length, and a chunk finishes with its
slowest row. Sorting a run's rows by PREDICTED length before cutting chunks makes chunks length-homogeneous, so the
chunks predicted short can run at the large "short" batch (16 for Qwen3-1.7B) and only the predicted-long chunks need
the cap-sized persisted batch (6).

Predictor (ordering and batch sizing ONLY; never used for selection, scoring or any reported number):
  "on_answer"  per item, the thinking-on VISIBLE-ANSWER length (n_answer) of the think_steer pair's saved
               gens/<split>_on.jsonl; an item whose thinking-on row hit the cap or never closed its thinking block has
               no visible answer (n_answer 0) and is predicted LONG (+inf), not short. GSM8K / Qwen3-1.7B Spearman with
               the thinking-off length: 0.695 test (2 +inf rows excluded), 0.671 val (prompt length: 0.50 / 0.57).
               think_followups' val runs also read the extra-val asset <pair>/<extra-val-dir>/gens/val250_on.jsonl.
  "prompt_len" fallback when that file is missing or lacks any of the run's items: the thinking-off generation
               prompt's token count (what the backend already sorts by inside a chunk). The source is logged.
Threshold (FIT/VAL only, never test): t = the q-quantile (--length-short-quantile, default 0.75) of the same
predictor over the pair's fit + val items (fit_on.jsonl + val_on.jsonl for on_answer; their prompt lengths for
prompt_len). Rows with predictor <= t are "short", the rest (and every +inf) "long". Test ids are asserted absent.

Partition (fixed per run, independent of what is already stored, so a resume rebuilds it exactly): all rows sorted
ascending by (predictor, original position); the short rows cut into ceil(n / chunk_rows) balanced chunks (at most
chunk_rows rows each, so no small tail chunk), then the long rows (their own chunks, never mixed with short rows). SHORTEST FIRST: the queues' memory-abort retry is sticky (batch 4 for
every later job), so the short chunks are banked at the big batch before the risky long chunks run; an abort in a long
chunk loses only that chunk (rows are stored per chunk) and the retry re-runs only the long chunks at 4.
Seeds: chunk k of this partition gets think_steer._chunk_seed(gen_seed, arm, split + "|lb", k) (its own namespace),
so a row's random draws differ from an unordered run (accepted by the user); temperature, top-p/k, penalties, cap
and stop tokens are untouched. Stored rows are keyed by (id, sample) and the arm spec is unchanged, so ordered and
unordered chunks may mix in one store (resume in either direction) without duplicates or a spec mismatch.

Per-chunk batch (base = the batch run_arm would use for the whole call today):
  short chunk  max(S, base) only for a TEST run whose reference val run is clean in the short regime (short_ok:
               the same setting's val store, else the pair's val_off; no cap hit / loop, max <= 0.25 x cap); S = --length-short-batch, else --off-test-batch-short (think_steer), else
               --test-big-batch (think_followups); no S -> base. NOT applied when base <= --length-retry-batch (4:
               every queue's memory-abort batch, so a retry never runs a big batch), nor on a val run without the
               loop gate active (ungated broken arms loop in every length regime).
  long chunk   min(base, L), L = --length-long-batch, else --off-completion-batch-size (think_steer's persisted 6).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_Q = 0.75
DEFAULT_RETRY = 4
MIN_THRESHOLD_ROWS = 50
INF = math.inf


ON_FIELDS = ("n_answer", "cap_hit", "think_closed")
REF_FIELDS = ("n_gen", "cap_hit", "loop")


def _read_rows(path: str, fields: Sequence[str] = ON_FIELDS) -> Dict[str, List[dict]]:
    """Read-only parse of a think_steer RecordStore file -> {id: [record fields]}. A torn final line is skipped (the
    store does the same); any other unreadable line fails loudly."""
    out: Dict[str, List[dict]] = {}
    with open(path) as f:
        lines = f.read().split("\n")
    for k, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            if k >= len(lines) - 2:
                break
            raise SystemExit(f"LENGTH_BATCH_FAIL unreadable line {k + 1} in {path}")
        if "header" in o:
            continue
        out.setdefault(str(o["id"]), []).append({k: o.get(k) for k in fields})
    return out


def on_answer_pred(rows: Sequence[dict]) -> float:
    """Predicted thinking-off length of one item from its thinking-on rows: mean visible-answer length; +inf (long)
    when any sample hit the cap or never closed its thinking block (no visible answer to measure)."""
    vals = []
    for r in rows:
        if r.get("cap_hit") or not r.get("think_closed") or r.get("n_answer") is None:
            return INF
        vals.append(float(r["n_answer"]))
    return float(np.mean(vals)) if vals else INF


_CACHE: Dict[tuple, dict] = {}


def _on_file(path: str) -> Optional[Dict[str, float]]:
    if not os.path.exists(path):
        return None
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size)
    if key not in _CACHE:
        _CACHE[key] = {i: on_answer_pred(r) for i, r in _read_rows(path).items()}
    return _CACHE[key]


def pred_dirs(ctx, out_dir_fn: Callable) -> List[str]:
    """Where <split>_on.jsonl may live: --length-pred-dir, the run's own gens dir (think_steer), the think_steer pair's
    gens dir (think_edit / think_followups write elsewhere)."""
    a = ctx.a
    c = []
    if getattr(a, "length_pred_dir", None):
        c.append(a.length_pred_dir)
    c.append(ctx.p("gens"))
    try:
        c.append(os.path.join(out_dir_fn(a), "gens"))
    except Exception:          # a namespace without the pair's arguments (unit tests)
        pass
    seen, out = set(), []
    for d in c:
        k = os.path.abspath(d)
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def quantile(vals: Sequence[float], q: float) -> float:
    v = np.asarray([x for x in vals if np.isfinite(x)], dtype=np.float64)
    if v.size < MIN_THRESHOLD_ROWS:
        raise ValueError(f"{v.size} finite fit/val predictor values (< {MIN_THRESHOLD_ROWS})")
    return float(np.quantile(v, q))


def threshold_ids(splits: dict) -> List[str]:
    """Fit + val ids (the only ids a threshold may be computed from); refuses any overlap with test."""
    ids = list(splits.get("fit", [])) + list(splits.get("val", []))
    bad = set(ids) & set(splits.get("test", []))
    if bad:
        raise SystemExit(f"LENGTH_BATCH_FAIL {len(bad)} fit/val ids are also test ids")
    return ids


def predictor(ctx, split: str, item_ids: Sequence[str], prompt_lens: Callable[[Sequence[str]], List[int]],
              out_dir_fn: Callable, q: float) -> dict:
    """-> dict(source, pred {id: value}, threshold, q, dir, basis). on_answer when the split's thinking-on file covers
    every item AND the fit/val thinking-on files give a threshold; else prompt_len for everything (one scale only)."""
    uniq = list(dict.fromkeys(item_ids))
    tids = threshold_ids(ctx.splits)
    why = []
    for d in pred_dirs(ctx, out_dir_fn):
        p = _on_file(os.path.join(d, f"{split}_on.jsonl"))
        if p is None:
            continue
        ex = getattr(ctx.a, "extra_val_dir", None)
        if split == "val" and ex:                  # think_followups' val = the pair's 150 + its extra-val asset
            e = _on_file(os.path.join(os.path.dirname(os.path.abspath(d)), ex, "gens", "val250_on.jsonl"))
            if e:
                p = dict(e, **p)
        miss = [i for i in uniq if i not in p]
        if miss:
            why.append(f"{d}: {split}_on lacks {len(miss)} of {len(uniq)} items")
            continue
        vals = []
        vpred = {}
        for s_ in ("fit", "val"):
            f = _on_file(os.path.join(d, f"{s_}_on.jsonl"))
            if f is not None:
                vals += [f[i] for i in ctx.splits.get(s_, []) if i in f]
                if s_ == "val":
                    vpred = {i: f[i] for i in ctx.splits.get("val", []) if i in f}
        try:
            t = quantile(vals, q)
        except ValueError as e:
            why.append(f"{d}: threshold: {e}")
            continue
        return dict(source="on_answer", pred={i: p[i] for i in uniq}, threshold=t, q=q, dir=d,
                    n_threshold=int(sum(np.isfinite(vals))), n_inf_dropped=int(sum(not np.isfinite(v) for v in vals)),
                    val_pred=vpred, basis="; ".join(why) or "ok")
    why = why or [f"no {split}_on.jsonl in {pred_dirs(ctx, out_dir_fn)}"]
    need = list(dict.fromkeys(list(uniq) + tids))
    lens = dict(zip(need, prompt_lens(need)))
    try:
        t = quantile([lens[i] for i in tids], q)
    except ValueError as e:
        raise SystemExit(f"LENGTH_BATCH_FAIL no threshold for {split} (prompt_len fallback: {e}; {'; '.join(why)})")
    return dict(source="prompt_len", pred={i: float(lens[i]) for i in uniq}, threshold=t, q=q, dir=None,
                n_threshold=len(tids), n_inf_dropped=0, val_pred={i: float(lens[i]) for i in ctx.splits.get("val", [])},
                basis="; ".join(why))


def partition(keys: Sequence[Tuple[str, int]], pred: Dict[str, float], threshold: float, R: int) -> List[dict]:
    """Fixed partition of ALL keys: ascending (predictor, original position); short (<= threshold) rows first, then
    long rows; each regime cut into ceil(n / R) chunks of balanced size (<= R rows each). -> [dict(index, regime, keys)]."""
    order = sorted(range(len(keys)), key=lambda j: (pred[keys[j][0]], j))
    short = [keys[j] for j in order if pred[keys[j][0]] <= threshold]
    long_ = [keys[j] for j in order if not pred[keys[j][0]] <= threshold]
    parts = []
    for regime, ks in (("short", short), ("long", long_)):
        k = -(-len(ks) // R)                       # as few chunks as chunk_rows allows, sizes balanced (no 10-row tail)
        for j in range(k):
            lo, hi = (j * len(ks)) // k, ((j + 1) * len(ks)) // k
            parts.append(dict(index=len(parts), regime=regime, keys=list(ks[lo:hi])))
    return parts


def partition_sha(parts: Sequence[dict]) -> str:
    s = json.dumps([[p["regime"], [list(k) for k in p["keys"]]] for p in parts])
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def short_batch_source(a) -> int:
    for k in ("length_short_batch", "off_test_batch_short", "test_big_batch"):
        v = int(getattr(a, k, 0) or 0)
        if v > 0:
            return v
    return 0


def val_reference(ctx, arm: str, out_dir_fn: Callable) -> Optional[str]:
    """The val run that vouches for a TEST run's short batch: the same setting's val store (the run's own gens dir,
    then the pair's), else the pair's unsteered thinking-off val run (settings without a val run: random, fmt)."""
    pair = None
    try:
        pair = os.path.join(out_dir_fn(ctx.a), "gens")
    except Exception:
        pass
    c = [ctx.p("gens", f"val_{arm}.jsonl")] + ([os.path.join(pair, f"val_{arm}.jsonl"),
                                                os.path.join(pair, "val_off.jsonl")] if pair else [])
    return next((x for x in c if os.path.exists(x)), None)


def short_ok(ctx, arm: str, split: str, pr: dict, cap: int, out_dir_fn: Callable) -> Tuple[bool, dict]:
    """May this run's SHORT chunks use the short batch? (audit MUST-FIX, rev 2.) Val runs: yes (chunk_batch then
    requires the loop gate). Test runs: only if the reference val run (val_reference) is clean IN THE SHORT REGIME:
    its rows with predicted length <= threshold (unknown predictions count as short) have no cap hit, no loop and
    max generated tokens <= --off-test-short-frac x cap: today's test_off_batch rule, restricted to short rows."""
    if split != "test":
        return True, dict(ref=None, why="val run (short batch only under the loop gate)")
    path = val_reference(ctx, arm, out_dir_fn)
    frac = float(getattr(ctx.a, "off_test_short_frac", 0.25))
    if path is None:
        return False, dict(ref=None, why="no val reference run: no short batch")
    rows = _read_rows(path, REF_FIELDS)
    vp, t = pr.get("val_pred") or {}, pr["threshold"]
    short = [r for i, rs in rows.items() if not (vp.get(i, -INF) > t) for r in rs]
    n = len(short)
    mx = max((int(r["n_gen"] or 0) for r in short), default=0)
    hits = sum(bool(r.get("cap_hit")) for r in short)
    loops = sum(bool(r.get("loop")) for r in short)
    ok = bool(n and not hits and not loops and mx <= frac * cap)
    info = dict(ref=path, ref_short_rows=n, ref_max_gen=mx, ref_cap_hits=hits, ref_loops=loops, frac=frac, cap=cap,
                why=("reference short rows clean" if ok else
                     f"reference short rows not clean (n {n}, max {mx}, cap hits {hits}, loops {loops}; need max <= "
                     f"{frac * cap:.0f}, none): no short batch"))
    return ok, info


def chunk_batch(regime: str, base: Optional[int], a, split: str, gated: bool,
                short_allowed: bool = True) -> Tuple[Optional[int], str]:
    """The completion batch of one chunk (see the module doc). base None (a backend without a batch knob) -> None."""
    if base is None:
        return None, "backend has no completion batch"
    retry = int(getattr(a, "length_retry_batch", DEFAULT_RETRY))
    if regime == "short":
        S = short_batch_source(a)
        if S <= 0:
            return base, "short chunk; no short batch configured"
        if base <= retry:
            return base, f"short chunk; base {base} <= retry batch {retry}"
        if split == "val" and not gated:
            return base, "short chunk; val run without the loop gate"
        if not short_allowed:
            return base, "short chunk; reference val run not clean in the short regime"
        return max(S, base), f"short chunk at max(short {S}, base {base})"
    L = int(getattr(a, "length_long_batch", 0) or getattr(a, "off_completion_batch_size", 0) or base)
    return min(base, L), f"long chunk at min(base {base}, long {L})"


def is_gated(b) -> bool:
    """loop_gate.loop_gate installs an INSTANCE-level generate for the duration of a gated run."""
    return "generate" in getattr(b, "__dict__", {})


def log_plan(path: str, rec: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
