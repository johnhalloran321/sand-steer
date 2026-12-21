"""think_tf: teacher-forced rank diagnostic for think_steer (Chen et al., arXiv 2611.33468, "step 2b"; research/
paper_2611.33468.md section 8). Question: at the answer positions where the thinking-ON answer diverges from what the
thinking-OFF model would say, is the thinking-on token already near the top of the thinking-off distribution
(a re-ranking that a small residual / logit shift could buy), or far down (new computation)?

Per (model, task), after that pair's step 0 (outputs/think_steer/<model>/<task>[_<tag>]/gens/test_{on,off}.jsonl):
  main      the thinking-ON visible answer (generated ids after the closing </think> / <channel|>) is teacher-forced
            under the thinking-OFF generation prompt, rendered exactly as step 0 rendered it (think_steer.convs +
            prompt_mode(b, False, off_prefill) + chat_tokens; the step-0 n_prompt is checked per item), in one forward
            pass (KV cache, logits per chunk), no generation. LFM2.5: the Thinking checkpoint's answer under the
            Instruct checkpoint (the OFF model and its tokenizer); the two tokenizers are compared first.
  self      control: the thinking-OFF model's own sampled step-0 answer (all generated ids) under its own prompt.
            Expect a high top-1 share (it was sampled from this distribution; < 1 only through sampling).
  shuffled  floor: item pi(i)'s thinking-on answer under item i's off prompt (pi = a seeded derangement).
At every forced position: rank of the forced token in the off next-token distribution (0 = top-1; ties broken by
lower token id, the argmax convention, so rank 0 <=> the off top-1 IS the forced token), its log-prob, the off
top-1 id and its log-prob. Divergence position = off top-1 != forced token (rank > 0).

Answer alignment (main / shuffled): the off prompt of think_tag templates already ends with the template's own
post-</think> ids S (Qwen3 / Qwen3.5: "\\n\\n"). If the on answer starts with S, S is not forced twice
(align "suffix"); else leading whitespace-only ids are dropped (align "ws_strip"; the off prompt supplies the
whitespace); else the ids are forced as they are (align "direct"). Shares are reported.

Output: <pair dir>/tf.json (summaries per condition x subset, bootstrap CIs over items, the pre-registered verdict),
<pair dir>/tf/<condition>.jsonl (per-item, per-position records; resumable by item), one TF_REPORT line, and
<out_root>/<model>/report.md (a table over every task's tf.json of that model).

--tf-split fit (reviewer, user-approved 2026-12-02): the same pass on the FIT split's thinking-on traces (stage 1's
gens/fit_on.jsonl), for per-position agreement from training data (test-split tf data must not drive selection).
Writes ONLY <pair dir>/tf_fit.json and tf_fit/ (never tf/ or report.md). Without gens/fit_off.jsonl the self control
and the correctness-crossed subsets are skipped (subsets: all / on_right / on_wrong); the off prompt rendering is then
checked against the fit thinking-on prompt length instead. The pre-registered verdict is defined on test only: a fit
run records verdict "not applicable (fit split)" and prints a TF_FIT_REPORT line.

Pre-registered heuristic (README, fixed before any run): on the KEY subset (thinking-on right, thinking-off wrong at
the matched cap) and the main condition, if the share of divergence tokens inside the off top-5 is < 0.90 the
verdict is "single-layer delta unlikely", else "re-ranking regime"; "insufficient data" below 10 key items or 30
key divergence tokens; "borderline" is added when the 95% CI contains 0.90. Controls are reported with the verdict
(controls_ok: self top-1 share >= 0.60 and main all-items div-top-5 share > shuffled).

Memory: rows are bucketed by length (rows x max length <= --tf-tok-budget, <= --tf-max-rows); each batch is prefilled
through a KV cache without the LM head up to the first scored position, then run in chunks of
--tf-logit-tokens / rows positions whose logits are reduced on the device to (rank, log-prob, top-1, top-1 log-prob);
full logits never leave a chunk. A pre-flight estimate (weights + KV + activations + logit temporaries) per batch must
stay <= --tf-mem-budget-gb (default 10.0 = the think_steer stage's memguard cap 12 GiB - 1.25 margin - slack); a batch
over budget is split, then its chunk shrunk, else THINK_TF_MEM_FAIL. Measured peak per batch: TF_MEM lines.

    python scripts/think/think_tf.py --model qwen3-1.7b --task gsm8k \\
        --fit-data data/think/gsm8k/train.jsonl --test-data data/think/gsm8k/test.jsonl [the step-0 args]
(the think_steer arguments must be the ones step 0 ran with: config.json is validated, never rewritten.)
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as T            # noqa: E402
import think_core as C       # noqa: E402
import think_steer as TS     # noqa: E402

TF_VERSION = 1
CONDITIONS = ("main", "self", "shuffled")
SUBSETS = ("all", "key", "both_right", "rest")
TOPK = (1, 2, 5, 10)
DIV_K = (1, 2, 5, 10)                          # div top-1 is 0 by definition; reported for completeness
RANK_BINS = ((0, 0), (1, 1), (2, 4), (5, 9), (10, 99), (100, 999), (1000, None))
HEURISTIC = dict(subset="key", condition="main", k=5, threshold=0.90, min_items=10, min_div=30)
SELF_MIN_TOP1 = 0.60
GIB = 1024 ** 3
LOGIT_BYTES = 20                               # bf16 + fp32 logits + compare / where temporaries per vocab entry
OVERHEAD = int(1.0 * GIB)                      # incl. the MLX buffer cache (MLXBackend caps it at 1 GiB)
PREFILL_CHUNK = 2048
PROBES = ("The answer is \\boxed{42}.", "</think>", "  12,345.6 + x^2 = \\frac{1}{2}\n\n", "Ünïcödé — ∑ π")


# ------------------------------------------------------------------------------------------------------------- args
def build_parser() -> argparse.ArgumentParser:
    ap = TS.build_parser()                     # the step-0 arguments (config.json must match them)
    ap.description = __doc__
    g = ap.add_argument_group("think_tf")
    g.add_argument("--tf-conditions", default="main,self,shuffled")
    g.add_argument("--tf-max-answer", type=int, default=0, help="forced answer tokens per row (0 = the matched cap)")
    g.add_argument("--tf-tok-budget", type=int, default=8192, help="rows x max length per batch")
    g.add_argument("--tf-logit-tokens", type=int, default=512, help="rows x positions per LM-head chunk")
    g.add_argument("--tf-max-rows", type=int, default=16)
    g.add_argument("--tf-mem-budget-gb", type=float, default=10.0, help="pre-flight MLX estimate cap per batch")
    g.add_argument("--tf-shuffle-seed", type=int, default=0)
    g.add_argument("--tf-n-boot", type=int, default=2000)
    g.add_argument("--tf-verify-full", type=int, default=0,
                   help="recompute the first K main rows by one full no-cache forward and report agreement")
    g.add_argument("--tf-tag", default="", help="separate output (tf_<tag>.json, tf_<tag>/)")
    g.add_argument("--tf-split", choices=("test", "fit"), default="test",
                   help="test (default: the step-0 pass) or fit (stage 1's fit thinking-on traces -> tf_fit.json / "
                        "tf_fit/ only; see the module docstring)")
    g.add_argument("--cross-tokenizer", choices=("strict", "retokenize"), default="strict",
                   help="cross-checkpoint pairs whose tokenizers differ: strict = fail (default); retokenize = "
                        "decode with the on tokenizer, re-encode with the off one (flagged per row)")
    return ap


def tf_split(a) -> str:
    return getattr(a, "tf_split", "test") or "test"


def tf_name(a) -> str:
    return "tf" + ("_fit" if tf_split(a) == "fit" else "") + (f"_{a.tf_tag}" if a.tf_tag else "")


# ------------------------------------------------------------------------------------------------------------ setup
def load_ctx(a) -> TS.Ctx:
    """think_steer.setup without any write: the config must equal step 0's config.json (refused otherwise), the split
    is step 0's splits.json, and both step-0 stores must be complete."""
    data_sha = {"fit": T.file_sha1(a.fit_data), "test": T.file_sha1(a.test_data)}
    if a.exclude_data:
        data_sha["exclude"] = T.file_sha1(a.exclude_data)
    cfg = TS.make_config(a, data_sha)
    out = TS.out_dir(a)
    cp = os.path.join(out, "config.json")
    if not os.path.exists(cp):
        raise SystemExit(f"THINK_TF_FAIL no step-0 run at {out} (config.json missing)")
    C.check_or_init_config(cp, TS.gen_config(cfg), write=False)
    sp = tf_split(a)
    need = (("step0.json", "splits.json", os.path.join("gens", "test_on.jsonl"), os.path.join("gens", "test_off.jsonl"))
            if sp == "test" else ("step0.json", "splits.json", os.path.join("gens", "fit_on.jsonl")))
    for f in need:
        if not os.path.exists(os.path.join(out, f)):
            raise SystemExit(f"THINK_TF_FAIL {'step 0' if sp == 'test' else 'stage 1 (fit)'} incomplete: "
                             f"{os.path.join(out, f)} missing")
    splits = json.load(open(os.path.join(out, "splits.json")))
    if sp == "test":
        items = {it["id"]: it for it in T.load_items(a.task, a.test_data, "test")}
    else:
        items = {it["id"]: it for it in T.load_items(a.task, a.fit_data, "fitval")}
    miss = [i for i in splits[sp] if i not in items]
    if miss:
        raise SystemExit(f"THINK_TF_FAIL {len(miss)} {sp} ids not in --{sp}-data (e.g. {miss[:3]})")
    return TS.Ctx(a, cfg, out, items, splits)


def step0_stores(ctx: TS.Ctx) -> Tuple[C.RecordStore, Optional[C.RecordStore]]:
    """(on, off) stores of the split; for fit, off is None when gens/fit_off.jsonl does not exist."""
    sp = tf_split(ctx.a)
    on = TS._open(ctx, sp, "on")
    off = (TS._open(ctx, sp, "off") if sp == "test" or os.path.exists(ctx.p("gens", f"{sp}_off.jsonl")) else None)
    for name, st in (("on", on), ("off", off)):
        if st is None:
            continue
        miss = [i for i in ctx.splits[sp] if (i, 0) not in st.records]
        if miss:
            raise SystemExit(f"THINK_TF_FAIL {sp}_{name} lacks {len(miss)} items ({'step 0' if sp == 'test' else 'stage 1'}"
                             " unfinished)")
    return on, off


def view_at(r: dict, cap: int) -> dict:
    return {**r, **r["caps"][str(cap)]} if str(cap) in r.get("caps", {}) else r


def subsets(ctx: TS.Ctx, on: C.RecordStore, off: C.RecordStore) -> Dict[str, set]:
    """By correctness at the matched cap (the step-0 gate's cells), sample 0."""
    cm = ctx.cap_m
    ids = ctx.splits[tf_split(ctx.a)]
    on_ok = {i for i in ids if view_at(on.records[(i, 0)], cm)["correct"]}
    if off is None:                    # fit without thinking-off generations: no correctness-crossed subsets
        return dict(all=set(ids), on_right=on_ok, on_wrong=set(ids) - on_ok)
    off_ok = {i for i in ids if view_at(off.records[(i, 0)], cm)["correct"]}
    key = on_ok - off_ok
    both = on_ok & off_ok
    return dict(all=set(ids), key=key, both_right=both, rest=set(ids) - key - both)


# ------------------------------------------------------------------------------------------------- tokenizers
def tok_vocab(tok) -> Optional[dict]:
    gv = getattr(tok, "get_vocab", None)
    return dict(gv()) if callable(gv) else None


def tokenizer_fingerprint(tok) -> dict:
    v = tok_vocab(tok)
    fp = dict(vocab_size=None if v is None else len(v),
              vocab_sha1=None if v is None else hashlib.sha1(C.canon(sorted(v.items())).encode()).hexdigest()[:12],
              probes=[list(tok.encode(p, add_special_tokens=False)) for p in PROBES])
    return fp


def compare_tokenizers(on_tok, off_tok) -> dict:
    """identical: same vocabulary (token -> id) AND the same ids for every probe text; else mismatch (details)."""
    a, b = tokenizer_fingerprint(on_tok), tokenizer_fingerprint(off_tok)
    va, vb = tok_vocab(on_tok), tok_vocab(off_tok)
    probes_eq = a["probes"] == b["probes"]
    if va is None or vb is None:
        status = "probe_only_match" if probes_eq else "mismatch"
        n_diff = None
    else:
        n_diff = len(set(va.items()) ^ set(vb.items()))
        status = "identical" if (n_diff == 0 and probes_eq) else "mismatch"
    return dict(status=status, on=a, off=b, n_vocab_entries_differing=n_diff, probes_equal=probes_eq)


def _hf_tokenizer(repo: str):
    """The thinking-on checkpoint's tokenizer only (no weights), from the local HF cache (step 0 downloaded it)."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    p = repo if os.path.isdir(repo) else snapshot_download(repo, local_files_only=True)
    return AutoTokenizer.from_pretrained(p)


# ----------------------------------------------------------------------------------------------- answers / rows
def off_suffix(off_prompt: Sequence[int], style_off) -> List[int]:
    """Template ids after the off prompt's last end-of-thinking tag (Qwen3 / Qwen3.5 / MiniCPM5 "\\n\\n"); [] if none."""
    e = getattr(style_off, "end_id", None)
    if style_off is None or style_off.name != "think_tag" or e is None or e < 0 or e not in off_prompt:
        return []
    off = list(off_prompt)
    j = len(off) - 1 - off[::-1].index(e)
    return off[j + 1:]


def align_answer(rest: Sequence[int], suffix: Sequence[int], is_ws: Callable[[int], bool]) -> Tuple[List[int], str]:
    rest = list(rest)
    if suffix and rest[:len(suffix)] == list(suffix):
        return rest[len(suffix):], "suffix"
    n = 0
    while n < len(rest) and is_ws(rest[n]):
        n += 1
    return rest[n:], ("ws_strip" if n else "direct")


def on_answer(rec: dict, end_id: int, suffix: Sequence[int], is_ws, retok=None) -> Tuple[Optional[List[int]], dict]:
    """The thinking-on VISIBLE answer of a step-0 record: ids after the first closing tag (think_end, as step 0
    split them), aligned to the off prompt. `retok(ids) -> ids` maps on-tokenizer ids to off-tokenizer ids
    (cross-checkpoint retokenize mode)."""
    if not rec.get("think_closed"):
        return None, dict(excluded="no_closed_trace")
    ids, k = list(rec["token_ids"]), int(rec["think_end"])
    if k >= len(ids) or ids[k] != end_id:
        raise SystemExit(f"THINK_TF_FAIL {rec['id']}: token_ids[think_end={k}] is not the end-of-thinking id {end_id} "
                         "(step-0 split and this tokenizer disagree)")
    rest = ids[k + 1:]
    info = {}
    if retok is not None:
        rest = retok(rest)
        info["retokenized"] = True
    ans, al = align_answer(rest, suffix, is_ws)
    if not ans:
        return None, dict(excluded="empty_answer", align=al)
    return ans, dict(info, align=al)


def derangement(ids: Sequence[str], seed: int) -> Dict[str, str]:
    """i -> pi(i): a seeded cyclic shift of a seeded permutation (no fixed point for >= 2 ids)."""
    ids = sorted(ids)
    if len(ids) < 2:
        return {}
    p = [ids[j] for j in np.random.default_rng(seed).permutation(len(ids))]
    return {p[k]: p[(k + 1) % len(p)] for k in range(len(p))}


# ------------------------------------------------------------------------------------------------ rank statistics
def np_stats(logits: np.ndarray, tgt: np.ndarray):
    """(B, c, V) logits, (B, c) targets -> rank, log-prob, top-1 id, top-1 log-prob (each (B, c)). rank = #logits
    above the target + #equal logits at a LOWER id (so rank 0 <=> top1 == target; top1 = lowest id among maxima)."""
    lg = np.asarray(logits, np.float64)
    V = lg.shape[-1]
    t = np.take_along_axis(lg, tgt[..., None], axis=-1)
    m = lg.max(-1, keepdims=True)
    lse = m + np.log(np.exp(lg - m).sum(-1, keepdims=True))
    ar = np.arange(V)
    rank = (lg > t).sum(-1) + ((lg == t) & (ar < tgt[..., None])).sum(-1)
    top1 = np.where(lg == m, ar, V).min(-1)
    return rank.astype(np.int64), (t - lse)[..., 0], top1.astype(np.int64), (m - lse)[..., 0]


def mx_stats(mx, logits, tgt):
    """np_stats on the device (MLX); only (B, c) results leave it."""
    lg = logits.astype(mx.float32)
    V = lg.shape[-1]
    tg = tgt[..., None]
    t = mx.take_along_axis(lg, tg, axis=-1)
    m = mx.max(lg, axis=-1, keepdims=True)
    lse = mx.logsumexp(lg, axis=-1, keepdims=True)
    ar = mx.arange(V, dtype=mx.int32)
    rank = mx.sum(lg > t, axis=-1) + mx.sum(mx.logical_and(lg == t, ar < tg), axis=-1)
    top1 = mx.min(mx.where(lg == m, ar, V), axis=-1)
    out = (rank, (t - lse)[..., 0], top1, (m - lse)[..., 0])
    mx.eval(*out)
    return tuple(np.array(x) for x in out)


class NumpyOps:
    """Reference / test ops: `logit_fn(prefix ids) -> (V,)` next-token logits of a causal toy model."""

    def __init__(self, logit_fn, vocab: int):
        self.f, self.vocab = logit_fn, vocab
        self.calls = {"prefix": 0, "logits": 0, "full": 0, "rows": 0}

    def new_state(self, B):
        return [[] for _ in range(B)]

    def prefix(self, state, toks):
        self.calls["prefix"] += 1
        for r, row in enumerate(np.asarray(toks)):
            state[r].extend(int(x) for x in row)

    def logits(self, state, toks):
        self.calls["logits"] += 1
        toks = np.asarray(toks)
        out = np.zeros(toks.shape + (self.vocab,), np.float32)
        for r, row in enumerate(toks):
            for c, x in enumerate(row):
                state[r].append(int(x))
                out[r, c] = self.f(state[r])
        return out

    def full_logits(self, seq):
        self.calls["full"] += 1
        return np.stack([self.f(list(seq[:p + 1])) for p in range(len(seq))])[None]

    def stats(self, logits, tgt):
        return np_stats(logits, np.asarray(tgt))

    def done(self):
        pass


class MLXOps:
    """MLXBackend: unsteered forwards of b.lm on a fresh prompt cache per batch (make_prompt_cache, as
    MLXBackend._prefill_cache). Prefix chunks stop after the LAST decoder layer (the backend's capture hook raises
    _StopForward once that layer has run and updated its cache), so no LM head runs over prompt positions: mlx_vlm's
    qwen3 LanguageModel swallows logits_to_keep in **kwargs and would return full-vocab logits. Scored chunks are
    reduced on the device by mx_stats."""

    def __init__(self, b, make_cache=None):
        import mlx.core as mx
        self.b, self.mx = b, mx
        if make_cache is None:
            from mlx_vlm.models.cache import make_prompt_cache as make_cache
        self.make_cache = make_cache
        self.vocab = None

    def new_state(self, B):
        self.b._clear_controls()
        return self.make_cache(self.b.lm)

    def _eval_cache(self, cache):
        self.mx.eval([c.state for c in cache])

    def prefix(self, cache, toks):
        from steering.backends import mlx_backend as MB
        last = self.b.num_layers - 1
        self.b._control(last).capture = {"store": {}, "idx": last, "stop": True}
        try:
            self.b.lm(self.mx.array(np.asarray(toks, np.int32)), cache=cache)
        except MB._StopForward:
            pass
        finally:
            self.b._clear_controls()
        self._eval_cache(cache)

    def logits(self, cache, toks):
        o = self.b.lm(self.mx.array(np.asarray(toks, np.int32)), cache=cache)
        return o.logits if hasattr(o, "logits") else o

    def full_logits(self, seq):
        o = self.b.lm(self.mx.array(np.asarray([list(seq)], np.int32)))
        return o.logits if hasattr(o, "logits") else o

    def stats(self, logits, tgt):
        return mx_stats(self.mx, logits, self.mx.array(np.asarray(tgt, np.int32)))

    def done(self):
        self.mx.clear_cache()


def teacher_force(ops, seqs: Sequence[Sequence[int]], starts: Sequence[int], ns: Sequence[int], chunk: int,
                  pad: int = 0) -> List[dict]:
    """One right-padded batch: row r forces seqs[r][starts[r] + 1 : starts[r] + 1 + ns[r]]; the prediction for
    target j is read at position starts[r] + j (starts[r] = last prompt position = the answer start). Causal
    attention: right padding never changes the real positions. Positions < min(starts) are prefilled without logits,
    the rest go through the LM head `chunk` positions at a time."""
    B = len(seqs)
    L = max(len(s) for s in seqs)
    toks = np.full((B, L), pad, np.int64)
    for r, s in enumerate(seqs):
        toks[r, :len(s)] = s
        if starts[r] + ns[r] + 1 > len(s) or ns[r] < 1:
            raise ValueError(f"row {r}: start {starts[r]} + {ns[r]} targets exceeds length {len(s)}")
    end = max(starts[r] + ns[r] for r in range(B))         # last input position whose prediction is used (+1)
    lo = min(starts)
    st = ops.new_state(B)
    for s in range(0, lo, PREFILL_CHUNK):
        ops.prefix(st, toks[:, s:min(s + PREFILL_CHUNK, lo)])
    res = {k: np.full((B, L), -1, np.float64 if k.endswith("lp") else np.int64) for k in ("rank", "lp", "top1", "top1_lp")}
    for s in range(lo, end, max(1, chunk)):
        e = min(s + max(1, chunk), end)
        lg = ops.logits(st, toks[:, s:e])
        tg = toks[:, s + 1:e + 1]
        rk, lp, t1, t1lp = ops.stats(lg, tg)
        res["rank"][:, s:e], res["lp"][:, s:e], res["top1"][:, s:e], res["top1_lp"][:, s:e] = rk, lp, t1, t1lp
        del lg
    ops.done()
    out = []
    for r in range(B):
        a, b = starts[r], starts[r] + ns[r]
        out.append(dict(targets=[int(x) for x in toks[r, a + 1:b + 1]], rank=[int(x) for x in res["rank"][r, a:b]],
                        lp=[round(float(x), 4) for x in res["lp"][r, a:b]], top1=[int(x) for x in res["top1"][r, a:b]],
                        top1_lp=[round(float(x), 4) for x in res["top1_lp"][r, a:b]]))
    return out


VERIFY_MAX_LEN = 2048


def verify_full(ops, seq: Sequence[int], start: int, n: int, got: dict, chunk: int = 512) -> Optional[dict]:
    """Recompute one row by a single full no-cache forward; agreement with the chunked/cached result. The stats run
    on slices of <= `chunk` positions (bounded temporaries); rows longer than VERIFY_MAX_LEN are skipped (None):
    the (1, L, V) logits of one full forward are not budgeted."""
    if len(seq) > VERIFY_MAX_LEN:
        return None
    lg = ops.full_logits(seq)
    tg = np.asarray([list(seq[start + 1:start + 1 + n])])
    parts = [ops.stats(lg[:, start + j:start + min(n, j + chunk)], tg[:, j:min(n, j + chunk)])
             for j in range(0, n, max(1, chunk))]
    del lg
    rk, lp, t1 = (np.concatenate([p_[k][0] for p_ in parts]) for k in (0, 1, 2))
    return dict(n=int(n), rank_agree=float(np.mean(rk == np.asarray(got["rank"]))),
                top1_agree=float(np.mean(t1 == np.asarray(got["top1"]))),
                max_abs_lp_diff=float(np.max(np.abs(lp - np.asarray(got["lp"])))))


# ------------------------------------------------------------------------------------------------------ memory
def model_mem_info(b) -> dict:
    """Bytes for the pre-flight estimate: loaded weights, KV per token (every layer counted as full attention:
    an over-estimate for Qwen3.5 / LFM2 hybrids), activations per in-flight token, vocabulary."""
    cfg = getattr(b.model.config, "text_config", None) or b.model.config
    get = (lambda k: cfg.get(k)) if isinstance(cfg, dict) else (lambda k: getattr(cfg, k, None))
    hid = int(get("hidden_size") or b.hidden_size)
    nl = int(get("num_hidden_layers") or b.num_layers)
    heads = int(get("num_attention_heads") or 1)
    kvh = int(get("num_key_value_heads") or heads)
    hd = int(get("head_dim") or max(1, hid // heads))
    inter = int(get("intermediate_size") or 4 * hid)
    vocab = int(get("vocab_size") or 0)
    from mlx.utils import tree_flatten
    w = int(sum(v.nbytes for _, v in tree_flatten(b.model.parameters())))
    return dict(weights=w, kv_per_token=2 * nl * kvh * hd * 2, act_per_token=(8 * hid + 3 * inter) * 4,
                vocab=vocab)


def estimate_bytes(mi: dict, rows: int, L: int, chunk: int) -> int:
    inflight = rows * min(max(chunk, 1), L)
    return int(mi["weights"] + rows * L * mi["kv_per_token"] + max(inflight, min(L, PREFILL_CHUNK) * rows) *
               mi["act_per_token"] + inflight * mi["vocab"] * LOGIT_BYTES + OVERHEAD)


def plan_batches(lengths: Sequence[int], tok_budget: int, max_rows: int, logit_tokens: int, mi: dict,
                 budget_bytes: int) -> List[dict]:
    """Length-sorted (descending) greedy packing under rows x max length <= tok_budget and <= max_rows; a batch
    whose estimate exceeds budget_bytes is split in halves, a single row then gets a smaller chunk (>= 16), else
    THINK_TF_MEM_FAIL."""
    order = sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i))
    groups, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > max_rows or int(lengths[cur[0]]) * (len(cur) + 1) > tok_budget):
            groups.append(cur)
            cur = []
        cur.append(i)
    if cur:
        groups.append(cur)
    out, stack = [], list(reversed(groups))
    while stack:
        g = stack.pop()
        L = int(lengths[g[0]])
        chunk = max(1, logit_tokens // len(g))
        est = estimate_bytes(mi, len(g), L, chunk)
        if est > budget_bytes and len(g) > 1:
            h = len(g) // 2
            stack += [g[h:], g[:h]]
            continue
        while est > budget_bytes and chunk > 16:
            chunk = max(16, chunk // 2)
            est = estimate_bytes(mi, len(g), L, chunk)
        if est > budget_bytes:
            raise SystemExit(f"THINK_TF_MEM_FAIL one row of length {L} needs ~{est / GIB:.2f} GiB > budget "
                             f"{budget_bytes / GIB:.2f} GiB (lower --tf-max-answer)")
        out.append(dict(idx=g, L=L, chunk=chunk, est=est))
    return out


# --------------------------------------------------------------------------------------------------- summaries
def ratio_ci(num, den, n_boot: int, seed: int = 0) -> dict:
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() <= 0:
        return dict(est=None, lo=None, hi=None)
    est = float(num.sum() / den.sum())
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    d = den[idx].sum(1)
    ok = d > 0
    r = num[idx].sum(1)[ok] / d[ok]
    if len(r) == 0:
        return dict(est=est, lo=None, hi=None)
    lo, hi = np.quantile(r, [0.025, 0.975])
    return dict(est=est, lo=float(lo), hi=float(hi))


def _dist(x) -> Optional[dict]:
    x = np.asarray(x, float)
    if len(x) == 0:
        return None
    return dict(n=int(len(x)), mean=float(x.mean()), median=float(np.median(x)), q10=float(np.quantile(x, 0.1)),
                q90=float(np.quantile(x, 0.9)))


def _hist(r: np.ndarray) -> Dict[str, dict]:
    out = {}
    for lo, hi in RANK_BINS:
        m = (r >= lo) & (True if hi is None else (r <= hi))
        c = int(np.sum(m))
        out[f"{lo}" if lo == hi else (f"{lo}+" if hi is None else f"{lo}-{hi}")] = dict(
            n=c, share=float(c / len(r)) if len(r) else None)
    return out


def summarize_rows(rows: Sequence[dict], n_boot: int, seed: int = 0) -> dict:
    rows = [r for r in rows if not r.get("excluded")]
    if not rows:
        return dict(n_items=0, n_positions=0, n_div=0)
    R = [np.asarray(r["rank"], np.int64) for r in rows]
    n = np.array([len(x) for x in R])
    top = {k: np.array([(x < k).sum() for x in R]) for k in TOPK}
    nd = np.array([(x > 0).sum() for x in R])
    dtop = {k: np.array([((x > 0) & (x < k)).sum() for x in R]) for k in DIV_K}
    allr = np.concatenate(R)
    divr = allr[allr > 0]
    lp = np.concatenate([np.asarray(r["lp"], float) for r in rows])
    first = [int(x[x > 0][0]) for x in R if (x > 0).any()]
    first1 = [int(x[1:][x[1:] > 0][0]) for x in R if (x[1:] > 0).any()]
    # exact top ties (bf16 logits): rank > 0 only by the lower-id tie-break; log-probs equal (stored rounded to 1e-4)
    tied = [(np.asarray(r["rank"]) > 0) & (np.asarray(r["lp"]) == np.asarray(r.get("top1_lp", r["lp"])))
            for r in rows]
    ndt = np.array([t.sum() for t in tied])
    dtop_u = {k: np.array([((x > 0) & (x < k) & ~t).sum() for x, t in zip(R, tied)]) for k in DIV_K}
    out = dict(n_items=len(R), n_positions=int(n.sum()), n_div=int(nd.sum()),
               top_share={str(k): ratio_ci(top[k], n, n_boot, seed) for k in TOPK},
               div_top_share={str(k): ratio_ci(dtop[k], nd, n_boot, seed) for k in DIV_K},
               rank_hist_all=_hist(allr), rank_hist_div=_hist(divr),
               div_rank_quantiles=None if len(divr) == 0 else
               {q: float(np.quantile(divr, float(q) / 100)) for q in ("50", "90", "99")},
               mean_lp=float(lp.mean()), mean_lp_div=float(lp[allr > 0].mean()) if len(divr) else None,
               per_item_top1=_dist(top[1] / np.maximum(n, 1)),
               per_item_div_top5=_dist([dtop[5][j] / nd[j] for j in range(len(R)) if nd[j] > 0]),
               first_div=dict(n_items_with_div=len(first),
                              share_top5=float(np.mean(np.asarray(first) < 5)) if first else None,
                              median_rank=float(np.median(first)) if first else None,
                              after_pos0_share_top5=float(np.mean(np.asarray(first1) < 5)) if first1 else None),
               n_div_tied_top=int(ndt.sum()),
               div_top_share_untied={str(k): ratio_ci(dtop_u[k], nd - ndt, n_boot, seed) for k in DIV_K},
               align={k: int(sum(r.get("align") == k for r in rows)) for k in ("suffix", "ws_strip", "direct")},
               n_truncated=int(sum(bool(r.get("truncated")) for r in rows)),
               n_retokenized=int(sum(bool(r.get("retokenized")) for r in rows)))
    return out


def verdict(summ: dict) -> dict:
    h = HEURISTIC
    k = summ[h["condition"]][h["subset"]]
    st = (k.get("div_top_share") or {}).get(str(h["k"]), {})
    est, lo, hi = st.get("est"), st.get("lo"), st.get("hi")
    if k.get("n_items", 0) < h["min_items"] or k.get("n_div", 0) < h["min_div"] or est is None:
        v = "insufficient data"
    else:
        v = "single-layer delta unlikely" if est < h["threshold"] else "re-ranking regime"
    border = bool(lo is not None and hi is not None and lo <= h["threshold"] <= hi and v != "insufficient data")
    eu = ((k.get("div_top_share_untied") or {}).get(str(h["k"])) or {}).get("est")
    tie_sensitive = bool(v != "insufficient data" and eu is not None and (eu < h["threshold"]) != (est < h["threshold"]))
    ctl = {}
    s1 = summ.get("self", {}).get("all", {}).get("top_share", {}).get("1", {}).get("est")
    ma = summ.get("main", {}).get("all", {}).get("div_top_share", {}).get("5", {}).get("est")
    sh = summ.get("shuffled", {}).get("all", {}).get("div_top_share", {}).get("5", {}).get("est")
    ctl["self_top1"] = s1
    ctl["self_ok"] = None if s1 is None else bool(s1 >= SELF_MIN_TOP1)
    ctl["main_vs_shuffled_div_top5"] = [ma, sh]
    ctl["shuffled_ok"] = None if (ma is None or sh is None) else bool(ma > sh)
    known = [x for x in (ctl["self_ok"], ctl["shuffled_ok"]) if x is not None]
    ctl["controls_ok"] = bool(known and all(known)) if len(known) == 2 else None
    return dict(verdict=v, borderline=border, tie_sensitive=tie_sensitive, key_div_top5_untied=eu,
                key_div_top5=dict(est=est, lo=lo, hi=hi), heuristic=h,
                n_key_items=k.get("n_items", 0), n_key_div=k.get("n_div", 0), controls=ctl)


def _f(x, nd=3):
    return "NA" if x is None else f"{x:.{nd}f}"


def report_line(model: str, task: str, res: dict) -> str:
    s, v = res["summaries"], res["verdict"]
    km, am = s["main"]["key"], s["main"]["all"]

    def ci(d):
        return f"{_f(d.get('est'))}[{_f(d.get('lo'))},{_f(d.get('hi'))}]"

    parts = [f"TF_REPORT {model} {task}",
             f"key: items={km['n_items']} pos={km['n_positions']} top1={ci(km.get('top_share', {}).get('1', {}))} "
             f"div={km['n_div']} div_top5={ci(km.get('div_top_share', {}).get('5', {}))}",
             f"all: top1={ci(am.get('top_share', {}).get('1', {}))} div_top5={ci(am.get('div_top_share', {}).get('5', {}))}"]
    if "self" in s:
        parts.append(f"self top1={_f(s['self']['all'].get('top_share', {}).get('1', {}).get('est'))}")
    if "shuffled" in s:
        parts.append(f"shuffled top1={_f(s['shuffled']['all'].get('top_share', {}).get('1', {}).get('est'))} "
                     f"div_top5={_f(s['shuffled']['all'].get('div_top_share', {}).get('5', {}).get('est'))}")
    parts.append(f"verdict={v['verdict'].replace(' ', '_')}{'(borderline)' if v['borderline'] else ''}"
                 f"{'(tie-sensitive)' if v.get('tie_sensitive') else ''} "
                 f"controls_ok={v['controls']['controls_ok']}")
    return " | ".join(parts)


def write_model_report(out_root: str, model: str) -> str:
    """<out_root>/<model>/report.md: one table over every tf*.json of this model (one row per task x condition x
    subset), then the verdict per task."""
    paths = sorted(glob.glob(os.path.join(out_root, model, "*", "tf*.json")))
    lines = [f"# think_tf: teacher-forced rank diagnostic, {model}", "",
             "Rank of the thinking-on token in the thinking-off next-token distribution (0 = top-1). div = positions "
             "where the off top-1 differs. CIs: 95% item bootstrap. Pre-registered: key-subset main div-in-top-5 "
             "< 0.90 -> 'single-layer delta unlikely', else 're-ranking regime'.", "",
             "| run | condition | subset | items | positions | top-1 same [CI] | div tokens | div in top-2 | "
             "div in top-5 [CI] | div in top-10 | first div in top-5 | median div rank | per-item top-1 (median) | "
             "mean log-prob |", "|" + "---|" * 14]
    verdicts = []
    for p in paths:
        res = json.load(open(p))
        if res.get("split", "test") != "test":      # fit runs (tf_fit*.json) are not part of the test report
            continue
        run = os.path.relpath(p, os.path.join(out_root, model))
        for cond, subs in res["summaries"].items():
            for sub, d in subs.items():
                if not d.get("n_items"):
                    lines.append(f"| {run} | {cond} | {sub} | 0 | | | | | | | | | | |")
                    continue
                t1, d5 = d["top_share"]["1"], d["div_top_share"]["5"]
                q = d.get("div_rank_quantiles") or {}
                lines.append(
                    f"| {run} | {cond} | {sub} | {d['n_items']} | {d['n_positions']} | {_f(t1['est'])} "
                    f"[{_f(t1['lo'])}, {_f(t1['hi'])}] | {d['n_div']} | {_f(d['div_top_share']['2']['est'])} | "
                    f"{_f(d5['est'])} [{_f(d5['lo'])}, {_f(d5['hi'])}] | {_f(d['div_top_share']['10']['est'])} | "
                    f"{_f(d['first_div']['share_top5'])} | {_f(q.get('50'), 0)} | "
                    f"{_f((d.get('per_item_top1') or {}).get('median'))} | {_f(d['mean_lp'])} |")
        v = res["verdict"]
        verdicts.append(f"* {run}: **{v['verdict']}**{' (borderline)' if v['borderline'] else ''}"
                        f"{' (tie-sensitive)' if v.get('tie_sensitive') else ''}; key div-in-top-5 "
                        f"{_f(v['key_div_top5']['est'])} [{_f(v['key_div_top5']['lo'])}, {_f(v['key_div_top5']['hi'])}]"
                        f" on {v['n_key_items']} items / {v['n_key_div']} divergences; controls_ok="
                        f"{v['controls']['controls_ok']} (self top-1 {_f(v['controls']['self_top1'])}); tokenizer "
                        f"{(res.get('tokenizer') or {}).get('status')}; excluded {res.get('excluded')}")
    lines += ["", "## Verdicts", ""] + verdicts + [""]
    path = os.path.join(out_root, model, "report.md")
    _atomic_text(path, "\n".join(lines))
    return path


def _atomic_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------- main
def store_spec(ctx: TS.Ctx, a, cond: str) -> dict:
    sp = dict(split="fit") if tf_split(a) == "fit" else {}          # test specs unchanged (existing runs resume)
    return dict(tf_version=TF_VERSION, condition=cond, config=ctx.gen_hash, max_answer=max_answer(ctx, a),
                cross_tokenizer=a.cross_tokenizer, shuffle_seed=a.tf_shuffle_seed if cond == "shuffled" else None, **sp)


def max_answer(ctx: TS.Ctx, a) -> int:
    return int(a.tf_max_answer) if a.tf_max_answer and a.tf_max_answer > 0 else int(ctx.cap_m)


def build_rows(ctx: TS.Ctx, a, b, on: C.RecordStore, off: Optional[C.RecordStore], conds: Sequence[str], on_tok=None) -> dict:
    """{cond: {prompt item id: row}}; a row is either {excluded: reason} or (prompt, ans, src, align, ...)."""
    tok = b.tokenizer
    style_off = TS.style_for(ctx, False)
    cross = TS.is_cross(ctx.cfg["model"])
    cap = max_answer(ctx, a)
    info = dict(cross=cross)
    retok = None
    if cross:
        cmp_ = compare_tokenizers(on_tok, tok)
        info["tokenizer"] = cmp_
        print(f"THINK_TF_TOKENIZER {ctx.cfg['model']} status={cmp_['status']} vocab on/off "
              f"{cmp_['on']['vocab_size']}/{cmp_['off']['vocab_size']} differing={cmp_['n_vocab_entries_differing']} "
              f"probes_equal={cmp_['probes_equal']}", flush=True)
        if cmp_["status"] != "identical":
            if a.cross_tokenizer != "retokenize":
                raise SystemExit(f"THINK_TF_FAIL {ctx.cfg['model']}: the thinking-on and thinking-off tokenizers differ "
                                 f"({cmp_['status']}); pass --cross-tokenizer retokenize to decode/re-encode (flagged)")
            print("THINK_TF_TOKENIZER retokenize: on answers are decoded with the on tokenizer and re-encoded with the "
                  "off tokenizer", flush=True)
            retok = lambda ids: list(tok.encode(on_tok.decode(ids, skip_special_tokens=False),   # noqa: E731
                                                add_special_tokens=False))
        end_id = on_tok.convert_tokens_to_ids("</think>")
    else:
        info["tokenizer"] = dict(status="same_checkpoint")
        end_id = ctx.style.end_id
    ws_cache: Dict[int, bool] = {}

    def is_ws(i):
        if i not in ws_cache:
            ws_cache[i] = tok.decode([i], skip_special_tokens=False).strip() == ""
        return ws_cache[i]

    ids = ctx.splits[tf_split(a)]
    prompts = {}
    for i in ids:
        cv = TS.convs(ctx, [i], thinking_on=False)[0]
        with TS.prompt_mode(b, False, ctx.off_prefill):
            p = list(b.chat_tokens(cv))
        if off is not None:
            n0 = off.records[(i, 0)]["n_prompt"]
            if n0 is not None and int(n0) != len(p):
                raise SystemExit(f"THINK_TF_FAIL {i}: off prompt has {len(p)} tokens here but {n0} in step 0 (the "
                                 "prompt rendering differs from step 0)")
        elif not cross:                # no off reference (fit): the same question renders like stage 1's on prompt
            with TS.prompt_mode(b, True, ()):
                pon = list(b.chat_tokens(TS.convs(ctx, [i], thinking_on=True)[0]))
            n0 = on.records[(i, 0)].get("n_prompt")
            if n0 is not None and int(n0) != len(pon):
                raise SystemExit(f"THINK_TF_FAIL {i}: on prompt has {len(pon)} tokens here but {n0} in stage 1 (the "
                                 "prompt rendering differs)")
        prompts[i] = p
    suffix = off_suffix(prompts[ids[0]], style_off) if ids else []
    answers, ainfo = {}, {}
    for i in ids:
        if not view_at(on.records[(i, 0)], ctx.cap_m).get("think_closed"):
            ainfo[i] = dict(excluded="not_closed_at_matched_cap" if on.records[(i, 0)].get("think_closed")
                            else "no_closed_trace")
            continue
        ans, inf = on_answer(on.records[(i, 0)], end_id, suffix, is_ws, retok)
        ainfo[i] = inf
        if ans is not None:
            answers[i] = ans
    info["off_suffix"] = suffix
    rows: Dict[str, Dict[str, dict]] = {}

    def mk(i, src, ans, extra):
        tr = len(ans) > cap
        ans = ans[:cap]
        return dict(id=i, src=src, prompt=prompts[i], ans=list(ans), truncated=tr, **extra)

    for cond in conds:
        rc = {}
        if cond == "main":
            for i in ids:
                rc[i] = (mk(i, i, answers[i], {k: v for k, v in ainfo[i].items() if k != "excluded"})
                         if i in answers else dict(id=i, excluded=ainfo[i]["excluded"]))
        elif cond == "self":
            if off is None:
                raise SystemExit("THINK_TF_FAIL self needs the split's thinking-off store")
            for i in ids:
                own = list(off.records[(i, 0)]["token_ids"])
                rc[i] = mk(i, i, own, dict(align="own")) if own else dict(id=i, excluded="empty_answer")
        elif cond == "shuffled":
            pi = derangement(list(answers), a.tf_shuffle_seed)
            for i in ids:
                rc[i] = (mk(i, pi[i], answers[pi[i]], {k: v for k, v in ainfo[pi[i]].items() if k != "excluded"})
                         if i in pi else dict(id=i, excluded="no_partner" if i in answers else ainfo[i]["excluded"]))
        rows[cond] = rc
    return dict(rows=rows, info=info)


def run_condition(ops, store: C.RecordStore, rows: Dict[str, dict], a, mi: Optional[dict], b=None,
                  verify: int = 0) -> dict:
    todo = [i for i in rows if (i, 0) not in store.records]
    excl = [dict(id=i, sample=0, excluded=rows[i]["excluded"]) for i in todo if rows[i].get("excluded")]
    if excl:
        store.append(excl)
    live = [i for i in todo if not rows[i].get("excluded")]
    stats = dict(n_scored=0, peak_mb=None, batches=0, verify=[])
    if not live:
        return stats
    seqs = [rows[i]["prompt"] + rows[i]["ans"] for i in live]
    lens = [len(s) for s in seqs]
    budget = int(a.tf_mem_budget_gb * GIB)
    if mi is None:                     # stub ops (tests): no weights; only the packing rules apply
        mi = dict(weights=0, kv_per_token=0, act_per_token=0, vocab=0)
    plan = plan_batches(lens, a.tf_tok_budget, a.tf_max_rows, a.tf_logit_tokens, mi, budget)
    big = max(plan, key=lambda p: p["est"])
    print(f"TF_PLAN batches={len(plan)} rows={sum(len(p['idx']) for p in plan)} max_est={big['est'] / GIB:.2f}GiB "
          f"(rows {len(big['idx'])} x L {big['L']}, chunk {big['chunk']}) budget={a.tf_mem_budget_gb}GiB", flush=True)
    pad = getattr(getattr(b, "tokenizer", None), "pad_token_id", None) or 0
    t0 = time.time()
    for bi, p in enumerate(plan):
        ids_b = [live[j] for j in p["idx"]]
        if b is not None and hasattr(b, "reset_peak_memory"):
            b.reset_peak_memory()
        outs = teacher_force(ops, [seqs[j] for j in p["idx"]], [len(rows[i]["prompt"]) - 1 for i in ids_b],
                             [len(rows[i]["ans"]) for i in ids_b], p["chunk"], pad)
        pk = b.peak_memory_mb() if (b is not None and hasattr(b, "peak_memory_mb")) else None
        recs = []
        for i, o in zip(ids_b, outs):
            r = rows[i]
            recs.append(dict(id=i, sample=0, src=r["src"], n_prompt=len(r["prompt"]), n_ans=len(r["ans"]),
                             align=r.get("align"), truncated=bool(r.get("truncated")),
                             retokenized=bool(r.get("retokenized")), **o))
        if verify > 0 and len(stats["verify"]) < verify:
            if hasattr(b, "reset_peak_memory"):
                b.reset_peak_memory()
            for i, o in zip(ids_b, outs):
                if len(stats["verify"]) >= verify:
                    break
                v = verify_full(ops, rows[i]["prompt"] + rows[i]["ans"], len(rows[i]["prompt"]) - 1,
                                len(rows[i]["ans"]), o, p["chunk"])
                if v is None:
                    print(f"TF_VERIFY_FULL {i} skipped (length > {VERIFY_MAX_LEN})", flush=True)
                    continue
                vp = b.peak_memory_mb() if hasattr(b, "peak_memory_mb") else None
                v["peak_mb"] = vp
                stats["verify"].append(dict(id=i, **v))
                print(f"TF_VERIFY_FULL {i} rank_agree={v['rank_agree']:.4f} top1_agree={v['top1_agree']:.4f} "
                      f"max_abs_lp_diff={v['max_abs_lp_diff']:.4f}", flush=True)
        store.append(recs)
        stats["n_scored"] += len(recs)
        stats["batches"] += 1
        if pk is not None:
            stats["peak_mb"] = max(stats["peak_mb"] or 0.0, float(pk))
        tok = sum(len(seqs[j]) for j in p["idx"])
        print(f"TF_MEM batch {bi + 1}/{len(plan)} rows={len(ids_b)} L={p['L']} chunk={p['chunk']} "
              f"est={p['est'] / GIB:.2f}GiB peak={'NA' if pk is None else f'{pk / 1024:.2f}GiB'} tokens={tok} "
              f"{time.time() - t0:.0f}s", flush=True)
    return stats


def main(argv=None, backend=None, on_tokenizer=None, ops=None) -> int:
    """Tests pass `backend` (a fake; for a cross-checkpoint model the OFF checkpoint), `on_tokenizer` and `ops`."""
    a = build_parser().parse_args(argv)
    conds = [c for c in a.tf_conditions.split(",") if c]
    if not conds or any(c not in CONDITIONS for c in conds) or "main" not in conds:
        raise SystemExit(f"THINK_TF_FAIL --tf-conditions must include main, from {CONDITIONS}")
    ctx = load_ctx(a)
    on, off = step0_stores(ctx)
    sp = tf_split(a)
    if off is None and "self" in conds:
        conds = [c for c in conds if c != "self"]
        print(f"TF_SKIP self: no gens/{sp}_off.jsonl (no thinking-off generations for the {sp} split)", flush=True)
    name = tf_name(a)
    paths = {c: ctx.p(name, f"{c}.jsonl") for c in conds}
    # a store file is created only once its rows are built (a refused run, e.g. a tokenizer mismatch, leaves none)
    stores = {c: C.RecordStore(paths[c], store_spec(ctx, a, c)) for c in conds if os.path.exists(paths[c])}
    keys = [(i, 0) for i in ctx.splits[sp]]
    pending = any(c not in stores or stores[c].missing(keys) for c in conds)
    info_path = ctx.p(name, "info.json")
    run_stats = {}
    if pending:
        if backend is not None:
            if TS.is_cross(a.model):
                TS.attach_cross(ctx, backend, False)
            else:
                TS.attach(ctx, backend)
            b = backend
        else:
            b = TS.load_backend(ctx, thinking_on=False)
        on_tok = None
        if TS.is_cross(a.model):
            on_tok = on_tokenizer if on_tokenizer is not None else _hf_tokenizer(ctx.cfg["repos"]["on"])
        built = build_rows(ctx, a, b, on, off, conds, on_tok)
        for c in conds:
            if c not in stores:
                stores[c] = C.RecordStore(paths[c], store_spec(ctx, a, c))
        C.atomic_write_json(info_path, built["info"])
        if ops is None:
            ops = MLXOps(b)
            mi = model_mem_info(b)
        else:
            mi = None
        for c in conds:
            run_stats[c] = run_condition(ops, stores[c], built["rows"][c], a, mi, b,
                                         a.tf_verify_full if c == "main" else 0)
    else:
        print(f"TF_RESUME all {len(conds)} conditions complete; no model loaded", flush=True)
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    sub = subsets(ctx, on, off)
    summ, excluded = {}, {}
    for c in conds:
        recs = [stores[c].records[k] for k in keys]
        summ[c] = {s: summarize_rows([r for r in recs if r["id"] in sub[s]], a.tf_n_boot) for s in sub}
        excluded[c] = {}
        for r in recs:
            if r.get("excluded"):
                excluded[c][r["excluded"]] = excluded[c].get(r["excluded"], 0) + 1
    res = dict(tf_version=TF_VERSION, model=a.model, task=a.task, config=ctx.gen_hash, matched_cap=ctx.cap_m,
               max_answer=max_answer(ctx, a), conditions=conds, n_test=len(keys),
               subset_sizes={s: len(v) for s, v in sub.items()}, tokenizer=info.get("tokenizer"),
               off_suffix=info.get("off_suffix"), summaries=summ, excluded=excluded, run=run_stats)
    if sp == "test":
        res["verdict"] = verdict(summ)
        C.atomic_write_json(ctx.p(f"{name}.json"), res)
        line = report_line(a.model, a.task + (f"_{a.tag}" if a.tag else ""), res)
        print(line, flush=True)
        rp = write_model_report(a.out_root, a.model)
        print(f"TF_MODEL_REPORT {rp}", flush=True)
    else:
        res.update(split=sp, n_test=None, n_items=len(keys), off_store=off is not None,
                   verdict=dict(verdict="not applicable (fit split)", note="the pre-registered verdict is defined "
                                "on the test split only"))
        C.atomic_write_json(ctx.p(f"{name}.json"), res)
        am = summ["main"]["all"]
        t1 = (am.get("top_share") or {}).get("1", {})
        d5 = (am.get("div_top_share") or {}).get("5", {})
        print(f"TF_FIT_REPORT {a.model} {a.task}{f'_{a.tag}' if a.tag else ''} | split={sp} items={am.get('n_items')} "
              f"pos={am.get('n_positions')} top1={_f(t1.get('est'))}[{_f(t1.get('lo'))},{_f(t1.get('hi'))}] "
              f"div={am.get('n_div')} div_top5={_f(d5.get('est'))} | conditions={','.join(conds)} | "
              f"subsets={ {s: len(v) for s, v in sub.items()} } | out={ctx.p(name + '.json')}", flush=True)
    print("THINK_TF_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
