"""Pure logic for scripts/think/think_steer.py (no model, no MLX): template styles and the answer-start position,
splitting generated ids into thinking / answer, the loop detector, cap derivation, paired bootstrap, the step-0 gate,
step-2 geometry, norm-matched random directions, relative strength, config validation and the resumable record store.

Answer-start position (the same definition for both modes and both model families): the position whose next-token
prediction is the FIRST ANSWER TOKEN. Extraction reads the output of layer L there, and steering with
positions="generated" adds the vector there (the last prompt token of the thinking-off prompt) and at every generated
token.

    style "think_tag" (Qwen3.5; chat_template.jinja):
        off prompt  = P + "<think>\\n\\n</think>\\n\\n"          answer start = its last token ("\\n\\n" after </think>)
        on prompt   = P + "<think>\\n"; the model writes trace + "</think>" + ...
        on sequence = on prompt + generated ids up to and including the first </think> + the off prompt's tokens after
                      its last </think> (the template's own "\\n\\n" ids, not the model's sampled ones), so the last
                      token AND the end-of-thinking token have identical ids in both sequences.
    style "channel" (Gemma-4; chat_template.jinja): thinking on = "<|think|>" at the top of a system turn; the model
        writes "<|channel>thought\\n...<channel|>" then the answer. Thinking off ends the prompt with "<|turn>model\\n"
        and (Gemma-4 model card: E2B/E4B are the exception to the empty-thought-block rule) no thought block.
        gemma_anchor "native" (default): off sequence = the plain off prompt (answer start "\\n" after
            "<|turn>model"); on sequence = on prompt + generated ids up to and including the first <channel|>.
            The two positions carry DIFFERENT token ids (confound recorded as token_identity=False).
        gemma_anchor "empty_channel": every thinking-off prompt (A0, steered arms, oracle, off extraction) gets the
            empty block "<|channel>thought\\n<channel|>" appended; the answer start is then <channel|> in both modes
            (token_identity=True), at the price of a non-default thinking-off condition (a prefilled empty block).
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

GEMMA_ANCHORS = ("native", "empty_channel")
EMPTY_CHANNEL = "<|channel>thought\n<channel|>"


# -------------------------------------------------------------------------------------------------- template styles
@dataclass(frozen=True)
class ThinkStyle:
    name: str                    # "think_tag" | "channel"
    open_id: Optional[int]       # token that opens a thinking block in GENERATED text (Qwen: <think>, Gemma: <|channel>)
    end_id: int                  # token that closes it (Qwen: </think>, Gemma: <channel|>)
    on_prompt_opens: bool        # the thinking-on prompt itself opens the block (Qwen: "...<think>\n")


def detect_style(off_text: str, on_text: str, token_id) -> ThinkStyle:
    """From the rendered thinking-off / thinking-on generation prompts of one dummy conversation. `token_id(str)`
    maps a special-token string to its id (tokenizer.convert_tokens_to_ids)."""
    off_r, on_r = off_text.rstrip(), on_text.rstrip()
    if off_r.endswith("</think>") and on_r.endswith("<think>"):
        # Qwen3.5 / MiniCPM5 ("...<think>\n" vs "...<think>\n\n</think>\n\n"), Granite-4.2 ("...<think>\n" vs
        # "...<think></think>"): the thinking-on prompt itself opens the block
        return ThinkStyle("think_tag", token_id("<think>"), token_id("</think>"), True)
    if off_r.endswith("</think>") and off_text.startswith(on_text) and "<think>" not in on_text[-16:]:
        # Qwen3 ("...assistant\n" vs "...assistant\n<think>\n\n</think>\n\n"): the MODEL opens the block itself
        return ThinkStyle("think_tag", token_id("<think>"), token_id("</think>"), False)
    if "<|think|>" in on_text and "<|think|>" not in off_text:
        return ThinkStyle("channel", token_id("<|channel>"), token_id("<channel|>"), False)
    raise ValueError("unrecognised thinking template (neither Qwen3.5 <think> nor Gemma-4 <|think|>)")


def split_generated(ids: Sequence[int], style: ThinkStyle, thinking_on: bool) -> Dict[str, object]:
    """-> {think_end: index of the closing token or None, n_think, answer_ids, think_closed}. For a thinking-on run of
    style think_tag the block was opened by the prompt, so thinking starts at 0. Otherwise a block counts only if the
    model emits `open_id` itself (thinking tokens emitted in a thinking-off / steered run). Tokens of an unclosed
    block are all thinking and the answer is None (no answer produced)."""
    ids = list(ids)
    if thinking_on and style.on_prompt_opens:
        start = 0
    else:
        start = ids.index(style.open_id) if (style.open_id is not None and style.open_id in ids) else None
        if start is None:
            return dict(think_end=None, n_think=0, answer_ids=ids, think_closed=None, think_start=None)
    end = ids.index(style.end_id, start) if style.end_id in ids[start:] else None
    if end is None:
        return dict(think_end=None, n_think=len(ids) - start, answer_ids=None, think_closed=False, think_start=start)
    return dict(think_end=end, n_think=end + 1 - start, answer_ids=ids[:start] + ids[end + 1:], think_closed=True,
                think_start=start)


def answer_start_sequences(on_prompt: Sequence[int], gen_on: Sequence[int], off_prompt: Sequence[int],
                           style: ThinkStyle) -> Optional[Tuple[List[int], List[int], Dict[str, object]]]:
    """(on_seq, off_seq, info): extraction reads the LAST position of each. `off_prompt` is the exact thinking-off
    generation prompt (incl. any empty_channel prefill), so off_seq == off_prompt and its last token is where
    positions="generated" steering acts. None if the thinking-on run never closed its block (no answer start)."""
    sp = split_generated(gen_on, style, thinking_on=True)
    if not sp["think_closed"]:
        return None
    k = int(sp["think_end"])
    off = list(off_prompt)
    if style.name == "think_tag":
        if style.end_id not in off:
            raise ValueError("think_tag off prompt has no </think>")
        j = len(off) - 1 - off[::-1].index(style.end_id)
        suffix = off[j + 1:]
    else:
        suffix = []
    on_seq = list(on_prompt) + list(gen_on[:k + 1]) + suffix
    tail = len(suffix) + 1
    info = dict(n_on=len(on_seq), n_off=len(off), n_think=int(sp["n_think"]), suffix_len=len(suffix),
                on_last_id=int(on_seq[-1]), off_last_id=int(off[-1]),
                token_identity=bool(on_seq[-tail:] == off[-tail:]))
    return on_seq, off, info


def fmt_prompt_ids(style: ThinkStyle, on_text: str, off_text: str, on_ids: Sequence[int], encode) -> List[int]:
    """Format-control state "fmt": the thinking-ON prompt (same flag) + an EMPTY thinking block (end-of-thinking
    token present, zero trace); its last token is the answer-start position.
        think_tag (Qwen3.5): the template's own empty block is the text the off prompt adds after the on prompt
            (on "...<think>\n", off "...<think>\n\n</think>\n\n"), so fmt TEXT = on text + that block, tokenised
            whole -> on Qwen3.5 this IS the thinking-off prompt (fmt == off; recorded, d_fmt = 0, no extraction).
        channel (Gemma-4): on prompt ids + "<|channel>thought\n<channel|>" (the empty block of the card), so the
            <|think|> system turn is kept and the position is <channel|> as in the on sequence."""
    if style.name == "think_tag":
        if off_text.startswith(on_text):         # Qwen3 / Qwen3.5 / MiniCPM5: fmt == off BY CONSTRUCTION
            return list(encode(on_text + off_text[len(on_text):]))
        if on_text.rstrip().endswith("<think>") and "</think>" in off_text:
            # Granite-4.2: on "...<think>\n", off "...<think></think>": close the on prompt's open block with the
            # template's own end tag (+ whatever the off prompt has after it): fmt = "...<think>\n</think>", which
            # differs from off by the "\n" inside the block (d_fmt measures that one-token difference)
            return list(encode(on_text + off_text[off_text.rindex("</think>"):]))
        raise ValueError("think_tag: cannot build the format-control prompt from these templates")
    return list(on_ids) + list(encode(EMPTY_CHANNEL))


# ------------------------------------------------------------------------------------------------------ loop detector
def loop_stats(ids: Sequence[int], n: int = 20, window: int = 4096, min_repeats: int = 4) -> Dict[str, object]:
    """Repeated n-gram detector ANCHORED AT THE TAIL: loop = the final n-gram (the last `n` generated ids) occurs at
    least `min_repeats` times in the last `window` ids, i.e. the generation is still repeating when it stops (a
    period-p loop of length >= (min_repeats-1)*p + n triggers it; an early repeat that the model left does not).
    Also reported: the max count of any n-gram in the window and the fraction of repeated n-grams."""
    t = list(ids)[-window:]
    if len(t) < n:
        return dict(loop=False, tail_ngram_count=0, max_ngram_count=0, dup_frac=0.0)
    c = Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
    tot = len(t) - n + 1
    tail = c[tuple(t[-n:])]
    dup = sum(v - 1 for v in c.values()) / tot
    return dict(loop=bool(tail >= min_repeats), tail_ngram_count=int(tail), max_ngram_count=int(max(c.values())),
                dup_frac=float(dup))


# ------------------------------------------------------------------------------------------------------ bootstrap etc
def bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0,
                   level: float = 0.95) -> Dict[str, float]:
    """Paired (item-level) bootstrap of mean(a) - mean(b); percentile CI."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("paired arrays of equal nonzero length required")
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), n=int(len(d)))


def bootstrap_recovery(arm: Sequence[float], off: Sequence[float], on: Sequence[float], n_boot: int = 10000,
                       seed: int = 0, level: float = 0.95) -> Dict[str, Optional[float]]:
    """R = (arm - off) / (on - off), paired item bootstrap; resamples with a gap <= 0 are counted (`frac_bad_gap`)
    and dropped from the percentile CI."""
    A, F, N = (np.asarray(x, float) for x in (arm, off, on))
    if not (A.shape == F.shape == N.shape) or A.ndim != 1:
        raise ValueError("paired arrays required")
    gap = N.mean() - F.mean()
    R = float((A.mean() - F.mean()) / gap) if gap > 0 else None
    if R is None:                                    # no point estimate -> no CI either
        return dict(R=None, lo=None, hi=None, frac_bad_gap=None)
    idx = np.random.default_rng(seed).integers(0, len(A), size=(n_boot, len(A)))
    g = N[idx].mean(1) - F[idx].mean(1)
    ok = g > 0
    r = (A[idx].mean(1) - F[idx].mean(1))[ok] / g[ok]
    if len(r) == 0:
        return dict(R=R, lo=None, hi=None, frac_bad_gap=1.0)
    lo, hi = np.quantile(r, [(1 - level) / 2, 1 - (1 - level) / 2])
    return dict(R=R, lo=float(lo), hi=float(hi), frac_bad_gap=float(1 - ok.mean()))


def beats_random(acc_arm: Sequence[float], rand: Sequence[Sequence[float]], n_boot: int = 10000) -> Dict[str, object]:
    """CI-based: the arm beats EVERY random direction (paired 95% CI of arm - random_k excluding 0, bootstrap seed
    k + 1) and their item-wise mean (seed 0)."""
    A = np.asarray(acc_arm, float)
    each = [bootstrap_diff(A, r, n_boot, seed=k + 1) for k, r in enumerate(rand)]
    mean = bootstrap_diff(A, np.mean(np.asarray(rand, float), axis=0), n_boot)
    return dict(beats=bool(all(d["lo"] > 0 for d in each) and mean["lo"] > 0), vs_each=each, vs_mean=mean)


def gate(acc_on: Sequence[float], acc_off: Sequence[float], n_boot: int = 10000, seed: int = 0) -> Dict[str, object]:
    """Step-0 gate: positive thinking gap with the paired 95% CI excluding zero."""
    ci = bootstrap_diff(acc_on, acc_off, n_boot, seed)
    return dict(gap=ci, passed=bool(ci["diff"] > 0 and ci["lo"] > 0))


# ----------------------------------------------------------------------------------------------------- step 2 geometry
def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    return (a * b).sum(-1) / np.maximum(na * nb, 1e-12)


def fmt_geometry(d_total: np.ndarray, d_fmt: np.ndarray) -> Dict[str, Optional[float]]:
    """How much of the thinking delta is format (flag + end-of-thinking token, no trace): norm share and cosine of
    d_fmt vs d_total, for the fit means and averaged over items."""
    D, F = np.asarray(d_total, np.float64), np.asarray(d_fmt, np.float64)
    if len(D) == 0:
        raise ValueError("no deltas")
    mD, mF = D.mean(0), F.mean(0)
    nD = np.linalg.norm(D, axis=1)
    zero = bool(np.allclose(F, 0))
    return dict(fmt_zero=zero, mean_norm_share=float(np.linalg.norm(mF) / max(np.linalg.norm(mD), 1e-12)),
                mean_cos=None if zero else float(_cos(mF[None], mD[None])[0]),
                item_norm_share=float(np.mean(np.linalg.norm(F, axis=1) / np.maximum(nD, 1e-12))),
                item_cos=None if zero else float(_cos(F, D).mean()))


def delta_geometry(d_fit: np.ndarray, d_val: Optional[np.ndarray] = None,
                   h_norm: Optional[float] = None) -> Dict[str, Optional[float]]:
    """How much of the per-item deltas a constant vector captures (one layer). m = fit mean.
        shared_frac_fit   ||m||^2 / mean ||d_i||^2 on fit (= 1 - between-item variance share; 1 = all items equal)
        mean_cos_fit      mean cos(d_i, m) on fit;  mean_pairwise_cos_fit  mean cos(d_i, d_j), i != j
        r2_const_val      1 - mean ||d_i - m||^2 / mean ||d_i||^2 on VAL (held out: the fit mean as the predictor)
        r2_scaled_val     same with the best scalar c*m, c fit on fit (least squares)
        mean_cos_val      mean cos(d_i, m) on val
        delta_over_h      mean ||d_i|| / mean ||h|| (scale of the delta relative to the activation norm)"""
    d_fit = np.asarray(d_fit, np.float64)
    if d_fit.ndim != 2 or len(d_fit) == 0:
        raise ValueError("no fit deltas")
    m = d_fit.mean(0)
    sq = (d_fit ** 2).sum(1)
    out = dict(n_fit=int(len(d_fit)), mean_norm=float(np.linalg.norm(m)),
               shared_frac_fit=float((m @ m) / sq.mean()), mean_cos_fit=float(_cos(d_fit, m[None]).mean()))
    U = d_fit / np.maximum(np.linalg.norm(d_fit, axis=1, keepdims=True), 1e-12)
    n = len(U)
    G = U @ U.T
    out["mean_pairwise_cos_fit"] = float((G.sum() - np.trace(G)) / (n * (n - 1))) if n > 1 else None
    out["delta_over_h"] = float(np.sqrt(sq).mean() / h_norm) if h_norm else None
    c = float((d_fit @ m).mean() / (m @ m)) if m @ m > 0 else 0.0
    out["scale_c"] = c
    if d_val is not None and len(d_val):
        dv = np.asarray(d_val, np.float64)
        sv = (dv ** 2).sum(1).mean()
        out.update(n_val=int(len(dv)), r2_const_val=float(1 - ((dv - m) ** 2).sum(1).mean() / sv),
                   r2_scaled_val=float(1 - ((dv - c * m) ** 2).sum(1).mean() / sv),
                   mean_cos_val=float(_cos(dv, m[None]).mean()))
    return out


# ---------------------------------------------------------------------------------------------- strength / random dirs
def relative_alpha(strength, vector: np.ndarray, mean_h_norm: float) -> float:
    """strength.py convention: displacement = s * mean ||h|| at the layer, i.e. alpha = s * ||h|| / ||v||.
    strength "raw" = alpha 1 (the mean delta itself)."""
    n = float(np.linalg.norm(vector))
    if not np.isfinite(n) or n == 0.0:
        raise ValueError("zero (or non-finite) steering vector")
    if strength == "raw":
        return 1.0
    return float(strength) * float(mean_h_norm) / n


def random_directions(dim: int, norm: float, n: int, seed: int) -> List[np.ndarray]:
    """n Gaussian directions, each rescaled to EXACTLY `norm` (float32), from default_rng(seed + k)."""
    out = []
    for k in range(n):
        u = np.random.default_rng(seed + k).standard_normal(dim)
        out.append((u / np.linalg.norm(u) * norm).astype(np.float32))
    return out


def parse_strengths(s: str) -> List:
    out = []
    for x in s.split(","):
        x = x.strip()
        out.append("raw" if x == "raw" else float(x))
    return out


def default_layer_grid(n_layers: int, fracs=(0.25, 0.4, 0.55, 0.7)) -> List[int]:
    return sorted({int(round(f * (n_layers - 1))) for f in fracs})


def extract_layer_grid(n_layers: int) -> List[int]:
    return list(range(1, n_layers - 1, 2))


# ------------------------------------------------------------------------------------------------- config / storage
class ConfigMismatch(RuntimeError):
    pass


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(obj) -> str:
    return hashlib.sha1(canon(obj).encode()).hexdigest()[:12]


def atomic_write_json(path: str, obj) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def check_or_init_config(path: str, config: dict, write: bool = True) -> dict:
    """Validate BEFORE anything else is written: an existing config must equal `config` exactly (after a JSON round
    trip) or ConfigMismatch is raised (nothing written). A new config is written only if `write`."""
    cfg = json.loads(canon(config))
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old != cfg:
            diff = sorted(k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k))
            raise ConfigMismatch(f"THINK_CONFIG_MISMATCH {path}: keys {diff} differ; use a new --tag / out dir")
        return old
    if write:
        atomic_write_json(path, cfg)
    return cfg


class RecordStore:
    """Append-only JSONL of generation records for one arm. Line 1 = {"header": spec}; a different spec refuses to
    resume. Records are keyed by (id, sample); a partial last line (crash mid-write) is dropped on load."""

    def __init__(self, path: str, spec: dict):
        self.path, self.spec = path, json.loads(canon(spec))
        self.records: Dict[Tuple[str, int], dict] = {}
        if os.path.exists(path):
            with open(path) as f:
                raw = f.read()
            lines = raw.split("\n")
            good = []
            for i, line in enumerate(lines):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    if i >= len(lines) - 2:
                        break                        # torn final line
                    raise
                good.append(line)
                if "header" in obj:
                    if obj["header"] != self.spec:
                        raise ConfigMismatch(f"THINK_ARM_MISMATCH {path}: stored arm spec differs")
                else:
                    self.records[(obj["id"], int(obj["sample"]))] = obj
            if not good:
                self._init()
            elif len(good) != len([l for l in lines if l.strip()]) or not raw.endswith("\n"):
                # rewrite without the torn line / with the missing final newline (else the next append glues records)
                with open(path, "w") as f:
                    f.write("\n".join(good) + "\n")
        else:
            self._init()

    def _init(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "w") as f:
            f.write(json.dumps({"header": self.spec}) + "\n")

    def missing(self, keys: Iterable[Tuple[str, int]]) -> List[Tuple[str, int]]:
        return [k for k in keys if k not in self.records]

    def append(self, recs: Sequence[dict]) -> None:
        with open(self.path, "a") as f:
            for r in recs:
                f.write(json.dumps(r, default=str) + "\n")
                self.records[(r["id"], int(r["sample"]))] = r
            f.flush()
            os.fsync(f.fileno())


def per_item(records: Dict[Tuple[str, int], dict], ids: Sequence[str], n_samples: int, field: str = "correct",
             cap: Optional[int] = None) -> np.ndarray:
    """Item-level mean of `field` over samples, in `ids` order (optionally from the derived view at `cap`)."""
    out = []
    for i in ids:
        vals = []
        for s in range(n_samples):
            r = records[(i, s)]
            if cap is not None and str(cap) in r.get("caps", {}):
                r = {**r, **r["caps"][str(cap)]}
            vals.append(float(r[field]))
        out.append(np.mean(vals))
    return np.asarray(out)


def summarize(records: Dict[Tuple[str, int], dict], ids: Sequence[str], n_samples: int,
              cap: Optional[int] = None) -> Dict[str, float]:
    rows = []
    for i in ids:
        for s in range(n_samples):
            r = records[(i, s)]
            if cap is not None and str(cap) in r.get("caps", {}):
                r = {**r, **r["caps"][str(cap)]}
            rows.append(r)
    fin = [r for r in rows if not r["cap_hit"]]
    return dict(n=len(rows), acc=float(np.mean([r["correct"] for r in rows])),
                acc_finished=float(np.mean([r["correct"] for r in fin])) if fin else None,
                cap_hit_rate=float(np.mean([r["cap_hit"] for r in rows])),
                loop_rate=float(np.mean([r["loop"] for r in rows])),
                no_answer_rate=float(np.mean([r["answer_text"] is None for r in rows])),
                mean_gen_tokens=float(np.mean([r["n_gen"] for r in rows])),
                mean_think_tokens=float(np.mean([r["n_think"] for r in rows])),
                mean_answer_tokens=float(np.mean([r["n_answer"] for r in rows])),
                emitted_think_rate=float(np.mean([r["n_think"] > 0 for r in rows])),
                boxed_rate=float(np.mean([r["extract"] == "boxed" for r in rows])))
