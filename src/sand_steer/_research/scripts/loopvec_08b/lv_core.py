"""loopvec_08b core (stage loopvec_08b): model-free pieces of a v_hard-style LOOP vector for the Astra-edited Qwen3.5-0.8B
(math500_08b's edited thinking-on model), fitted on its leftover thinking-on loops on MATH-train and applied on top of the
edit. No MLX, no model.

The recipe: v = mean_{q in H} [h_L(F; q, pos) -
h_L(W; q, pos')], pos' matched to pos, with F = the trace loops (the loop detector fired), W = the trace closes
`</think>` on its own; H = fit questions with both behaviours among K samples.

Here (user-approved design, README "Design"):
  * detector    loop_gate.flag's rule evaluated after EVERY thinking token (a 20-gram whose final occurrence is the trace
                tail repeated >= 3 times in the last 800 tokens), incrementally: O(1) per token (`LoopDetector`)
  * labels      LOOP = the detector fired while thinking; CLOSE = `</think>` emitted with no fire before it; DROP = neither
                (cap or EOS inside thinking) -- neither side
  * windows     LOOP trace: the W (= the detector's 800) thinking positions just before its first fire f, [f - W, f);
                CLOSE traces of the same question: the SAME depth [f - W, f) if their thinking reaches f, else the
                nearest available window (their last W thinking positions; logged)
  * vector      per question mean(LOOP windows) - mean(matched CLOSE windows); mean over the hard set; per layer
  * modes       proj (remove the v component), sub (h - alpha v, alpha = s * mean||h|| / ||v||: strength.py's
                relative strength, sm_core.resid_alpha), and their GATED forms (switched on at the first fire, latched)
                -- thinking positions only (columns whose input token precedes `</think>`)
  * selection   val accuracy at the 32,768 cap, rows = [edited-on] + grid; the best grid row must STRICTLY beat
                edited-on, else edited-on is kept
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sys
from typing import Callable, Dict, Iterable, List, NoReturn, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("LV_REPO", ROOT)            # tests run from the patch tree: the live repo holds the rest
for _k in ("M32_REPO", "M08_REPO"):
    os.environ.setdefault(_k, LIVE)
for _p in ("scripts/m08_32k", "scripts/math500_08b"):
    _d = os.path.join(LIVE, _p)
    if _d not in sys.path:
        sys.path.insert(0, _d)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import m32_core as C32        # noqa: E402  m08_32k (read-only; sets m08_core's paths)

M8, K, MC = C32.M8, C32.K, C32.MC

STAGE = "loopvec_08b"
VERSION = 3                                       # rev 3: d_q = mean over matched PAIRS (audit S5); rev 2: M1, K-free
NAME = M8.NAME                                    # qwen3.5-0.8b-loopfix (math500_08b's model key)
CAP = C32.CAP32                                   # 32,768: Astra's authors' max_tokens (lf_astra.py:42), m08_32k's cap
THINK_END = 248069                                # registry ids["</think>"] (sm_core.py:258); re-checked at load
DET = dict(n=20, window=800, min_repeats=3)       # scripts/think/loop_gate.py flag(ids, at=800, n=20, min_repeats=3)
MARGIN = 512                                      # fit traces: cut this many tokens after the first fire
K_FIT = 4                                         # samples per fit question
K_TOPUP, TOPUP_BELOW = 8, 40                      # rev 2 (audit S1), PRE-DECLARED: if the strict hard set at K_FIT has
                                                  # < TOPUP_BELOW questions, sample streams K_FIT..K_TOPUP-1 too (a SETTING)
N_FIT, N_VAL = 150, 50
SPLIT_SEED = 20261216
LEVELS = (1, 2, 3, 4)                             # the headline213 levels (m08_core.LEVELS_HEAD)
HEAD_LEVEL_COUNTS = {1: 23, 2: 56, 3: 64, 4: 70}  # m08_core.LEVEL_COUNTS_300, levels 1-4 (= the 213)
FIT_LAYERS = (11, 13, 15, 17, 19, 21)             # Astra's 15 / 19 (lf_astra.LAYERS) + the sweep; 0-based decoder layers
WINDOW = DET["window"]                            # the detector's window: the fit window length
CAPTURE_CHUNK = 512                               # prefill chunk of the capture (in the vector key: bf16 numerics)
MODES = ("proj", "sub", "gproj", "gsub")          # g = gated (on at the first fire, latched)
GRID = dict(layers=(15, 19), modes=("gproj", "gsub"), strengths=("0.1",))   # rev 2: the audit's default (gated only)


def fit_stream(k: int) -> str:
    """Fit sample k's RNG stream: lv_fit<k> for ANY k (rev 2, audit S1: K = 8 reuses streams 0-3 unchanged)."""
    return f"lv_fit{int(k)}"


FIT_STREAMS = tuple(fit_stream(k) for k in range(K_FIT))
VAL_STREAM = "on"                                 # val / test rows share the edited-on stream (paired draws)
ANSWER_CAP = 8192                                 # dart_budget db_core.ANSWER_CAP (re-checked at import of dart_budget)
SMOKE = dict(n_fit=3, k=2, n_val=2, n_test=2, cap=2048, margin=128, window=64, layers=(15,), grid_layers=(15,),
             modes=("gproj", "sub"), strengths=("0.1",), test_tail=256)
SPLITS_REL = "scripts/loopvec_08b/splits.json"

LOOP, CLOSE, DROP = "LOOP", "CLOSE", "DROP"


class LoopvecFail(SystemExit):
    pass


def fail(msg: str) -> NoReturn:
    raise LoopvecFail(f"LOOPVEC_FAIL {msg}")


def canon(o) -> str:
    return K.canon(o)


def chash(o, n: int = 12) -> str:
    return K.chash(o, n)


def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()


def toks_sha(t: Sequence[int]) -> str:
    return C32.toks_sha(t)


# ------------------------------------------------------------------------------------------------ the detector
class LoopDetector:
    """loop_gate.flag(ids, at=window, n, min_repeats) == think_core.loop_stats(ids[-window:], n, window,
    min_repeats)["loop"] evaluated after EVERY appended token, incrementally: a sliding Counter of the n-grams that lie
    inside the last `window` tokens (window - n + 1 of them) and a check of the tail n-gram's count. O(n) per token
    (one tuple), O(window) memory; never re-scans the trace (per-step host cost flat in the row length)."""

    __slots__ = ("n", "window", "m", "tail", "grams", "cnt", "length", "fired_at")

    def __init__(self, n: int = DET["n"], window: int = DET["window"], min_repeats: int = DET["min_repeats"]):
        if window < n or n < 1 or min_repeats < 2:
            raise ValueError(f"detector: bad settings n={n} window={window} min_repeats={min_repeats}")
        self.n, self.window, self.m = int(n), int(window), int(min_repeats)
        self.tail: collections.deque = collections.deque(maxlen=self.n)
        self.grams: collections.deque = collections.deque()
        self.cnt: Dict[tuple, int] = {}
        self.length = 0
        self.fired_at: Optional[int] = None

    def push(self, tok: int) -> bool:
        """Append one token; True iff the rule holds NOW (the first True sets fired_at = the trace length)."""
        self.tail.append(int(tok))
        self.length += 1
        if self.length < self.n:
            return False
        g = tuple(self.tail)
        self.grams.append(g)
        self.cnt[g] = self.cnt.get(g, 0) + 1
        if len(self.grams) > self.window - self.n + 1:          # the n-gram that started before the window leaves
            old = self.grams.popleft()
            c = self.cnt[old] - 1
            if c:
                self.cnt[old] = c
            else:
                del self.cnt[old]
        hit = self.cnt[g] >= self.m
        if hit and self.fired_at is None:
            self.fired_at = self.length
        return hit


def think_close(gen: Sequence[int], end: int = THINK_END) -> Optional[int]:
    """Index of the first `</think>` in the generated ids (None: never closed)."""
    for i, t in enumerate(gen):
        if int(t) == int(end):
            return i
    return None


def first_fire(gen: Sequence[int], end: int = THINK_END, det: dict = DET) -> Optional[int]:
    """The detector's first fire over the THINKING tokens (those before the first `</think>`): the trace length f at
    which it first holds (the fire is decided right after token f-1 is appended), else None."""
    d = LoopDetector(det["n"], det["window"], det["min_repeats"])
    for t in gen:
        if int(t) == int(end):
            return None
        if d.push(t):
            return d.fired_at
    return None


class RowState:
    """The per-row steering state, a pure function of the row's generated ids (so a parked / re-admitted row rebuilds it
    exactly from its tokens): thinking open / closed, the detector, the first fire."""

    __slots__ = ("end", "closed", "det", "fire")

    def __init__(self, gen: Sequence[int], end: int = THINK_END, det: dict = DET):
        self.end = int(end)
        self.closed = False
        self.det = LoopDetector(det["n"], det["window"], det["min_repeats"])
        self.fire: Optional[int] = None
        for t in gen:
            self.push(t)

    def push(self, tok: int) -> None:
        if self.closed:
            return
        if int(tok) == self.end:
            self.closed = True
            return
        if self.det.push(tok) and self.fire is None:
            self.fire = self.det.fired_at

    def active(self, gated: bool) -> bool:
        """Steer the NEXT forward (whose input is the last generated token, or the last prompt token)? Thinking only;
        gated: only once the detector has fired (latched)."""
        return (not self.closed) and (not gated or self.fire is not None)


# ------------------------------------------------------------------------------------------------ host cost (rev 6)
def host_cost(new_row: Callable[[int], object], step: Callable[[object, int], None], tok: int, sizes=(500, 4000),
              n_steps: int = 64, clock=None) -> dict:
    """Per-step HOST cost at two row lengths: new_row(n) builds a row whose generated prefix has n tokens; step(row,
    tok) appends one token the way the engine does. -> {n: seconds per step}, ratio, flat. m08_32k rev 6's lesson: a
    per-step full-text UTF-8 decode made a long row's step cost grow with its length (13 -> 0.16 steps/s); a flat path
    costs the same at both lengths. flat: ratio <= 4 (a quadratic path at 500 vs 4,000 gives ~64) or both under 20 us."""
    import time
    clock = clock or time.perf_counter
    per = {}
    for n in sizes:
        r = new_row(int(n))
        t0 = clock()
        for _ in range(int(n_steps)):
            step(r, tok)
        per[int(n)] = (clock() - t0) / int(n_steps)
    a, b = per[int(sizes[0])], per[int(sizes[-1])]
    ratio = b / max(a, 1e-9)
    return dict(per_step_s=per, ratio=round(ratio, 2), flat=bool(ratio <= 4.0 or max(a, b) < 2e-5))


# ------------------------------------------------------------------------------------------------ splits
def make_splits(train: Sequence[dict], level_of_train: Dict[str, int], exclude_ids: Iterable[str],
                exclude_questions: Sequence[str], n_fit: int = N_FIT, n_val: int = N_VAL, seed: int = SPLIT_SEED,
                levels: Sequence[int] = LEVELS, counts: Dict[int, int] = HEAD_LEVEL_COUNTS) -> dict:
    """Fit / val ids from MATH-train: levels 1-4 only, minus `exclude_ids` (MATH-500 test ids; the gpu_check probe50)
    and minus any problem whose text matches a MATH-500 problem (tasks._qkey semantics: whitespace collapsed,
    lower-cased); per level, the pool is sorted by id and permuted with default_rng(seed + level); fit takes the first
    round(n_fit * share) of each level, val the next round(n_val * share) (shares = the headline213 level mix
    23 / 56 / 64 / 70), so fit, val and test have the same level mix. Deterministic; returns the id lists + the rule."""
    ex_ids = set(exclude_ids)
    ex_q = {" ".join(str(q).split()).lower() for q in exclude_questions}
    tot = sum(counts[lv] for lv in levels)

    def per(n):
        raw = {lv: n * counts[lv] / tot for lv in levels}
        out = {lv: int(math.floor(x)) for lv, x in raw.items()}
        for lv in sorted(levels, key=lambda l: (-(raw[l] - out[l]), l))[:n - sum(out.values())]:
            out[lv] += 1
        return out
    nf, nv = per(n_fit), per(n_val)
    fit, val = [], []
    for lv in levels:
        pool = sorted(it["id"] for it in train if level_of_train.get(it["id"]) == lv and it["id"] not in ex_ids
                      and " ".join(str(it["question"]).split()).lower() not in ex_q)
        perm = [pool[i] for i in np.random.default_rng(seed + lv).permutation(len(pool))]
        if len(perm) < nf[lv] + nv[lv]:
            fail(f"level {lv}: {len(perm)} MATH-train items < {nf[lv] + nv[lv]} needed")
        fit += perm[:nf[lv]]
        val += perm[nf[lv]:nf[lv] + nv[lv]]
    return dict(fit=fit, val=val, seed=seed, levels=list(levels), fit_per_level={str(k): v for k, v in nf.items()},
                val_per_level={str(k): v for k, v in nv.items()},
                rule=("MATH-train (data/think/math/train.jsonl, sand_math500's pinned file) levels 1-4, minus the "
                      "MATH-500 test ids, the probe50 ids and any problem text equal to a MATH-500 problem "
                      "(whitespace collapsed, lower-cased); per level: sorted ids permuted by "
                      "numpy default_rng(seed + level); fit = the first round(150 x share), val = the next "
                      "round(50 x share); shares = headline213's level mix 23 / 56 / 64 / 70"),
                fit_sha1=K.ids_sha1(fit), val_sha1=K.ids_sha1(val))


def check_splits(sp: dict, test_ids: Iterable[str], probe: Iterable[str]) -> None:
    f, v, t, p = set(sp["fit"]), set(sp["val"]), set(test_ids), set(probe)
    if len(f) != len(sp["fit"]) or len(v) != len(sp["val"]):
        fail("splits: duplicate ids")
    for a, b, what in ((f, v, "fit / val"), (f, t, "fit / test"), (v, t, "val / test"), (f, p, "fit / probe"),
                       (v, p, "val / probe")):
        if a & b:
            fail(f"splits: {what} overlap ({len(a & b)} ids)")
    if K.ids_sha1(sp["fit"]) != sp["fit_sha1"] or K.ids_sha1(sp["val"]) != sp["val_sha1"]:
        fail("splits: id sha1 mismatch")


# ------------------------------------------------------------------------------------------------ labels / hard set
def fit_meta(gen: Sequence[int], finish: str, end: int = THINK_END, det: dict = DET) -> dict:
    """The fields a fit trace is labelled by (from its ids): fire, think close index, label (LOOP / CLOSE / DROP)."""
    f = first_fire(gen, end, det)
    c = think_close(gen, end)
    lab = LOOP if f is not None else (CLOSE if c is not None else DROP)
    return dict(fire=f, close=c, label=lab, finish=finish, n_gen=len(gen))


def hard_set(lines: Dict[Tuple[str, int], dict]) -> Dict[str, dict]:
    """{qid: {loop: [k...], close: [k...], drop: [k...]}} for every fit question; `hard_any` = >= 1 LOOP and >= 1 CLOSE
    (rev 1's hard set); `hard` (rev 2, audit M1) = >= 1 DEPTH-MATCHED pair: a LOOP trace with fire f and a CLOSE trace
    whose thinking length c >= f; `n_matched` = such pairs."""
    out: Dict[str, dict] = {}
    for (q, k), o in sorted(lines.items()):
        d = out.setdefault(q, dict(loop=[], close=[], drop=[]))
        d[o["lv"]["label"].lower()].append(int(k))
    for q, d in out.items():
        d["hard_any"] = bool(d["loop"] and d["close"])
        d["n_matched"] = sum(int(lines[(q, kc)]["lv"]["close"]) >= int(lines[(q, kl)]["lv"]["fire"])
                             for kl in d["loop"] for kc in d["close"])
        d["hard"] = d["n_matched"] > 0
    return out


def n_hard(lines: Dict[Tuple[str, int], dict], k: Optional[int] = None) -> int:
    """Strict (matched) hard-set size using only samples < k (None: all)."""
    sub = {key: o for key, o in lines.items() if k is None or key[1] < int(k)}
    return sum(d["hard"] for d in hard_set(sub).values())


def effective_k(lines: Dict[Tuple[str, int], dict], k: int = K_FIT, k_topup: int = K_TOPUP,
                below: int = TOPUP_BELOW) -> Tuple[int, int]:
    """The pre-declared top-up rule (rev 2, audit S1): (K to use, strict hard set at k). A pure function of the first
    k samples, so fit_sample and fit_vec always agree."""
    h = n_hard(lines, k)
    return (int(k_topup) if (k_topup and k_topup > k and h < int(below)) else int(k)), h


def loop_window(f: int, W: int = WINDOW) -> Tuple[int, int]:
    """[f - W, f) clipped at 0: the generated positions (columns whose INPUT is gen[j]) just before the first fire."""
    return (max(0, int(f) - int(W)), int(f))


def close_window(f: int, c: int, W: int = WINDOW) -> Tuple[Tuple[int, int], bool]:
    """A CLOSE trace's window at depth f (its thinking positions are [0, c)): [f - W, f) if c >= f, else the nearest
    available window, its last W thinking positions [c - W, c) (-> short=True, logged)."""
    if int(c) >= int(f):
        return loop_window(f, W), False
    return (max(0, int(c) - int(W)), int(c)), True


def capture_plan(lines: Dict[Tuple[str, int], dict], hs: Dict[str, dict], W: int = WINDOW) -> dict:
    """The windows to capture and the pairing per question.
    rev 2 (audit M1): `pairs` = the PRIMARY vector's pairs, strictly depth-matched (CLOSE thinking length c >= the LOOP
    fire f; window [f - W, f) in both); questions with none leave the hard set. `pairs_nearest` = rev 1's pairing (c < f
    -> the CLOSE trace's last W thinking positions), a DIAGNOSTIC only (own file, never selection / test).
    -> {traces: {(q, k): [windows]}, pairs, pairs_nearest: {q: dict(loop=[((q, k), win)], close=[((q, k_loop),
    (q, k_close), win, short)])}, short: [the substitutions only the diagnostic uses]}"""
    traces: Dict[Tuple[str, int], List[Tuple[int, int]]] = {}
    pairs: Dict[str, dict] = {}
    near: Dict[str, dict] = {}
    short = []

    def add(t, w):
        traces.setdefault(t, [])
        if w not in traces[t]:
            traces[t].append(w)
    for q, d in sorted(hs.items()):
        if not d.get("hard_any", d["hard"]):
            continue
        P, N = dict(loop=[], close=[]), dict(loop=[], close=[])
        for kl in d["loop"]:
            f = int(lines[(q, kl)]["lv"]["fire"])
            w = loop_window(f, W)
            if w[1] <= w[0]:
                fail(f"{q}/{kl}: empty loop window at fire {f}")
            matched = []
            for kc in d["close"]:
                c = int(lines[(q, kc)]["lv"]["close"])
                cw, sh = close_window(f, c, W)
                if cw[1] <= cw[0]:
                    fail(f"{q}/{kc}: empty close window (thinking length {c})")
                N["close"].append(((q, kl), (q, kc), cw, sh))
                if sh:
                    short.append(dict(q=q, loop=kl, close=kc, fire=f, close_at=c, window=list(cw)))
                else:
                    matched.append(((q, kl), (q, kc), cw, sh))
            N["loop"].append(((q, kl), w))
            if matched:
                P["loop"].append(((q, kl), w))
                P["close"] += matched
        for x in N["close"]:
            add(x[1], x[2])
        for x in N["loop"]:
            add(x[0], x[1])
        near[q] = N
        if P["loop"]:
            pairs[q] = P
    return dict(traces=traces, pairs=pairs, pairs_nearest=near, short=short)


def smoke_pseudo_plan(lines: Dict[Tuple[str, int], dict], W: int) -> Tuple[dict, dict]:
    """SMOKE ONLY (rev 4; never called on the main path, which fails on an empty hard set): a deterministic capture
    plan whenever the smoke's few short traces give no matched LOOP / CLOSE pair, so the GPU smoke always exercises
    capture -> vector -> val -> test -> report. Labels are PSEUDO (logged as SMOKE_PSEUDO): the vector is plumbing only.
      base  = the first LOOP trace (sorted ids) at its fire f; with no LOOP trace, the longest trace at a pseudo fire
              f = its thinking length // 2
      pair  = another trace whose thinking reaches f, at the same window [f - W', f); else the base trace's own early
              window [0, W') (W' = min(W, f // 2), so the two windows never overlap)
    -> (plan in capture_plan's format, info)."""
    def think_len(o):
        lv = o["lv"]
        return int(lv["close"]) if lv.get("close") is not None else int(lv.get("n_gen", 0))
    keys = sorted(lines)
    loops = [t for t in keys if lines[t]["lv"]["label"] == LOOP and lines[t]["lv"].get("fire")]
    if loops:
        base, f, how = loops[0], int(lines[loops[0]]["lv"]["fire"]), "first LOOP trace at its fire"
    else:
        base = sorted(keys, key=lambda t: (-think_len(lines[t]), t))[0]
        f, how = think_len(lines[base]) // 2, "no LOOP trace: the longest trace at half its thinking length"
    if f < 2:
        fail(f"smoke pseudo plan: trace {base} too short ({f})")
    w = max(1, min(int(W), f // 2))
    lw = (f - w, f)
    other = [t for t in keys if t != base and think_len(lines[t]) >= f]
    if other:
        pt, pw, src = other[0], lw, f"trace {other[0]} at the same depth"
    else:
        pt, pw, src = base, (0, w), "the base trace's own early window"
    traces = {base: [lw]} if pt != base else {base: [lw, pw]}
    if pt != base:
        traces[pt] = [pw]
    P = {"smoke": dict(loop=[(base, lw)], close=[(base, pt, pw, False)])}
    info = dict(base=list(base), fire=f, loop_window=list(lw), pseudo_close=list(pt), pseudo_window=list(pw),
                how=how, pair=src, labels={lab: sum(1 for o in lines.values() if o["lv"]["label"] == lab)
                                            for lab in (LOOP, CLOSE, DROP)})
    return dict(traces=traces, short=[], pairs=P, pairs_nearest=P), info


def fit_vectors(sums: Dict[Tuple[str, int], Dict[Tuple[int, int], Dict[int, tuple]]], plan: dict,
                layers: Sequence[int], key: str = "pairs") -> dict:
    """sums[(q, k)][window][layer] = (sum over the window's positions of h_L, n positions), captured from the hard-set
    traces. rev 3 (audit S5): per question d_q = the mean over its matched PAIRS of (LOOP window - CLOSE window at the
    same depth), so every pair weighs the same on both sides (rev 2 averaged the LOOP side per LOOP trace and the CLOSE
    side per pair: a LOOP trace with more matches pulled only the CLOSE side towards its depth); v_L = mean_q d_q. Also: per-question consistency (mean cos(d_q, v)), and a leave-one-question-out
    separation (AUC of <window mean, v_(-q)> for LOOP vs matched CLOSE windows) -- fit-split DIAGNOSTICS only (never
    selection). -> dict(v={L: vec}, n_q, diag)."""
    qs = sorted(plan[key])
    if not qs:
        fail(f"fit_vectors: no question in {key} (the hard set is empty)")

    def wmean(t, w, L):
        s, n = sums[tuple(t)][tuple(w)][int(L)]
        return np.asarray(s, np.float64) / float(n)
    out_v, diag = {}, {}
    for L in layers:
        D, Lm, Cm = {}, {}, {}
        for q in qs:
            P = plan[key][q]
            lw = {tuple(t): w for t, w in P["loop"]}
            Lm[q] = [wmean(t, w, L) for t, w in P["loop"]]
            Cm[q] = [wmean(tc, w, L) for _, tc, w, _ in P["close"]]
            D[q] = np.mean([wmean(tl, lw[tuple(tl)], L) - wmean(tc, w, L) for tl, tc, w, _ in P["close"]], axis=0)
        v = np.mean([D[q] for q in qs], axis=0)
        out_v[int(L)] = v.astype(np.float32)
        nv = float(np.linalg.norm(v))
        cos = [float(D[q] @ v / max(np.linalg.norm(D[q]) * nv, 1e-12)) for q in qs]
        auc = []
        for q in qs:
            if len(qs) < 2:
                break
            vq = (v * len(qs) - D[q]) / (len(qs) - 1)
            a = [float(x @ vq) for x in Lm[q]]
            b = [float(x @ vq) for x in Cm[q]]
            wins = sum((x > y) + 0.5 * (x == y) for x in a for y in b)
            auc.append(wins / (len(a) * len(b)))
        diag[str(L)] = dict(v_norm=round(nv, 6), mean_cos_dq_v=round(float(np.mean(cos)), 4),
                            loqo_auc=None if not auc else round(float(np.mean(auc)), 4))
    return dict(v=out_v, n_q=len(qs), diag=diag)


def vec_sha(v) -> str:
    return hashlib.sha1(np.ascontiguousarray(np.asarray(v, np.float32)).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ grid / application
def cfg_name(mode: str, layer: int, s: Optional[str] = None) -> str:
    if mode not in MODES:
        fail(f"mode {mode}")
    return f"{mode}|L{int(layer)}" + (f"|s{s}" if mode in ("sub", "gsub") else "")


def grid_cfgs(layers: Sequence[int], modes: Sequence[str], strengths: Sequence[str]) -> List[dict]:
    """The val grid: proj / gproj once per layer (no strength), sub / gsub per strength. Strength s: relative
    (displacement = s x mean ||h||_L), or 'raw' (subtract v itself) -- sm_core.resid_alpha's convention."""
    out = []
    for L in layers:
        for m in modes:
            if m not in MODES:
                fail(f"unknown mode {m}")
            for s in ((None,) if m in ("proj", "gproj") else tuple(strengths)):
                if s is not None and s != "raw":
                    float(s)
                out.append(dict(name=cfg_name(m, L, s), mode=m, layer=int(L), strength=s,
                                gated=m.startswith("g"), op="proj" if m in ("proj", "gproj") else "sub"))
    names = [c["name"] for c in out]
    if len(set(names)) != len(names):
        fail("grid: duplicate configs")
    return out


def alpha_of(cfg: dict, v_norm: float, mean_h: float) -> float:
    """sub: alpha with ||alpha v|| = s x mean ||h||_L (strength.py / sm_core.resid_alpha); proj: 1 (unused)."""
    if cfg["op"] == "proj":
        return 1.0
    if cfg["strength"] == "raw":
        return 1.0
    if v_norm <= 0:
        fail("zero loop-vector norm")
    return float(cfg["strength"]) * float(mean_h) / float(v_norm)


def steer_np(h: np.ndarray, v: np.ndarray, op: str, alpha: float) -> np.ndarray:
    """Reference arithmetic (float64): proj h - (h . u) u (u = v / ||v||; v = 0 -> h); sub h - alpha v."""
    h = np.asarray(h, np.float64)
    v = np.asarray(v, np.float64)
    if op == "proj":
        n = np.linalg.norm(v)
        if n == 0:
            return h
        u = v / n
        return h - (h @ u)[..., None] * u
    return h - alpha * v


# ------------------------------------------------------------------------------------------------ selection
def select(base: dict, grid: Dict[str, dict]) -> dict:
    """Val selection by ACCURACY only (never loop rate): the best grid row (acc desc, then mean tokens asc, then cap-hit
    asc, then name) is picked iff acc > edited-on's (strict); else edited-on is kept."""
    if not grid:
        return dict(pick="edited_on", best=None, rule="no grid rows")
    best = sorted(grid, key=lambda k: (-grid[k]["acc"], grid[k]["tokens"], grid[k]["cap"], k))[0]
    win = grid[best]["acc"] > base["acc"] + 1e-12
    return dict(pick=best if win else "edited_on", best=best, best_acc=grid[best]["acc"], base_acc=base["acc"],
                rule="best grid row by val accuracy (ties: fewer mean tokens, fewer cap hits, name); kept only if its "
                     "accuracy is STRICTLY above edited-on's, else edited-on")


# ------------------------------------------------------------------------------------------------ derived rows
def gated_rows(on: Dict[str, dict], cont: Dict[str, dict], ids: Sequence[str], fire: Dict[str, Optional[int]]) -> dict:
    """A gated config's (or the forced close's) rows: a question whose edited-on trace never fires IS the edited-on row
    (exact: the gate never opens / the close is never forced); a firing one is its continued row. -> {q: record}."""
    out = {}
    for q in ids:
        if fire.get(q) is None:
            out[q] = dict(on[q], lv_src="reuse_on")
        else:
            if q not in cont:
                fail(f"{q}: fired at {fire[q]} but no continued row")
            out[q] = dict(cont[q], lv_src="cont")
    return out


def check_cont(rec: dict, prefix_sha: str, f: int, cap: int, forced: bool = False) -> List[str]:
    """A continued row keeps its stored prefix (sha of its first f ids), stays within the cap; a forced row carries
    exactly prefix + `</think>` (dart_budget check_forced: n_think == f + 1, closed)."""
    out = []
    t = list(rec.get("token_ids") or [])
    if toks_sha(t[:f]) != prefix_sha:
        out.append("prefix differs from the source trace")
    if int(rec["n_gen"]) > int(cap) or int(rec["n_gen"]) < int(f):
        out.append(f"n_gen {rec['n_gen']} outside [{f}, {cap}]")
    if forced and (rec.get("think_closed") is not True or int(rec.get("n_think", -1)) != int(f) + 1):
        out.append(f"forced row: n_think {rec.get('n_think')} / closed {rec.get('think_closed')} != {f} + 1")
    return out


def forced_cap(k: int, cap: int = CAP, answer_cap: int = ANSWER_CAP) -> int:
    """The forced-close row's cap (generated tokens incl. the forced prefix): dart_budget's rule (k thinking tokens +
    `</think>` + at most ANSWER_CAP answer tokens), clamped by the row's own cap so the baseline stays at the matched
    32,768 cap (binds only if the detector fires after ~24.5k thinking tokens)."""
    return int(min(int(k) + 1 + int(answer_cap), int(cap)))


# ------------------------------------------------------------------------------------------------ summaries
def rates(R: Dict[str, dict], ids: Sequence[str], fire: Optional[Dict[str, Optional[int]]] = None) -> dict:
    """acc / cap-hit / closed / loop (the records' loop rule, m08's) / mean tokens (+ the detector's fire rate on the
    row's own trace when `fire` is given)."""
    r = dict(n=len(ids), acc=float(np.mean([bool(R[q]["correct"]) for q in ids])),
             cap=float(np.mean([bool(R[q].get("cap_hit")) for q in ids])),
             closed=float(np.mean([R[q].get("think_closed") is True for q in ids])),
             loop=float(np.mean([bool(R[q].get("loop")) for q in ids])),
             tokens=float(np.mean([int(R[q]["n_gen"]) for q in ids])))
    if fire is not None:
        r["fire"] = float(np.mean([fire.get(q) is not None for q in ids]))
    return r


def recover(R: Dict[str, dict], ids: Sequence[str], fire: Dict[str, Optional[int]], ref_recover: Sequence[str]) -> dict:
    """rev 2 (audit S4): fire-then-recover. own: questions whose OWN trace fired and then closed `</think>` on its own
    (for a forced row the close is the injected one, so own == its fires); rate and accuracy among them. on_ref: the
    accuracy of THIS row on the reference recoverers (the questions where edited-on fired and then closed itself): what a
    gated config or the forced close does to traces that would have recovered."""
    own = [q for q in ids if fire.get(q) is not None and R[q].get("think_closed") is True]
    ref = [q for q in ids if q in set(ref_recover)]
    return dict(n_fired=int(sum(fire.get(q) is not None for q in ids)), n_recover=len(own),
                recover_rate=len(own) / max(1, len(ids)),
                recover_acc=None if not own else float(np.mean([bool(R[q]["correct"]) for q in own])),
                n_ref=len(ref), acc_on_ref_recoverers=None if not ref else float(np.mean([bool(R[q]["correct"]) for q in ref])))


def paired(a: Dict[str, dict], b: Dict[str, dict], ids: Sequence[str], n_boot: int = 10000) -> dict:
    """Paired item bootstrap (think_core.bootstrap_diff, seed 0) of accuracy AND cap rate: a - b."""
    import think_core as TC
    acc = TC.bootstrap_diff([float(a[q]["correct"]) for q in ids], [float(b[q]["correct"]) for q in ids],
                            n_boot=n_boot, seed=0)
    acc.update(gains=int(sum(bool(a[q]["correct"]) and not bool(b[q]["correct"]) for q in ids)),
               losses=int(sum(bool(b[q]["correct"]) and not bool(a[q]["correct"]) for q in ids)))
    cap = TC.bootstrap_diff([float(bool(a[q].get("cap_hit"))) for q in ids],
                            [float(bool(b[q].get("cap_hit"))) for q in ids], n_boot=n_boot, seed=0)
    return dict(acc=acc, cap=cap)


def sand_block(ids, A: Dict[str, dict], drafts: Dict[str, Dict[str, dict]], fallbacks: Dict[str, Dict[str, dict]],
               base: str, n_boot: int = 10000) -> dict:
    """SAND (lf_nudge.sand3_summary, unchanged) and its loop guard (m08_core.guard_summary) per fallback row; only the
    fallback changes (the drafts are math500_08b's stored rows). Paired CIs of each fallback's SAND vs SAND with the
    `base` (edited-on) fallback, same draft 2."""
    import lf_nudge as LN
    import think_core as TC
    out = {}
    for fb, F in fallbacks.items():
        s3 = LN.sand3_summary(ids, A, drafts, F, n_boot)
        guard = {k: M8.guard_summary(ids, A, d, F, n_boot) for k, d in drafts.items()}
        out[fb] = dict(sand=s3, guard=guard)
    for fb in fallbacks:
        vs = {}
        for k, d in drafts.items():
            x = LN.with_on(A, d, fallbacks[fb], ids)
            y = LN.with_on(A, d, fallbacks[base], ids)
            vs[k] = TC.bootstrap_diff([float(x[q]["correct"]) for q in ids], [float(y[q]["correct"]) for q in ids],
                                      n_boot=n_boot, seed=0)
        out[fb]["vs_base_fallback"] = vs
    return out


# ------------------------------------------------------------------------------------------------ report
def _ci(d) -> str:
    return "n/a" if not d else f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def report_md(o: dict) -> str:
    """HTML-friendly markdown (the report_headline213.md style). Never answer text: rates, counts, CIs only."""
    L = [f"# loopvec_08b: loop vector on the Astra-edited Qwen3.5-0.8B, MATH-500 {o['ids_name']} (n {o['n']})", "",
         f"**MATH-500 accuracy: {o['grader']}.** Every cell uses the same scorer (math500_08b's). Cap {o['cap']} "
         f"(every thinking-on row). Card {json.dumps(o['card'])}. Vector `{o['vector']['key']}` (hard set "
         f"{o['vector']['n_q']} fit questions, window {o['vector']['window']}); val pick **{o['pick']['pick']}** "
         f"({o['pick']['rule']}). Detector: {o['detector']}. Paired item bootstrap 95% CIs (10k, seed 0).", "",
         o["protocol_note"], "",
         "| row | acc | cap-hit | closed | loop | detector fire | mean tokens | acc - edited-on | cap - edited-on |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k, r in o["singles"].items():
        if r.get("pending"):
            L.append(f"| {r['label']} | pending | | | | | | | |")
            continue
        v = r.get("vs_edited_on") or {}
        L.append(f"| {r['label']} | {r['acc']:.3f} | {r['cap']:.3f} | {r['closed']:.3f} | {r['loop']:.3f} | "
                 f"{r.get('fire', float('nan')):.3f} | {r['tokens']:.0f} | {_ci(v.get('acc'))} | {_ci(v.get('cap'))} |")
    if o.get("recover"):
        L += ["", "Fire-then-recover (audit S4): a trace whose detector fired and that then closed `</think>` on its own. "
              "Gated configs and the forced close also act on these rows.", "",
              "| row | fired | fired then closed | rate | acc among them | acc on edited-on's recoverers (n) |",
              "|---|---|---|---|---|---|"]
        f3 = lambda x: "n/a" if x is None else f"{x:.3f}"                     # noqa: E731
        for k, r in o["recover"].items():
            L.append(f"| {o['singles'][k]['label']} | {r['n_fired']} | {r['n_recover']} | {r['recover_rate']:.3f} | "
                     f"{f3(r['recover_acc'])} | {f3(r['acc_on_ref_recoverers'])} ({r['n_ref']}) |")
    for fb, blk in o["sand"].items():
        L += ["", f"**SAND, fallback = {o['singles'][fb]['label']}**", "",
              "| SAND draft 2 | draft acc | SAND acc | fire | cascaded tokens | SAND cap-hit | fallback cap among fired | "
              "SAND - A | SAND - this fallback alone | SAND - SAND(edited-on fallback) | + loop guard acc (guarded) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, r in blk["sand"]["variants"].items():
            g = blk["guard"][k]
            L.append(f"| {k} | {r['draft_acc']:.3f} | {r['acc']:.3f} | {r['fire']:.3f} | {r['tokens']:.0f} | "
                     f"{r['cap']:.3f} | {'n/a' if r['on_cap_fired'] is None else format(r['on_cap_fired'], '.3f')} | "
                     f"{_ci(r['vs_base_off'])} | {_ci(r['vs_edited_on'])} | {_ci(blk['vs_base_fallback'][k])} | "
                     f"{g['acc']:.3f} ({g['n_guarded']}) |")
    if o.get("val"):
        L += ["", "## Val grid (selection; val ids only)", "",
              "| row | acc | cap-hit | closed | loop | detector fire | mean tokens |", "|---|---|---|---|---|---|---|"]
        for k, r in o["val"]["rows"].items():
            L.append(f"| {k} | {r['acc']:.3f} | {r['cap']:.3f} | {r['closed']:.3f} | {r['loop']:.3f} | "
                     f"{r.get('fire', float('nan')):.3f} | {r['tokens']:.0f} |")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ GPU-h estimate
# Bases (this model, paged35; rev 2 re-based on the audit's figures, audits/loopvec_08b.md S2):
#   * edited-on MATH-500 headline213: the 800/20/3 detector fires on 176/213 16k traces (median depth 3,117); 32 close
#     before any fire, 5 drop. 32k edited-on mean ~20.3k (audit: the partial m08_32k store); range 18-22k.
#   * firing rows are the long ones: 128 of 176 never close at 16k; continued 32k rows average 26.9k -> a gated row's
#     remainder after the fire ~18k (16-20k).
#   * forced answers: dart_budget's stored forced rows on this model average 5,536 answer tokens (13 / 24 hit 8,192).
#   * decode: 10 pinned rows 128 (m08_32k full-length memfit) - 190 tok/s; fit sampling (up to 32 unpinned short rows)
#     190-266 (m08 edited-on 235-266).
#   * fit traces: LOOP cut at fire + 512 (~4.5k), CLOSE ~6k, DROP 32,768 (2%); K = 8 top-up doubles fit sampling.
#   * test: under a strict > on 50 val items with several configs, a pick is LIKELY (audit): lo = a gated pick.
EST = dict(eon32=(18000, 22000), fire_frac=176 / 213, remainder=(16000, 20000), forced_ans=5536, pinned=(128, 190),
           unpinned=(190, 266), loop_trace=4500, close_trace=6000, p_close=32 / 213, p_drop=5 / 213, prefill=(2000, 6000))


def gpu_h(n_fit: int = N_FIT, k: int = K_FIT, n_val: int = N_VAL, n_test: int = 213, n_grid_full: int = 0,
          n_grid_gated: int = 4, topup: bool = True, val_forced: bool = True) -> Dict[str, dict]:
    """(lo, hi) GPU-h per step with its basis (EST). lo: no K top-up, a gated test pick; hi: the K = 8 top-up and an
    ungated test pick if the grid has an ungated config (else gated)."""
    e = EST
    h = lambda tok, r: tok / r / 3600.0                                           # noqa: E731
    pl, ph = 1 - e["p_close"] - e["p_drop"], e["p_close"]
    fit_tok = n_fit * k * (pl * e["loop_trace"] + ph * e["close_trace"] + e["p_drop"] * CAP)
    r = {}
    r["gpu_check"] = dict(lo=0.3, hi=0.5, basis="host-cost check, parity rows x 64-96 greedy tokens, 2 memfit legs at "
                          "full 32k (pinned 10 rows; unpinned 12 rows with parks; m08_32k's one leg took ~6 min)")
    r["smoke"] = dict(lo=0.1, hi=0.3, basis="3 fit x 2 samples + 2 val x (1 + 2 configs) + 2 test rows at cap 2,048")
    r["fit_sample"] = dict(lo=h(fit_tok, e["unpinned"][1]), hi=h(fit_tok * (2 if topup else 1) * 1.3, e["unpinned"][0]),
                           basis=f"{n_fit} x {k} traces x (0.83 LOOP x 4.5k + 0.15 CLOSE x 6k + 0.02 DROP x 32.8k) = "
                                 f"{fit_tok / 1e6:.2f}M tokens at 266-190 tok/s; hi: + the K = 8 top-up (x2) + 30%")
    cap_tok = 0.3 * n_fit * k * 3000
    r["fit_vec"] = dict(lo=h(cap_tok, e["prefill"][1]), hi=h(cap_tok * 4, e["prefill"][0]),
                        basis="prefill only, ~3k tokens per captured trace, 2,000-6,000 tok/s (hi: K = 8)")
    full = lambda n, i: h(n * e["eon32"][i], e["pinned"][1 - i])                              # noqa: E731
    gate = lambda n, i: h(n * e["fire_frac"] * e["remainder"][i], e["pinned"][1 - i])         # noqa: E731
    vf = lambda n, i: h(n * e["fire_frac"] * e["forced_ans"] * (0.8, 1.2)[i], e["pinned"][1 - i])  # noqa: E731
    r["val_grid"] = dict(lo=full(n_val, 0) * (1 + n_grid_full) + gate(n_val, 0) * n_grid_gated + (vf(n_val, 0) if val_forced else 0),
                         hi=full(n_val, 1) * (1 + n_grid_full) + gate(n_val, 1) * n_grid_gated + (vf(n_val, 1) if val_forced else 0),
                         basis=f"val edited-on (+ {n_grid_full} ungated configs): {n_val} x 18-22k; {n_grid_gated} gated "
                               f"configs: 83% of rows x an 16-20k remainder after the fire; informational forced rows "
                               f"83% x 5.5k answer; 10 pinned rows at 190-128 tok/s")
    r["test"] = dict(lo=vf(n_test, 0) + gate(n_test, 0), hi=vf(n_test, 1) + (full(n_test, 1) if n_grid_full else gate(n_test, 1)),
                     basis=f"forced close on ~{round(n_test * e['fire_frac'])} firing rows x ~5.5k answer tokens; the "
                           f"pick decoded (strict > on 50 val items: likely): gated {round(n_test * e['fire_frac'])} x "
                           f"16-20k" + (", ungated 213 x 22k at the high end" if n_grid_full else ""))
    for v in r.values():
        v["lo"], v["hi"] = round(v["lo"], 1), round(v["hi"], 1)
    r["total"] = dict(lo=round(sum(v["lo"] for v in r.values()), 1), hi=round(sum(v["hi"] for v in r.values()), 1),
                      basis="sum of the steps")
    return r
