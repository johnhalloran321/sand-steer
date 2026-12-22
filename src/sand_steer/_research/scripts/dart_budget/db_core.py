"""dart_budget core (CPU only, numpy): DART's Stage 1 + Stage 2 (Lee et al., arXiv:2606.23181v4, EMNLP Findings 2026)
replayed on stored SAND rows. No model, no MLX, no dataset text: ids, token counts, entropies and correctness only.

DART as published (README of the patch has the quotes):
  Stage 1 (Eq. 2, Alg. 1 l.3-6): K = 2 NoThink drafts; if their extracted answers agree -> a(r_1), zero thinking.
  Stage 2 (Eq. 3-4, Alg. 1 l.8-10, Sec. 2.3): H(q) = mean over the K drafts of the mean token-level (full-vocabulary)
    entropy of the model's next-token distribution over the draft's tokens; B(q) = gamma * f(H(q)), gamma = 1.5,
    f = isotonic regression (non-decreasing) of the thinking-token cost on H(q), fit label-free on a probe run of
    disagreement-flagged queries; when the trace reaches B(q), `</think>` is injected and the answer is produced in a
    separate completion.
Our protocol: the probe = OUR VAL split's disagreement questions (never test); the Think call = the cell's stored
thinking-on row (the fallback SAND uses); final budget = min(B(q), the cell's thinking-on cap).
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

GAMMA = 1.5          # Sec. 2.3 / Eq. 4 / App. F: "a safety margin gamma=1.5"
K = 2                # Sec. 2.2 / App. C: "We adopt K=2 as the default in all other tables"
ANSWER_CAP = 8192    # r9 (user decision 2026-12-15; r8's 32-token limit withdrawn): the faithful rule (= r6). After a
                     # forced `</think>` the answer is a separate continuation (no added prompt) of at most 8,192
                     # tokens; its tokens are charged; a cap hit is wrong. Paper v4 Sec. 2.3: "inject a </think> token and
                     # generate the answer in a separate completion call"; Sec. 3: the two-phase protocol eliminates
                     # answer truncation. 8,192 is our choice (the paper is silent; the code caps a whole call at 8,192).

CACHED, FORCED, REANSWER = "cached", "forced", "reanswer"


# ------------------------------------------------------------------------------------------------- Stage 1
def agree(r1: dict, r2: dict) -> bool:
    """SAND's agreement (loopfix.agree == bc_core.d_reference strings=True): both drafts have an answer and the
    scorer's extracted prediction strings are equal. Used for every SAND row and for the parity check."""
    return r1.get("pred") is not None and r1.get("pred") == r2.get("pred")


def make_agree_value(value_fn: Callable[[str], object]) -> Callable[[dict, dict], bool]:
    """DART's eq for math (App. E.2: "we normalize extracted answers by stripping LaTeX, canonicalizing numbers, and
    lowercasing strings"): both drafts have an answer and their canonical NUMBER values are equal (value_fn = the
    scorer's comparison value, bc_core.final_value for GSM8K); if either does not parse, the lowercased, stripped
    strings are compared."""
    def eq(r1: dict, r2: dict) -> bool:
        p1, p2 = r1.get("pred"), r2.get("pred")
        if p1 is None or p2 is None:
            return False
        v1, v2 = value_fn(p1), value_fn(p2)
        if v1 is not None and v2 is not None:
            return v1 == v2
        return str(p1).strip().lower() == str(p2).strip().lower()
    return eq


# ------------------------------------------------------------------------------------------------- Stage 2
def think_content(on: dict) -> int:
    """Thinking tokens EMITTED before `</think>` (think_core.split_generated counts the closing token in n_think when
    the block closed; an unclosed block is all thinking)."""
    c = on.get("think_closed")
    n = int(on["n_think"])
    if c is True:
        return n - 1
    if c is False:
        return n
    raise ValueError(f"DART_FAIL thinking-on row {on.get('id')} has no thinking block (think_closed=None)")


def draft_entropy(per_draft: Sequence[Sequence[float]]) -> float:
    """Eq. 3: H(q) = (1/K) sum_k (1/|T_k|) sum_t H_t^(k); per_draft = K (entropy sum, n tokens) pairs."""
    if len(per_draft) != K:
        raise ValueError(f"DART_FAIL Eq. 3 needs K={K} drafts, got {len(per_draft)}")
    m = []
    for s, n in per_draft:
        if int(n) <= 0:
            raise ValueError("DART_FAIL a draft with no tokens")
        m.append(float(s) / int(n))
    return float(np.mean(m))


class Iso:
    """Non-decreasing isotonic regression (pool-adjacent-violators), scikit-learn's IsotonicRegression semantics:
    equal x values are pooled first (weighted mean of y), predictions interpolate linearly between the fitted
    thresholds, out_of_bounds='clip' (App. F names the method, not the bounds rule; sklearn's default 'nan' would give
    no budget at all)."""

    def __init__(self, x: Iterable[float], y: Iterable[float]):
        x = np.asarray(list(x), float)
        y = np.asarray(list(y), float)
        if x.shape != y.shape or x.ndim != 1 or len(x) == 0:
            raise ValueError("DART_FAIL isotonic fit needs paired non-empty 1-d x, y")
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError("DART_FAIL non-finite calibration data")
        o = np.lexsort((y, x))
        x, y = x[o], y[o]
        ux, inv = np.unique(x, return_inverse=True)
        w = np.bincount(inv).astype(float)
        ym = np.bincount(inv, weights=y) / w
        # PAVA on (ux, ym, w)
        vals, wts, cnt = [], [], []
        for v, ww in zip(ym, w):
            vals.append(v); wts.append(ww); cnt.append(1)
            while len(vals) > 1 and vals[-2] > vals[-1]:
                v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
                v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
                vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
        fit = np.repeat(vals, cnt)
        self.x, self.y = ux, fit
        self.n = int(len(x))

    def __call__(self, h: float) -> float:
        if len(self.x) == 1:
            return float(self.y[0])
        return float(np.interp(float(h), self.x, self.y))        # np.interp clips outside [x_min, x_max]

    def as_dict(self) -> dict:
        return dict(x=[float(v) for v in self.x], y=[float(v) for v in self.y], n=self.n)


def budget(h: float, f: Iso, gamma: float = GAMMA) -> int:
    """Eq. 4: B(q) = gamma * f(H(q)), as an integer token budget (floor of the product; a 1e-6 tolerance keeps an
    exact product such as 1.5 * 1750 from flooring to 2624 through interpolation round-off)."""
    b = gamma * f(h)
    if not math.isfinite(b) or b < 0:
        raise ValueError(f"DART_FAIL budget {b}")
    return int(math.floor(b + 1e-6))


def clamp(b: int, on_cap: int) -> int:
    """The final budget: min(DART's budget, the cell's thinking-on cap)."""
    return int(min(int(b), int(on_cap)))


def classify(on: dict, bud: int, on_cap: int) -> str:
    """Where the stored thinking-on row stands under the final budget `bud` (= clamp(B, on_cap)), DART being TWO-PHASE
    (Sec. 2.3: the answer always gets its own completion):
      cached    the trace ended within the budget (closed `</think>`, or stopped unclosed before it) and its answer was
                not cut by our one-phase cap: DART's Think call reproduces the stored row
      reanswer  the trace closed `</think>` within the budget but our one-phase cap cut the ANSWER: DART would give the
                answer a separate completion (prefix = the stored trace incl. its own `</think>`); NOT in the cache
      forced    the trace reaches `bud` before closing (bud <= on_cap; a cap-hit unclosed row is forced at bud = cap):
                DART injects `</think>` after bud thinking tokens and decodes the answer separately; NOT in the cache"""
    L = think_content(on)
    closed = on.get("think_closed") is True
    if closed and L <= bud:
        return REANSWER if bool(on.get("cap_hit")) else CACHED
    if not closed and L <= bud and not bool(on.get("cap_hit")):
        return CACHED                           # EOS inside an unclosed block before the budget: the row stands
    return FORCED


def prefix_len(on: dict, bud: int, on_cap: int) -> int:
    """Thinking tokens before the injected / own `</think>` of a decode row: bud (forced) or the trace's own L (reanswer)."""
    c = classify(on, bud, on_cap)
    if c == FORCED:
        return int(bud)
    if c == REANSWER:
        return think_content(on)
    raise ValueError("DART_FAIL no decode needed for a cached row")


# ------------------------------------------------------------------------------------------------- per question
def dart_res(a: dict, b: dict, on: Optional[dict], bud: Optional[int], on_cap: int, forced: Optional[dict] = None,
             missing: str = "fail", eq: Callable[[dict, dict], bool] = agree) -> dict:
    """DART on one question from stored rows. bud None = infinite budget, one-phase stored row (== plain-sample SAND).
    Token accounting = SAND's cascaded tokens (sm_core.sand_res): len(A) + len(B) + (Think call if fired); a decode row
    counts its prefix (k thinking tokens + `</think>`) plus the decoded answer (its n_gen).
    missing: what a needed-but-absent decode row counts as: 'fail' | 'wrong' (lower bound: accuracy AND tokens, the
    answer counted as 0 tokens) | 'right' (upper bound: accuracy AND tokens, the answer counted at ANSWER_CAP)."""
    base = int(a["n_gen"]) + int(b["n_gen"])
    if eq(a, b):
        return dict(correct=bool(a["correct"]), tokens=base, fired=False, cls=None, exact=True,
                    cap_hit=bool(a.get("cap_hit")), think=0)
    if on is None:
        raise ValueError("DART_FAIL fired question without a thinking-on row")
    cls = CACHED if bud is None else classify(on, bud, on_cap)
    if cls == CACHED:
        return dict(correct=bool(on["correct"]), tokens=base + int(on["n_gen"]), fired=True, cls=cls, exact=True,
                    cap_hit=bool(on.get("cap_hit")), think=think_content(on))
    k = prefix_len(on, bud, on_cap)
    if forced is not None:
        check_forced(forced, k)
        return dict(correct=bool(forced["correct"]), tokens=base + int(forced["n_gen"]), fired=True, cls=cls,
                    exact=True, cap_hit=bool(forced.get("cap_hit")), think=k)
    if missing == "fail":
        raise ValueError("DART_FAIL decode row needed but not stored")
    extra = 0 if missing == "wrong" else ANSWER_CAP
    return dict(correct=(missing == "right"), tokens=base + k + 1 + extra, fired=True, cls=cls, exact=False,
                cap_hit=False, think=k)


def check_forced(forced: dict, k: int) -> None:
    """A decode row must carry exactly its prefix: k thinking tokens + `</think>` (split_generated on a thinking-on row:
    n_think counts the closing token), closed, decoded at the same prefix length."""
    if int(forced.get("k", k)) != int(k):
        raise ValueError(f"DART_FAIL decode row {forced.get('id')} has prefix {forced.get('k')} != {k}")
    if forced.get("think_closed") is not True or int(forced["n_think"]) != int(k) + 1:
        raise ValueError(f"DART_FAIL decode row {forced.get('id')}: n_think {forced.get('n_think')} / closed "
                         f"{forced.get('think_closed')} != the prefix ({k} + `</think>`)")
    if int(forced["n_gen"]) < int(k) + 1:
        raise ValueError(f"DART_FAIL decode row {forced.get('id')}: n_gen below the prefix")


def sand_res(a: dict, d2: dict, on: Optional[dict]) -> dict:
    """SAND (plain or steered draft 2) exactly as sm_core.sand_res / bc_core.d_reference(strings=True)."""
    base = int(a["n_gen"]) + int(d2["n_gen"])
    if agree(a, d2):
        return dict(correct=bool(a["correct"]), tokens=base, fired=False)
    return dict(correct=bool(on["correct"]), tokens=base + int(on["n_gen"]), fired=True)


def summary(res: Dict[str, dict], ids: Sequence[str]) -> dict:
    fq = [q for q in ids if res[q]["fired"]]
    return dict(n=len(ids), acc=float(np.mean([res[q]["correct"] for q in ids])),
                tokens=float(np.mean([res[q]["tokens"] for q in ids])), fire=len(fq) / len(ids), n_fired=len(fq),
                n_forced=sum(1 for q in ids if res[q].get("cls") == FORCED),
                n_reanswer=sum(1 for q in ids if res[q].get("cls") == REANSWER),
                budget_hit=(sum(1 for q in fq if res[q].get("cls") == FORCED) / len(fq)) if fq else 0.0,
                budget_hit_all=sum(1 for q in ids if res[q].get("cls") == FORCED) / len(ids),
                exact=all(res[q].get("exact", True) for q in ids),
                think_mean=float(np.mean([res[q].get("think", 0) for q in ids])))
