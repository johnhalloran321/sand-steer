"""think_followups core: model-free pieces (numpy only) of the thinking-steer follow-ups (stage think_followups).

    gate        the selection gate, the rule every item uses: max val accuracy subject to mean generated tokens <=
                1.15x thinking-off AND loop rate <= thinking-off's AND cap-hit rate <= thinking-off's; the pick must
                STRICTLY beat thinking-off (rows = [base] + grid; otherwise the pick is base = no steering)
    stats       generation-length stats per arm (mean / median / p95 / max tokens, cap-hit, loop) at the matched cap
    acceptance  paired-bootstrap move acceptance (lower CI bound of the paired gain > 0, or gain >= k items)
    fading      strength schedules over generated-token offsets (k = 0 is the answer-start position)
    search      coordinate ascent over per-layer strength indices (generic: evaluate / line choice / acceptance are
                callbacks, so the plain generation reference and the anti-noise variants V1-V5 share one driver);
                flat-optimum line scores; shortlist
    batches     the thinking-off completion batch of a TEST arm from that arm's VAL length distribution
Nothing here loads a model or touches MLX.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

FADE_FAMILIES = ("linear", "exp")
POLICIES = ("answer_start", "fading")      # "pw" (item 2b) is compared in the report, never a CA policy


# ------------------------------------------------------------------------------------------------------------ io
def _np_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def write_json(path: str, obj) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_np_default)
    os.replace(tmp, path)


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_np_default)


def chash(obj, n: int = 12) -> str:
    return hashlib.sha1(canon(obj).encode()).hexdigest()[:n]


def vec_sha(v: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(np.asarray(v, np.float32)).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------- arm stats
def view(r: dict, cap: Optional[int]) -> dict:
    """A record seen at the derived cap `cap` (think_core.per_item / summarize convention)."""
    if cap is not None and str(cap) in r.get("caps", {}):
        return {**r, **r["caps"][str(cap)]}
    return r


def length_stats(records: Dict[Tuple[str, int], dict], ids: Sequence[str], n_samples: int,
                 cap: Optional[int] = None) -> dict:
    """Generation-length stats at `cap`: mean / median / p95 / max generated tokens, cap-hit and loop rates."""
    rows = [view(records[(i, s)], cap) for i in ids for s in range(n_samples)]
    if not rows:
        raise ValueError("length_stats: no rows")
    n = np.asarray([r["n_gen"] for r in rows], float)
    return dict(n=len(rows), mean=float(n.mean()), median=float(np.median(n)), p95=float(np.percentile(n, 95)),
                max=int(n.max()), cap_hit_rate=float(np.mean([bool(r["cap_hit"]) for r in rows])),
                loop_rate=float(np.mean([bool(r["loop"]) for r in rows])))


def item_acc(records, ids: Sequence[str], n_samples: int, cap: Optional[int] = None) -> np.ndarray:
    return np.asarray([np.mean([float(view(records[(i, s)], cap)["correct"]) for s in range(n_samples)])
                       for i in ids], float)


def arm_row(name: str, records, ids: Sequence[str], n_samples: int, cap: Optional[int], **extra) -> dict:
    """One selection row: accuracy, the selection-gate fields and the length stats (no per-item arrays)."""
    acc = item_acc(records, ids, n_samples, cap)
    ls = length_stats(records, ids, n_samples, cap)
    return dict(name=name, acc=float(acc.mean()), mean_gen_tokens=ls["mean"], loop_rate=ls["loop_rate"],
                cap_hit_rate=ls["cap_hit_rate"], length=ls, n=len(ids), **extra)


# ----------------------------------------------------------------------------------------------- selection gate
def gate_reasons(row: dict, base: dict, ratio_max: float) -> List[str]:
    """Why `row` violates the selection gate's cutoffs relative to `base` (thinking-off); [] = within all cutoffs."""
    out = []
    if row["mean_gen_tokens"] > ratio_max * base["mean_gen_tokens"] + 1e-9:
        out.append("tokens")
    if row["loop_rate"] > base["loop_rate"] + 1e-12:
        out.append("loop")
    if row["cap_hit_rate"] > base["cap_hit_rate"] + 1e-12:
        out.append("cap_hit")
    return out


def gate_ok(row: dict, base: dict, ratio_max: float) -> bool:
    return not gate_reasons(row, base, ratio_max)


def rank_key(row: dict):
    """Higher accuracy first; ties: fewer mean tokens, then the row's `order` (grid order), then name."""
    return (-row["acc"], row["mean_gen_tokens"], row.get("order", 0), str(row.get("name", "")))


def select_gate(rows: Sequence[dict], base: dict, ratio_max: float,
                 accept: Optional[Callable[[dict, dict], bool]] = None) -> Tuple[Optional[dict], dict]:
    """Selection gate. rows = the grid (base = thinking-off, never in `rows`). Among rows within all cutoffs the best by
    rank_key wins iff it STRICTLY beats base accuracy (and, if given, accept(row, base) holds: the V2+ acceptance);
    otherwise the pick is None = base (no steering). With `accept`, ONLY the top-ranked within-cutoff row is tested
    (one try, no multiple comparisons): if it fails acceptance the pick is base."""
    info = dict(n_rows=len(rows), base_acc=base["acc"], base_tokens=base["mean_gen_tokens"],
                base_loop=base["loop_rate"], base_cap=base["cap_hit_rate"], ratio_max=ratio_max,
                excluded={r["name"]: gate_reasons(r, base, ratio_max) for r in rows
                          if gate_reasons(r, base, ratio_max)})
    ok = sorted([r for r in rows if gate_ok(r, base, ratio_max)], key=rank_key)
    info["n_ok"] = len(ok)
    info["best_ok"] = ok[0]["name"] if ok else None
    info["best_ok_acc"] = ok[0]["acc"] if ok else None
    pick = None
    if ok and ok[0]["acc"] > base["acc"] and (accept is None or accept(ok[0], base)):
        pick = ok[0]
    info["pick"] = pick["name"] if pick else "base"
    info["reason"] = ("picked" if pick else "no row within the cutoffs" if not ok else
                      "no row within the cutoffs strictly beats thinking-off" if ok[0]["acc"] <= base["acc"] else
                      "no row passed acceptance vs thinking-off")
    return pick, info


# ---------------------------------------------------------------------------------------------------- acceptance
def bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0,
                   level: float = 0.95) -> Dict[str, float]:
    """Paired item bootstrap of mean(a) - mean(b), percentile CI (think_core.bootstrap_diff's arithmetic)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("paired arrays of equal nonzero length required")
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    bs = d[idx].mean(axis=1)
    lo, hi = np.quantile(bs, [(1 - level) / 2, 1 - (1 - level) / 2])
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), n=int(len(d)))


def k_items(n: int, frac: float) -> int:
    """The fixed item margin of the acceptance rule: ceil(frac * n) (frac 0.02 -> 3 of 150, 8 of 400)."""
    return max(1, int(math.ceil(frac * n - 1e-9)))


def accept_paired(cand: Sequence[float], cur: Sequence[float], n_boot: int, seed: int = 0,
                  k: Optional[int] = None) -> Tuple[bool, dict]:
    """Move acceptance: lower 95% bound of the paired gain > 0, OR (k given; 0/1 accuracies) the summed item gain
    >= k items. The gain must be positive in either case."""
    bd = bootstrap_diff(cand, cur, n_boot, seed)
    gain = float(np.sum(np.asarray(cand, float) - np.asarray(cur, float)))
    by_ci = bool(bd["lo"] > 0 and bd["diff"] > 0)
    by_k = bool(k is not None and gain >= k - 1e-9 and gain > 0)
    return bool(by_ci or by_k), dict(bd, gain_items=gain, k=k, by_ci=by_ci, by_k=by_k)


# -------------------------------------------------------------------------------------------------------- fading
def fade_weight(k: int, decay: Optional[float], family: str = "linear") -> float:
    """Strength multiplier at generated-token offset k (k = 0: the answer-start position = last prompt token).
    decay None / inf: 1 everywhere (the constant "generated" policy).
      linear: max(0, 1 - k / decay)  -> full at k = 0, exactly 0 from k = decay on (compact support)
      exp:    exp(-k / decay)        -> never exactly 0 (kept for completeness; not the default)"""
    if k < 0:
        raise ValueError("negative offset")
    if decay is None or (isinstance(decay, float) and math.isinf(decay)):
        return 1.0
    decay = float(decay)
    if decay <= 0:
        raise ValueError("decay must be > 0")
    if family == "linear":
        return float(max(0.0, 1.0 - k / decay))
    if family == "exp":
        return float(math.exp(-k / decay))
    raise ValueError(f"unknown fade family {family!r}")


def bucket_weight(k: int, buckets) -> float:
    """Position-weighted policy (item 2b): w(k) of the bucket [start, end) holding k; 0 past the last bucket."""
    for s_, e_, w in buckets:
        if s_ <= k < e_:
            return float(w)
    return 0.0


def pw_buckets(rows: Sequence[dict], horizon: int = 512, min_obs: int = 200, clip: float = 1.0) -> dict:
    """Item 2b weights from think_tf "main" records of the FIT split (thinking-ON answer forced under the thinking-OFF
    prompt; rank[j] = rank of the forced token at answer index j, j = 0 predicted AT the answer start = generated
    offset k = 0). Disagreement at j = (rank[j] > 0) = thinking-off top-1 != thinking-on token.
    Smoothing / bucketing (pre-registered): bucket 0 = {0} exactly, then log2 buckets [1,2), [2,4), [4,8), ...,
    up to `horizon` (default 512); a bucket pools every (row, j) observation in it; log2 buckets with fewer than
    `min_obs` observations are merged FORWARD with the next ones until the pooled count reaches min_obs (a small tail
    joins the last bucket); bucket 0 is never merged. w = rate(bucket) / rate(bucket 0), so w(0) = 1, clipped to
    [0, clip] (default 1: never stronger than the answer-start push); offsets >= horizon (or past the data) get 0."""
    edges = [0, 1]
    while edges[-1] < horizon:
        edges.append(min(edges[-1] * 2, horizon))
    dis = np.zeros(len(edges) - 1)
    cnt = np.zeros(len(edges) - 1)
    for r in rows:
        rk = np.asarray(r["rank"][:horizon])
        if not len(rk):
            continue
        d = rk > 0
        for q in range(len(edges) - 1):
            seg = d[edges[q]:edges[q + 1]]
            dis[q] += seg.sum()
            cnt[q] += len(seg)
    if cnt[0] == 0 or dis[0] == 0:
        raise ValueError("pw_buckets: no answer-start observations or zero disagreement at the answer start")
    merged = [[0, 1, dis[0], cnt[0]]]             # bucket 0 = offset 0 exactly, never merged ([start, end, dis, cnt])
    pend = None                                   # small log2 buckets accumulate FORWARD until >= min_obs
    for q in range(1, len(edges) - 1):
        if cnt[q] == 0:
            break
        pend = [edges[q], edges[q + 1], dis[q], cnt[q]] if pend is None else \
            [pend[0], edges[q + 1], pend[2] + dis[q], pend[3] + cnt[q]]
        if pend[3] >= min_obs:
            merged.append(pend)
            pend = None
    if pend is not None:                          # a small tail joins the last bucket after 0 (or stands alone)
        if len(merged) > 1:
            merged[-1] = [merged[-1][0], pend[1], merged[-1][2] + pend[2], merged[-1][3] + pend[3]]
        else:
            merged.append(pend)
    rate0 = merged[0][2] / merged[0][3]
    raw = [m[2] / m[3] / rate0 for m in merged]
    buckets = [[int(m[0]), int(m[1]), float(min(max(w, 0.0), clip))] for m, w in zip(merged, raw)]
    return dict(buckets=buckets, rate0=float(rate0), rates=[float(m[2] / m[3]) for m in merged],
                counts=[int(m[3]) for m in merged], raw_w=[float(w) for w in raw], max_raw_w=float(max(raw)),
                horizon=horizon, min_obs=min_obs, clip=clip, n_rows=len(rows))


def schedule(policy: str, decay: Optional[float] = None, family: str = "linear", n: int = 1024,
             buckets=None) -> np.ndarray:
    """Weights for offsets 0..n-1 of a positions policy: answer_start = [1, 0, 0, ...]; fading = fade_weight;
    pw = bucket_weight (item 2b)."""
    if policy == "pw":
        return np.asarray([bucket_weight(k, buckets) for k in range(n)], np.float32)
    if policy == "answer_start":
        w = np.zeros(n, np.float32)
        w[0] = 1.0
        return w
    if policy == "fading":
        return np.asarray([fade_weight(k, decay, family) for k in range(n)], np.float32)
    raise ValueError(f"unknown positions policy {policy!r}")


# ------------------------------------------------------------------------------------------------------ strengths
def rel_of(strength, vec_norm: float, h_norm: float) -> float:
    """Effective relative strength (displacement / mean ||h||); "raw" = the mean delta itself at alpha 1."""
    if strength == "raw":
        return float(vec_norm / h_norm)
    return float(strength)


def sort_grid(strengths: Sequence, vec_norm: float, h_norm: float) -> List:
    """Strength grid of one layer ordered by effective relative strength. No 0 (user rev 4: a layer of a multi-layer
    search cannot be switched off); a 0 given in `strengths` is dropped."""
    s = [x for x in strengths if x != 0 and x != 0.0]
    if not s:
        raise ValueError("empty strength grid")
    return sorted(s, key=lambda x: (rel_of(x, vec_norm, h_norm), str(x)))


def skey(s) -> str:
    return "raw" if s == "raw" else ("0" if s == 0 else f"s{float(s):g}")


def snap(strength, grid: Sequence, vec_norm: float, h_norm: float):
    """The grid value nearest to `strength` in effective relative strength (V3's coarse start); a nonzero strength
    never snaps to 0 (the layer stays on); ties go to the weaker value."""
    if strength == 0:
        return 0
    r = rel_of(strength, vec_norm, h_norm)
    cand = [g for g in grid if g != 0]
    return min(cand, key=lambda g: (abs(rel_of(g, vec_norm, h_norm) - r), rel_of(g, vec_norm, h_norm)))


# -------------------------------------------------------------------------------------------- coordinate ascent
def coordinate_ascent(init: Tuple[int, ...], passes: Sequence[Sequence[int]], grid_sizes: Sequence[int],
                      evaluate: Callable[[Tuple[int, ...]], dict],
                      pick_line: Callable[[List[Tuple[int, ...]], Dict[Tuple[int, ...], dict], int, Tuple[int, ...]],
                                          Tuple[int, ...]],
                      accept: Callable[[dict, dict], Tuple[bool, dict]]) -> Tuple[Tuple[int, ...], List[dict]]:
    """Coordinate ascent over per-layer grid indices. For each pass and each coordinate j in it: every grid value of
    j (the others held) is evaluated (cached by the caller's `evaluate`), pick_line chooses one candidate, and the
    move is taken iff it differs from the current state and accept(cand_result, cur_result) holds. Returns the final
    state and a history row per line search."""
    cur = tuple(int(x) for x in init)
    hist = []
    for p, coords in enumerate(passes):
        for j in coords:
            cands = [tuple(g if q == j else cur[q] for q in range(len(cur))) for g in range(grid_sizes[j])]
            res = {c: evaluate(c) for c in cands}
            best = tuple(pick_line(cands, res, j, cur))
            moved, info = False, {}
            if best != cur:
                moved, info = accept(res[best], res[cur])
            hist.append(dict(pass_=p, coord=j, cur=list(cur), cand=list(best), moved=bool(moved), accept=info))
            if moved:
                cur = best
    return cur, hist


def flat_scores(line: List[float]) -> List[float]:
    """Flat-optimum line score (V4): min(own score, mean of the grid neighbours' scores) -- a point counts as good
    only if its +-1 neighbours on the strength grid also score well. Endpoints use their single neighbour."""
    out = []
    for i, s in enumerate(line):
        nb = [line[k] for k in (i - 1, i + 1) if 0 <= k < len(line)]
        out.append(float(min(s, np.mean(nb))) if nb else float(s))
    return out


def shortlist(scored: Dict[Tuple[int, ...], float], k: int, exclude: Sequence[Tuple[int, ...]] = (),
              must: Sequence[Tuple[int, ...]] = ()) -> List[Tuple[int, ...]]:
    """Top-k distinct states by search score (higher first; ties by state), `must` states always included first,
    `exclude` (e.g. the all-off state) never."""
    ex = {tuple(e) for e in exclude}
    out: List[Tuple[int, ...]] = []
    for m in must:
        if tuple(m) not in ex and tuple(m) not in out:
            out.append(tuple(m))
    for st, _ in sorted(scored.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(out) >= k:
            break
        if st not in ex and st not in out:
            out.append(st)
    return out


# ------------------------------------------------------------------------------------------------------ gate risk
GATE_FA_RATE = 1.0 / 4350     # loop-gate false alarms per answer (coordinator: 1 in 4,350 saved val answers)


def gate_risk(n_rows: int) -> dict:
    """The gate's false-alarm risk for an arm of n rows (reported next to its flagged rows)."""
    return dict(fa_rate_basis="1 false alarm in 4,350 saved val answers (coordinator)", fa_rate=GATE_FA_RATE,
                expected_false_alarms=n_rows * GATE_FA_RATE, p_any_false_alarm=1 - (1 - GATE_FA_RATE) ** n_rows)


# ----------------------------------------------------------------------------------------------------- batches
def test_batch(val_len: dict, cap: int, persisted: int, big: int, frac: float = 0.25) -> Tuple[int, str]:
    """Thinking-off completion batch of a TEST arm from the same config's VAL length stats: a bigger batch only when
    the val run had no cap hit, no loop and its longest row (p100) <= frac x cap (the MLX KV cache is sized by the
    LONGEST row in a batch); otherwise the persisted batch."""
    if big <= persisted:
        return persisted, f"persisted {persisted} (big batch {big} not larger)"
    if val_len["cap_hit_rate"] == 0 and val_len["loop_rate"] == 0 and val_len["max"] <= frac * cap:
        return big, f"val max {val_len['max']} <= {frac:g} x cap {cap}, no cap hit / loop -> {big}"
    return persisted, (f"val max {val_len['max']} cap_hit {val_len['cap_hit_rate']:.3f} loop "
                       f"{val_len['loop_rate']:.3f} -> persisted {persisted}")


# --------------------------------------------------------------------------------------------------------- splits
def extra_val_ids(perm_val: Sequence[str], n_val: int, n_extra: int, fit: Sequence[str], val: Sequence[str],
                  test: Sequence[str]) -> List[str]:
    """V5's bigger val: the NEXT n_extra ids of think_steer's own fit/val permutation (tasks.make_splits with
    n_val + n_extra), checked disjoint from fit / val / test by explicit id lists."""
    perm_val = list(perm_val)
    if perm_val[:n_val] != list(val):
        raise ValueError("the extended permutation does not reproduce think_steer's val split")
    ext = perm_val[n_val:n_val + n_extra]
    if len(ext) != n_extra:
        raise ValueError(f"only {len(ext)} extra val ids available")
    bad = set(ext) & (set(fit) | set(val) | set(test))
    if bad or len(set(ext)) != len(ext):
        raise ValueError(f"extra val ids overlap fit/val/test: {sorted(bad)[:5]}")
    return ext
