"""te_onpolicy: model-free pieces (numpy only) of stage onpolicy_edit (README research-notes/patches/
onpolicy_edit/README.md). Nothing here loads a model or touches MLX.

    labels    on-policy FORK / AGREE labels from the thinking-OFF answer's own tokens and thinking-ON's teacher-forced
              next-token distribution over the same prefix (top-k), position keeping up to the K-th fork, item stats
    LP        the JOINT J-lens LP over several layers: one row per position, columns = every band layer's down_proj
              input weighted by that layer's lens coefficient c_l(t) (te_core's single-layer E3 rows, concatenated),
              the per-layer split of the solution, the joint secant correction
    rounds    the round-choice metric (thinking-ON fork rate of an edit's OWN val generations) and the rule
    keys      content hashes of the data / fit / screen caches
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

import te_core as K

LABEL_VERSION = 1


# ------------------------------------------------------------------------------------------------------------ hashes
def cfg_hash(obj) -> str:
    return K.cfg_hash(obj)


def arr_sha(*arrs) -> str:
    """Content hash of arrays (dtype, shape, bytes)."""
    h = hashlib.sha1()
    for x in arrs:
        x = np.ascontiguousarray(np.asarray(x))
        h.update(f"{x.dtype.str}{x.shape}".encode())
        h.update(memoryview(x).cast("B"))
    return h.hexdigest()[:16]


def data_key(round_: int, edit_hash: Optional[str], settings: dict, split: str) -> str:
    """Key of one round's on-policy data of one split: the round, the hash of the edit that generated the answers
    ("none" = unedited) and every setting the data depends on (sampling hash, cap, max answer, tau, K, top-k, seeds,
    item ids)."""
    return cfg_hash(dict(v=LABEL_VERSION, round=int(round_), edit=edit_hash or "none", split=split, **settings))


# ------------------------------------------------------------------------------------------------------------ labels
def fork_agree(off_tok: np.ndarray, on_top: np.ndarray, on_p_top: np.ndarray, control: Iterable[int],
               tau: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per answer position j (thinking-OFF chose off_tok[j]; thinking-ON, teacher-forced on the same prefix, has top-1
    on_top[j] with probability on_p_top[j]):
        FORK  = on_top != off_tok and p_on(on_top) >= tau     (ON confidently prefers another token)
        AGREE = on_top == off_tok                             (ON accepts OFF's token: protected)
        neither (ON prefers another token but below tau)      -> unlabelled (excluded from both)
    excluded: off_tok or on_top is a control / template id (te_core.control_ids), never labelled."""
    off_tok, on_top = np.asarray(off_tok, np.int64), np.asarray(on_top, np.int64)
    ctl = np.array(sorted(int(x) for x in control), np.int64) if control else np.zeros(0, np.int64)
    excl = np.isin(off_tok, ctl) | np.isin(on_top, ctl)
    fork = (on_top != off_tok) & (np.asarray(on_p_top, np.float64) >= float(tau)) & ~excl
    agree = (on_top == off_tok) & ~excl
    return fork, agree, excl


def keep_positions(fork: np.ndarray, agree: np.ndarray, K_forks: int, rng: np.random.Generator,
                   max_agree: int) -> Tuple[np.ndarray, np.ndarray, int]:
    """Positions kept for one answer: every FORK up to and including the K-th one, and AGREE positions before the
    K-th fork (all of them if the answer has fewer than K forks), subsampled to max_agree (deterministic given rng).
    -> (fork js, agree js, n_prefix) with n_prefix = the number of answer positions the kept set spans (j < n_prefix);
    after the K-th fork the OFF answer leaves the trajectory a fixed edit would take, so later positions are dropped."""
    f = np.flatnonzero(fork)
    n = len(fork)
    if K_forks > 0 and len(f) >= K_forks:
        f = f[:K_forks]
        n_prefix = int(f[-1]) + 1
    else:
        n_prefix = n
    a = np.flatnonzero(np.asarray(agree)[:n_prefix])
    if max_agree >= 0 and len(a) > max_agree:
        a = np.sort(rng.choice(a, max_agree, replace=False))
    return f.astype(np.int64), a.astype(np.int64), n_prefix


def topk_kl(on_ids: np.ndarray, on_lp: np.ndarray, off_ids: np.ndarray, off_lp: np.ndarray) -> np.ndarray:
    """Approximate KL(ON || OFF) per position from top-k lists (fork_tokens.md Part B (b)): the sum over ON's top-k
    ids of p_on (lp_on - lp_off), with lp_off of an id outside OFF's top-k set to OFF's k-th log-prob (an upper bound
    on that id's log-prob, so the term is a LOWER bound for it). The ON mass outside its top-k is ignored. Report only."""
    on_ids, off_ids = np.asarray(on_ids), np.asarray(off_ids)
    on_lp, off_lp = np.asarray(on_lp, np.float64), np.asarray(off_lp, np.float64)
    P, k = on_ids.shape
    out = np.zeros(P)
    for p in range(P):
        m = dict(zip(off_ids[p].tolist(), off_lp[p].tolist()))
        floor = float(off_lp[p].min())
        lo = np.array([m.get(int(t), floor) for t in on_ids[p]])
        out[p] = float(np.sum(np.exp(on_lp[p]) * (on_lp[p] - lo)))
    return out


def runner_up(off_ids: np.ndarray, off_tok: np.ndarray) -> np.ndarray:
    """The best OFF token other than off_tok per position (from OFF's top-k, sorted by log-prob): the 'b' token of an
    AGREE position's margin (E3: leave-alone positions are held against the runner-up)."""
    off_ids = np.asarray(off_ids)
    out = np.empty(len(off_ids), np.int64)
    for p in range(len(off_ids)):
        row = off_ids[p]
        out[p] = int(row[0]) if int(row[0]) != int(off_tok[p]) else int(row[1])
    return out


def item_stats(fork: np.ndarray, agree: np.ndarray, excl: np.ndarray, off_tok: np.ndarray, digits: set,
               on_top: np.ndarray) -> dict:
    """Per answer: positions, forks, agrees, first fork j, digit forks (off_tok or on_top is a digit token)."""
    f = np.flatnonzero(fork)
    dig = np.isin(np.asarray(off_tok), sorted(digits)) | np.isin(np.asarray(on_top), sorted(digits)) if digits \
        else np.zeros(len(fork), bool)
    return dict(n=int(len(fork)), n_fork=int(len(f)), n_agree=int(np.sum(agree)), n_excl=int(np.sum(excl)),
                first_fork=int(f[0]) if len(f) else None, n_fork_digit=int(np.sum(fork & dig)))


def summarize_items(stats: List[dict], dropped: Dict[str, int]) -> dict:
    """Fork counts, digit share of forks, per-item stats (README 'what is reported')."""
    if not stats:
        return dict(n_items=0, dropped=dropped)
    nf = np.array([s["n_fork"] for s in stats])
    n = np.array([s["n"] for s in stats])
    ff = [s["first_fork"] for s in stats if s["first_fork"] is not None]
    tot_f = int(nf.sum())
    q = lambda x, p: float(np.quantile(x, p)) if len(x) else None          # noqa: E731
    return dict(n_items=len(stats), dropped=dropped, n_positions=int(n.sum()), n_fork=tot_f,
                n_agree=int(sum(s["n_agree"] for s in stats)), n_excl=int(sum(s["n_excl"] for s in stats)),
                fork_rate=float(tot_f / max(1, n.sum())),
                digit_share_of_forks=float(sum(s["n_fork_digit"] for s in stats) / tot_f) if tot_f else None,
                items_with_fork=float(np.mean(nf > 0)), forks_per_item=dict(mean=float(nf.mean()), p10=q(nf, 0.1),
                                                                           median=q(nf, 0.5), p90=q(nf, 0.9)),
                first_fork_j=dict(median=q(np.array(ff), 0.5), p90=q(np.array(ff), 0.9),
                                  share_j0=float(np.mean(np.array(ff) == 0)) if ff else None))


# ---------------------------------------------------------------------------------------------------- round choice
def fork_rate_metric(per_item: List[dict], bad_items: int) -> dict:
    """Round-choice metric of one edit = the thinking-ON fork rate of the edit's OWN val generations: forks / labelled
    answer positions over every position of every kept answer (not just up to K), with every dropped row (cap hit,
    loop, empty) counted as one answer whose every position forks (rate 1, weight = the mean kept answer length), so
    a looping edit cannot look good by having its loops dropped. Lower = closer to what thinking-ON would write."""
    n = np.array([s["n"] for s in per_item], np.float64)
    f = np.array([s["n_fork"] for s in per_item], np.float64)
    w = float(n.mean()) if len(n) else 1.0
    tot_n = float(n.sum()) + bad_items * w
    tot_f = float(f.sum()) + bad_items * w
    return dict(fork_rate=float(tot_f / tot_n) if tot_n else None, n_items=len(per_item), n_bad=int(bad_items),
                fork_rate_kept_only=float(f.sum() / n.sum()) if n.sum() else None)


def choose_round(metrics: Dict[int, Optional[float]]) -> Optional[int]:
    """Lowest fork rate; ties -> the earlier round; rounds without a metric are skipped."""
    ok = [(m, r) for r, m in metrics.items() if m is not None and np.isfinite(m)]
    return min(ok)[1] if ok else None


# ---------------------------------------------------------------------------------------------------- joint LP
def _f32(x) -> np.ndarray:
    x = np.asarray(x)
    return (x.astype(np.uint32) << 16).view(np.float32) if x.dtype == np.uint16 else x.astype(np.float32, copy=False)


def joint_rows(cc: Sequence[np.ndarray], A: Sequence[np.ndarray], rows: np.ndarray, dtype=np.float64) -> np.ndarray:
    """LP rows of the joint J-lens LP at positions `rows`: [c_l(t) a_l(t)]_l concatenated over layers. Per layer the
    product is E3's (think_edit.step_e3 `cc[dpos, None] * Af[dpos]`: float64 c times float32 a, in float64), written
    block by block into a `dtype` array (A may be bf16 bits: converted per layer, rows only), so no full-width float64
    intermediate exists."""
    rows = np.asarray(rows)
    F = [np.asarray(a).shape[1] for a in A]
    out = np.empty((len(rows), int(sum(F))), dtype)
    o = 0
    for c, a, f in zip(cc, A, F):
        out[:, o:o + f] = np.asarray(c, np.float64)[rows, None] * _f32(np.asarray(a)[rows])
        o += f
    return out


def split_v(v: np.ndarray, layers: Sequence[int], F: int) -> Dict[int, np.ndarray]:
    """Joint solution (len(layers) * F) -> {layer: v_l} for layers with a nonzero block."""
    v = np.asarray(v, np.float32)
    if v.shape != (len(layers) * F,):
        raise ValueError(f"joint v has shape {v.shape}, expected ({len(layers) * F},)")
    out = {}
    for i, l in enumerate(layers):
        b = v[i * F:(i + 1) * F]
        if np.any(b != 0):
            out[int(l)] = b.copy()
    return out


def joint_pred(cc: Sequence[np.ndarray], A: Sequence[np.ndarray], vl: Dict[int, np.ndarray], layers: Sequence[int],
               rows: np.ndarray, only: Optional[int] = None) -> np.ndarray:
    """Linearised margin change sum_l c_l(t) (a_l(t) . v_l) at `rows` (only=l: that layer's term alone)."""
    out = np.zeros(len(rows))
    for i, l in enumerate(layers):
        if int(l) not in vl or (only is not None and int(l) != int(only)):
            continue
        out += np.asarray(cc[i], np.float64)[rows] * (_f32(np.asarray(A[i])[rows]).astype(np.float64)
                                                      @ np.asarray(vl[int(l)], np.float64))
    return out


def col_scale(A: Sequence[np.ndarray], rows: np.ndarray, cc: Optional[Sequence[np.ndarray]] = None) -> np.ndarray:
    """Barry's column scale for the joint LP: per layer, std of the RAW down_proj inputs over the LP rows
    (think_edit.col_std's arithmetic, E3's `col_std(Af[labelled_rows(fit)])`) TIMES rms_t(c_l(t)) over the same rows
    (rev 3, audit M1): the joint column is c_l(t) a_l,j(t), so the ranking |v_j| * scale_j must be invariant to
    c_l -> g c_l, a_l -> a_l / g (which leaves the LP unchanged). With one layer the factor is common to every column,
    so the ranking (and E3 parity) is unchanged. Concatenated in layer order."""
    rows = np.asarray(rows)
    out = []
    for i, a in enumerate(A):
        s = col_std(np.asarray(a)[rows])
        if cc is not None:
            s = s * float(np.sqrt(np.mean(np.asarray(cc[i], np.float64)[rows] ** 2)))
        out.append(s)
    return np.concatenate(out)


def col_std(X) -> np.ndarray:
    """think_edit.col_std (same chunked float64 arithmetic; uint16 = bf16 bits), without importing think_edit."""
    n = len(X)
    s1 = s2 = 0.0
    for i in range(0, n, 2048):
        x = X[i:i + 2048]
        x = (np.asarray(x, np.uint16).astype(np.uint32) << 16).view(np.float32) if x.dtype == np.uint16 else \
            np.asarray(x, np.float32)
        x = x.astype(np.float64)
        s1 = s1 + x.sum(0)
        s2 = s2 + (x * x).sum(0)
    m = s1 / max(n, 1)
    return np.sqrt(np.maximum(s2 / max(n, 1) - m * m, 0.0))


def accuracy(pred: np.ndarray, act: np.ndarray) -> dict:
    """J-lens accuracy of one verification: pearson, spearman, median / mean ratio realised / predicted (|pred| > 0),
    slope of the least-squares fit act ~ pred through the origin, n."""
    pred, act = np.asarray(pred, np.float64), np.asarray(act, np.float64)
    if len(pred) == 0:
        return dict(n=0, pearson=None, spearman=None, median_ratio=None, mean_pred=None, mean_act=None, slope=None)
    ok = np.abs(pred) > 1e-9
    r = act[ok] / pred[ok]
    return dict(n=int(len(pred)), pearson=K.pearson(pred, act), spearman=K.spearman(pred, act),
                median_ratio=float(np.median(r)) if ok.any() else None, mean_pred=float(pred.mean()) if len(pred) else None,
                mean_act=float(act.mean()) if len(act) else None,
                slope=float(np.dot(pred, act) / np.dot(pred, pred)) if np.dot(pred, pred) > 0 else None)


def jlens_layers(oinfo: dict, band: Sequence[int]) -> List[int]:
    """The band layers that pass think_edit's J-lens offset check (te jlens_orientation: J[l] is the best reader of
    layer l, i.e. winner == 0); README: 'te_core.jlens_band: 10..24, or the subset passing e2's checks'."""
    per = (oinfo.get("offset_check") or {}).get("per_layer") or {}
    out = []
    for l in band:
        e = per.get(l) or per.get(str(l))
        if e is None or "winner" not in e:            # rev 3 (audit N1): a layer the check did not cover fails loudly
            raise ValueError(f"J-lens offset check has no entry for band layer {l}")
        if int(e["winner"]) == 0:
            out.append(int(l))
    return out


def write_json(path: str, obj) -> None:
    K.write_json(path, obj)


def jdump(obj) -> str:
    return json.dumps(obj, default=K._np_default)
