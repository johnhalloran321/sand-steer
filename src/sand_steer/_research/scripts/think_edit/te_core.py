"""think_edit core: model-free pieces (numpy / scipy only) shared by the four think_edit experiments.

    labels      teacher-forced positions -> divergent ("change") / agreeing ("leave alone") masks, template and
                control tokens excluded from both; deterministic per-item position sampling
    LP          weight-space LP after Barry (nathan.rs/posts/weight-space-lp, as summarised in the design note
                EXP_lastlayer_dim_lp_rdo.md): min sum |v_j| over MLP output columns s.t. push >= delta on change
                tokens and |push| <= eps on leave-alone tokens, slacks penalised; solve, keep top-k columns,
                re-solve. scipy.optimize.linprog (HiGHS). ATTRIBUTION (research/barry_code_review.md): the
                768-column prefilter (mean_div^2 / (mean_agree(a^2) + floor)) is OUR addition, not Barry's; his code
                solves stage 1 over all columns, ranks by |v_j| * std(h_j) and re-solves with L1 weight 1e-3 (ours:
                top-k by |v_j|, re-solve with cost 1). Barry's recipe is ported as an ablation (lp_fit_barry,
                pdhg; MIT, attribution below).
    metrics     teacher-forced flip / keep / KL aggregation, screening order, the val selection rule
    J-lens      structure parsing of the pre-fitted lens file, the workspace band
    compute     wall-time / GPU-hour ledger (user requirement)
Nothing here loads a model or touches MLX, except: backend="mlx" on pdhg / lp_fit_barry dispatches (lazily) to
te_lp_mlx (stage mlx_lp: the same PDHG on the MLX device, in the model process); the default "numpy" is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

CONTROL_STRINGS = ("<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>")


# ------------------------------------------------------------------------------------------------------ compute ledger
class Ledger:
    """Wall time per named stage. `device` is "gpu" for a stage that runs MLX work in the model process, "cpu" for
    numpy / scipy work (the model stays loaded, so the process still holds the GPU: `held_gpu_h` counts both).
    gpu_h = wall hours of "gpu" stages (one model process at a time, so wall time == GPU time)."""

    def __init__(self, path: Optional[str] = None, tag: Optional[str] = None):
        """`path`: a JSONL file; rows of earlier (interrupted) runs are loaded and every new row is appended at once,
        so a resumed step still accounts for the time already spent. Only rows with the same `tag` (the step's
        settings hash) are loaded: a rerun under new settings does not inherit the old run's hours."""
        self.path, self.tag = path, tag
        self.run = time.strftime("%Y%m%d-%H%M%S")
        self.rows: List[dict] = []
        if path and os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue                   # torn last line
                    if r.get("tag") == tag:
                        self.rows.append(r)
        self.t_start = time.time()

    def _push(self, row: dict) -> None:
        row["run"], row["tag"] = self.run, self.tag
        self.rows.append(row)
        if self.path:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "a") as f:
                f.write(json.dumps(row) + "\n")

    @contextmanager
    def stage(self, name: str, device: str = "gpu", **extra):
        t0 = time.time()
        try:
            yield
        finally:
            w = time.time() - t0
            self._push(dict(stage=name, device=device, wall_s=round(w, 2),
                            gpu_h=round(w / 3600.0, 5) if device == "gpu" else 0.0, **extra))

    def add(self, name: str, wall_s: float, device: str = "gpu", **extra):
        self._push(dict(stage=name, device=device, wall_s=round(float(wall_s), 2),
                        gpu_h=round(float(wall_s) / 3600.0, 5) if device == "gpu" else 0.0, **extra))

    def totals(self) -> dict:
        g = sum(r["gpu_h"] for r in self.rows)
        c = sum(r["wall_s"] for r in self.rows if r["device"] == "cpu") / 3600.0
        o = sum(r["wall_s"] for r in self.rows if r["device"] == "cpu_overlapped") / 3600.0
        by: Dict[str, float] = {}
        for r in self.rows:
            if r["device"] == "cpu_overlapped":        # rev 7: worker time overlapped with GPU work (not held)
                continue
            k = r["stage"].split(".")[0]
            by[k] = by.get(k, 0.0) + r["wall_s"] / 3600.0
        return dict(gpu_h=round(g, 4), cpu_h_in_model_process=round(c, 4), held_gpu_h=round(g + c, 4),
                    cpu_overlapped_h=round(o, 4), by_group_h={k: round(v, 4) for k, v in by.items()})

    def to_json(self) -> dict:
        return dict(stages=self.rows, totals=self.totals())


# --------------------------------------------------------------------------------------------------------- labels
def control_ids(tok, style=None, extra: Iterable[int] = ()) -> set:
    """Template / control ids never used as a label: the tokenizer's special ids, the thinking tags, role markers and
    the stop ids. A position whose forced token OR whose thinking-off top-1 is one of them is excluded from both the
    change and the leave-alone sets (Lazarus p12: edits key on such cues; design note E1 "Labels")."""
    out = set(int(x) for x in (getattr(tok, "all_special_ids", None) or []))
    out |= set(int(x) for x in extra)
    if style is not None:
        for x in (getattr(style, "open_id", None), getattr(style, "end_id", None)):
            if x is not None and int(x) >= 0:
                out.add(int(x))
    conv = getattr(tok, "convert_tokens_to_ids", None)
    unk = getattr(tok, "unk_token_id", None)
    if conv is not None:
        for s in CONTROL_STRINGS:
            try:
                i = conv(s)
            except Exception:       # noqa: BLE001 - a tokenizer without the string
                continue
            if isinstance(i, int) and i >= 0 and i != unk:
                out.add(i)
    return out


def label_masks(targets: np.ndarray, top1: np.ndarray, control: set) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (div, agree, excluded) boolean masks over positions. div = thinking-off top-1 != forced (thinking-on) token,
    agree = equal; excluded = forced token or off top-1 is a control id. div and agree are disjoint and never contain
    an excluded position."""
    targets, top1 = np.asarray(targets), np.asarray(top1)
    ctl = np.array(sorted(control), dtype=np.int64) if control else np.zeros(0, np.int64)
    excl = np.isin(targets, ctl) | np.isin(top1, ctl)
    div = (top1 != targets) & ~excl
    agree = (top1 == targets) & ~excl
    return div, agree, excl


def item_rng(seed: int, item_id: str) -> np.random.Generator:
    h = int(hashlib.sha1(f"{seed}:{item_id}".encode()).hexdigest()[:12], 16)
    return np.random.default_rng(h)


def sample_positions(div: np.ndarray, agree: np.ndarray, rng: np.random.Generator, max_div: int, max_agree: int,
                     min_agree: int) -> Tuple[np.ndarray, np.ndarray]:
    """Per item: up to max_div divergent positions (random subset, sorted) and max(min_agree, #div kept) agreeing
    positions capped at max_agree. Deterministic given rng."""
    d = np.flatnonzero(div)
    a = np.flatnonzero(agree)
    if len(d) > max_div:
        d = np.sort(rng.choice(d, max_div, replace=False))
    na = min(len(a), max_agree, max(min_agree, len(d)))
    if len(a) > na:
        a = np.sort(rng.choice(a, na, replace=False))
    return d.astype(np.int64), a.astype(np.int64)


# ------------------------------------------------------------------------------------------------------------ LP
def prefilter_columns(A_div: np.ndarray, A_agree: np.ndarray, P: int) -> np.ndarray:
    """Candidate MLP columns for the LP: score_j = mean_div(a_j)^2 / (mean_agree(a_j^2) + 1e-6): columns that fire on
    change tokens and are quiet on leave-alone tokens (a push from column j is a_j(t) * v_j). Top-P, sorted."""
    md = np.asarray(A_div, np.float64).mean(0)
    ea = (np.asarray(A_agree, np.float64) ** 2).mean(0) if len(A_agree) else np.zeros_like(md)
    s = md ** 2 / (ea + max(1e-6, 1e-3 * float(np.median(ea))))      # relative floor: near-dead columns rank low
    P = min(int(P), len(s))
    return np.sort(np.argsort(-s, kind="stable")[:P])


def lp_size(n_div: int, n_agree: int, n_cols: int) -> dict:
    nnz = (n_div + 2 * n_agree) * 2 * n_cols + n_div + 2 * n_agree
    return dict(n_div=n_div, n_agree=n_agree, n_cols=n_cols, n_vars=2 * n_cols + n_div + n_agree,
                n_rows=n_div + 2 * n_agree, nnz=int(nnz), approx_mb=round(nnz * 12 / 2 ** 20, 1))


def solve_lp(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, C: float, time_limit: float = 600.0,
             max_nnz: int = 30_000_000) -> Tuple[np.ndarray, dict]:
    """min sum(v+ + v-) + C (sum xi + sum zeta)
       s.t. A_div v + xi >= delta,  |A_agree v| <= eps + zeta,  v = v+ - v-, all >= 0.
    `delta` / `eps` are scalars or per-row arrays. Returns (v, info); v is None if HiGHS fails."""
    from scipy import sparse
    from scipy.optimize import linprog
    A_div = np.asarray(A_div, np.float64)
    A_agree = np.asarray(A_agree, np.float64).reshape(-1, A_div.shape[1])
    nD, P = A_div.shape
    nA = A_agree.shape[0]
    sz = lp_size(nD, nA, P)
    if sz["nnz"] > max_nnz:
        raise ValueError(f"LP too large: {sz} (raise the prefilter / subsample limits)")
    dl = np.broadcast_to(np.asarray(delta, np.float64), (nD,))
    ep = np.broadcast_to(np.asarray(eps, np.float64), (nA,))
    Z = lambda r, c: sparse.csr_matrix((r, c))                                       # noqa: E731
    I = lambda n: sparse.identity(n, format="csr")                                   # noqa: E731
    Ad, Aa = sparse.csr_matrix(A_div), sparse.csr_matrix(A_agree)
    rows = [sparse.hstack([-Ad, Ad, -I(nD), Z(nD, nA)])]
    b = [-dl]
    if nA:
        rows += [sparse.hstack([Aa, -Aa, Z(nA, nD), -I(nA)]), sparse.hstack([-Aa, Aa, Z(nA, nD), -I(nA)])]
        b += [ep, ep]
    A_ub = sparse.vstack(rows, format="csr")
    c = np.concatenate([np.ones(2 * P), np.full(nD + nA, float(C))])
    t0 = time.time()
    res = linprog(c, A_ub=A_ub, b_ub=np.concatenate(b), bounds=(0, None), method="highs",
                  options=dict(time_limit=float(time_limit), presolve=True))
    info = dict(size=sz, status=int(res.status), message=str(res.message), solve_s=round(time.time() - t0, 2))
    if res.x is None or res.status not in (0,):
        return None, info
    x = res.x
    v = x[:P] - x[P:2 * P]
    xi, ze = x[2 * P:2 * P + nD], x[2 * P + nD:]
    push_d, push_a = A_div @ v, A_agree @ v
    info.update(objective=float(res.fun), l1=float(np.abs(v).sum()), nnz_v=int((np.abs(v) > 1e-9).sum()),
                div_satisfied=float(np.mean(push_d >= dl - 1e-7)) if nD else None,
                agree_within=float(np.mean(np.abs(push_a) <= ep + 1e-7)) if nA else None,
                slack_div_sum=float(xi.sum()), slack_agree_sum=float(ze.sum()))
    return v, info


def lp_fit(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, C: float, prefilter: int, k: int,
           time_limit: float = 600.0) -> Tuple[Optional[np.ndarray], dict]:
    """Two-stage LP over the full column space F = A.shape[1]: prefilter to `prefilter` columns (OUR addition, not in
    Barry's code; see the module docstring), solve, keep the top-k |v_j|, re-solve on those columns only. Returns (v of length F with <= k nonzeros, info)."""
    F = A_div.shape[1]
    cols = prefilter_columns(A_div, A_agree, prefilter)
    v1, i1 = solve_lp(A_div[:, cols], A_agree[:, cols], delta, eps, C, time_limit)
    info = dict(prefilter=int(len(cols)), k=int(k), stage1=i1)
    if v1 is None:
        return None, info
    keep = cols[np.sort(np.argsort(-np.abs(v1), kind="stable")[:min(k, len(cols))])]
    v2, i2 = solve_lp(A_div[:, keep], A_agree[:, keep], delta, eps, C, time_limit)
    info["stage2"] = i2
    if v2 is None:
        return None, info
    v = np.zeros(F, np.float64)
    v[keep] = v2
    info["columns"] = [int(c) for c in keep[np.abs(v2) > 1e-9]]
    return v.astype(np.float32), info


# --------------------------------------------------------------------- LP column-selection ablation: Barry's recipe
# Ported (re-implemented in numpy, nothing executed) from Nathan Barry, weight-space-lp (MIT License, Copyright (c) 2026
# Nathan Barry), read at research/scratch_barry/src/weight-space-lp-main/:
#   src/wslp/lp.py:125-182   pdhg(): Chambolle-Pock on the slack-eliminated hinge form, power-iteration step sizes
#                            (:144-150, tau*sigma*||K||^2 = 0.95^2), soft-threshold L1 prox (:165), |v| <= v_max clamp
#                            (:166-167, v_max = 10 from Spec :29), best objective tracked every 200 its (:171-175),
#                            stop after it > 2000 when the objective moved < tol over 5 checks (:178)
#   scripts/e2_sparsity_sweep.py:41  stage 1 over ALL columns, cost 1, omega = 100
#   scripts/e2_sparsity_sweep.py:42  scale = std(h) over the fit tokens
#   scripts/e2_sparsity_sweep.py:45  support = top-k of |v| * scale
#   scripts/e2_sparsity_sweep.py:46-47  stage 2 on that support with L1 cost 1e-3, omega = 100
#   docs/WRITEUP.md:134-135  k = 8 per layer picked
# Sign mapping: his R rows are v.h <= -delta (push down); our change rows are a.v >= delta, i.e. his form with
# H_R = -A_div. P rows |a.v| <= eps are identical. The same C, delta and eps as our LP are used.
# Bound: his |v_j| <= v_max = 10 (lp.py:29, :166-167) is absolute with delta ~ 1 (0.961 / 1.271; review §2), i.e.
# v_max ~ 10 x delta; our delta is relative (0.1 x mean ||h||, ~5-67 across layers), so the caller passes
# v_max = 10 x delta (rev 6, audit must-fix); n_at_vmax in the info counts columns at the bound.
# The pdhg / lp_fit_barry code below is a port of that MIT-licensed code; its notice, as required:
#   MIT License
#
#   Copyright (c) 2026 Nathan Barry
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
def _lp_mlx():
    """te_lp_mlx (stage mlx_lp), imported only when backend="mlx" is requested."""
    import sys
    d = os.path.dirname(os.path.abspath(__file__))
    if d not in sys.path:
        sys.path.insert(0, d)
    import te_lp_mlx
    return te_lp_mlx


def pdhg(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, C: float, cost=None, v_max: float = 10.0,
         iters: int = 20000, tol: float = 1e-5, omega: float = 100.0, seed: int = 0, backend: str = "numpy"
         ) -> Tuple[np.ndarray, dict]:
    """min sum_j cost_j |v_j| + C sum_div max(0, delta - a.v) + C sum_agree max(0, |a.v| - eps), |v_j| <= v_max:
    the LP solve_lp states (slacks eliminated), by PDHG in float32 numpy (Barry's lp.pdhg, ported).
    backend="mlx": the same algorithm on the MLX device (te_lp_mlx.pdhg; stage mlx_lp)."""
    if backend != "numpy":
        LM = _lp_mlx()
        LM.check_backend(backend)
        return LM.pdhg(A_div, A_agree, delta, eps, C, cost=cost, v_max=v_max, iters=iters, tol=tol, omega=omega,
                       seed=seed)
    t0 = time.time()
    Ad = np.asarray(A_div, np.float32)
    Aa = np.asarray(A_agree, np.float32).reshape(-1, Ad.shape[1])
    K_ = np.concatenate([-Ad, Aa])
    nR, P = Ad.shape
    dl = np.broadcast_to(np.asarray(delta, np.float32), (nR,)).astype(np.float32)
    ep = np.broadcast_to(np.asarray(eps, np.float32), (len(Aa),)).astype(np.float32)
    cst = np.ones(P, np.float32) if cost is None else np.broadcast_to(np.asarray(cost, np.float32), (P,)).astype(np.float32)
    x = np.random.default_rng(seed).standard_normal(P).astype(np.float32)
    for _ in range(50):
        x = K_.T @ (K_ @ x)
        x /= np.linalg.norm(x) + 1e-30
    L = float(np.linalg.norm(K_ @ x))
    tau, sigma = 0.95 / (L * omega), 0.95 * omega / L

    def objective(v):
        z = K_ @ v
        return float((cst * np.abs(v)).sum() + C * np.maximum(z[:nR] + dl, 0).sum()
                     + C * np.maximum(np.abs(z[nR:]) - ep, 0).sum())
    v = np.zeros(P, np.float32)
    vbar, y = v.copy(), np.zeros(K_.shape[0], np.float32)
    best, hist, it = (np.inf, v.copy()), [], 0
    for it in range(iters):
        w = y + sigma * (K_ @ vbar)
        y = np.concatenate([np.clip(w[:nR] + sigma * dl, 0, C),
                            np.sign(w[nR:]) * np.minimum(np.maximum(np.abs(w[nR:]) - sigma * ep, 0), C)])
        u = v - tau * (K_.T @ y)
        vn = np.sign(u) * np.maximum(np.abs(u) - tau * cst, 0)
        if v_max:
            vn = np.clip(vn, -v_max, v_max)
        vbar = 2 * vn - v
        v = vn.astype(np.float32)
        if it % 200 == 0 or it == iters - 1:
            obj = objective(v)
            if obj < best[0]:
                best = (obj, v.copy())
            hist.append(obj)
            if it > 2000 and len(hist) > 5 and abs(hist[-5] - obj) < tol * max(1.0, abs(obj)):
                break
    vb = best[1].astype(np.float64)
    push_d, push_a = Ad @ vb, Aa @ vb
    n_at = int((np.abs(vb) >= float(v_max) * (1 - 1e-6)).sum()) if v_max else 0
    info = dict(solver="pdhg", iters=int(it + 1), v_max=float(v_max) if v_max else None, n_at_vmax=n_at, objective=float(best[0]), l1=float(np.abs(vb).sum()),
                nnz_v=int((np.abs(vb) > 1e-9).sum()), solve_s=round(time.time() - t0, 2), status=0,
                div_satisfied=float(np.mean(push_d >= dl - 1e-4)) if nR else None,
                agree_within=float(np.mean(np.abs(push_a) <= ep + 1e-4)) if len(Aa) else None,
                size=dict(n_div=int(nR), n_agree=int(len(Aa)), n_cols=int(P), dense_mb=round(K_.nbytes / 2 ** 20, 1)))
    return vb, info


def lp_fit_barry(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, C: float, k: int = 8, scale=None,
                 iters: int = 20000, omega: float = 100.0, tol: float = 1e-5, v_max: Optional[float] = None,
                 backend: str = "numpy") -> Tuple[Optional[np.ndarray], dict]:
    """Barry's column selection (ablation arm): stage 1 PDHG over ALL columns with L1 cost 1, rank columns by
    |v_j| * scale_j (scale = std of the raw down_proj inputs over the fit rows), keep the top k, stage 2 PDHG on that
    support with L1 cost 1e-3 (see the attribution block above). `v_max` (|v_j| bound) defaults to 10 x max(delta),
    Barry's ratio (see above). `scale` = std over the LABELLED fit tokens (his e2_sparsity_sweep.py:28,42:
    `fitR, fitP = (lab == 2) & ~ho, (lab == 0) & ~ho`; `scale = h[fitP | fitR].std(0)`); the fallback is the LP rows.
    Returns (v of length F with <= k nonzeros, info). backend="mlx": both stages on the MLX device (stage mlx_lp);
    the info then also carries the top-k boundary gap and near-tie flag (support_cut) and stage-2 small entries."""
    F = A_div.shape[1]
    if v_max is None:
        v_max = 10.0 * float(np.max(np.asarray(delta, np.float64)))
    if scale is None:
        scale = np.concatenate([np.asarray(A_div, np.float64), np.asarray(A_agree, np.float64).reshape(-1, F)]).std(0)
    v1, i1 = pdhg(A_div, A_agree, delta, eps, C, cost=1.0, v_max=v_max, iters=iters, tol=tol, omega=omega,
                  backend=backend)
    info = dict(variant="barry", k=int(k), stage1=i1)
    if not np.isfinite(i1["objective"]):
        return None, info
    keep = np.sort(np.argsort(-(np.abs(v1) * np.asarray(scale, np.float64)), kind="stable")[:min(k, F)])
    if backend != "numpy":                 # mlx_lp: a support that float32 reordering could flip is never silent
        info["support_cut"] = dict(_lp_mlx().topk_margin(np.abs(v1) * np.asarray(scale, np.float64), min(k, F)),
                                   support=[int(c) for c in keep])
        if info["support_cut"]["near_tie"]:
            print(f"TE_LP_NEAR_TIE support k={k} gap_rel={info['support_cut']['gap_rel']:.3g}", flush=True)
    v2, i2 = pdhg(np.asarray(A_div)[:, keep], np.asarray(A_agree).reshape(-1, F)[:, keep], delta, eps, C, cost=1e-3,
                  v_max=v_max, iters=iters, tol=tol, omega=omega, backend=backend)
    info["stage2"] = i2
    if backend != "numpy":
        info["stage2_small_nonzero"] = _lp_mlx().stage2_small(v2)
    v = np.zeros(F, np.float64)
    v[keep] = v2
    if not np.any(v2):
        return None, info
    info["columns"] = [int(c) for c in keep[np.abs(v2) > 1e-9]]
    return v.astype(np.float32), info


# ------------------------------------------------------------------------------------------------- tf metrics
def tf_metrics(top1_new: np.ndarray, targets: np.ndarray, is_div: np.ndarray, kl: np.ndarray,
               dlogp: np.ndarray) -> dict:
    """Teacher-forced effect of one edit at the sampled positions.
        flip_div    share of change positions whose edited top-1 is the thinking-on token
        keep_agree  share of leave-alone positions whose top-1 is still the forced token
        kl_agree    mean KL(base || edited) over leave-alone positions (nats)
        dlogp_div   mean change of log p(thinking-on token) at change positions
        tf_score    flip_div - (1 - keep_agree)   (pre-registered screening score; ties -> lower kl_agree)"""
    top1_new, targets = np.asarray(top1_new), np.asarray(targets)
    d = np.asarray(is_div, bool)
    a = ~d
    hit = top1_new == targets
    out = dict(n_div=int(d.sum()), n_agree=int(a.sum()),
               flip_div=float(hit[d].mean()) if d.any() else None,
               keep_agree=float(hit[a].mean()) if a.any() else None,
               kl_agree=float(np.asarray(kl)[a].mean()) if a.any() else None,
               kl_div=float(np.asarray(kl)[d].mean()) if d.any() else None,
               dlogp_div=float(np.asarray(dlogp)[d].mean()) if d.any() else None)
    out["tf_score"] = (None if out["flip_div"] is None or out["keep_agree"] is None else
                       float(out["flip_div"] - (1.0 - out["keep_agree"])))
    return out


def screen_order(rows: List[dict]) -> List[dict]:
    """Pre-registered screening order: higher tf_score, then lower kl_agree, then the config name."""
    def key(r):
        m = r["tf"]
        s = m.get("tf_score")
        return (-(s if s is not None else -9.0), m.get("kl_agree") if m.get("kl_agree") is not None else 9e9,
                r["name"])
    return sorted(rows, key=key)


def select_val(rows: List[dict], off_acc: float, off_tokens: float, ratio_max: float) -> Tuple[Optional[dict], dict]:
    """Rows = [base] + finalists: best val accuracy among rows within ratio_max x thinking-off tokens (tie: fewer
    tokens, then name); it must STRICTLY beat thinking-off on val; otherwise -- including when no finalist is within
    the budget -- the pick is base (no edit, None)."""
    if not rows:
        return None, dict(reason="no rows")
    ok = [r for r in rows if r["mean_gen_tokens"] <= ratio_max * off_tokens]
    if not ok:      # rev 2 default (reviewer): [base] + grid -> base is the only row within budget -> no edit
        best = sorted(rows, key=lambda r: (-r["acc"], r["mean_gen_tokens"], r["name"]))[0]
        return None, dict(best=None, best_over_budget=best["name"], best_over_budget_acc=best["acc"], off_acc=off_acc,
                          within_budget=False, beats_base=False, reason="no finalist within the token budget")
    best = sorted(ok, key=lambda r: (-r["acc"], r["mean_gen_tokens"], r["name"]))[0]
    info = dict(best=best["name"], best_acc=best["acc"], off_acc=off_acc, within_budget=True,
                beats_base=bool(best["acc"] > off_acc))
    return (best if info["beats_base"] else None), info


# -------------------------------------------------------------------------------------------------------- J-lens
def jlens_band(n_layers: int, lo_frac: float = 1.0 / 3.0, top_excl: int = 3) -> List[int]:
    """Workspace band (design note E2: "noisy in the first third; last few layers select the output"): layers
    ceil(n * lo_frac) .. n - 1 - top_excl. Qwen3-1.7B (28 layers): 10..24."""
    lo = int(np.ceil(n_layers * lo_frac))
    return list(range(lo, n_layers - top_excl))


_LAYER_RE = re.compile(r"(\d+)")


def parse_jlens(tensors: Dict[str, np.ndarray], n_layers: int, d: int) -> Tuple[Dict[int, np.ndarray], dict]:
    """Find the per-layer d x d Jacobian-lens matrices in a flat {name: array} dict (the torch file, converted).
    Accepted: one (L, d, d) stack (layer = index; L in {n_layers, n_layers - 1, n_layers + 1}, the +1 case being an
    embedding-layer entry at index 0, recorded as `offset`), or separate (d, d) entries whose names contain exactly
    one integer = the layer index. Anything else fails loudly with the observed structure."""
    shapes = {k: tuple(np.shape(v)) for k, v in tensors.items()}
    stacks = [k for k, s in shapes.items() if len(s) == 3 and s[1:] == (d, d)]
    mats = [k for k, s in shapes.items() if s == (d, d)]
    info = dict(shapes={k: list(s) for k, s in shapes.items()})
    if len(stacks) == 1 and not mats:
        arr = tensors[stacks[0]]
        L = arr.shape[0]
        if L == n_layers + 1:
            off = 1
        elif L in (n_layers, n_layers - 1):
            off = 0
        else:
            raise ValueError(f"J-lens stack {stacks[0]} has {L} layers; model has {n_layers}: {info}")
        info.update(kind="stack", key=stacks[0], offset=off)
        return {l: np.asarray(arr[l + off], np.float32) for l in range(min(n_layers, L - off))}, info
    if mats and not stacks:
        out = {}
        for k in mats:
            nums = _LAYER_RE.findall(k)
            if len(nums) != 1:
                raise ValueError(f"J-lens entry {k!r}: cannot read one layer index from the name: {info}")
            l = int(nums[0])
            if l in out:
                raise ValueError(f"J-lens layer {l} appears twice: {info}")
            out[l] = np.asarray(tensors[k], np.float32)
        if max(out) >= n_layers + 1:
            raise ValueError(f"J-lens layer index {max(out)} out of range for {n_layers} layers: {info}")
        info.update(kind="per_layer", n=len(out))
        return out, info
    raise ValueError(f"unrecognised J-lens structure (expected one (L,{d},{d}) stack or ({d},{d}) per-layer "
                     f"entries): {info}")


def spearman(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    from scipy.stats import spearmanr
    return float(spearmanr(x, y).statistic)


def pearson(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def rank_layers(scores: Dict[int, Optional[float]]) -> List[int]:
    """Higher score first; ties -> lower layer; None last."""
    return sorted(scores, key=lambda l: (scores[l] is None, -(scores[l] or 0.0), l))


def secant_update(c: np.ndarray, pred: np.ndarray, actual: np.ndarray, lo: float = 0.1, hi: float = 3.0,
                  min_pred: float = 1e-3) -> Tuple[np.ndarray, dict]:
    """E3 re-linearisation: per verified position, rho = actual / predicted margin change (clipped to [lo, hi]); the
    coefficient is rescaled by rho. Positions with |pred| < min_pred keep the global median rho."""
    pred, actual = np.asarray(pred, np.float64), np.asarray(actual, np.float64)
    okp = np.abs(pred) >= min_pred
    rho = np.full(len(pred), np.nan)
    rho[okp] = actual[okp] / pred[okp]
    med = float(np.nanmedian(rho)) if okp.any() else 1.0
    rho = np.where(np.isfinite(rho), rho, med)
    rho = np.clip(rho, lo, hi)
    return np.asarray(c, np.float64) * rho, dict(median_ratio=med, corr=pearson(pred, actual),
                                                n=int(len(pred)), n_valid=int(okp.sum()))


# --------------------------------------------------------------------------------------------------------- misc
def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_json(path: str, obj) -> None:
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_np_default)
    os.replace(tmp, path)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def cfg_hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=_np_default).encode()).hexdigest()[:12]
