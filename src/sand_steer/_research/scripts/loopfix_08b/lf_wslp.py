"""Vendored from Nathan Barry's weight-space-lp (https://github.com/nathanrs/weight-space-lp, commit
a7de510b204cf5263780bf481198567225ded4c8), MIT License, Copyright (c) 2026 Nathan Barry -- full text in
LICENSE.weight-space-lp next to this file. Model-free parts only (numpy), ported with the smallest changes:

  dup_mask / onset / Labels / label      src/wslp/loops.py (VERBATIM logic and constants K, FRAC, GAP)
  pick_positions                         src/wslp/collect.py `collect` loop without the model (TAIL, MAX_FINISHED,
                                         MAX_CTX, N_P, N_ON, N_DUR; one rng(seed) over the traces in order)
  heldout_split                          src/wslp/acts.py `load` (80/20 trace split, rng(0))
  pdhg_ref                               src/wslp/lp.py `pdhg` transliterated from torch to numpy float32 (REFERENCE for
                                         the parity test only; the stage solves with think_edit's te_core.pdhg). One
                                         change: his power-iteration start is torch.randn (unseeded); here x0 is given.

Changes vs his source are marked `# LF:`. Nothing here loads a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------------------------- loops.py (verbatim)
K, FRAC, GAP = 16, 0.8, 256


def dup_mask(ids: np.ndarray, k: int = K) -> np.ndarray:
    seen, out = set(), np.zeros(len(ids), bool)
    for t in range(k - 1, len(ids)):
        w = ids[t - k + 1:t + 1].tobytes()
        out[t] = w in seen
        seen.add(w)
    return out


def onset(dup: np.ndarray, frac: float = FRAC, min_tail: int = 512) -> Optional[int]:
    n = len(dup)
    if n < min_tail:
        return None
    suffix = np.cumsum(dup[::-1])[::-1] / np.arange(n, 0, -1)
    ok = np.flatnonzero((suffix >= frac) & dup & (np.arange(n) <= n - min_tail))
    return int(ok[0]) if len(ok) else None


@dataclass
class Labels:
    onset: Optional[int]       # in response-token coordinates
    R_onset: np.ndarray        # response-token positions
    R_during: np.ndarray
    P: np.ndarray


def label(resp_ids: np.ndarray, cut: bool) -> Labels:
    resp_ids = np.asarray(resp_ids, np.int64)          # LF: his ids are np.int64 (collect.py); fixes the window bytes
    dup = dup_mask(resp_ids)
    o = onset(dup) if cut else None
    n = len(resp_ids)
    if o is None:
        P = np.arange(n) if not cut else np.arange(0)   # cut traces without a detected loop: unlabeled
        return Labels(None, np.arange(0), np.arange(0), P)
    R_on = np.arange(max(o - 16, 0), min(o + 48, n))
    t = np.arange(o + 64, n)
    return Labels(o, R_on, t[dup[o + 64:]], np.arange(0, max(o - GAP, 0)))


# ---------------------------------------------------------------------------------------------- collect.py (no model)
TAIL, MAX_FINISHED, MAX_CTX = 1024, 8192, 16384
N_P, N_ON, N_DUR = 256, 64, 64
NAMES = {0: "P", 1: "R_onset", 2: "R_during"}


def pick_positions(traces: Sequence[dict], seed: int = 0) -> List[dict]:
    """traces: [{"id", "n_prompt", "resp" (response token ids), "cut"}] in order. Returns, per USED trace,
    {"ti", "id", "onset", "end", "pick": [(label, response position)]} exactly as his collect() picks them: one
    rng(seed) consumed trace by trace, label by label (P, R_onset, R_during), sorted within a label."""
    rng = np.random.default_rng(seed)
    out = []
    for ti, tr in enumerate(traces):
        rids = np.asarray(tr["resp"], np.int64)
        L = label(rids, bool(tr["cut"]))
        if L.onset is None and tr["cut"]:
            continue
        end = L.onset + TAIL if L.onset is not None else MAX_FINISHED
        end = min(end, len(rids), MAX_CTX - int(tr["n_prompt"]))
        pick = []
        for lab, arr, k in ((0, L.P, N_P), (1, L.R_onset, N_ON), (2, L.R_during, N_DUR)):
            arr = arr[arr < end]
            if len(arr) > k:
                arr = np.sort(rng.choice(arr, k, replace=False))
            pick += [(lab, int(t)) for t in arr]
        if not pick:
            continue
        out.append(dict(ti=ti, id=tr["id"], onset=L.onset, end=int(end), pick=pick))
    return out


# ---------------------------------------------------------------------------------------------- acts.py
def heldout_split(trace: np.ndarray, heldout_frac: float = 0.2, seed: int = 0) -> np.ndarray:
    traces = np.unique(trace)
    rng = np.random.default_rng(seed)
    held = set(rng.choice(traces, int(len(traces) * heldout_frac), replace=False).tolist())
    return np.array([t in held for t in trace])


# ---------------------------------------------------------------------------------------------- lp.py pdhg (numpy)
def pdhg_ref(H_R, H_P, delta_R, eps: float, C: float, cost=None, support=None, v_max: float = 10.0,
             iters: int = 20000, tol: float = 1e-5, omega: float = 1.0, x0=None) -> Tuple[np.ndarray, list]:
    """His `pdhg` (LP-A: min sum c_j|v_j| + C sum_R max(0, h.v + delta) + C sum_P max(0, |h.v| - eps)), float32."""
    f32 = np.float32
    cols = np.arange(H_R.shape[1]) if support is None else np.asarray(support)
    Km = np.concatenate([H_R[:, cols], H_P[:, cols]]).astype(f32)
    nR = len(H_R)
    delta = np.asarray(delta_R, f32)
    eps, C = float(eps), float(C)
    cst = np.ones(len(cols), f32) if cost is None else np.asarray(cost, f32)[cols]
    x = (np.random.default_rng(0).standard_normal(len(cols)) if x0 is None else np.asarray(x0)).astype(f32)  # LF
    for _ in range(50):
        x = Km.T @ (Km @ x)
        x /= np.linalg.norm(x)
    L = float(np.linalg.norm(Km @ x))
    tau, sigma = 0.95 / (L * omega), 0.95 * omega / L
    v = np.zeros(len(cols), f32)
    vbar, y = v.copy(), np.zeros(Km.shape[0], f32)
    hist = []

    def objective(v):
        z = Km @ v
        return float((cst * np.abs(v)).sum() + C * np.maximum(z[:nR] + delta, 0).sum()
                     + C * np.maximum(np.abs(z[nR:]) - eps, 0).sum())
    best = (np.inf, v.copy())
    for it in range(iters):
        w = y + sigma * (Km @ vbar)
        y = np.concatenate([np.clip(w[:nR] + sigma * delta, 0, C),
                            np.sign(w[nR:]) * np.minimum(np.maximum(np.abs(w[nR:]) - sigma * eps, 0), C)]).astype(f32)
        u = v - tau * (Km.T @ y)
        vn = np.sign(u) * np.maximum(np.abs(u) - tau * cst, 0)
        if v_max:
            vn = np.clip(vn, -v_max, v_max)
        vbar = (2 * vn - v).astype(f32)
        v = vn.astype(f32)
        if it % 200 == 0 or it == iters - 1:
            obj = objective(v)
            if obj < best[0]:
                best = (obj, v.copy())
            hist.append((it, obj))
            if it > 2000 and len(hist) > 5 and abs(hist[-5][1] - obj) < tol * max(1.0, abs(obj)):
                break
    out = np.zeros(H_R.shape[1])
    out[cols] = best[1]
    return out, hist


def lp_a_exact(H_R, H_P, delta_R, eps: float, C: float, cost=None, support=None, v_max: float = 10.0):
    """His LP-A (lp.py `_solve` with eps fixed) through scipy's HiGHS (his reference solver is highspy IPM): variables
    [v+, v-, sR, sP], min c(v+ + v-) + C(sR + sP), HR(v+ - v-) - sR <= -dR, +-HP(v+ - v-) - sP <= eps."""
    from scipy.optimize import linprog
    import scipy.sparse as sp
    cols = np.arange(H_R.shape[1]) if support is None else np.asarray(support)
    HRc, HPc = H_R[:, cols].astype(np.float64), H_P[:, cols].astype(np.float64)
    k, nR, nP = len(cols), len(HRc), len(HPc)
    cst = np.ones(k) if cost is None else np.asarray(cost, np.float64)[cols]
    c = np.concatenate([cst, cst, C * np.ones(nR), C * np.ones(nP)])
    IR, IP = sp.identity(nR), sp.identity(nP)
    A = sp.vstack([sp.hstack([sp.csr_matrix(HRc), sp.csr_matrix(-HRc), -IR, sp.csr_matrix((nR, nP))]),
                   sp.hstack([sp.csr_matrix(HPc), sp.csr_matrix(-HPc), sp.csr_matrix((nP, nR)), -IP]),
                   sp.hstack([sp.csr_matrix(-HPc), sp.csr_matrix(HPc), sp.csr_matrix((nP, nR)), -IP])], format="csr")
    b = np.concatenate([-np.asarray(delta_R, np.float64), np.full(2 * nP, eps)])
    bounds = [(0, v_max)] * (2 * k) + [(0, None)] * (nR + nP)
    r = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    v = np.zeros(H_R.shape[1])
    v[cols] = r.x[:k] - r.x[k:2 * k]
    return v, float(r.fun)
