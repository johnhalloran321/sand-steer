"""te_noise_reg: model-free pieces (numpy / scipy only) of stage noise_reg (README
research-notes/patches/noise_reg/README.md). Nothing here loads a model or touches MLX.

The stage regularises the best teacher-forced edit (think_edit E1 lp_barry: Barry's sparse k = 8 LP at the last layer)
and the best on-policy edit (onpolicy_edit op_ridge_last, with its matched tf_ridge_last) so the edit follows the
teacher less rigidly. Arms:

  A  dropout on the ridge inputs: in expectation, input dropout with rate p is ridge with the extra diagonal penalty
     rho * diag(C_c + lam C_a), rho = p / (1 - p) (derivation in ridge_solve_dropout's docstring and the README)
  B  per-row LP margins weighted by thinking-ON's confidence: delta_i = delta * w_i, w = clip((p - tau) / (1 - tau),
     0, 1) (raw: margins only relaxed; a mean-1 renormalised variant behind a flag) (conf_weights)
  C  robust LP: every change / leave-alone constraint must hold for every l_inf perturbation of radius rho of its input
     row on the k-column support of Barry's stage 2; the robust counterpart subtracts rho ||v||_1, an LP in the
     positive / negative split (pdhg_robust, lp_fit_barry_robust)
  D  trajectory noise: SHELVED by the user (revision 1, 2026-12-03); nothing of it is built here

ATTRIBUTION. pdhg_robust is a modification of te_core.pdhg, itself a port of Nathan Barry's weight-space-lp
(src/wslp/lp.py:125-182, MIT License, Copyright (c) 2026 Nathan Barry; the full notice is in te_core.py next to pdhg).
The same notice applies to pdhg_robust: the step sizes (power iteration, tau * sigma * ||K||^2 = 0.95^2), the
best-objective tracking every 200 iterations and the stopping rule are Barry's; the split variables, the robust rows
and the paired leave-alone dual projection are ours.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import te_core as K      # noqa: E402
import te_ridge as RG    # noqa: E402

NR_VERSION = 1


# ------------------------------------------------------------------------------------------------------- hashes
def cfg_hash(obj) -> str:
    return K.cfg_hash(obj)


def vsha(*arrs) -> str:
    """think_edit.vsha (float32 bytes), kept here so this module stays MLX-free."""
    h = hashlib.sha1()
    for x in arrs:
        h.update(np.ascontiguousarray(np.asarray(x, np.float32)).tobytes())
    return h.hexdigest()[:12]


# ------------------------------------------------------------------------------------------- A: dropout ridge
def dropout_rho(p: float) -> float:
    """Input-dropout rate p (keep probability 1 - p, inverted scaling 1 / (1 - p)) -> the ridge penalty factor
    rho = p / (1 - p)."""
    p = float(p)
    if not 0.0 <= p < 1.0:
        raise ValueError(f"dropout rate {p} outside [0, 1)")
    return p / (1.0 - p)


def dropout_second_moment(k: np.ndarray, p: float) -> np.ndarray:
    """EXACT E[k~ k~^T] of one key k under inverted input dropout (k~_j = m_j k_j / (1 - p), m_j ~ Bernoulli(1 - p)),
    by enumerating every mask (tests only; len(k) <= 12)."""
    k = np.asarray(k, np.float64)
    F = len(k)
    if F > 12:
        raise ValueError("enumeration is for tiny keys only")
    q = 1.0 - float(p)
    out = np.zeros((F, F))
    for code in range(2 ** F):
        m = np.array([(code >> j) & 1 for j in range(F)], np.float64)
        pr = float(np.prod(np.where(m > 0, q, 1.0 - q)))
        kt = m * k / q
        out += pr * np.outer(kt, kt)
    return out


def ridge_solve_dropout(Cc: np.ndarray, Ca: np.ndarray, B: np.ndarray, lam: float, mu: float, rho: float
                        ) -> Tuple[np.ndarray, dict]:
    """te_ridge.ridge_solve under inverted input dropout on every key (change AND leave-alone), in expectation.

    ridge_solve minimises  (1/n_c) sum_c ||dW k_t - r_t||^2 + lam (1/n_a) sum_a ||dW k_t||^2 + mu m ||dW||_F^2,
    m = mean diag(C_c + lam C_a), by solving dW G = B with G = C_c + lam C_a + mu m I, B = R K_c^T / n_c (primal,
    F_k x F_k; the k-rank truncation and the strength are applied afterwards to the solution). Replace every key k by
    k~ = (m o k) / (1 - p), m_j ~ Bernoulli(1 - p) independently. Then E[k~] = k and
        E[k~ k~^T] = k k^T + rho diag(k o k),   rho = p / (1 - p)
    (off-diagonal: E[m_i m_j] / (1 - p)^2 = 1 for i != j; diagonal: E[m_j^2] / (1 - p)^2 = 1 / (1 - p) = 1 + rho).
    Expanding the squares, the expected objective is the clean one plus
        rho sum_j ||dW_:j||^2 [ (1/n_c) sum_c k_tj^2 + lam (1/n_a) sum_a k_tj^2 ] = rho sum_j ||dW_:j||^2 G0_jj,
    G0 = C_c + lam C_a, i.e. ridge with the per-column penalty rho diag(G0). Its normal equations:
        dW (C_c + lam C_a + mu m I + rho diag(C_c + lam C_a)) = B        (B unchanged: E[r k~^T] = r k^T)
    m stays the CLEAN mean diagonal, so mu keeps its meaning. dW* G_drop = B still holds, so te_ridge.rank_basis(dW,
    B) is the optimal rank-k truncation in the dropout objective's own metric. rho = 0 calls te_ridge.ridge_solve
    itself (bit-exact parity)."""
    if float(rho) == 0.0:
        dW, info = RG.ridge_solve(Cc, Ca, B, lam, mu)
        info.update(rho=0.0, drop_diag_mean=0.0)
        return dW, info
    if not np.isfinite(rho) or rho < 0:
        raise ValueError(f"ridge_solve_dropout: rho {rho}")
    from scipy.linalg import solve
    G = Ca * float(lam)
    G += Cc
    m = float(np.trace(G)) / G.shape[0]
    if not np.isfinite(m) or m <= 0:
        raise ValueError(f"ridge_solve_dropout: degenerate key moments (mean diag {m})")
    dg = np.diag(G).copy()
    G[np.diag_indices_from(G)] += float(mu) * m + float(rho) * dg
    X = solve(G, np.ascontiguousarray(B.T), assume_a="pos", overwrite_a=True, check_finite=True)
    return np.ascontiguousarray(X.T), dict(lam=float(lam), mu=float(mu), mean_diag=m, rho=float(rho),
                                           drop_diag_mean=float(rho * dg.mean()))


# ------------------------------------------------------------------------------------------ B: confidence weights
def conf_weights(p: np.ndarray, tau: float, renorm: bool = False) -> Tuple[np.ndarray, dict]:
    """thinking-ON confidence p_i (in [0, 1]) of each change row -> margin weights w_i:
        w_raw = clip((p - tau) / (1 - tau), 0, 1)          (default, rev 2 audit S2: delta_i = delta w_i <= delta)
        w     = w_raw / mean(w_raw)                       (renorm=True: the rev-1 mean-1 variant, behind a flag)
    The default only RELAXES margins where thinking-ON is unsure (the label-smoothing analogue: no row is asked for
    more than delta); rows with p <= tau get delta_i = 0 (no push demanded, the hinge still penalises pushing them the
    wrong way). tau = 0 gives w = p. The renormalised variant keeps sum_i delta_i = n delta and therefore RAISES the
    confident rows' margins. Exact parity input: when every w_raw is equal, renorm returns exact ones (rev 2 audit S4:
    w_raw / mean(w_raw) is 1 - 1e-16 at real n), and the raw map gives exact ones at p = 1."""
    p = np.asarray(p, np.float64)
    if not 0.0 <= float(tau) < 1.0:
        raise ValueError(f"conf tau {tau} outside [0, 1)")
    if len(p) == 0 or not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1 + 1e-9:
        raise ValueError("conf_weights: confidences must be finite and in [0, 1]")
    w = np.clip((p - float(tau)) / (1.0 - float(tau)), 0.0, 1.0)
    if not w.sum() > 0:
        raise ValueError(f"conf_weights: every change row has p <= tau = {tau}")
    if renorm:
        w = np.ones_like(w) if np.ptp(w) == 0 else w / w.mean()
    return w, dict(tau=float(tau), renorm=bool(renorm), n=int(len(w)), share_zero=float(np.mean(w == 0)),
                   w_max=float(w.max()), w_mean=float(w.mean()), w_min_nonzero=float(w[w > 0].min()),
                   p_mean=float(p.mean()), p_quantiles=[float(np.quantile(p, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)])


# ------------------------------------------------------------------------------------------------ C: robust LP
def _proj_pair(a: np.ndarray, b: np.ndarray, Cc: float) -> Tuple[np.ndarray, np.ndarray]:
    """Euclidean projection of each (a_i, b_i) onto {y1 >= 0, y2 >= 0, y1 + y2 <= C}."""
    a0, b0 = np.maximum(a, 0), np.maximum(b, 0)
    over = a0 + b0 > Cc
    y1 = np.where(over, np.clip((a - b + Cc) / 2, 0, Cc), a0)
    y2 = np.where(over, Cc - y1, b0)
    return y1.astype(np.float32), y2.astype(np.float32)


def robust_objective(A_div, A_agree, v, delta, eps, Cc: float, rho: float, cost) -> float:
    """sum cost_j |v_j| + C sum_change max(0, delta - a.v + rho |v|_1) + C sum_agree max(0, |a.v| + rho |v|_1 - eps)
    (rho = 0: te_core.pdhg's objective)."""
    v = np.asarray(v, np.float64)
    Ad = np.asarray(A_div, np.float64)
    Aa = np.asarray(A_agree, np.float64).reshape(-1, Ad.shape[1])
    l1 = float(np.abs(v).sum())
    dl = np.broadcast_to(np.asarray(delta, np.float64), (len(Ad),))
    ep = np.broadcast_to(np.asarray(eps, np.float64), (len(Aa),))
    cst = np.broadcast_to(np.asarray(1.0 if cost is None else cost, np.float64), v.shape)
    return float((cst * np.abs(v)).sum() + Cc * np.maximum(dl - Ad @ v + rho * l1, 0).sum()
                 + Cc * np.maximum(np.abs(Aa @ v) + rho * l1 - ep, 0).sum())


def pdhg_robust(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, Cc: float, rho: float, cost=None,
                v_max: float = 10.0, iters: int = 20000, tol: float = 1e-5, omega: float = 100.0, seed: int = 0,
                backend: str = "numpy") -> Tuple[np.ndarray, dict]:
    """The ROBUST counterpart of te_core.pdhg's LP: every row's input vector a may move anywhere in the l_inf ball
    ||a' - a||_inf <= rho, and the constraint must hold for all of them:
        change:      min_{a'} a'.v = a.v - rho ||v||_1 >= delta - xi
        leave-alone: max_{a'} |a'.v| = |a.v| + rho ||v||_1 <= eps + zeta
    With v = v+ - v-, v+, v- >= 0 and ||v||_1 replaced by 1^T (v+ + v-) (>= ||v||_1, equal at the optimum since the
    objective charges both parts), every row is linear in x = [v+; v-]:
        change          max(0, [-a + rho, a + rho] . x + delta)
        leave-alone     max(0, max([a + rho, -a + rho] . x, [-a + rho, a + rho] . x) - eps)   (one slack, two rows)
    minimised with the L1 cost on x and 0 <= x <= v_max, by te_core.pdhg's PDHG (Barry's step sizes, tracking and
    stopping rule) on the split operator; the paired leave-alone duals are projected onto {y >= 0, y1 + y2 <= C}.
    rho = 0 is exactly te_core.pdhg's LP in split form. -> (v = v+ - v-, info).
    backend="mlx" (stage mlx_lp): the same iteration on the MLX device, te_lp_mlx.pdhg_robust."""
    if backend != "numpy":
        LM = K._lp_mlx()
        LM.check_backend(backend)
        return LM.pdhg_robust(A_div, A_agree, delta, eps, Cc, rho, cost=cost, v_max=v_max, iters=iters, tol=tol,
                              omega=omega, seed=seed)
    t0 = time.time()
    Ad = np.asarray(A_div, np.float32)
    Aa = np.asarray(A_agree, np.float32).reshape(-1, Ad.shape[1])
    nR, P = Ad.shape
    nA = len(Aa)
    r = np.float32(rho)
    K_ = np.concatenate([np.concatenate([-Ad + r, Ad + r], 1), np.concatenate([Aa + r, -Aa + r], 1),
                         np.concatenate([-Aa + r, Aa + r], 1)]).astype(np.float32)
    dl = np.broadcast_to(np.asarray(delta, np.float32), (nR,)).astype(np.float32)
    ep = np.broadcast_to(np.asarray(eps, np.float32), (nA,)).astype(np.float32)
    c1 = np.ones(P, np.float32) if cost is None else np.broadcast_to(np.asarray(cost, np.float32), (P,))
    cst = np.concatenate([c1, c1]).astype(np.float32)
    z0 = np.random.default_rng(seed).standard_normal(2 * P).astype(np.float32)
    for _ in range(50):
        z0 = K_.T @ (K_ @ z0)
        z0 /= np.linalg.norm(z0) + 1e-30
    L = float(np.linalg.norm(K_ @ z0))
    tau, sigma = 0.95 / (L * omega), 0.95 * omega / L

    def objective(x):
        z = K_ @ x
        return float((cst * x).sum() + Cc * np.maximum(z[:nR] + dl, 0).sum()
                     + Cc * np.maximum(np.maximum(z[nR:nR + nA], z[nR + nA:]) - ep, 0).sum())
    x = np.zeros(2 * P, np.float32)
    xbar, y = x.copy(), np.zeros(K_.shape[0], np.float32)
    best, hist, it = (np.inf, x.copy()), [], 0
    for it in range(iters):
        w = y + sigma * (K_ @ xbar)
        yu, yl = _proj_pair(w[nR:nR + nA] - sigma * ep, w[nR + nA:] - sigma * ep, Cc)
        y = np.concatenate([np.clip(w[:nR] + sigma * dl, 0, Cc), yu, yl]).astype(np.float32)
        u = x - tau * (K_.T @ y)
        xn = np.clip(u - tau * cst, 0, v_max if v_max else np.inf).astype(np.float32)
        xbar = 2 * xn - x
        x = xn
        if it % 200 == 0 or it == iters - 1:
            obj = objective(x)
            if obj < best[0]:
                best = (obj, x.copy())
            hist.append(obj)
            if it > 2000 and len(hist) > 5 and abs(hist[-5] - obj) < tol * max(1.0, abs(obj)):
                break
    xb = best[1].astype(np.float64)
    vb = xb[:P] - xb[P:]
    chk = robust_check(Ad, Aa, vb, dl, ep, float(rho))
    info = dict(solver="pdhg_robust", rho=float(rho), iters=int(it + 1), v_max=float(v_max) if v_max else None,
                n_at_vmax=int((np.abs(vb) >= float(v_max) * (1 - 1e-6)).sum()) if v_max else 0,
                objective=float(best[0]), l1=float(np.abs(vb).sum()), split_overlap=float(np.minimum(xb[:P], xb[P:]).sum()),
                nnz_v=int((np.abs(vb) > 1e-9).sum()), solve_s=round(time.time() - t0, 2), status=0,
                size=dict(n_div=int(nR), n_agree=int(nA), n_cols=int(P), dense_mb=round(K_.nbytes / 2 ** 20, 1)),
                **chk)
    return vb, info


def robust_check(A_div, A_agree, v, delta, eps, rho: float) -> dict:
    """Worst case over the l_inf ball of radius rho: change rows a.v - rho |v|_1 >= delta, leave-alone rows
    |a.v| + rho |v|_1 <= eps (shares satisfied, 1e-4 slack as te_core.pdhg's info), and the nominal shares."""
    v = np.asarray(v, np.float64)
    Ad = np.asarray(A_div, np.float64)
    Aa = np.asarray(A_agree, np.float64).reshape(-1, Ad.shape[1])
    l1 = float(np.abs(v).sum())
    dl = np.broadcast_to(np.asarray(delta, np.float64), (len(Ad),))
    ep = np.broadcast_to(np.asarray(eps, np.float64), (len(Aa),))
    pd_, pa = Ad @ v, Aa @ v
    return dict(div_satisfied=float(np.mean(pd_ >= dl - 1e-4)) if len(Ad) else None,
                agree_within=float(np.mean(np.abs(pa) <= ep + 1e-4)) if len(Aa) else None,
                div_satisfied_robust=float(np.mean(pd_ - rho * l1 >= dl - 1e-4)) if len(Ad) else None,
                agree_within_robust=float(np.mean(np.abs(pa) + rho * l1 <= ep + 1e-4)) if len(Aa) else None,
                robust_penalty=float(rho * l1))


def worst_case_rows(A_div, A_agree, v, rho: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The explicit worst perturbations (tests): change a' = a - rho sign(v) (smallest a'.v), leave-alone
    a' = a + rho sign(a.v) sign(v) (largest |a'.v|). -> (change a'.v, leave-alone |a'.v| upper, lower)."""
    v = np.asarray(v, np.float64)
    s = np.sign(v)
    Ad = np.asarray(A_div, np.float64)
    Aa = np.asarray(A_agree, np.float64).reshape(-1, Ad.shape[1])
    ch = (Ad - rho * s) @ v
    up = (Aa + rho * s) @ v
    lo = (Aa - rho * s) @ v
    return ch, up, lo


def stage1_cached(path: Optional[str], A_div, A_agree, delta, eps, Cc: float, v_max: float, iters: int, omega: float,
                  tol: float, backend: str = "numpy") -> Tuple[np.ndarray, dict, bool]:
    """Barry's stage 1 (te_core.pdhg over all columns, L1 cost 1), cached by content (path chosen by the caller)."""
    if path and os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return z["v"], json.loads(str(z["info"])), True
    v1, i1 = K.pdhg(A_div, A_agree, delta, eps, Cc, cost=1.0, v_max=v_max, iters=iters, tol=tol, omega=omega,
                    backend=backend)
    if path:
        RG.save_npz_atomic(path, v=np.asarray(v1), info=np.array(json.dumps(i1, default=K._np_default)))
    return v1, i1, False


def lp_fit_barry_robust(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, Cc: float, k: int, scale: np.ndarray,
                        iters: int, omega: float, tol: float, v_max: float, rho_rel: float,
                        stage1_path: Optional[str] = None, backend: str = "numpy"
                        ) -> Tuple[Optional[np.ndarray], dict]:
    """te_core.lp_fit_barry with a ROBUST stage 2. rho_rel = 0 calls te_core.lp_fit_barry itself (bit-exact parity).
    Otherwise: stage 1 exactly as lp_fit_barry (te_core.pdhg over all columns, cost 1; content-cached so the rho grid
    shares it), support = top-k of |v1| * scale (the same ranking), then the robust stage 2 (pdhg_robust, L1 cost 1e-3)
    on the support with rho = rho_rel * mean(scale[support]) (the radius in units of the support columns' std over the
    labelled fit tokens). Returns (v of length F with <= k nonzeros, info). backend="mlx" (stage mlx_lp): both stages
    on the MLX device (the stage-1 cache path must then carry the backend; noise_reg's key does), plus the top-k
    boundary gap / near-tie flag (support_cut) as in te_core.lp_fit_barry."""
    if float(rho_rel) == 0.0:
        return K.lp_fit_barry(A_div, A_agree, delta, eps, Cc, k=k, scale=scale, iters=iters, omega=omega, tol=tol,
                              v_max=v_max, backend=backend)
    F = A_div.shape[1]
    if v_max is None:                    # review nit: the same default as te_core.lp_fit_barry
        v_max = 10.0 * float(np.max(np.asarray(delta, np.float64)))
    scale = np.asarray(scale, np.float64)
    v1, i1, hit = stage1_cached(stage1_path, A_div, A_agree, delta, eps, Cc, v_max, iters, omega, tol, backend)
    info = dict(variant="barry_robust", k=int(k), stage1=i1, stage1_cached=bool(hit), rho_rel=float(rho_rel))
    if not np.isfinite(i1["objective"]):
        return None, info
    keep = np.sort(np.argsort(-(np.abs(v1) * scale), kind="stable")[:min(k, F)])
    if backend != "numpy":                 # mlx_lp: a support that float32 reordering could flip is never silent
        info["support_cut"] = K._lp_mlx().topk_margin(np.abs(v1) * scale, min(k, F))
        if info["support_cut"]["near_tie"]:
            print(f"TE_LP_NEAR_TIE robust support k={k} gap_rel={info['support_cut']['gap_rel']:.3g}", flush=True)
    rho = float(rho_rel) * float(np.mean(scale[keep]))
    v2, i2 = pdhg_robust(np.asarray(A_div)[:, keep], np.asarray(A_agree).reshape(-1, F)[:, keep], delta, eps, Cc, rho,
                         cost=1e-3, v_max=v_max, iters=iters, tol=tol, omega=omega, backend=backend)
    info.update(stage2=i2, rho=rho, support=[int(c) for c in keep])
    v = np.zeros(F, np.float64)
    v[keep] = v2
    if not np.any(v2):
        return None, info
    info["columns"] = [int(c) for c in keep[np.abs(v2) > 1e-9]]
    return v.astype(np.float32), info


# ---------------------------------------------------------------------------------------------- LP data indices
def lp_index(div: np.ndarray, allow: Optional[np.ndarray], max_div: int, max_agree: int, seed: int
             ) -> Tuple[np.ndarray, np.ndarray]:
    """think_edit.lp_data's row choice, returning the sel INDICES (the rows themselves are Aall[d], Aall[g]): change
    rows d = div positions, leave-alone rows g = the rest, each subsampled to its cap with default_rng(seed) (d first).
    `allow` (smoke only) restricts both to allowed positions first; None = every position (== lp_data)."""
    div = np.asarray(div, bool)
    ok = np.ones(len(div), bool) if allow is None else np.asarray(allow, bool)
    d = np.flatnonzero(div & ok)
    g = np.flatnonzero(~div & ok)
    rng = np.random.default_rng(seed)
    if len(d) > max_div:
        d = np.sort(rng.choice(d, max_div, replace=False))
    if len(g) > max_agree:
        g = np.sort(rng.choice(g, max_agree, replace=False))
    return d, g


# ------------------------------------------------------------------------------------------------ selection
def finalists_per_level(rows: List[dict], n: int) -> List[dict]:
    """Top n screened rows of EVERY regularisation level (te_core.screen_order within the level), levels in their
    grid order. The screen (teacher-forced fit to the teacher) falls as the regulariser grows by design, so pooled
    top-n finalists would almost always come from the weakest level (README decision)."""
    out, seen = [], []
    for r in rows:
        if r["nr_level"] not in seen:
            seen.append(r["nr_level"])
    for lv in seen:
        out += K.screen_order([r for r in rows if r["nr_level"] == lv])[:n]
    return out


# ------------------------------------------------------------------------------------------------ report
def rcb_summary(j: dict) -> dict:
    """The fully random baseline (random_config_baseline.json): mean +- sd (ddof 1) over ALL draws, the median and the
    per-draw rows (user decision 2026-12-03: keep every draw, report the median too)."""
    out = dict(draws=[])
    for sp in ("val", "test"):
        sc = [float(x) for x in (j.get(sp) or {}).get("scores") or []]
        out[sp] = dict(n=len(sc), scores=sc, mean=float(np.mean(sc)) if sc else None,
                       sd=float(np.std(sc, ddof=1)) if len(sc) > 1 else None,
                       median=float(np.median(sc)) if sc else None)
    for d in j.get("draws") or []:
        out["draws"].append(dict(k=d.get("k"), layer=d.get("layer"), strength=d.get("strength"),
                                 displacement=d.get("displacement"), val=(d.get("val") or {}).get("acc"),
                                 test=(d.get("test") or {}).get("acc"),
                                 test_cap_hit=(d.get("test") or {}).get("cap_hit_rate"),
                                 test_loop=(d.get("test") or {}).get("loop_rate")))
    return out
