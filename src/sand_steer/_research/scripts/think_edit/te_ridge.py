"""te_ridge: closed-form (ridge least squares, MEMIT-style) multi-parameter edits for stage ridge_edit. numpy (+ scipy
for the SPD solve) only; nothing here loads a model or touches MLX.

Sources (formulas quoted in research-notes/research/closed_form_edits.md, verified from the papers' text):
  MEMIT (Meng et al., ICLR 2023, arXiv:2210.07229; code MIT): Eq. 14 "Delta = R K1^T (C0 + K1 K1^T)^-1", Eq. 15
    "C0 = lambda E_k[k k^T]" (lambda = 15,000 for GPT-J), Eq. 20 "r^l_i = (z_i - h^L_i) / (L - l + 1)", layers edited
    "iteratively in ascending layer order" with activations re-collected after each layer.
  Gupta et al. (Findings EMNLP 2024, arXiv:2403.14236) Eq. 4/5: argmin lambda ||W K0 - W0 K0||^2 + ||W K_E - V_E||^2,
    "Delta = (V_E - W0 K_E) K_E^T (lambda C0 + K_E K_E^T)^-1".
  AlphaEdit (Fang et al., ICLR 2025, arXiv:2410.02355; code MIT): Eq. 8/9 "P = U^ U^T" (null space of K0 K0^T, "the
    eigenvalues above 10^-2" removed), Eq. 14 "Delta_AlphaEdit = R K1^T P (Kp Kp^T P + K1 K1^T P + I)^-1".
No code from any of these repos is copied; this is a re-implementation from the equations.

OUR mapping (README "Design"). Edited set = the fit "change" (div) positions, keys K_c (F_k x n_c), residual targets R
(D x n_c); protected set = the fit "leave-alone" (agree) positions, keys K_a, target 0 (their value must not move).
Per-key means C_c = K_c K_c^T / n_c, C_a = K_a K_a^T / n_a, B = R K_c^T / n_c. We minimise
    (1/n_c) ||dW K_c - R||^2 + lam (1/n_a) ||dW K_a||^2 + mu m ||dW||_F^2,   m = mean diag(C_c + lam C_a)
=>  dW (C_c + lam C_a + mu m I) = B     (ridge_solve)
Multiplying by n_c gives MEMIT Eq. 14 with K1 = K_c and C0 = lam (n_c / n_a) K_a K_a^T + n_c mu m I, i.e. MEMIT's
Eq. 15 "lambda" equals lam * n_c with E[k k^T] taken over OUR agree keys (not Wikitext). With n_c ~ 7,852 sampled
change positions, MEMIT's GPT-J lambda = 15,000 corresponds to lam ~ 1.9: the default grid {0.2, 2, 20} is centred on it.

Keys ("what the edit reads", revision 1 ablation):
  "down"  : k(t) = a_l(t), the input of layer l's mlp.down_proj (F_k = d_ff = 6144); dW is added to W_down
            (push = dW a_l(t) at layer l's output: the weight-space reading, LPDelta's generalisation);
  "resid" : k(t) = h_l(t), the OUTPUT of decoder layer l before the edit (F_k = d = 2048), i.e. exactly the tensor the
            layer-output hook receives (AGENTS.md "Steering point"); the edit is h -> h + dW h (untied U V^T).
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

KEY_KINDS = ("down", "resid")


# ------------------------------------------------------------------------------------------------------------ io
def bits_f32(u: np.ndarray) -> np.ndarray:
    """bf16 bits (uint16) -> float32 (exact)."""
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)


def as_f32(X) -> np.ndarray:
    X = np.asarray(X)
    return bits_f32(X) if X.dtype == np.uint16 else X.astype(np.float32, copy=False)


def arr_sha(*arrs) -> str:
    """Content hash (dtype, shape and raw bytes) of arrays; never an index or a file name."""
    h = hashlib.sha1()
    for x in arrs:
        x = np.ascontiguousarray(np.asarray(x))
        h.update(f"{x.dtype.str}{x.shape}".encode())
        h.update(memoryview(x).cast("B"))
    return h.hexdigest()[:16]


def cfg_hash(obj) -> str:
    def dflt(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=dflt).encode()).hexdigest()[:16]


def save_npz_atomic(path: str, **arrs) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrs)
    os.replace(tmp, path)


def save_npy_atomic(path: str, arr: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------------- moments
def second_moment(X, rows: Optional[np.ndarray] = None, chunk: int = 2048, f64_max_dim: int = 2048) -> np.ndarray:
    """(1/n) sum_t x(t) x(t)^T over the given rows (F x F, float64). Chunks are formed in float32 (MEMIT keeps its
    covariance in fp32) and summed into a float64 accumulator; keys of dimension <= f64_max_dim use float64 chunk
    products."""
    idx = np.arange(len(X)) if rows is None else np.asarray(rows)
    F = X.shape[1]
    S = np.zeros((F, F), np.float64)
    f64 = F <= f64_max_dim          # narrow keys (resid, d = 2048, massive-activation outliers ~1e8 when squared):
    for s in range(0, len(idx), chunk):          # chunk products in float64 too (review should-fix 7); cheap there
        x = as_f32(X[idx[s:s + chunk]])
        if f64:
            x = x.astype(np.float64)
        S += (x.T @ x).astype(np.float64)
    return S / max(len(idx), 1)


def cross_moment(R: np.ndarray, X, rows: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """(1/n) sum_t r(t) x(t)^T (D x F, float64); R (n, D) aligned with rows."""
    S = np.zeros((R.shape[1], X.shape[1]), np.float64)
    for s in range(0, len(rows), chunk):
        x = as_f32(X[rows[s:s + chunk]]).astype(np.float64)
        S += np.asarray(R[s:s + chunk], np.float64).T @ x
    return S / max(len(rows), 1)


# --------------------------------------------------------------------------------------------------------- solves
def ridge_solve(Cc: np.ndarray, Ca: np.ndarray, B: np.ndarray, lam: float, mu: float) -> Tuple[np.ndarray, dict]:
    """dW (D x F, float64) solving dW (C_c + lam C_a + mu m I) = B, m = mean diag(C_c + lam C_a) (module docstring)."""
    from scipy.linalg import solve
    G = Ca * float(lam)
    G += Cc
    m = float(np.trace(G)) / G.shape[0]
    if not np.isfinite(m) or m <= 0:
        raise ValueError(f"ridge_solve: degenerate key moments (mean diag {m})")
    G[np.diag_indices_from(G)] += float(mu) * m
    X = solve(G, np.ascontiguousarray(B.T), assume_a="pos", overwrite_a=True, check_finite=True)
    return np.ascontiguousarray(X.T), dict(lam=float(lam), mu=float(mu), mean_diag=m)


def nullspace_projector(Ca: np.ndarray, tau: float) -> Tuple[np.ndarray, dict]:
    """AlphaEdit Eq. 8/9: P = U^ U^T over the eigenvectors of the protected keys' second moment whose eigenvalue is
    <= tau * mean diag(C_a). DEVIATION: AlphaEdit's threshold 1e-2 is absolute in its key units; ours is relative to
    the mean diagonal so it is scale-free (README)."""
    w, Q = np.linalg.eigh(Ca)
    md = float(np.trace(Ca)) / Ca.shape[0]
    keep = w <= tau * md
    U = Q[:, keep]
    return U @ U.T, dict(tau=float(tau), n_null=int(keep.sum()), dim=int(len(w)), mean_diag=md,
                         top_eig=float(w[-1]))


def alphaedit_solve(Cc: np.ndarray, B: np.ndarray, P: np.ndarray, mu: float) -> Tuple[np.ndarray, dict]:
    """AlphaEdit Eq. 14 with no previously edited keys (Kp empty), per-key normalised as ridge_solve:
    dW = B P (C_c P + mu m I)^-1, m = mean diag(C_c). The result already satisfies dW = dW P (README)."""
    m = float(np.trace(Cc)) / Cc.shape[0]
    A = P @ Cc
    A[np.diag_indices_from(A)] += float(mu) * m          # (C_c P + mu m I)^T = P C_c + mu m I (both symmetric)
    X = np.linalg.solve(A, P @ B.T)
    return np.ascontiguousarray(X.T), dict(mu=float(mu), mean_diag=m)


def apply_metric(dW: np.ndarray, G_parts: Sequence[Tuple[float, np.ndarray]], ridge: float = 0.0) -> np.ndarray:
    """dW @ (sum_i c_i C_i + ridge I) without forming the sum."""
    out = ridge * dW
    for c, C in G_parts:
        out = out + c * (dW @ C)
    return out


def rank_basis(dW: np.ndarray, GdW: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Left basis for the optimal rank-k truncation IN THE SOLVE'S OWN METRIC G: the objective equals
    ||(dW - dW*) G^1/2||_F^2 + const, so (Eckart-Young) the best rank-k edit is U_k U_k^T dW* with U_k the top-k
    eigenvectors of dW* G dW*^T = GdW dW*^T (D x D). GdW = dW* G (for ridge_solve that is B exactly).
    -> (U (D x D) columns by decreasing eigenvalue, eigenvalues). Left projection keeps AlphaEdit's dW = dW P."""
    M = GdW @ dW.T
    M = 0.5 * (M + M.T)
    w, U = np.linalg.eigh(M)
    return np.ascontiguousarray(U[:, ::-1]), w[::-1].copy()


def truncate(dW: np.ndarray, U: np.ndarray, k) -> dict:
    """-> edit dict for one layer: {"kind": "dense", "W": dW (D x F)} for k == "full", else factors
    {"kind": "factors", "U": (D x k) orthonormal, "V": (F x k) = dW^T U} (dW_k = U V^T)."""
    if k == "full":
        return dict(kind="dense", W=np.asarray(dW, np.float32))
    k = int(k)
    if k < 1 or k > U.shape[1]:
        raise ValueError(f"rank {k} outside 1..{U.shape[1]}")
    Uk = U[:, :k]
    return dict(kind="factors", U=np.asarray(Uk, np.float32), V=np.asarray(dW.T @ Uk, np.float32))


def dense_of(e: dict) -> np.ndarray:
    return np.asarray(e["W"], np.float64) if e["kind"] == "dense" else \
        np.asarray(e["U"], np.float64) @ np.asarray(e["V"], np.float64).T


def edit_sha(e: dict) -> str:
    return arr_sha(e["W"]) if e["kind"] == "dense" else arr_sha(e["U"], e["V"])


def push(e: dict, K: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """strength * dW k(t) for rows K (n, F) -> (n, D) float32 (numpy reference of the MLX provider)."""
    K = as_f32(K)
    if e["kind"] == "dense":
        return (K @ (np.asarray(e["W"], np.float32).T * np.float32(strength))).astype(np.float32)
    return ((K @ e["V"]) @ (np.asarray(e["U"], np.float32) * np.float32(strength)).T).astype(np.float32)


# --------------------------------------------------------------------------------------------------------- targets
def margin_grad(H: np.ndarray, Wd: np.ndarray, eps: float) -> np.ndarray:
    """Exact gradient w.r.t. the last-layer state h of the forced-token vs off-top-1 logit margin of
    W_U RMSNorm(h) (te_mlx.lens_margin_change with J = I, the E3 linearisation incl. the radial term):
        g = [w - (w.h) h / (D rms^2)] / rms,   w = gamma * (W_U[a] - W_U[b]),   rms = sqrt(mean(h^2) + eps)."""
    H = np.asarray(H, np.float64)
    Wd = np.asarray(Wd, np.float64)
    D = H.shape[1]
    rms2 = np.mean(H * H, axis=1) + eps
    wh = np.sum(Wd * H, axis=1)
    return ((Wd - (wh / (D * rms2))[:, None] * H) / np.sqrt(rms2)[:, None])


def min_norm_targets(g: np.ndarray, gain: float) -> np.ndarray:
    """Smallest displacement r with g.r = gain (linearised margin gain of `gain` nats): r = gain g / ||g||^2."""
    n2 = np.sum(g * g, axis=1)
    if np.any(n2 <= 0) or not np.all(np.isfinite(n2)):
        raise ValueError("margin gradient is zero / non-finite at some change position")
    return gain * g / n2[:, None]


def clamp_rows(R: np.ndarray, Href: np.ndarray, factor: float) -> Tuple[np.ndarray, dict]:
    """MEMIT's norm clamp of the target change: ||r(t)|| <= factor ||h(t)|| (factor 0.75 = MEMIT's GPT-J
    clamp_norm_factor per closed_form_edits.md "delta_i norm was clamped (3/4 ...) of ||h||"). factor <= 0: off."""
    R = np.asarray(R, np.float64)
    if factor <= 0:
        return R, dict(factor=factor, frac_clamped=0.0)
    nr = np.linalg.norm(R, axis=1)
    lim = factor * np.linalg.norm(np.asarray(Href, np.float64), axis=1)
    sc = np.where(nr > lim, lim / np.maximum(nr, 1e-30), 1.0)
    return R * sc[:, None], dict(factor=factor, frac_clamped=float(np.mean(nr > lim)))


def spread_shares(layers: Sequence[int], mode: str = "count") -> List[float]:
    """MEMIT Eq. 20 share of the remaining residual taken by each edited layer (ascending order), recomputed after
    every layer from the re-collected top-layer state. "depth": 1 / (L - l + 1) (MEMIT's literal formula; its layer
    range is contiguous); "count": 1 / (number of edited layers >= l), equal to "depth" on a contiguous range and
    "spreads updates evenly" over a non-contiguous set like ours (7/11/15/19). The last layer takes 1 (the remainder)."""
    layers = list(layers)
    if layers != sorted(layers) or len(set(layers)) != len(layers):
        raise ValueError("edited layers must be ascending and distinct")
    L = layers[-1]
    if mode == "count":
        return [1.0 / (len(layers) - i) for i in range(len(layers))]
    if mode == "depth":
        return [1.0 / (L - l + 1) for l in layers]
    raise ValueError(f"spread mode {mode!r}")


# ----------------------------------------------------------------------------------------------- random controls
def random_orthonormal(D: int, k: int, seed: int) -> np.ndarray:
    """Haar-distributed D x k orthonormal columns (QR of a Gaussian with the sign fix)."""
    g = np.random.default_rng(seed).standard_normal((D, k))
    q, r = np.linalg.qr(g)
    return q * np.sign(np.where(np.diag(r) == 0, 1.0, np.diag(r)))[None, :]


def random_like(e: dict, seed: int) -> dict:
    """Norm-matched random control of one layer's edit: the input side (which keys fire, and how strongly) is kept and
    the OUTPUT directions are replaced by Haar-random orthonormal ones: factors U V^T -> Q V^T (Q D x k), dense
    dW -> Q dW (Q D x D orthogonal). Same singular values, hence the same Frobenius norm and rank, and the same push
    magnitude ||dW k(t)|| at every token, in random directions (think_edit's LP random control: same v, random u)."""
    if e["kind"] == "dense":
        W = np.asarray(e["W"], np.float64)
        Q = random_orthonormal(W.shape[0], W.shape[0], seed)
        return dict(kind="dense", W=(Q @ W).astype(np.float32))
    U = np.asarray(e["U"])
    Q = random_orthonormal(U.shape[0], U.shape[1], seed)
    return dict(kind="factors", U=Q.astype(np.float32), V=np.asarray(e["V"], np.float32))


def fro(e: dict) -> float:
    return float(np.linalg.norm(dense_of(e)))


def rank_of(e: dict, tol: float = 1e-6) -> int:
    s = np.linalg.svd(dense_of(e), compute_uv=False)
    return int((s > tol * max(s[0], 1e-30)).sum())


# ------------------------------------------------------------------------------------------------- diagnostics
def fit_stats(dW: np.ndarray, Kc_rows, Ka_rows, R: np.ndarray, href_norm: float, n: int = 2048,
              seed: int = 0) -> dict:
    """In-sample: relative residual ||dW K_c - R|| / ||R|| and mean push norms on change / leave-alone keys relative
    to mean ||h|| (<= n sampled rows each)."""
    rng = np.random.default_rng(seed)
    Kc, Ka = as_f32(Kc_rows).astype(np.float64), as_f32(Ka_rows).astype(np.float64)
    ic = rng.choice(len(Kc), min(n, len(Kc)), replace=False) if len(Kc) else np.zeros(0, int)
    ia = rng.choice(len(Ka), min(n, len(Ka)), replace=False) if len(Ka) else np.zeros(0, int)
    pc = Kc[ic] @ dW.T
    pa = Ka[ia] @ dW.T
    Rs = np.asarray(R, np.float64)[ic]
    return dict(rel_resid=float(np.linalg.norm(pc - Rs) / max(np.linalg.norm(Rs), 1e-30)),
                push_div_rel=float(np.mean(np.linalg.norm(pc, axis=1)) / href_norm),
                push_agree_rel=float(np.mean(np.linalg.norm(pa, axis=1)) / href_norm) if len(pa) else None,
                target_rel=float(np.mean(np.linalg.norm(Rs, axis=1)) / href_norm), fro=float(np.linalg.norm(dW)))
