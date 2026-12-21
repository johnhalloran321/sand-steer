"""onpolicy_v numpy pieces (no MLX): the rank-1-per-KV-group v_proj edit of the joint J-lens LP (stage onpolicy_v;
README research-notes/patches/onpolicy_v/README.md; vetting memo research/vqk_vet.md A2 / A5).

Model (Qwen3 attention, mlx_vlm models/qwen3/language.py): values = v_proj(x~) (no norm, no RoPE, no bias), output =
o_proj(concat_h SDPA_h). With dW_v,g = u_g v_g^T on KV group g (u_g in the group's head_dim value space, v_g in the
v_proj input space) the attention output changes EXACTLY by
    d attn(t) = sum_{query heads h in g} (v_g . z_h(t)) W_o,h u_g,      z_h(t) = sum_{s >= start} a_h(t, s) x~(s)
(a_h = head h's attention probabilities, unchanged by a V edit at the same layer; only edited positions s >= start
contribute, the "generated" apply positions). Query head h reads KV head h // (n_heads / n_kv_heads) (GQA; the memo's
tiny-model check and tests/onpolicy_v/test_opv_mlx.py). The J-lens LP column of group g is therefore
    R_g(t) = sum_{h in g} c_{l,h}(t) z_h(t),   c_{l,h}(t) = te_mlx.lens_margin_change(J_l, h_l(t), W_o,h u_g)
and the predicted margin change is sum_g R_g(t) . v_g, linear in v. Exact only up to the attention output: the push
enters the residual BEFORE the same layer's MLP and the J-lens reads h_l after it (the same approximation as an o_proj
edit; the verify forward + secant re-solve absorb it).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def groups_of(n_heads: int, n_kv: int) -> List[List[int]]:
    """Query heads of every KV group: head h reads KV head h // rep (mx.fast SDPA's GQA layout)."""
    if n_kv < 1 or n_heads % n_kv:
        raise ValueError(f"n_heads {n_heads} not a multiple of n_kv_heads {n_kv}")
    rep = n_heads // n_kv
    return [[g * rep + r for r in range(rep)] for g in range(n_kv)]


def head_dirs(Wo: np.ndarray, u: np.ndarray, n_heads: int, n_kv: int, hd: int) -> Tuple[np.ndarray, np.ndarray, dict]:
    """The fixed u_g of every KV group and the residual write direction W_o,h u_g of every query head.

    Wo: o_proj weight (D, n_heads * hd) (nn.Linear layout: out x in); u: the residual-space direction of the existing
    joint LP at this layer (think_edit's DIM at change positions, unit). u_g = normalise(sum_{h in g} W_o,h^T u): the
    unit vector of the group's value space whose residual writes, summed over the group's query heads, are most aligned
    with u (argmax_{|u_g| = 1} sum_h <W_o,h u_g, u>), i.e. the same DIM direction mapped into head space.
    -> Ug (n_kv, hd) float32, dH (n_heads, D) float32 (row h = W_o,h u_{g(h)}), info (per-group cosine of the summed
    write with u, and its norm)."""
    Wo = np.asarray(Wo, np.float64)
    u = np.asarray(u, np.float64)
    D = Wo.shape[0]
    if Wo.shape[1] != n_heads * hd or u.shape != (D,):
        raise ValueError(f"head_dirs: Wo {Wo.shape}, u {u.shape}, heads {n_heads} x {hd}")
    G = groups_of(n_heads, n_kv)
    Ug = np.zeros((n_kv, hd))
    dH = np.zeros((n_heads, D))
    cos, nrm = [], []
    for g, hs in enumerate(G):
        s = sum(Wo[:, h * hd:(h + 1) * hd].T @ u for h in hs)
        n = float(np.linalg.norm(s))
        if not np.isfinite(n) or n < 1e-12:
            raise ValueError(f"head_dirs: group {g} has no component along u (norm {n})")
        Ug[g] = s / n
        w = np.zeros(D)
        for h in hs:
            dH[h] = Wo[:, h * hd:(h + 1) * hd] @ Ug[g]
            w += dH[h]
        cos.append(float(w @ u / max(np.linalg.norm(w), 1e-30)))
        nrm.append(float(np.linalg.norm(w)))
    return Ug.astype(np.float32), dH.astype(np.float32), dict(group_cos_with_u=cos, group_write_norm=nrm)


def v_edit(vblock: np.ndarray, Ug: np.ndarray) -> Optional[dict]:
    """One layer's LP solution (n_kv * Dm,) -> ridge_edit edit dict of dW_v = sum_g e_g(u_g) v_g^T as factors
    U (n_kv * hd, r), V (Dm, r) over the r groups with a nonzero v_g (None if every group is zero). Column order =
    group order. U's columns are orthonormal (unit u_g on disjoint row blocks), so te_ridge.random_like (Haar output
    directions, same V) keeps the edit's singular values: the norm / rank matched random control."""
    Ug = np.asarray(Ug, np.float32)
    G, hd = Ug.shape
    vb = np.asarray(vblock, np.float32)
    if vb.size % G:
        raise ValueError(f"v_edit: block of {vb.size} is not {G} groups")
    Dm = vb.size // G
    cols_u, cols_v = [], []
    for g in range(G):
        vg = vb[g * Dm:(g + 1) * Dm]
        if np.any(vg != 0):
            cu = np.zeros(G * hd, np.float32)
            cu[g * hd:(g + 1) * hd] = Ug[g]
            cols_u.append(cu)
            cols_v.append(vg.copy())
    if not cols_u:
        return None
    return dict(kind="factors", U=np.stack(cols_u, 1).astype(np.float32), V=np.stack(cols_v, 1).astype(np.float32))


def v_groups(e: dict, hd: int) -> List[int]:
    """KV groups an LP V edit writes (from U's nonzero row blocks; report only)."""
    U = np.asarray(e["U"])
    return sorted({int(np.flatnonzero(np.any(U[:, k:k + 1] != 0, 1))[0] // hd) for k in range(U.shape[1])
                   if np.any(U[:, k] != 0)})


def combine(z: np.ndarray, c: np.ndarray, n_kv: int) -> np.ndarray:
    """Numpy reference of the capture-time combination: z (n, H, Dm) per query head, c (n, H) -> LP rows
    R (n, n_kv * Dm) with R_g = sum_{h in g} c_h z_h."""
    z, c = np.asarray(z, np.float64), np.asarray(c, np.float64)
    n, H, Dm = z.shape
    rep = H // n_kv
    return (z * c[..., None]).reshape(n, n_kv, rep, Dm).sum(2).reshape(n, n_kv * Dm)


def pred_push(z: np.ndarray, dWv: np.ndarray, Wo: np.ndarray, n_kv: int) -> np.ndarray:
    """Numpy reference of the exact attention-output change: z (n, H, Dm), dWv (n_kv * hd, Dm), Wo (D, H * hd) ->
    (n, D) = sum_h W_o,h dW_v,g(h) z_h."""
    z = np.asarray(z, np.float64)
    n, H, Dm = z.shape
    hd = Wo.shape[1] // H
    rep = H // n_kv
    out = np.zeros((n, Wo.shape[0]))
    for h in range(H):
        g = h // rep
        out += (z[:, h] @ np.asarray(dWv, np.float64)[g * hd:(g + 1) * hd].T) @ np.asarray(Wo, np.float64)[:, h * hd:
                                                                                                         (h + 1) * hd].T
    return out


def group_write(Wo: np.ndarray, g: int, ug: np.ndarray, n_heads: int, n_kv: int, hd: int) -> np.ndarray:
    """sum_{h in g} W_o,h u_g: the residual direction (and size) group g writes per unit of v_g . z."""
    Wo = np.asarray(Wo, np.float64)
    return sum(Wo[:, h * hd:(h + 1) * hd] @ np.asarray(ug, np.float64) for h in groups_of(n_heads, n_kv)[g])


def _cols(e: dict, hd: int):
    U = np.asarray(e["U"], np.float64)
    for k in range(U.shape[1]):
        rows = np.flatnonzero(U[:, k] != 0)
        if len(rows):
            g = int(rows[0]) // hd
            yield k, g, U[g * hd:(g + 1) * hd, k]


def resid_write(e: dict, Wo: np.ndarray, n_heads: int, n_kv: int, hd: int) -> float:
    """|| sum_cols ||v_k|| sum_{h in g_k} W_o,h u_k ||: the layer's COHERENT residual write scale (rev 3, audit M1:
    the groups and heads of the pick all write along u_l and add up; a per-head norm sum ignores that)."""
    V = np.asarray(e["V"], np.float64)
    D = np.asarray(Wo).shape[0]
    tot = np.zeros(D)
    for k, g, ug in _cols(e, hd):
        tot += np.linalg.norm(V[:, k]) * group_write(Wo, g, ug, n_heads, n_kv, hd)
    return float(np.linalg.norm(tot))


def random_dir(D: int, seed: int) -> np.ndarray:
    """The Haar-random residual unit direction of one control layer: normalise(default_rng(seed).standard_normal(D)).
    Equal (sign included) to te_ridge.random_orthonormal(D, 1, seed)[:, 0], i.e. what te_ridge.random_like draws for a
    rank-1 edit at the same seed (QR of one Gaussian column with the sign fix)."""
    g = np.random.default_rng(seed).standard_normal(D)
    return g / np.linalg.norm(g)


def random_rank1_like(e: dict, rho: np.ndarray) -> dict:
    """Random control of a rank-1 down / o edit with an EXPLICIT residual direction (rev 5): U = rho, same V (what
    te_ridge.random_like does with its own draw; |push| per token is exact)."""
    if np.asarray(e["U"]).shape[1] != 1:
        raise ValueError("random_rank1_like: rank-1 edits only")
    return dict(kind="factors", U=np.asarray(rho, np.float32).reshape(-1, 1), V=np.asarray(e["V"], np.float32))


def random_v_like(e: dict, Wo: np.ndarray, n_heads: int, n_kv: int, hd: int, seed: int,
                  rho: Optional[np.ndarray] = None) -> dict:
    """Random control of an LP V edit before calibration (rev 3, audit M1; the analogue of jlp's 'same v, Haar-random
    residual u' control). ONE Haar-random residual direction rho per layer is mapped into every group's head space by
    the same map the pick used (head_dirs(W_o, rho)), so the control's groups write along one direction like the
    pick's; the READ side v_g and the group set are kept; each column is rescaled so that its group write
    ||sum_{h in g} W_o,h r_g|| equals the pick's. The realised push is then matched EXACTLY per layer on val rows by
    te_opv_mlx.calibrate_layers (a V edit's attention push is linear in v), because analytic norm matching cannot
    see how the groups' read coefficients v_g . z_h(t) add up token by token."""
    V = np.asarray(e["V"], np.float64)
    U = np.asarray(e["U"], np.float64)
    if rho is None:                               # rev 5 (audit S1): callers pass the layer's direction explicitly
        rho = random_dir(np.asarray(Wo).shape[0], seed)
    Ur, _, _ = head_dirs(Wo, np.asarray(rho, np.float64), n_heads, n_kv, hd)
    Un, Vn = np.zeros_like(U), V.copy()
    for k, g, ug in _cols(e, hd):
        r = Ur[g].astype(np.float64)
        sc = np.linalg.norm(group_write(Wo, g, ug, n_heads, n_kv, hd)) / max(
            np.linalg.norm(group_write(Wo, g, r, n_heads, n_kv, hd)), 1e-30)
        Un[g * hd:(g + 1) * hd, k] = r
        Vn[:, k] = V[:, k] * sc
    return dict(kind="factors", U=Un.astype(np.float32), V=Vn.astype(np.float32))


# ---------------------------------------------------------------------------------------------------- memory budget
BYTES_PER_ENTRY = dict(barry=16, ours=20)    # barry: float32 joint rows (Ad, Ag) + PDHG's -Ad temporary and stacked
#                                              float32 K + the final float64 `Ad @ vb` cast of the div rows (rev 3,
#                                              audit S4: ~14-16 B); ours: float64 rows + the prefilter / HiGHS copy


def est_host_bytes(n_ext: int, n_rows: int, n_cols: int, variants: Sequence[str]) -> int:
    """Host bytes of one vlp LP: the captured key bits (bf16, every extracted position x every column) + the largest
    variant's joint rows / solver copies (LP rows x columns)."""
    per = max(BYTES_PER_ENTRY.get(v, 16) for v in variants) if variants else 8
    return int(n_ext) * int(n_cols) * 2 + int(n_rows) * int(n_cols) * per


def fit_budget(sizes_fn, caps: Tuple[int, int, int], n_cols: int, variants: Sequence[str], host_gb: float,
               min_rows: int = 100, min_verify: int = 8, shrink: float = 0.85, max_steps: int = 60) -> dict:
    """Largest (max_div, max_agree, verify_items) = f x caps (f = 1, 0.85, 0.85^2, ...) whose est_host_bytes fits
    host_gb. sizes_fn(max_div, max_agree, verify_items) -> (n_div, n_agree, n_ext) for those caps (the step's own
    deterministic sampling). Floors: min_rows per side, min_verify items. Returns the chosen caps, sizes, estimate and
    whether anything was subsampled (loud OPV_SUBSAMPLE in the step)."""
    md0, ma0, vi0 = (int(x) for x in caps)
    budget = float(host_gb) * 2 ** 30
    f, step = 1.0, 0
    while True:
        md = max(min(md0, min_rows), int(md0 * f))
        ma = max(min(ma0, min_rows), int(ma0 * f))
        vi = max(min(vi0, min_verify), int(vi0 * f))
        nd, na, ne = sizes_fn(md, ma, vi)
        est = est_host_bytes(ne, nd + na, n_cols, variants)
        floor = md == min(md0, min_rows) and ma == min(ma0, min_rows) and vi == min(vi0, min_verify)
        if est <= budget or floor or step >= max_steps:
            return dict(max_div=md, max_agree=ma, verify_items=vi, n_div=nd, n_agree=na, n_ext=ne, n_cols=int(n_cols),
                        est_gb=round(est / 2 ** 30, 3), budget_gb=float(host_gb), factor=round(f, 4),
                        subsampled=bool(f < 1.0), fits=bool(est <= budget))
        f *= shrink
        step += 1


# ------------------------------------------------------------------------------------------- rev 4: blocks, L2 solver
CONV_MAX_ANGLE = 0.15  # rad: converged iff the extrapolated remaining direction change is below this (cos >= ~0.99)
CONV_MIN_FIRST = 2000  # iterations: the windows must start after PDHG's initial transient (rev 6 calibration)
# mlx_lp rev 3 (audit S2): converged also needs the primal-dual gap test. rel_gap = (best primal - best dual) /
# max(1, |primal|) (qp_l2's own field). The angle test alone reads a STALLED iterate (tiny tau at omega = 100, e.g. a
# warm start from L1) as converged: synthetic 20k its, true angle 0.82 rad, converged=True (audit exp/exact_qp.log).
CONV_MAX_GAP = 0.1    # a STALL detector, not a norm test: the flag judges direction (rev 6: norm is absorbed by the scale grid and the secant re-solve); stalled solves have gaps >> 0.1 (synthetic warm 0.33, real smoke L2 43 / 176), a direction-converged toy solve 0.049
CONV_RULE = 2          # enters qp_l2's LP cache key in onpolicy_v (`conv_rule`), so no cached pre-rule solve is reused


def conv_estimate(snaps, max_angle: float = CONV_MAX_ANGLE, min_first: int = CONV_MIN_FIRST, rel_gap=None,
                  max_gap: float = CONV_MAX_GAP) -> dict:
    """Rate-aware convergence of an iterate sequence (rev 6, audit 'Rev 5 verification' M1). snaps = v at equally
    spaced checkpoints (1,000 iterations apart; the last may be the final iterate). With the angles theta_i between
    consecutive snapshots, the contraction rate r = max_i theta_{i+1} / theta_i (capped at 0.999)
    extrapolates the REMAINING direction change sum_{k>=1} theta_last r^k = theta_last r / (1 - r); converged iff it is
    <= max_angle. A plain per-window drift threshold measures speed, not distance left (it passes slow, far-from-done
    runs) and a fixed norm-drift threshold failed good solves; norm is reported only (the scale grid and the secant
    re-solve absorb it). snaps = [(iteration, v)]; windows that start before `min_first` (the initial transient, whose
    fast early decay makes r look small) never count as converged. Calibration (README, scratch calib/): on the
    auditor's real-scaled toy generator the estimate tracked the true angle to a 100k-iteration reference within
    ~10-30% on most configurations, but it can under-read 2-20x on two-timescale tails (fast drop, slow plateau);
    flagged solves were within cos >= ~0.985 (true angle <= ~0.17 rad) of 100-150k-iteration references in the
    implementer's and the rev-6 reviewer's probes. snaps are taken every 1,000 iterations; the flag describes the trajectory up to the last
    grid point (the returned best-objective iterate is at or past it: conservative).
    mlx_lp rev 3: with rel_gap given (qp_l2 passes its own), converged additionally requires rel_gap <= max_gap, and
    conv_gap_ok is reported; rel_gap=None (any other caller) returns exactly the pre-rev-3 dict."""
    out = _conv_angle(snaps, max_angle, min_first)
    if rel_gap is not None:
        ok = bool(np.isfinite(rel_gap) and rel_gap <= max_gap)
        out.update(conv_gap_ok=ok, converged=bool(out["converged"] and ok))
    return out


def _conv_angle(snaps, max_angle: float, min_first: int) -> dict:
    its = [int(i) for i, _ in snaps]
    vs = [np.asarray(x, np.float64) for _, x in snaps]
    if len(vs) < 3:
        return dict(conv_angle_last=None, conv_rate=None, conv_remaining_angle=None, cos_drift=None,
                    norm_drift=None, converged=False, conv_first_iter=its[0] if its else None)

    def ang(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return np.pi / 2
        return float(np.arccos(np.clip(a @ b / (na * nb), -1.0, 1.0)))
    th = [ang(vs[i], vs[i + 1]) for i in range(len(vs) - 1)]
    t1 = th[-1]
    # rev-6 review S5: the most conservative (largest) consecutive ratio, not first-vs-last (a middle spike such as
    # theta = [0.1, 0.5, 0.001] must not read as fast convergence); capped below 1 (accelerating drift -> 0.999)
    r = min(0.999, max(th[i + 1] / max(th[i], 1e-15) for i in range(len(th) - 1))) if t1 > 0 else 0.0
    rem = t1 * r / (1.0 - r) if t1 > 0 else 0.0
    nl = np.linalg.norm(vs[-1])
    return dict(conv_angle_last=t1, conv_rate=r, conv_remaining_angle=float(rem),
                cos_drift=float(1 - np.cos(t1)), norm_drift=float(abs(nl - np.linalg.norm(vs[-2])) / max(nl, 1e-30)),
                converged=bool(rem <= max_angle and its[0] >= min_first), conv_first_iter=its[0])


def split_blocks(v: np.ndarray, sids: Sequence[int], widths: Sequence[int]) -> Dict[int, np.ndarray]:
    """Joint solution over column blocks (one per (site, layer): sid) of different widths -> {sid: block} for the
    blocks with a nonzero entry (te_onpolicy.split_v for unequal widths)."""
    v = np.asarray(v, np.float32)
    if v.shape != (int(sum(widths)),):
        raise ValueError(f"joint v has shape {v.shape}, expected ({int(sum(widths))},)")
    out, o = {}, 0
    for s, w in zip(sids, widths):
        b = v[o:o + w]
        if np.any(b != 0):
            out[int(s)] = b.copy()
        o += w
    return out


def warm_init(x0, y0, P: int, M: int, v_max):
    """mlx_lp rev 2: the PDHG start (v, y) of a warm-started qp_l2. x0 (primal, length P) is projected onto the box
    |v| <= v_max (the primal prox's range), y0 (dual, length M = rows) onto the dual's feasible set is left to the
    first dual prox (clip / sign-min). None -> zeros (the cold start)."""
    v = np.zeros(P, np.float32) if x0 is None else np.array(np.asarray(x0, np.float32).reshape(-1))
    if v.shape != (P,):
        raise ValueError(f"warm start x0 has {v.shape[0]} entries, the QP has {P} columns")
    if x0 is not None and v_max:
        v = np.clip(v, -v_max, v_max).astype(np.float32)
    y = np.zeros(M, np.float32) if y0 is None else np.array(np.asarray(y0, np.float32).reshape(-1))
    if y.shape != (M,):
        raise ValueError(f"warm start y0 has {y.shape[0]} entries, the QP has {M} rows")
    return v, y


def qp_l2(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, C: float, lam: float = 1.0, v_max: float = 10.0,
          iters: int = 20000, tol: float = 1e-5, omega: float = 100.0, seed: int = 0, backend: str = "numpy",
          x0=None, y0=None, return_state: bool = False):
    """The L2 penalty variant (rev 4): the joint LP's objective with the L1 cost replaced by a squared norm,
        min_v  lam/2 ||v||^2 + C sum_div max(0, delta - a.v) + C sum_agree max(0, |a.v| - eps),  |v_j| <= v_max,
    a QP solved by te_core.pdhg's primal-dual iteration (Chambolle-Pock; same K = [-A_div; A_agree], same step sizes
    from the power-iterated ||K||, same dual prox) with the QUADRATIC primal prox prox_{tau f}(u) =
    clip(u / (1 + tau lam), -v_max, v_max) instead of soft-thresholding. Dense: no top-k cut. float32 numpy, no new
    dependency. -> (v float32 or None, info with the same fields as te_core.pdhg's).
    backend="mlx": the same algorithm on the MLX device (te_lp_mlx.qp_l2; stage mlx_lp).
    Warm start (mlx_lp rev 2; default off = the cold start above, bit-identical): x0 = primal start (e.g. the same arm's
    L1 / Barry solution, or the previous L2 solve of the chain), y0 = dual start (rows); return_state=True adds the
    final dual iterate as info["y_last"] (a later warm start's y0). info["warm"] records what was used."""
    if backend != "numpy":
        import os
        import sys
        d_ = os.path.dirname(os.path.abspath(__file__))
        if d_ not in sys.path:
            sys.path.insert(0, d_)
        import te_lp_mlx as LM
        LM.check_backend(backend)
        return LM.qp_l2(A_div, A_agree, delta, eps, C, lam, v_max, iters, tol, omega, seed, x0=x0, y0=y0,
                        return_state=return_state)
    import time
    t0 = time.time()
    Ad = np.asarray(A_div, np.float32)
    Aa = np.asarray(A_agree, np.float32).reshape(-1, Ad.shape[1])
    K_ = np.concatenate([-Ad, Aa])
    nR, P = Ad.shape
    dl = np.broadcast_to(np.asarray(delta, np.float32), (nR,)).astype(np.float32)
    ep = np.broadcast_to(np.asarray(eps, np.float32), (len(Aa),)).astype(np.float32)
    x = np.random.default_rng(seed).standard_normal(P).astype(np.float32)
    for _ in range(50):
        x = K_.T @ (K_ @ x)
        x /= np.linalg.norm(x) + 1e-30
    L = float(np.linalg.norm(K_ @ x)) or 1.0
    tau, sigma = 0.95 / (L * omega), 0.95 * omega / L

    def objective(v):
        z = K_ @ v
        return float(0.5 * lam * float(v.astype(np.float64) @ v.astype(np.float64)) + C * np.maximum(z[:nR] + dl, 0).sum()
                     + C * np.maximum(np.abs(z[nR:]) - ep, 0).sum())
    vm_ = float(v_max) if v_max else np.inf

    def dual(y):
        """-f*(-K^T y) + delta sum y_div - eps sum |y_agree|; f = lam/2 v^2 + box |v| <= v_max, whose conjugate is
        w^2 / (2 lam) for |w| <= lam v_max and v_max |w| - lam v_max^2 / 2 beyond (Huber); one extra matvec."""
        w = -(K_.T @ y).astype(np.float64)
        aw = np.abs(w)
        fs = np.where(aw <= lam * vm_, w * w / (2 * lam), vm_ * aw - lam * vm_ * vm_ / 2)
        return float(-fs.sum() + float(dl.astype(np.float64) @ y[:nR]) - float(ep.astype(np.float64) @ np.abs(y[nR:])))
    if x0 is None and y0 is None:
        v = np.zeros(P, np.float32)
        vbar, y = v.copy(), np.zeros(K_.shape[0], np.float32)
    else:                                         # mlx_lp rev 2: warm start
        v, y = warm_init(x0, y0, P, K_.shape[0], v_max)
        vbar = v.copy()
    best, hist, it, dbest = (np.inf, v.copy()), [], 0, -np.inf
    snaps = []                                    # v every 1,000 iterations (last 4): the rate-aware convergence test
    for it in range(iters):
        w = y + sigma * (K_ @ vbar)
        y = np.concatenate([np.clip(w[:nR] + sigma * dl, 0, C),
                            np.sign(w[nR:]) * np.minimum(np.maximum(np.abs(w[nR:]) - sigma * ep, 0), C)])
        u = v - tau * (K_.T @ y)
        vn = u / (1.0 + tau * lam)
        if v_max:
            vn = np.clip(vn, -v_max, v_max)
        vbar = 2 * vn - v
        v = vn.astype(np.float32)
        if it % 200 == 0 or it == iters - 1:
            obj = objective(v)
            if obj < best[0]:
                best = (obj, v.copy())
            dbest = max(dbest, dual(y))
            if it % 1000 == 0:
                snaps = (snaps + [(it, v.copy())])[-4:]
            hist.append(obj)
            if it > 2000 and len(hist) > 5 and abs(hist[-5] - obj) < tol * max(1.0, abs(obj)):
                break
    vb = best[1]
    gap = float(best[0] - dbest) / max(1.0, abs(best[0]))     # relative primal-dual gap (>= 0 up to float error)
    # rev-6 review S6: the windows stay on the 1,000-iteration grid (equal spacing for the rate); the returned vb (best
    # objective, checked every 200 iterations) is at or ahead of the last snapshot, so the flag is conservative
    conv = conv_estimate(snaps, rel_gap=gap)          # mlx_lp rev 3: + the gap test
    obj_change = float(abs(hist[-1] - hist[-6]) / max(1.0, abs(hist[-1]))) if len(hist) >= 6 else None
    push_d, push_a = Ad @ vb, Aa @ vb
    info = dict(solver="pdhg_l2", variant="l2", lam=float(lam), iters=int(it + 1), rel_gap=gap,
                obj_rel_change=obj_change, best_is_last=bool(np.array_equal(vb, v)), **conv,
                dual=float(dbest),
                v_max=float(v_max) if v_max else None,
                n_at_vmax=int((np.abs(vb) >= float(v_max) * (1 - 1e-6)).sum()) if v_max else 0,
                objective=float(best[0]), l2=float(np.linalg.norm(vb)), nnz_v=int((np.abs(vb) > 1e-9).sum()),
                solve_s=round(time.time() - t0, 2), status=0,
                div_satisfied=float(np.mean(push_d >= dl - 1e-4)) if nR else None,
                agree_within=float(np.mean(np.abs(push_a) <= ep + 1e-4)) if len(Aa) else None,
                size=dict(n_div=int(nR), n_agree=int(len(Aa)), n_cols=int(P)))
    if x0 is not None or y0 is not None:
        info["warm"] = dict(x0=x0 is not None, y0=y0 is not None)
    if return_state:
        info["y_last"] = [float(t) for t in np.asarray(y, np.float32)]
    if not np.isfinite(best[0]) or not np.any(vb):
        return None, info
    return vb.astype(np.float32), info
