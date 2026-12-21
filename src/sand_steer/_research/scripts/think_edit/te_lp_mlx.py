"""MLX port of the PDHG-family LP / QP solvers (stage mlx_lp; README research-notes/patches/mlx_lp/README.md).

Same algorithm as the numpy solvers, run on the default MLX device (the GPU in the model process; the CPU device in
tests):
    pdhg         te_core.pdhg          L1 LP, Barry's PDHG port (soft-threshold prox, |v| <= v_max box)
The pdhg / pdhg_robust solvers port Nathan Barry's weight-space-lp (src/wslp/lp.py, MIT License, Copyright (c) 2026
Nathan Barry; the full notice is in te_core.py next to pdhg).
    qp_l2        te_opv.qp_l2          L2 QP (quadratic prox), primal-dual gap + rate-aware convergence diagnostics
    pdhg_robust  te_noise_reg.pdhg_robust   robust LP on the split [v+; v-] operator (noise_reg rev 3)
What is identical to numpy, by construction:
  * the operator K (built on the host with the numpy code's own expressions, then copied: bit-identical values);
  * the power-iteration start x0 = default_rng(seed).standard_normal(P) (host, bit-identical); 50 iterations; the
    step sizes tau = 0.95 / (L omega), sigma = 0.95 omega / L in Python float64 from L;
  * the per-iteration constants sigma*delta, sigma*eps, tau*cost (computed on the host by numpy's own float32 ops);
  * the iteration's operation order (float32 throughout, python scalars weakly typed as in numpy >= 2 / NEP 50);
  * the check cadence (every 200 iterations and the last), the objective / dual / gap arithmetic (on the host, numpy,
    with the numpy code's float32 / float64 expressions, from z = K v computed on the device), the best-objective
    tracking, the stopping rule, the 1,000-iteration convergence snapshots and the final float64 verification
    (`Ad @ vb` etc. on the CPU in float64 exactly as now);
  * the iteration-count semantics (info["iters"] = last check iteration + 1).
What differs: the two matvecs per iteration (K @ vbar, K^T y) reduce in a different order on the device, so iterates
differ at float32 rounding level and can drift apart over 20,000 non-converged iterations. The tolerances, the
near-tie flags (top-k support, stopping rule, stage-2 threshold) and the replay evidence are in the README.

Nothing here imports MLX at module import time (te_core / te_lp_pool workers import this file's helpers only through
te_core's lazy dispatch). The MLX path refuses to run inside an LP worker process (TE_LP_IN_WORKER=1, set by
te_lp_pool.LPPool for its children): only the model process may use the GPU.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Optional, Tuple

import numpy as np

BACKENDS = ("numpy", "mlx")
ENV_BACKEND = "TE_LP_BACKEND"          # default of --lp-backend (the flag wins)
ENV_WORKER = "TE_LP_IN_WORKER"         # set by te_lp_pool.LPPool for its worker processes
ENV_MAX_GB = "TE_LP_MLX_MAX_GB"        # process footprint ceiling for the solve (default: memguard's 10.5 GB fail line)
ENV_EVAL_EVERY = "TE_LP_MLX_EVAL_EVERY"
CHECK_EVERY = 200                      # numpy's objective / stopping cadence (te_core.pdhg, te_opv.qp_l2, pdhg_robust)
SNAP_EVERY = 1000                      # qp_l2's convergence snapshots
DEFAULT_MAX_GB = 10.5
DEFAULT_EVAL_EVERY = 25                # async device flush cadence (no host sync inside a 200-iteration chunk)
# Tolerances (README "Precision"): measured backend noise on the real E1 L27 LP (3,000 x 6,144, 20,000 non-converged
# stage-1 iterations): ||dv|| / ||v|| = 1.4e-6 (MLX CPU device vs numpy), 1.0e-6 (numpy on column-permuted K, a pure
# reduction-order change); objective rel. diff <= 2.4e-7; identical support, columns and stage iterations.
V_REL_TOL = 1e-3                       # ||v_mlx - v_np|| / ||v_np|| (final edit vector) ~1000x the measured noise
OBJ_REL_TOL = 1e-4                     # |obj_mlx - obj_np| / max(1, |obj_np|)
TIE_REL = 1e-3                         # top-k boundary gap (relative) below which the support is flagged near-tie
STOP_TIE = 0.05                        # stopping-rule ratio within 1 +- this -> stop iteration flagged near-tie
SMALL_NZ = 1e-6                        # stage-2 entries in (1e-9, SMALL_NZ] flagged (nnz threshold te_core uses: 1e-9)


# ---------------------------------------------------------------------------------------------------- switch
def env_backend() -> str:
    b = (os.environ.get(ENV_BACKEND) or "numpy").strip().lower()
    if b not in BACKENDS:
        raise SystemExit(f"THINK_EDIT_FAIL {ENV_BACKEND}={b!r}: choose from {BACKENDS}")
    return b


def add_arg(g) -> None:
    """--lp-backend on an argparse group (think_edit's LP group; every derived stage parser inherits it)."""
    g.add_argument("--lp-backend", choices=BACKENDS, default=env_backend(),
                   help="stage mlx_lp: PDHG solver backend (te_core.pdhg / lp_fit_barry stage 1+2, te_opv.qp_l2, "
                        "noise_reg's robust PDHG). numpy = the float32 numpy solvers, unchanged (default; also the "
                        f"default when ${ENV_BACKEND} is unset); mlx = the same algorithm in MLX float32 on the GPU, "
                        "in the model process (LP worker pools are switched off). Part of the settings hash and of "
                        "the LP cache keys ONLY when mlx, so numpy runs keep every existing hash and cache file. HiGHS "
                        "('ours') solves are unaffected")


_ANNOUNCED = set()


def backend_of(a, announce: bool = True) -> str:
    b = getattr(a, "lp_backend", None) or "numpy"
    if b not in BACKENDS:
        raise ValueError(f"lp_backend {b!r}: choose from {BACKENDS}")
    if announce and b not in _ANNOUNCED:                 # review S7: the effective backend and where it came from, once per process
        _ANNOUNCED.add(b)
        env = os.environ.get(ENV_BACKEND)
        print(f"TE_LP_BACKEND backend={b} (${ENV_BACKEND}={env if env else 'unset'}; the flag wins over the env)",
              flush=True)
    return b


def key_extra(a, announce: bool = True) -> dict:
    """Extra settings-hash / cache-key fields: none for numpy (every existing hash unchanged), lp_backend for mlx."""
    b = backend_of(a, announce)
    return {} if b == "numpy" else dict(lp_backend=b)


def ledger_device(a) -> str:
    return "gpu" if backend_of(a) == "mlx" else "cpu"


def check_backend(backend: str) -> str:
    if backend not in BACKENDS:
        raise ValueError(f"LP backend {backend!r}: choose from {BACKENDS}")
    return backend


def _mx():
    if os.environ.get(ENV_WORKER) == "1":
        raise RuntimeError("THINK_EDIT_FAIL lp-mlx: the MLX LP backend must not run in an LP worker process (it would "
                           "contend with the model process for the GPU); use the in-process path")
    import mlx.core as mx
    return mx


# ---------------------------------------------------------------------------------------------------- memory
def footprint_gb() -> Tuple[float, str]:
    """This process's CURRENT physical footprint (what memguard / jetsam count on macOS; includes Metal buffers)."""
    if sys.platform == "darwin":
        try:
            import ctypes
            buf = (ctypes.c_uint64 * 64)()
            lib = ctypes.CDLL("/usr/lib/libproc.dylib")
            if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0 and int(buf[2 + 7]) > 0:
                return int(buf[2 + 7]) / 2 ** 30, "phys_footprint"
        except Exception:                                   # noqa: BLE001
            pass
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 30, "rss"
    except Exception:                                       # noqa: BLE001
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / (2 ** 30 if sys.platform == "darwin" else 2 ** 20), "ru_maxrss"


def mem_plan(rows: int, cols: int, label: str, extra_bytes: int = 0, host_k_factor: float = 1.0, mx=None) -> dict:
    """Estimate of the solve's added peak: the host K copy (transient, freed before the iterations) + the device K +
    ~8 device vectors; the final float64 check (numpy, after the device K is freed) needs at most the float64 copy of
    the change rows, which `extra_bytes` carries. Fails loudly (THINK_EDIT_FAIL lp-mlx memory) if the current footprint
    plus the estimate exceeds $TE_LP_MLX_MAX_GB (default 10.5 = memguard's fail line); logs TE_LP_MLX_MEM always."""
    kb = int(rows) * int(cols) * 4
    vec = (4 * int(rows) + 6 * int(cols)) * 4
    add = max(int((1 + host_k_factor) * kb) + vec, kb + vec + int(extra_bytes))
    if mx is not None:                      # review S2: MLX's free-buffer cache is reusable, not a real footprint
        mx.clear_cache()
    cur, src = footprint_gb()
    lim = float(os.environ.get(ENV_MAX_GB) or DEFAULT_MAX_GB)
    plan = dict(rows=int(rows), cols=int(cols), k_gb=round(kb / 2 ** 30, 3), add_peak_gb=round(add / 2 ** 30, 3),
                footprint_gb=round(cur, 3), footprint_source=src, est_peak_gb=round(cur + add / 2 ** 30, 3),
                limit_gb=lim)
    print(f"TE_LP_MLX_MEM {label} rows={rows} cols={cols} K={plan['k_gb']}GB add_peak={plan['add_peak_gb']}GB "
          f"footprint={plan['footprint_gb']}GB ({src}) est_peak={plan['est_peak_gb']}GB limit={lim}GB", flush=True)
    if plan["est_peak_gb"] > lim:
        raise RuntimeError(f"THINK_EDIT_FAIL lp-mlx memory: {label} would reach ~{plan['est_peak_gb']} GB > {lim} GB "
                           f"(${ENV_MAX_GB}); run this solve with --lp-backend numpy or shrink the LP")
    return plan


# ---------------------------------------------------------------------------------------------------- diagnostics
def topk_margin(scores, k: int) -> dict:
    """The top-k cut of `scores` (te_core.lp_fit_barry: argsort(-scores, stable)[:k]): the k-th and (k+1)-th scores and
    their relative gap. near_tie = gap_rel < TIE_REL: a float32-level change of the stage-1 iterate could swap the
    boundary columns, so a backend difference there is reported, never silent."""
    s = np.asarray(scores, np.float64)
    k = int(min(k, len(s)))
    if k <= 0 or k >= len(s):
        return dict(k=k, kth=None, next=None, gap_rel=None, near_tie=False)
    o = np.argsort(-s, kind="stable")
    a, b = float(s[o[k - 1]]), float(s[o[k]])
    gap = (a - b) / max(abs(a), 1e-30)
    return dict(k=k, kth=a, next=b, gap_rel=float(gap), near_tie=bool(gap < TIE_REL))


def stage2_small(v2) -> int:
    """Stage-2 entries just above te_core's 1e-9 nnz threshold (a sparsity pattern that float noise could flip)."""
    a = np.abs(np.asarray(v2, np.float64))
    return int(((a > 1e-9) & (a <= SMALL_NZ)).sum())


def compare(v_ref, v_new, obj_ref=None, obj_new=None) -> dict:
    """Backend parity numbers (tests and the GPU check): ||dv|| / ||v_ref||, max |dv| / max |v_ref|, objective relative
    difference, identical nonzero pattern (|v| > 1e-9, te_core's nnz threshold)."""
    a, b = np.asarray(v_ref, np.float64), np.asarray(v_new, np.float64)
    n = float(np.linalg.norm(a))
    out = dict(v_rel_l2=float(np.linalg.norm(b - a) / max(n, 1e-30)),
               v_rel_inf=float(np.max(np.abs(b - a)) / max(float(np.max(np.abs(a))), 1e-30)) if a.size else 0.0,
               nnz_ref=int((np.abs(a) > 1e-9).sum()), nnz_new=int((np.abs(b) > 1e-9).sum()),
               same_pattern=bool(np.array_equal(np.abs(a) > 1e-9, np.abs(b) > 1e-9)))
    if obj_ref is not None and obj_new is not None:
        out["obj_rel"] = float(abs(obj_new - obj_ref) / max(1.0, abs(obj_ref)))
    return out


# ---------------------------------------------------------------------------------------------------- engine
def _device_K(K_host: np.ndarray, mx):
    Kd = mx.array(K_host)
    mx.eval(Kd)
    return Kd


def _power_L(Kd, P: int, seed: int, mx, or_one: bool) -> float:
    """te_core.pdhg's operator-norm estimate: x0 = default_rng(seed).standard_normal(P) (host, identical), 50 steps of
    x <- K^T K x / (||.|| + 1e-30) in float32, L = ||K x|| (qp_l2: `or 1.0`)."""
    x = mx.array(np.random.default_rng(seed).standard_normal(P).astype(np.float32))
    for i in range(50):
        x = (Kd @ x) @ Kd
        x = x / (mx.linalg.norm(x) + 1e-30)
        if i % 10 == 9:
            mx.eval(x)
    L = float(mx.linalg.norm(Kd @ x).item())
    return (L or 1.0) if or_one else L


def _schedule(iters: int):
    """The numpy loops' check iterations, in order: it % 200 == 0 or it == iters - 1."""
    it = 0
    while it < iters:
        c = it if it % CHECK_EVERY == 0 else min((it // CHECK_EVERY + 1) * CHECK_EVERY, iters - 1)
        yield it, c
        it = c + 1


def _stop(hist, obj, it, tol, diag) -> bool:
    """numpy's rule: it > 2000 and len(hist) > 5 and |hist[-5] - obj| < tol max(1, |obj|) (hist already has obj).
    Records the ratio |hist[-5] - obj| / (tol max(1, |obj|)) for the stopping-iteration near-tie flag."""
    if it > 2000 and len(hist) > 5:
        thr = tol * max(1.0, abs(obj))
        r = abs(hist[-5] - obj) / thr if thr > 0 else np.inf
        diag["ratio_min"] = min(diag.get("ratio_min", np.inf), float(r))
        if abs(r - 1.0) <= STOP_TIE:        # review S3: ANY check near the threshold (numpy could stop there)
            diag["near"] = True
        if abs(hist[-5] - obj) < thr:
            diag["ratio_at_stop"] = float(r)
            return True
    return False


def _stop_info(diag: dict, stopped: bool) -> dict:
    rmin = diag.get("ratio_min")
    near = bool(diag.get("near"))
    return dict(stopped_early=bool(stopped), ratio_min=None if rmin is None or not np.isfinite(rmin) else rmin,
                ratio_at_stop=diag.get("ratio_at_stop"), near_tie=near)


def _step_fn(kind: str, nR: int, nA: int, sigma: float, tau: float, C: float, v_max, lam: float, mx):
    """One iteration, the numpy loop body in the same operation order (float32; python scalars weakly typed)."""
    if kind == "l1":
        def step(K, v, vbar, y, sdl, sep, tcst):
            w = y + sigma * (K @ vbar)
            wd, wa = w[:nR], w[nR:]
            y = mx.concatenate([mx.clip(wd + sdl, 0, C),
                                mx.sign(wa) * mx.minimum(mx.maximum(mx.abs(wa) - sep, 0), C)])
            u = v - tau * (y @ K)
            vn = mx.sign(u) * mx.maximum(mx.abs(u) - tcst, 0)
            if v_max:
                vn = mx.clip(vn, -v_max, v_max)
            vbar = 2 * vn - v
            return vn, vbar, y
    elif kind == "l2":
        div = 1.0 + tau * lam

        def step(K, v, vbar, y, sdl, sep, tcst):
            w = y + sigma * (K @ vbar)
            wd, wa = w[:nR], w[nR:]
            y = mx.concatenate([mx.clip(wd + sdl, 0, C),
                                mx.sign(wa) * mx.minimum(mx.maximum(mx.abs(wa) - sep, 0), C)])
            u = v - tau * (y @ K)
            vn = u / div
            if v_max:
                vn = mx.clip(vn, -v_max, v_max)
            vbar = 2 * vn - v
            return vn, vbar, y
    elif kind == "robust":
        def step(K, x, xbar, y, sdl, sep, tcst):
            w = y + sigma * (K @ xbar)
            a = w[nR:nR + nA] - sep
            b = w[nR + nA:] - sep
            a0, b0 = mx.maximum(a, 0), mx.maximum(b, 0)            # te_noise_reg._proj_pair
            over = (a0 + b0) > C
            y1 = mx.where(over, mx.clip((a - b + C) / 2, 0, C), a0)
            y2 = mx.where(over, C - y1, b0)
            y = mx.concatenate([mx.clip(w[:nR] + sdl, 0, C), y1, y2])
            u = x - tau * (y @ K)
            xn = mx.clip(u - tcst, 0, v_max) if v_max else mx.maximum(u - tcst, 0)
            xbar = 2 * xn - x
            return xn, xbar, y
    else:
        raise ValueError(kind)
    return step


def _iterate(kind: str, Kd, x_len: int, nR: int, nA: int, consts: Tuple[np.ndarray, np.ndarray, np.ndarray],
             sigma: float, tau: float, C: float, v_max, lam: float, iters: int, tol: float, host_check, mx,
             need_KTy: bool, compile_: bool = True, x_init=None, y_init=None) -> Tuple[int, bool, dict]:
    """The device loop: chunks between the numpy loop's check iterations, async flush every EVAL_EVERY steps (no
    per-iteration host sync), one sync per check (z = K x, optionally K^T y, x, y to the host)."""
    ev = max(1, int(os.environ.get(ENV_EVAL_EVERY) or DEFAULT_EVAL_EVERY))
    fn = _step_fn(kind, nR, nA, sigma, tau, C, v_max, lam, mx)
    step = mx.compile(fn) if compile_ else fn
    M = int(Kd.shape[0])
    sdl, sep, tcst = (mx.array(c) for c in consts)
    x = mx.zeros((x_len,), dtype=mx.float32) if x_init is None else mx.array(np.asarray(x_init, np.float32))
    y = mx.zeros((M,), dtype=mx.float32) if y_init is None else mx.array(np.asarray(y_init, np.float32))
    xbar = x
    diag: dict = {}
    it_last, stopped, n_checks, t_chk = 0, False, 0, 0.0
    t0 = time.time()
    for start, c in _schedule(int(iters)):
        for j in range(start, c + 1):
            x, xbar, y = step(Kd, x, xbar, y, sdl, sep, tcst)
            if (j + 1) % ev == 0:
                mx.async_eval(x, xbar, y)
        tc = time.time()
        z = Kd @ x
        g = (y @ Kd) if need_KTy else None
        mx.eval(*(t for t in (z, x, y, g) if t is not None))
        it_last = c
        n_checks += 1
        stop = host_check(c, np.array(x), np.array(z), np.array(y), None if g is None else np.array(g), diag)
        t_chk += time.time() - tc
        if stop:
            stopped = True
            break
    wall = time.time() - t0
    n_it = it_last + 1 if iters > 0 else 0
    return it_last, stopped, dict(loop_s=round(wall, 3), per_iter_ms=round(1e3 * wall / max(n_it, 1), 4),
                                  check_s=round(t_chk, 3), n_checks=n_checks, eval_every=ev, compiled=bool(compile_),
                                  stop=_stop_info(diag, stopped))


def _release(mx):
    """Return the solve's device buffers (K, vectors) to the system; the CALLER must drop its K reference first
    (review M1: a `del` inside a helper only drops the helper's name)."""
    mx.clear_cache()


def _host_K_l(Ad: np.ndarray, Aa: np.ndarray) -> np.ndarray:
    """np.concatenate([-Ad, Aa]) (te_core.pdhg / te_opv.qp_l2), written in place (no -Ad temporary): bit-identical."""
    K_ = np.empty((Ad.shape[0] + Aa.shape[0], Ad.shape[1]), np.float32)
    np.negative(Ad, out=K_[:Ad.shape[0]])
    K_[Ad.shape[0]:] = Aa
    return K_


# ---------------------------------------------------------------------------------------------------- solvers
def pdhg(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, C: float, cost=None, v_max: float = 10.0,
         iters: int = 20000, tol: float = 1e-5, omega: float = 100.0, seed: int = 0, compile_: bool = True,
         return_state: bool = False) -> Tuple[np.ndarray, dict]:
    """te_core.pdhg on the MLX default device: same signature, same return (vb float64, info with the numpy info's
    fields first, then backend='mlx' and mlx={...}). return_state (rev 3, the G1b check only): info["y_last"] = the
    final dual iterate (for an LP duality gap)."""
    t0 = time.time()
    mx = _mx()
    Ad = np.asarray(A_div, np.float32)
    Aa = np.asarray(A_agree, np.float32).reshape(-1, Ad.shape[1])
    nR, P = Ad.shape
    nA = len(Aa)
    dl = np.broadcast_to(np.asarray(delta, np.float32), (nR,)).astype(np.float32)
    ep = np.broadcast_to(np.asarray(eps, np.float32), (nA,)).astype(np.float32)
    cst = np.ones(P, np.float32) if cost is None else np.broadcast_to(np.asarray(cost, np.float32), (P,)).astype(np.float32)
    plan = mem_plan(nR + nA, P, "pdhg", extra_bytes=max(nR, nA) * P * 8, mx=mx)
    K_ = _host_K_l(Ad, Aa)
    dense_mb = round(K_.nbytes / 2 ** 20, 1)
    Kd = _device_K(K_, mx)
    del K_
    t1 = time.time()
    L = _power_L(Kd, P, seed, mx, or_one=False)
    tau, sigma = 0.95 / (L * omega), 0.95 * omega / L
    t_pow = time.time() - t1
    consts = (sigma * dl, sigma * ep, tau * cst)          # numpy's own float32 products (as in its loop)
    best, hist = [np.inf, np.zeros(P, np.float32)], []
    ylast = [np.zeros(nR + nA, np.float32)]

    def check(it, v, z, y, g, diag):
        ylast[0] = y
        obj = float((cst * np.abs(v)).sum() + C * np.maximum(z[:nR] + dl, 0).sum()
                    + C * np.maximum(np.abs(z[nR:]) - ep, 0).sum())
        if obj < best[0]:
            best[0], best[1] = obj, v.copy()
        hist.append(obj)
        return _stop(hist, obj, it, tol, diag)
    it, stopped, ml = _iterate("l1", Kd, P, nR, nA, consts, sigma, tau, C, v_max, 0.0, iters, tol, check, mx, False,
                               compile_)
    del Kd
    _release(mx)
    vb = best[1].astype(np.float64)
    push_d, push_a = Ad @ vb, Aa @ vb                     # float64 on the CPU, exactly as te_core.pdhg
    n_at = int((np.abs(vb) >= float(v_max) * (1 - 1e-6)).sum()) if v_max else 0
    info = dict(solver="pdhg", iters=int(it + 1), v_max=float(v_max) if v_max else None, n_at_vmax=n_at,
                objective=float(best[0]), l1=float(np.abs(vb).sum()),
                nnz_v=int((np.abs(vb) > 1e-9).sum()), solve_s=round(time.time() - t0, 2), status=0,
                div_satisfied=float(np.mean(push_d >= dl - 1e-4)) if nR else None,
                agree_within=float(np.mean(np.abs(push_a) <= ep + 1e-4)) if nA else None,
                size=dict(n_div=int(nR), n_agree=int(nA), n_cols=int(P), dense_mb=dense_mb))
    if return_state:
        info["y_last"] = np.asarray(ylast[0], np.float32)
    info.update(backend="mlx", mlx=dict(ml, device=str(mx.default_device()), L=L, power_s=round(t_pow, 3),
                                        setup_s=round(t1 - t0, 3), mem=plan))
    return vb, info


def qp_l2(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, C: float, lam: float = 1.0, v_max: float = 10.0,
          iters: int = 20000, tol: float = 1e-5, omega: float = 100.0, seed: int = 0, compile_: bool = True,
          x0=None, y0=None, return_state: bool = False):
    """te_opv.qp_l2 on the MLX default device: same signature and return ((v float32 or None), info with every numpy
    field: rel_gap, obj_rel_change, best_is_last, conv_* / converged (te_opv.conv_estimate on the same 1,000-iteration
    snapshots), dual, n_at_vmax, ...; then backend='mlx' and mlx={...}). x0 / y0 / return_state: the warm start, as
    te_opv.qp_l2 (mlx_lp rev 2)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import te_opv as OV
    t0 = time.time()
    mx = _mx()
    Ad = np.asarray(A_div, np.float32)
    Aa = np.asarray(A_agree, np.float32).reshape(-1, Ad.shape[1])
    nR, P = Ad.shape
    nA = len(Aa)
    dl = np.broadcast_to(np.asarray(delta, np.float32), (nR,)).astype(np.float32)
    ep = np.broadcast_to(np.asarray(eps, np.float32), (nA,)).astype(np.float32)
    plan = mem_plan(nR + nA, P, "qp_l2", extra_bytes=max(nR, nA) * P * 4, mx=mx)
    xi, yi = OV.warm_init(x0, y0, P, nR + nA, v_max)
    K_ = _host_K_l(Ad, Aa)
    Kd = _device_K(K_, mx)
    del K_
    t1 = time.time()
    L = _power_L(Kd, P, seed, mx, or_one=True)
    tau, sigma = 0.95 / (L * omega), 0.95 * omega / L
    t_pow = time.time() - t1
    vm_ = float(v_max) if v_max else np.inf
    consts = (sigma * dl, sigma * ep, np.zeros(P, np.float32))
    st = dict(best=(np.inf, xi.copy()), dbest=-np.inf, hist=[], snaps=[], v_last=xi.copy(), y_last=yi.copy())

    def objective(v, z):
        return float(0.5 * lam * float(v.astype(np.float64) @ v.astype(np.float64)) + C * np.maximum(z[:nR] + dl, 0).sum()
                     + C * np.maximum(np.abs(z[nR:]) - ep, 0).sum())

    def dual(y, KTy):
        w = -(KTy).astype(np.float64)
        aw = np.abs(w)
        fs = np.where(aw <= lam * vm_, w * w / (2 * lam), vm_ * aw - lam * vm_ * vm_ / 2)
        return float(-fs.sum() + float(dl.astype(np.float64) @ y[:nR]) - float(ep.astype(np.float64) @ np.abs(y[nR:])))

    def check(it, v, z, y, g, diag):
        obj = objective(v, z)
        if obj < st["best"][0]:
            st["best"] = (obj, v.copy())
        st["dbest"] = max(st["dbest"], dual(y, g))
        if it % SNAP_EVERY == 0:
            st["snaps"] = (st["snaps"] + [(it, v.copy())])[-4:]
        st["hist"].append(obj)
        st["v_last"], st["y_last"] = v, y
        return _stop(st["hist"], obj, it, tol, diag)
    it, stopped, ml = _iterate("l2", Kd, P, nR, nA, consts, sigma, tau, C, v_max, float(lam), iters, tol, check, mx,
                               True, compile_, x_init=None if x0 is None else xi, y_init=None if y0 is None else yi)
    del Kd
    _release(mx)
    best, dbest, hist, v = st["best"], st["dbest"], st["hist"], st["v_last"]
    vb = best[1]
    gap = float(best[0] - dbest) / max(1.0, abs(best[0]))
    conv = OV.conv_estimate(st["snaps"], rel_gap=gap)  # mlx_lp rev 3: + the gap test (as te_opv.qp_l2)
    obj_change = float(abs(hist[-1] - hist[-6]) / max(1.0, abs(hist[-1]))) if len(hist) >= 6 else None
    push_d, push_a = Ad @ vb, Aa @ vb                     # as te_opv.qp_l2 (vb float32 there)
    info = dict(solver="pdhg_l2", variant="l2", lam=float(lam), iters=int(it + 1), rel_gap=gap,
                obj_rel_change=obj_change, best_is_last=bool(np.array_equal(vb, v)), **conv,
                dual=float(dbest),
                v_max=float(v_max) if v_max else None,
                n_at_vmax=int((np.abs(vb) >= float(v_max) * (1 - 1e-6)).sum()) if v_max else 0,
                objective=float(best[0]), l2=float(np.linalg.norm(vb)), nnz_v=int((np.abs(vb) > 1e-9).sum()),
                solve_s=round(time.time() - t0, 2), status=0,
                div_satisfied=float(np.mean(push_d >= dl - 1e-4)) if nR else None,
                agree_within=float(np.mean(np.abs(push_a) <= ep + 1e-4)) if nA else None,
                size=dict(n_div=int(nR), n_agree=int(nA), n_cols=int(P)))
    if x0 is not None or y0 is not None:
        info["warm"] = dict(x0=x0 is not None, y0=y0 is not None)
    if return_state:
        info["y_last"] = [float(t) for t in np.asarray(st["y_last"], np.float32)]
    info.update(backend="mlx", mlx=dict(ml, device=str(mx.default_device()), L=L, power_s=round(t_pow, 3),
                                        setup_s=round(t1 - t0, 3), mem=plan))
    if not np.isfinite(best[0]) or not np.any(vb):
        return None, info
    return vb.astype(np.float32), info


def pdhg_robust(A_div: np.ndarray, A_agree: np.ndarray, delta, eps, Cc: float, rho: float, cost=None,
                v_max: float = 10.0, iters: int = 20000, tol: float = 1e-5, omega: float = 100.0, seed: int = 0,
                compile_: bool = True) -> Tuple[np.ndarray, dict]:
    """noise_reg rev 3's te_noise_reg.pdhg_robust on the MLX default device (same signature / return / info fields,
    robust_check on the CPU in float64 as there; then backend='mlx' and mlx={...})."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import te_noise_reg as NR
    t0 = time.time()
    mx = _mx()
    Ad = np.asarray(A_div, np.float32)
    Aa = np.asarray(A_agree, np.float32).reshape(-1, Ad.shape[1])
    nR, P = Ad.shape
    nA = len(Aa)
    r = np.float32(rho)
    plan = mem_plan(nR + 2 * nA, 2 * P, "pdhg_robust", extra_bytes=(nR + nA) * P * 8, host_k_factor=3.0, mx=mx)
    K_ = np.concatenate([np.concatenate([-Ad + r, Ad + r], 1), np.concatenate([Aa + r, -Aa + r], 1),
                         np.concatenate([-Aa + r, Aa + r], 1)]).astype(np.float32)   # the numpy code's expression
    dense_mb = round(K_.nbytes / 2 ** 20, 1)
    dl = np.broadcast_to(np.asarray(delta, np.float32), (nR,)).astype(np.float32)
    ep = np.broadcast_to(np.asarray(eps, np.float32), (nA,)).astype(np.float32)
    c1 = np.ones(P, np.float32) if cost is None else np.broadcast_to(np.asarray(cost, np.float32), (P,))
    cst = np.concatenate([c1, c1]).astype(np.float32)
    Kd = _device_K(K_, mx)
    del K_
    t1 = time.time()
    L = _power_L(Kd, 2 * P, seed, mx, or_one=False)
    tau, sigma = 0.95 / (L * omega), 0.95 * omega / L
    t_pow = time.time() - t1
    consts = (sigma * dl, sigma * ep, tau * cst)
    best, hist = [np.inf, np.zeros(2 * P, np.float32)], []

    def check(it, x, z, y, g, diag):
        obj = float((cst * x).sum() + Cc * np.maximum(z[:nR] + dl, 0).sum()
                    + Cc * np.maximum(np.maximum(z[nR:nR + nA], z[nR + nA:]) - ep, 0).sum())
        if obj < best[0]:
            best[0], best[1] = obj, x.copy()
        hist.append(obj)
        return _stop(hist, obj, it, tol, diag)
    it, stopped, ml = _iterate("robust", Kd, 2 * P, nR, nA, consts, sigma, tau, float(Cc), v_max, 0.0, iters, tol,
                               check, mx, False, compile_)
    del Kd
    _release(mx)
    xb = best[1].astype(np.float64)
    vb = xb[:P] - xb[P:]
    chk = NR.robust_check(Ad, Aa, vb, dl, ep, float(rho))
    info = dict(solver="pdhg_robust", rho=float(rho), iters=int(it + 1), v_max=float(v_max) if v_max else None,
                n_at_vmax=int((np.abs(vb) >= float(v_max) * (1 - 1e-6)).sum()) if v_max else 0,
                objective=float(best[0]), l1=float(np.abs(vb).sum()), split_overlap=float(np.minimum(xb[:P], xb[P:]).sum()),
                nnz_v=int((np.abs(vb) > 1e-9).sum()), solve_s=round(time.time() - t0, 2), status=0,
                size=dict(n_div=int(nR), n_agree=int(nA), n_cols=int(P), dense_mb=dense_mb),
                **chk)
    info.update(backend="mlx", mlx=dict(ml, device=str(mx.default_device()), L=L, power_s=round(t_pow, 3),
                                        setup_s=round(t1 - t0, 3), mem=plan))
    return vb, info
