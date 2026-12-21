"""loopfix_08b core (model-free, numpy): Barry's weight-space LP loop fix for Qwen3.5-0.8B (README quotes his source).

    direction     heuristic u = normalize(mean resid_L | R_during - mean resid_L | P) on FIT tokens (e2_sparsity_sweep,
                  usrc "real"); resid = decoder-layer output
    delta         mult * (mean s | fitR - mean s | fitP), s = h . (u^T W0)  (mult 4 = his default; 2 / 8 swept)
    LP            his LP-A per layer over the 3,584 down_proj columns: min sum|v_j| + C sum slack, v.h <= -delta (R),
                  |v.h| <= eps (P); C 10, PDHG omega 100, |v_j| <= 10; 4,000 R / 8,000 P fit rows (rng(0) over the
                  layers in order 15, 19); stage 1 all columns (cost 1), keep top k by |v_j| * std(h_j) over fit P|R,
                  stage 2 on that support (cost 1e-3). Solved by think_edit's te_core.pdhg (= his pdhg, tested)
    steering      his E4 baseline: vec_L = mean_fit(v.h) * u (scripts/e3_overlap.py), x {0.5, 1, 2}
    overlays      {"kind": "rank1", "layers": {L: (u, v)}} or {"kind": "bias", "layers": {L: vec}}; content sha256
    select / gate the val pick rule and the pre-set success gate (README)
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("SANDM_REPO", ROOT)
for _r in (ROOT, LIVE):
    for _p in ("scripts/think_edit", "scripts/loopfix_08b"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)
import lf_wslp as W          # noqa: E402

STAGE = "loopfix_08b"
LAYERS = (15, 19)            # Astra's / Barry's layers (paths.py EDIT_LAYERS)
LP = dict(C=10.0, omega=100.0, v_max=10.0, iters=20000, tol=1e-5, n_R=4000, n_P=8000, cost1=1.0, cost2=1e-3)
VARIANTS = {                 # his dev-sweep ids: realshift_k8 (headline heuristic edit), realsel_k64 (selective)
    "lp": dict(eps=1.0, k=8, mult=4.0, his_id="realshift_k8"),
    "lp_sel": dict(eps=0.25, k=64, mult=4.0, his_id="realsel_k64"),
}
STEER_SCALES = (0.5, 1.0, 2.0)
DEFAULT_CANDS = ("lp", "steer_x0.5", "steer_x1", "steer_x2")
CAP_RATE_MAX = 0.15          # sand_models step0 thresholds (sm_core.CAP_RATE_MAX / CLOSED_MIN)
CLOSED_MIN = 0.85


# ------------------------------------------------------------------------------------------------ direction / delta
def masks(lab: np.ndarray, ho: np.ndarray):
    return (lab == 2) & ~ho, (lab == 0) & ~ho


def direction(resid: np.ndarray, lab: np.ndarray, ho: np.ndarray) -> np.ndarray:
    fitR, fitP = masks(lab, ho)
    R = np.asarray(resid, np.float32)
    u = R[fitR].mean(0) - R[fitP].mean(0)
    return (u / np.linalg.norm(u)).astype(np.float32)


def delta_for(h: np.ndarray, W0: np.ndarray, u: np.ndarray, lab, ho, mult: float) -> float:
    fitR, fitP = masks(lab, ho)
    wu = u @ np.asarray(W0, np.float32)
    s = h @ wu
    return float(mult * (s[fitR].mean() - s[fitP].mean()))


def _te():
    import te_core
    return te_core


def fit_layer(h: np.ndarray, W0: np.ndarray, u: np.ndarray, lab, ho, rng: np.random.Generator, eps: float, k: int,
              mult: float, iters: Optional[int] = None) -> dict:
    """His e2_sparsity_sweep.py body for one layer (real u): -> dict(v, delta, support, stage infos, diag)."""
    TE = _te()
    it = int(iters or LP["iters"])
    fitR, fitP = masks(lab, ho)
    delta = delta_for(h, W0, u, lab, ho, mult)
    iR = rng.choice(np.flatnonzero(fitR), min(LP["n_R"], int(fitR.sum())), replace=False)
    iP = rng.choice(np.flatnonzero(fitP), min(LP["n_P"], int(fitP.sum())), replace=False)
    HR, HP = h[iR], h[iP]
    kw = dict(C=LP["C"], v_max=LP["v_max"], iters=it, tol=LP["tol"], omega=LP["omega"])
    # te_core.pdhg's change rows enter as -A_div: A_div = -h_R gives his rows h_R (v.h_R <= -delta)
    v1, i1 = TE.pdhg(-HR, HP, delta, eps, cost=LP["cost1"], **kw)
    scale = h[fitP | fitR].std(0)
    sc = np.abs(v1) * scale
    sup = np.sort(np.argsort(-sc)[:k])
    srt = np.sort(sc)[::-1]                      # rev 2 (audit nit): the k-th vs (k+1)-th score (support stability)
    tkm = dict(kth=float(srt[k - 1]), next=float(srt[k]) if len(srt) > k else None,
               gap_rel=float((srt[k - 1] - srt[k]) / max(srt[k - 1], 1e-30)) if len(srt) > k else None)
    v2, i2 = TE.pdhg(-HR[:, sup], HP[:, sup], delta, eps, cost=LP["cost2"], **kw)
    v = np.zeros(h.shape[1], np.float64)
    v[sup] = v2
    return dict(v=v.astype(np.float32), delta=delta, support=[int(c) for c in sup], stage1=i1, stage2=i2, topk_margin=tkm,
                diag=diag(h, v, lab, ho, delta), n_rows=[int(len(iR)), int(len(iP))])


def diag(h, v, lab, ho, delta) -> dict:
    """His held-out diagnostics (sweep json rows): mean push per label, P |push| p90, R_during hit rate."""
    if not ho.any():
        return {}
    z = h[ho] @ v
    out = {}
    for kk, n in W.NAMES.items():
        m = lab[ho] == kk
        out[n] = round(float(z[m].mean()), 3) if m.any() else None
    mP, mR = lab[ho] == 0, lab[ho] == 2
    out["P_abs_p90"] = round(float(np.percentile(np.abs(z[mP]), 90)), 3) if mP.any() else None
    out["R_during_hit"] = round(float((z[mR] <= -delta).mean()), 3) if mR.any() else None
    return out


def mean_push(h, v, ho) -> float:
    """e3_overlap.py: float(z[fit].mean()), fit = ~heldout over every labelled token."""
    return float((h[~ho] @ v).mean())


# ------------------------------------------------------------------------------------------------ overlays
def _arr(ov: dict, a):
    """rank1 / bias: float32; replace (rev 3, the released edit): the uint16 bf16 bit patterns, never cast."""
    if ov["kind"] == "replace":
        a = np.asarray(a)
        if a.dtype != np.uint16:
            raise ValueError("LOOPFIX_FAIL replace overlay arrays must be uint16 bf16 bit patterns")
        return np.ascontiguousarray(a)
    return np.ascontiguousarray(np.asarray(a, np.float32))


def overlay_sha(ov: dict) -> str:
    hsh = hashlib.sha256(ov["kind"].encode())
    for L in sorted(ov["layers"]):
        hsh.update(str(int(L)).encode())
        for arr in (ov["layers"][L] if ov["kind"] == "rank1" else (ov["layers"][L],)):
            a = _arr(ov, arr)
            hsh.update(str(a.shape).encode() + a.tobytes())
    return hsh.hexdigest()


def save_overlay(path: str, ov: dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arrs = {}
    for L, x in ov["layers"].items():
        if ov["kind"] == "rank1":
            arrs[f"u{int(L)}"], arrs[f"v{int(L)}"] = np.asarray(x[0], np.float32), np.asarray(x[1], np.float32)
        elif ov["kind"] == "replace":
            arrs[f"w{int(L)}"] = _arr(ov, x)
        else:
            arrs[f"b{int(L)}"] = np.asarray(x, np.float32)
    meta = dict(kind=ov["kind"], name=ov.get("name"), layers=sorted(int(L) for L in ov["layers"]), sha=overlay_sha(ov))
    tmp = path + ".tmp.npz"
    np.savez(tmp, meta=np.array(json.dumps(meta)), **arrs)
    os.replace(tmp, path)
    return meta["sha"]


def load_overlay(path: str, want_sha: Optional[str] = None) -> dict:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    if meta["kind"] == "rank1":
        layers = {L: (z[f"u{L}"], z[f"v{L}"]) for L in meta["layers"]}
    elif meta["kind"] == "bias":
        layers = {L: z[f"b{L}"] for L in meta["layers"]}
    elif meta["kind"] == "replace":
        layers = {L: z[f"w{L}"] for L in meta["layers"]}
    else:
        raise ValueError(f"LOOPFIX_FAIL overlay kind {meta['kind']}")
    ov = dict(kind=meta["kind"], name=meta.get("name"), layers=layers)
    sha = overlay_sha(ov)
    if sha != meta["sha"] or (want_sha is not None and sha != want_sha):
        raise ValueError(f"LOOPFIX_FAIL overlay {path}: content sha {sha} != recorded {want_sha or meta['sha']}")
    ov["sha"] = sha
    return ov


def zero_overlay(kind: str, hidden: int = 1024, inter: int = 3584) -> dict:
    if kind == "rank1":
        e = np.zeros(hidden, np.float32)
        e[0] = 1.0
        return dict(kind="rank1", name="zero", layers={L: (e, np.zeros(inter, np.float32)) for L in LAYERS})
    return dict(kind="bias", name="zero", layers={L: np.zeros(hidden, np.float32) for L in LAYERS})


def bf16_bits_to_f32(b: np.ndarray) -> np.ndarray:
    """uint16 bf16 bit patterns -> the exact float32 values (bf16 is the top half of float32)."""
    return (np.asarray(b, np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 (round to nearest even, as MLX's astype) -> float32; finite inputs."""
    b = np.ascontiguousarray(np.asarray(x, np.float32)).view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)


def rank1_weight(W0: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """His edits.write: bf16(W0 + u v^T) computed in float64 (here: float64 -> float32 -> bf16; README)."""
    W = np.asarray(W0, np.float64) + np.outer(np.asarray(u, np.float64), np.asarray(v, np.float64))
    return W.astype(np.float32)


def changed_weights(W0: np.ndarray, u, v) -> int:
    return int((bf16_round(rank1_weight(W0, u, v)) != bf16_round(np.asarray(W0, np.float32))).sum())


# ------------------------------------------------------------------------------------------------ selection / gate
def _sm():
    for r in (ROOT, LIVE):
        d = os.path.join(r, "scripts", "sand_models")
        if os.path.isdir(d) and d not in sys.path:
            sys.path.append(d)
    import sm_core as SC
    return SC


def rates(recs: Dict[str, dict], ids: Sequence[str]) -> dict:
    r = [recs[q] for q in ids]
    return dict(n=len(r), acc=float(np.mean([bool(x["correct"]) for x in r])),
                cap=float(np.mean([bool(x.get("cap_hit")) for x in r])),
                closed=float(np.mean([x.get("think_closed") is True for x in r])),
                unclosed=float(np.mean([x.get("think_closed") is False for x in r])),
                tokens=float(np.mean([int(x["n_gen"]) for x in r])))


def select(cands: Dict[str, Dict[str, dict]], ids: Sequence[str], order: Sequence[str], n_boot: int = 10000) -> dict:
    """Pick = the lowest cap-hit rate among the candidates whose accuracy is not below the best candidate's by more
    than CI noise (paired bootstrap 95% CI of acc_c - acc_best reaches 0). Ties: higher acc, fewer tokens, order."""
    SC = _sm()
    import think_core as C
    st = {c: rates(cands[c], ids) for c in order}
    best = max(order, key=lambda c: (st[c]["acc"], -order.index(c)))
    ok_b = [float(cands[best][q]["correct"]) for q in ids]
    rows = []
    for c in order:
        ci = C.bootstrap_diff([float(cands[c][q]["correct"]) for q in ids], ok_b, n_boot=n_boot, seed=0)
        rows.append(dict(name=c, **st[c], vs_best=ci, eligible=bool(c == best or ci["hi"] >= 0.0)))
    el = [r for r in rows if r["eligible"]]
    pick = min(el, key=lambda r: (r["cap"], -r["acc"], r["tokens"], order.index(r["name"])))
    return dict(best_acc=best, pick=pick["name"], rows=rows, rule="lowest cap-hit among candidates whose paired 95% "
                "CI of (acc - best acc) reaches 0; ties: acc, tokens, order", n=len(ids))


def gate(on: Dict[str, dict], off: Dict[str, dict], ids: Sequence[str], margin: float, n_boot: int = 10000) -> dict:
    """Pre-set success gate: thinking-on health (cap <= 0.15, unclosed <= 0.15 i.e. closed >= 0.85: sm_core.on_health)
    then the thinking gap on val (sm_core.step0_gate: gap >= margin, and rev 23's paired 95% CI excludes 0)."""
    SC = _sm()
    h = SC.on_health([on[q] for q in ids])
    g = SC.step0_gate([float(off[q]["correct"]) for q in ids], [float(on[q]["correct"]) for q in ids], margin,
                      n_boot=n_boot)
    why = list(h["stop_reasons"])
    if not g["cont"]:
        why.append(f"thinking-on - thinking-off = {g['gap']:+.3f} < margin {g['margin']}")
    elif not g["lo"] > 0:
        why.append(f"paired on - off 95% CI [{g['lo']:+.3f}, {g['hi']:+.3f}] includes 0")
    return dict(health=h, gap=g, passed=not why, reasons=why, n=len(ids))
