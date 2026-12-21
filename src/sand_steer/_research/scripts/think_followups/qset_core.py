"""qset_nudge core (numpy only, no model, no MLX): the user's question-set nudge at the answer start
(research-notes/research/question_set_loss.md, sections 2-4 and 7).

Fit split only. Labels (single sample each): thinking-off = onpolicy_edit's fit run (opfit_op_none.jsonl), thinking-on =
think_steer's fit_on.jsonl, both read as their stored `correct` field (the spec's table: 435 / 34 / 12 / 19 on 500).
Classes: E = both right, H = off wrong & on right (hard), X = off right & on wrong, W = both wrong.

States at the answer-start position (the last prompt token of the thinking-off prompt = the "\\n\\n" after "</think>"):
    h_off(q)  onpolicy_edit's cached thinking-off states (rows with j == 0 of sel.npz; bf16 stored as uint16)
    delta(q)  think_steer's step-1 delta d_L = h_on - h_off at the same position and layer (deltas_fit.npz, float32)
    h_on(q) = h_off(q) + delta(q)
Vectors per layer (float64 arithmetic, stored float32):
    v_full = mean({h_off(q): q in E} U {h_on(q): q in H}) - mean({h_off(q): q in H})      (the user's set formula)
    v_hard = mean over q in H of (h_on(q) - h_off(q)) = mean over H of delta(q)
The nudged v_hard (vector "hard") is the mean over EVERY hard fit item (it needs only the deltas: 34 on the real data);
v_full needs h_off, so it (and its identity check, whose v_hard term is over the same items) uses the hard items that
have cached states (29 on the real data). Both are reported.
Exact identity (section 3):
    v_full = |E| / (|E| + |H|) * [mean h_off(E) - mean h_off(H)] + |H| / (|E| + |H|) * v_hard
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VECTORS = ("full", "hard")
CLASSES = ("E", "H", "X", "W")


class QsetFail(SystemExit):
    pass


def fail(msg: str):
    raise QsetFail(f"QSET_FIT_FAIL {msg}")


# ---------------------------------------------------------------------------------------------------------- io
def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    """bf16 bit patterns stored as uint16 -> float32 (exact)."""
    return (np.asarray(u16, np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bit patterns (round to nearest even), the inverse used by the CPU tests' synthetic states."""
    u = np.asarray(x, np.float32).view(np.uint32).astype(np.uint64)
    r = ((u >> 16) & 1) + 0x7FFF
    return ((u + r) >> 16).astype(np.uint16)


def file_sha(path: str, n: int = 16) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()[:n]


def vec_sha(v: np.ndarray) -> str:
    """fu_core.vec_sha's arithmetic (sha1 of the float32 bytes, 16 hex)."""
    return hashlib.sha1(np.ascontiguousarray(np.asarray(v, np.float32)).tobytes()).hexdigest()[:16]


def load_labels(path: str) -> Dict[str, bool]:
    """{id: correct} of a think-format generation store (header line skipped; sample 0 only; a duplicate id fails)."""
    out: Dict[str, bool] = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if "header" in d or "id" not in d:
                continue
            if int(d.get("sample", 0)) != 0:
                continue
            if d["id"] in out:
                fail(f"{path}: duplicate id {d['id']}")
            out[d["id"]] = bool(d["correct"])
    return out


def load_states(states_dir: str, layers: Sequence[int]) -> Tuple[List[str], Dict[int, np.ndarray], dict]:
    """onpolicy_edit's cached thinking-off states at the answer start: rows of sel.npz with j == 0 (one per item), the
    item's id from meta.json. -> (ids, {layer: (N, D) float64}, info). Missing layer files fail loudly."""
    mp, sp = os.path.join(states_dir, "meta.json"), os.path.join(states_dir, "sel.npz")
    for p in (mp, sp):
        if not os.path.exists(p):
            fail(f"states file {p} missing")
    meta = json.load(open(mp))
    items = meta["items"]
    with np.load(sp, allow_pickle=False) as z:
        j, it = np.asarray(z["j"]), np.asarray(z["item"])
    rows = np.flatnonzero(j == 0)
    ids = [str(items[int(i)]["id"]) for i in it[rows]]
    if len(set(ids)) != len(ids):
        fail(f"{states_dir}: more than one j == 0 row for some item")
    have = [int(l) for l in meta.get("layers", [])]
    X = {}
    for l in layers:
        p = os.path.join(states_dir, f"h_L{int(l)}.npy")
        if not os.path.exists(p):
            fail(f"layer {l}: states file {p} missing (the states hold layers {have})")
        h = np.load(p, mmap_mode="r")
        if h.dtype != np.uint16 or h.shape[0] != len(j):
            fail(f"{p}: expected uint16 bf16 bits with {len(j)} rows, got {h.dtype} {h.shape}")
        X[int(l)] = bf16_to_f32(np.asarray(h[rows])).astype(np.float64)
        del h
    info = dict(states_dir=states_dir, n_items=len(ids), n_meta_items=len(items), layers_available=have,
                keep_key=meta.get("keep_key"), labels_key=meta.get("labels_key"),
                dropped=(meta.get("stats", {}).get("all_positions", {}) or {}).get("dropped"),
                meta_sha=file_sha(mp), sel_sha=file_sha(sp))
    return ids, X, info


def load_deltas(path: str, layers: Sequence[int]) -> Tuple[List[str], dict, dict]:
    """think_steer's deltas_fit.npz -> (ids, {layer: d (N, D) float64}, {layer: dict(hoff_norm, hon_norm)})."""
    if not os.path.exists(path):
        fail(f"{path} missing")
    with np.load(path, allow_pickle=False) as z:
        have = [int(x) for x in z["layers"]]
        miss = [int(l) for l in layers if int(l) not in have]
        if miss:
            fail(f"layers {miss} not in {path} (it holds {have})")
        ids = [str(x) for x in z["ids"]]
        D = {int(l): np.asarray(z[f"d_{int(l)}"], np.float64) for l in layers}
        N = {int(l): dict(hoff=np.asarray(z[f"hoff_norm_{int(l)}"], np.float64),
                          hon=np.asarray(z[f"hon_norm_{int(l)}"], np.float64)) for l in layers}
    return ids, D, N


# ------------------------------------------------------------------------------------------------------- labels
def classes(ids: Sequence[str], off: Dict[str, bool], on: Dict[str, bool]) -> Dict[str, List[str]]:
    """E both right, H off wrong & on right, X off right & on wrong, W both wrong (ids in the given order)."""
    out = {k: [] for k in CLASSES}
    for i in ids:
        if i not in off or i not in on:
            fail(f"item {i} lacks a thinking-off or thinking-on label")
        o, n = off[i], on[i]
        out["E" if (o and n) else "H" if (n and not o) else "X" if o else "W"].append(i)
    return out


def counts(cl: Dict[str, List[str]]) -> Dict[str, int]:
    return {k: len(cl[k]) for k in CLASSES}


# ---------------------------------------------------------------------------------------------------- vectors
def set_formula(h_off_E: np.ndarray, h_off_H: np.ndarray, d_H: np.ndarray) -> np.ndarray:
    """v_full straight from the set formula: mean of the union {h_off(E)} U {h_on(H)} minus mean {h_off(H)}."""
    pos = np.concatenate([h_off_E, h_off_H + d_H], axis=0)
    return pos.mean(0) - h_off_H.mean(0)


def decomposition(h_off_E: np.ndarray, h_off_H: np.ndarray, d_H: np.ndarray) -> dict:
    """The section-3 split: weights |E|/(|E|+|H|), |H|/(|E|+|H|); term1 = mean h_off(E) - mean h_off(H); v_hard."""
    nE, nH = len(h_off_E), len(h_off_H)
    wE, wH = nE / (nE + nH), nH / (nE + nH)
    t1 = h_off_E.mean(0) - h_off_H.mean(0)
    vh = d_H.mean(0)
    return dict(wE=wE, wH=wH, term1=t1, v_hard=vh, recombined=wE * t1 + wH * vh)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def fit_layer(X: np.ndarray, x_ids: Sequence[str], D: np.ndarray, d_ids: Sequence[str], cl: Dict[str, List[str]],
              h_norm: float, d_all_mean: np.ndarray, hard_all: Optional[Sequence[str]] = None) -> dict:
    """One layer: v_full, v_hard (float64), the identity residual, norms and cosines. X rows follow x_ids, D rows
    d_ids; cl = the classes of the items that HAVE states. hard_all (optional) = every hard id of the fit split (incl.
    those without states): v_hard over it is reported as a diagnostic only."""
    xi = {i: k for k, i in enumerate(x_ids)}
    di = {i: k for k, i in enumerate(d_ids)}
    E, H = cl["E"], cl["H"]
    if not E or not H:
        fail(f"empty class: |E| = {len(E)}, |H| = {len(H)}")
    hE = X[[xi[i] for i in E]]
    hH = X[[xi[i] for i in H]]
    dH = D[[di[i] for i in H]]
    v_full = set_formula(hE, hH, dH)
    dec = decomposition(hE, hH, dH)
    v_hard = dec["v_hard"]
    resid = float(np.max(np.abs(v_full - dec["recombined"])))
    scale = float(max(np.max(np.abs(v_full)), 1e-30))
    out = dict(v_full=v_full, v_hard=v_hard, term1=dec["term1"], wE=dec["wE"], wH=dec["wH"],
               identity_max_abs=resid, identity_rel=resid / scale,
               norm=dict(v_full=float(np.linalg.norm(v_full)), v_hard=float(np.linalg.norm(v_hard)),
                         term1=float(np.linalg.norm(dec["term1"])), wE_term1=float(np.linalg.norm(dec["wE"] * dec["term1"])),
                         wH_v_hard=float(np.linalg.norm(dec["wH"] * v_hard)), mean_delta_all=float(np.linalg.norm(d_all_mean)),
                         mean_h_off=float(h_norm)),
               rel=dict(v_full=float(np.linalg.norm(v_full) / h_norm), v_hard=float(np.linalg.norm(v_hard) / h_norm),
                        mean_delta_all=float(np.linalg.norm(d_all_mean) / h_norm)),
               cos=dict(v_hard__mean_delta_all=cos(v_hard, d_all_mean), v_full__v_hard=cos(v_full, v_hard),
                        v_full__mean_delta_all=cos(v_full, d_all_mean), v_full__term1=cos(v_full, dec["term1"]),
                        term1__v_hard=cos(dec["term1"], v_hard)),
               ratio_hard_over_all=float(np.linalg.norm(v_hard) / max(np.linalg.norm(d_all_mean), 1e-30)))
    if hard_all is not None and set(hard_all) != set(H):
        vh_all = D[[di[i] for i in hard_all]].mean(0)
        out["v_hard_all_hard"] = dict(n=len(hard_all), cos_with_v_hard=cos(v_hard, vh_all),
                                      norm=float(np.linalg.norm(vh_all)),
                                      note="v_hard over EVERY hard fit item incl. those without cached states "
                                           "(diagnostic only; not a nudge)")
    return out


def norm_check(X: np.ndarray, x_ids: Sequence[str], D: np.ndarray, d_ids: Sequence[str], hoff: np.ndarray,
               hon: np.ndarray, tol: float) -> dict:
    """Do the cached states sit at the SAME position / layer as think_steer's deltas? ||h_off|| must match
    think_steer's stored hoff_norm and ||h_off + delta|| its hon_norm, per item, within `tol` (relative; bf16 storage
    of h_off gives ~1e-3). A shuffled pairing is reported as the contrast."""
    di = {i: k for k, i in enumerate(d_ids)}
    idx = [di[i] for i in x_ids]
    n_off = np.linalg.norm(X, axis=1)
    n_on = np.linalg.norm(X + D[idx], axis=1)
    r_off = np.abs(n_off - hoff[idx]) / np.maximum(hoff[idx], 1e-30)
    r_on = np.abs(n_on - hon[idx]) / np.maximum(hon[idx], 1e-30)
    sh = np.roll(np.arange(len(idx)), 1) if len(idx) > 1 else np.arange(len(idx))
    r_sh = np.abs(np.linalg.norm(X[sh] + D[idx], axis=1) - hon[idx]) / np.maximum(hon[idx], 1e-30)
    ok = bool(len(idx) and r_off.max() <= tol and r_on.max() <= tol)
    return dict(ok=ok, tol=tol, off_rel_max=float(r_off.max()), off_rel_median=float(np.median(r_off)),
                on_rel_max=float(r_on.max()), on_rel_median=float(np.median(r_on)),
                shuffled_on_rel_median=float(np.median(r_sh)))


def fit(states_dir: str, deltas_path: str, off_labels: str, on_labels: str, layers: Sequence[int],
        fit_ids: Sequence[str], tol: float = 0.02) -> dict:
    """The whole fit (CPU). Every input is checked: the states and deltas ids must be fit-split ids; the deltas must
    cover the fit split; labels must cover the deltas' ids; the states must match the deltas' norms (norm_check).
    Items without cached states are dropped from E / H (logged per class); v_hard over every hard item is reported
    as a diagnostic."""
    fit_set = set(fit_ids)
    off, on = load_labels(off_labels), load_labels(on_labels)
    d_ids, D, N = load_deltas(deltas_path, layers)
    x_ids, X, sinfo = load_states(states_dir, layers)
    if set(d_ids) != fit_set:
        fail(f"deltas ids != the fit split ({len(set(d_ids) - fit_set)} extra, {len(fit_set - set(d_ids))} missing)")
    bad = [i for i in x_ids if i not in fit_set]
    if bad:
        fail(f"{len(bad)} state ids are not fit-split ids (e.g. {bad[:3]})")
    lab_miss = [i for i in d_ids if i not in off or i not in on]
    if lab_miss:
        fail(f"{len(lab_miss)} fit ids lack a thinking-off / thinking-on label")
    cl_all = classes(d_ids, off, on)
    cl = classes(x_ids, off, on)
    dropped = {k: len(cl_all[k]) - len(cl[k]) for k in CLASSES}
    out = dict(n_fit=len(d_ids), n_states=len(x_ids), counts_all=counts(cl_all), counts_used=counts(cl),
               dropped_no_state=dropped, states=sinfo, layers={}, classes_used={k: list(cl[k]) for k in CLASSES},
               hard_all=list(cl_all["H"]),
               inputs=dict(states_dir=states_dir, deltas=deltas_path, deltas_sha=file_sha(deltas_path),
                           off_labels=off_labels, off_labels_sha=file_sha(off_labels), on_labels=on_labels,
                           on_labels_sha=file_sha(on_labels)),
               label_field="correct (stored; thinking-on at its full cap, as the spec's table)")
    vecs = {}
    for l in layers:
        l = int(l)
        hn = float(np.mean(N[l]["hoff"]))              # think_followups' normaliser: mean ||h_off|| over the fit split
        nc = norm_check(X[l], x_ids, D[l], d_ids, N[l]["hoff"], N[l]["hon"], tol)
        if not nc["ok"]:
            fail(f"L{l}: cached states do not match think_steer's deltas at the answer start "
                 f"(off rel max {nc['off_rel_max']:.3g}, on rel max {nc['on_rel_max']:.3g}, tol {tol})")
        r = fit_layer(X[l], x_ids, D[l], d_ids, cl, hn, D[l].mean(0), cl_all["H"])
        r["norm_check"] = nc
        di = {i: k for k, i in enumerate(d_ids)}
        v_hard_all = D[l][[di[i] for i in cl_all["H"]]].mean(0)          # the nudged v_hard: every hard fit item
        vh_used = r.pop("v_hard")                                         # the identity's term (items with states)
        r["v_hard_nudge"] = dict(n=len(cl_all["H"]), norm=float(np.linalg.norm(v_hard_all)),
                                 rel=float(np.linalg.norm(v_hard_all) / hn),
                                 cos_mean_delta_all=cos(v_hard_all, D[l].mean(0)), cos_v_full=cos(v_hard_all, r["v_full"]),
                                 cos_v_hard_identity=cos(v_hard_all, vh_used))
        vecs[f"full:L{l}"] = r.pop("v_full").astype(np.float32)
        vecs[f"hard:L{l}"] = v_hard_all.astype(np.float32)
        r.pop("term1")
        r["vec_sha"] = dict(full=vec_sha(vecs[f"full:L{l}"]), hard=vec_sha(vecs[f"hard:L{l}"]))
        r["h_norm_mean"] = hn
        out["layers"][str(l)] = r
    out["vectors"] = vecs
    return out


def public(fr: dict) -> dict:
    """fit() result without the arrays (json)."""
    return {k: v for k, v in fr.items() if k != "vectors"}


# ------------------------------------------------------------------------------------------------------ metrics
def flips(arm: Sequence[float], off: Sequence[float]) -> dict:
    """Single-sample per-item correctness (0 / 1) of an arm vs thinking-off on the same ids:
    gains = #(off wrong, arm right), losses = #(off right, arm wrong), existence accuracy = (off right + gains) / n =
    the oracle classifier-gated nudge (thinking-off where off is right, the arm otherwise)."""
    a, o = np.asarray(arm, float), np.asarray(off, float)
    if a.shape != o.shape or a.ndim != 1 or not len(a):
        raise ValueError("paired 1-d arrays of equal nonzero length required")
    if not (np.isin(a, (0.0, 1.0)).all() and np.isin(o, (0.0, 1.0)).all()):
        raise ValueError("single-sample 0/1 correctness required")
    n = len(a)
    g = int(np.sum((o == 0) & (a == 1)))
    lo = int(np.sum((o == 1) & (a == 0)))
    return dict(n=n, acc=float(a.mean()), off_acc=float(o.mean()), gains=g, losses=lo, net=g - lo,
                existence_acc=float((o.sum() + g) / n), off_right=int(o.sum()))
