"""loopvec_08b MLX layer: the loop-vector interventions on the production engine (math500_08b / m08_32k's paged35 card
engine of Qwen3.5-0.8B), the per-row detector / gate state, the residual capture of the vector fit, and the engine's
per-step host-cost check. Only this module touches MLX.

Engine hooks (INSTANCE level, on one engine object; no shared module or class is changed):
  * e.pushes = {layer: LayerSteer}: the engine's own per-layer control slot (q35_mlx.Q35Engine._install installs
    self.pushes at run start; mlx_backend._steerable_class calls steer_mlx on the OUTPUT of decoder layer L, the
    project's steering point). Prefill chunks are never steered (the engine clears the weights before them,
    q35_mlx / ds_paged_q35 _prefill: _clear_w, chunks, then _set_w for the final column only).
  * _set_w(rows): per row, the config (meta["lv"]) and its RowState: steer the next forward iff thinking is still open
    and (ungated, or the detector has fired: latched). The final column of a fresh row is its last prompt token
    ("<think>\\n": a thinking position); a continued row's final column is the last prefix token.
  * _new_live / _accept: the RowState follows the row's ids (rebuilt from the ids on every admission, so a parked row
    resumes exactly); _accept optionally cuts a firing row `cut` tokens after its first fire (fit sampling).
  * make_rec: + lv_fire / lv_close / lv_cfg.
A row with a config is PINNED (spec.push set: never parked, the plan allows no restart), as every steered row of the
project: a re-prefill would not re-apply a steer inside its prefix.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

import lv_core as LC
from steering.interventions import Intervention


class LayerSteer(Intervention):
    """Several loop-vector configs at ONE layer; per forward, A[b] = the row's slot (-1: untouched) and W[b] its weight
    (sub: alpha; proj: 1). Slot ops: proj h - ((h . u) u) in float32, cast back (u = v / ||v||; v = 0 -> exactly h);
    sub h + (v * -alpha).astype(h.dtype) (bc_mlx.RowPush's arithmetic with a negative weight). Rows outside a slot keep h
    exactly (mx.where)."""
    positions = "generated"

    def __init__(self, slots: Sequence[Tuple[str, np.ndarray]]):
        self.slots = []
        for op, v in slots:
            v = np.asarray(v, np.float32)
            n = float(np.linalg.norm(v.astype(np.float64)))
            self.slots.append(dict(op=op, v=v, u=(v / n).astype(np.float32) if n > 0 else None))
        self.A: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None
        self._dev: Dict = {}

    def _arr(self, mx, key, make):
        if key not in self._dev:
            if len(self._dev) > 512:
                self._dev.clear()
            self._dev[key] = make()
        return self._dev[key]

    def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
        import mlx.core as mx
        A, W = self.A, self.W
        if A is None or not np.any(A >= 0):
            return h
        if len(A) != h.shape[0]:
            raise RuntimeError(f"LOOPVEC_FAIL steer slots for {len(A)} rows, batch has {h.shape[0]}")
        out = h
        for si, sl in enumerate(self.slots):
            m = A == si
            if not m.any():
                continue
            mask = mx.array(m)[:, None, None]
            if sl["op"] == "proj":
                if sl["u"] is None:
                    continue                                 # v = 0: the projection is the identity
                u = self._arr(mx, ("u", si), lambda: mx.array(sl["u"]))
                hf = h.astype(mx.float32)
                coef = (hf * u).sum(axis=-1, keepdims=True)
                hs = h - (coef * u).astype(h.dtype)
            else:
                V = mx.stack([self._arr(mx, ("v", si, float(w), h.dtype),
                                        lambda w=w: (mx.array(sl["v"]) * float(-w)).astype(h.dtype)) if a == si
                              else mx.zeros((h.shape[-1],), h.dtype) for a, w in zip(A, W)])
                hs = h + V[:, None, :]
            out = mx.where(mask, hs, out)
        return out


def hook_engine(e, cfgs: Dict[str, dict], end: int = LC.THINK_END, det: dict = LC.DET, cut: Optional[int] = None,
                fire_at: Optional[Callable[[Sequence[int]], bool]] = None):
    """Install the loop-vector configs on engine `e` (see the module docstring). cfgs: {name: dict(layer, op, gated,
    v (np), alpha)}; a row uses cfgs[meta["lv"]] (None / absent: untouched). cut: finish a row `cut` tokens after its
    first fire (finish "loop_cut"). fire_at: TEST hook replacing the detector's verdict (never used by the steps).
    Returns e."""
    layers = sorted({int(c["layer"]) for c in cfgs.values()})
    slot: Dict[str, Tuple[int, int]] = {}
    per: Dict[int, list] = {L: [] for L in layers}
    for name, c in cfgs.items():
        L = int(c["layer"])
        slot[name] = (L, len(per[L]))
        per[L].append((c["op"], np.asarray(c["v"], np.float32)))
    steers = {L: LayerSteer(per[L]) for L in layers}
    if getattr(e, "pushes", None):
        raise RuntimeError("LOOPVEC_FAIL the engine already carries residual pushes (built with vecs)")
    e.pushes = steers
    orig_new, orig_acc, orig_rec = e._new_live, e._accept, e.make_rec

    def new_state(gen):
        st = LC.RowState(gen, end, det)
        if fire_at is not None:
            st.fire = None
            for i in range(1, len(gen) + 1):
                if not st.closed and fire_at(gen[:i]):
                    st.fire = i
                    break
        return st

    def _new_live(s):
        lv = orig_new(s)
        c = s.meta.get("lv")
        if c is not None:
            if c not in cfgs:
                raise RuntimeError(f"LOOPVEC_FAIL row {s.key}: unknown config {c!r}")
            if s.push is None:
                raise RuntimeError(f"LOOPVEC_FAIL row {s.key}: a steered row must be pinned (spec.push set)")
        if s.meta.get("resid") is not None or s.meta.get("state"):
            raise RuntimeError(f"LOOPVEC_FAIL row {s.key}: residual / state pushes are not loopvec rows")
        lv._lv = new_state(lv.gen)
        return lv

    def _accept(r, tok):
        n0 = len(r.gen)
        orig_acc(r, tok)
        st = r._lv
        if len(r.gen) > n0:
            if fire_at is None:
                st.push(r.gen[-1])
            else:
                if int(r.gen[-1]) == st.end:
                    st.closed = True
                elif st.fire is None and not st.closed and fire_at(r.gen):
                    st.fire = len(r.gen)
        if cut is not None and r.finish is None and st.fire is not None and len(r.gen) >= st.fire + int(cut):
            r.finish = "loop_cut"

    def _set_w(rows):
        A = {L: np.full(len(rows), -1, np.int64) for L in layers}
        W = {L: np.zeros(len(rows), np.float64) for L in layers}
        for i, r in enumerate(rows):
            c = r.spec.meta.get("lv")
            if c is None:
                continue
            cf = cfgs[c]
            if r._lv.active(bool(cf["gated"])):
                L, k = slot[c]
                A[L][i], W[L][i] = k, float(cf["alpha"])
        for L, s in steers.items():
            s.A, s.W = A[L], W[L]

    def _clear_w():
        for s in steers.values():
            s.A = s.W = None

    def make_rec(live):
        rec = orig_rec(live)
        st = getattr(live, "_lv", None)
        if st is not None:
            rec = dict(rec, lv_fire=st.fire, lv_closed=bool(st.closed), lv_cfg=live.spec.meta.get("lv"))
        return rec

    e._new_live, e._accept, e._set_w, e._clear_w, e.make_rec = _new_live, _accept, _set_w, _clear_w, make_rec
    e._lv_cfgs = cfgs
    return e


# ------------------------------------------------------------------------------------------------ host cost
def byte_tokens(piece, n_vocab: int, want=(b"a", bytes([0xE2]))) -> Dict[bytes, int]:
    """Token ids whose raw piece is exactly each wanted byte string (byte-level BPE has one per byte)."""
    out = {}
    for t in range(int(n_vocab)):
        b = piece(t)
        if b in want and b not in out:
            out[b] = t
            if len(out) == len(want):
                break
    if len(out) != len(want):
        raise RuntimeError(f"LOOPVEC_FAIL host check: no single-byte tokens for {[w for w in want if w not in out]}")
    return out


def engine_host_cost(e, n_vocab: int, sizes=(500, 4000), n_steps: int = 64) -> dict:
    """The per-step host cost of THIS engine instance's own row path (its _new_live / _accept, i.e. whatever text
    bookkeeping m08_32k rev 6 left in the engine) at two row lengths, on a synthetic row that never enters a batch:
    one INCOMPLETE UTF-8 lead byte early, then single-byte tokens (the pattern that made a full-text re-decode of the
    undecodable tail quadratic). -> lv_core.host_cost's dict."""
    import bc_mlx as M
    bt = byte_tokens(e.piece, n_vocab)
    a, bad = bt[b"a"], bt[bytes([0xE2])]

    def new_row(n):
        gen = [a] * 3 + [bad] + [a] * (int(n) - 4)
        s = M.RowSpec(key="lv_host|x", group="lv_host", branch=0, tokens=[a, a] + gen, n_prompt=2, stream="lv_host",
                      temp=0.0, top_p=1.0, top_k=20, cap=10 ** 9, thinking=True, meta=dict(qid="lv_host", cfg="x"))
        return e._new_live(s)
    return LC.host_cost(new_row, lambda r, t: e._accept(r, t), a, sizes=sizes, n_steps=n_steps)


# ------------------------------------------------------------------------------------------------ capture (fit)
def capture_windows(b, tokens: Sequence[int], n_prompt: int, windows: Sequence[Tuple[int, int]],
                    layers: Sequence[int], chunk: int = LC.CAPTURE_CHUNK) -> Tuple[Dict[Tuple[int, int], Dict[int, tuple]], dict]:
    """Teacher-forced, UNSTEERED, prefill-only: the outputs of decoder layers `layers` at the generated positions of
    each window ([a, b): the columns whose INPUT is gen[j], j in [a, b); sequence position n_prompt + j), for ONE row
    (prompt + generated ids), chunked through the Qwen3.5 inner model with a batch-1 cache (q35_mlx.Q35LM.model, the
    engine's prefill forward). Only tokens up to the last window end are run.
    -> ({window: {layer: (sum float64 (H,), n)}}, dict(norm_sum={L: sum ||h||}, n_pos=...)) (norms over the union of
    the windows' positions)."""
    import q35_mlx as QM
    from mlx_vlm.generate.ar import _make_cache
    mx = b.mx
    end = max(w[1] for w in windows)
    seq = list(tokens[:int(n_prompt) + int(end)])
    lm = QM.Q35LM(b.lm)
    caches = _make_cache(b.lm, [0])
    sums = {tuple(w): {int(L): [np.zeros(b.hidden_size, np.float64), 0] for L in layers} for w in windows}
    want = np.zeros(len(seq), bool)
    for a_, b_ in windows:
        want[int(n_prompt) + int(a_):int(n_prompt) + int(b_)] = True
    nsum = {int(L): 0.0 for L in layers}
    store: Dict[int, object] = {}
    b._clear_controls()
    try:
        for L in layers:
            b._control(int(L)).capture = {"store": store, "idx": int(L), "stop": False}
        x = mx.array(np.asarray([seq], np.int32))
        for s0 in range(0, len(seq), int(chunk)):
            s1 = min(len(seq), s0 + int(chunk))
            lm.model(x[:, s0:s1], caches)
            if not want[s0:s1].any():
                mx.eval([c.state for c in caches])
                continue
            mx.eval([store[int(L)] for L in layers] + [c.state for c in caches])
            for L in layers:
                H = np.array(store[int(L)][0].astype(mx.float32), dtype=np.float64)      # (s1 - s0, hidden)
                for w in windows:
                    lo, hi = max(s0, int(n_prompt) + w[0]), min(s1, int(n_prompt) + w[1])
                    if hi > lo:
                        acc = sums[tuple(w)][int(L)]
                        acc[0] += H[lo - s0:hi - s0].sum(axis=0)
                        acc[1] += hi - lo
                m = want[s0:s1]
                nsum[int(L)] += float(np.linalg.norm(H[m], axis=1).sum())
            store.clear()
    finally:
        b._clear_controls()
        del caches
    out = {w: {L: (v[0], int(v[1])) for L, v in d.items()} for w, d in sums.items()}
    for w, d in out.items():
        for L, (s, n) in d.items():
            if n != w[1] - w[0]:
                raise RuntimeError(f"LOOPVEC_FAIL capture window {w} layer {L}: {n} positions")
    return out, dict(norm_sum=nsum, n_pos=int(want.sum()))


def full_capture(b, tokens: Sequence[int], layers: Sequence[int]) -> Dict[int, np.ndarray]:
    """TEST reference: one unchunked forward, every position's layer outputs (float64)."""
    import q35_mlx as QM
    from mlx_vlm.generate.ar import _make_cache
    mx = b.mx
    caches = _make_cache(b.lm, [0])
    store: Dict[int, object] = {}
    b._clear_controls()
    try:
        for L in layers:
            b._control(int(L)).capture = {"store": store, "idx": int(L), "stop": False}
        QM.Q35LM(b.lm).model(mx.array(np.asarray([list(tokens)], np.int32)), caches)
        mx.eval([store[int(L)] for L in layers])
        return {int(L): np.array(store[int(L)][0].astype(mx.float32), dtype=np.float64) for L in layers}
    finally:
        b._clear_controls()
