"""ridge_edit MLX pieces: the ridge edit as a delta provider (generation and teacher forcing), a multi-layer
teacher-forced forward (te_mlx.tf_forward generalised to several edits and an early stop), and position captures.

Hook point: every edit sits at the OUTPUT of decoder layer l (AGENTS.md "Steering point"), positions "generated" in
generation and positions >= each row's answer start in teacher forcing (te_mlx.MaskedEdit), exactly as think_edit's LP
edit. Key kinds (te_ridge.KEY_KINDS):
  down : push(t) = s dW a_l(t), a_l = layer l's down_proj input, read by a tap on that Linear (te_mlx.add_tap; the
         LPDelta mechanism). Equals W_down += s dW at the edited positions (CPU test).
  resid: push(t) = s dW h_l(t), h_l = the tensor the layer-output hook receives (layer l's output before the edit);
         no tap. This is the same tensor the cache stores as h_L<l> (captured at the same hook with no edit there).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import te_mlx as M


class RidgeDelta:
    """Token-dependent push strength * dW k(t) of one layer's ridge edit (te_ridge edit dict: dense W (D x F_k) or
    factors U (D x k), V (F_k x k)). Arithmetic: s = k.astype(float32) @ (v | V | W^T) in float32, then the push is
    cast to h.dtype and added (MaskedEdit / GenEdit). Rank 1 uses LPDelta's exact operations (u = U[:, 0] * strength,
    v = V[:, 0]), so a rank-1 'down' edit u v^T is bit-identical to te_mlx.LPDelta(u, v, strength) (CPU test)."""

    def __init__(self, edit: dict, strength: float = 1.0, key: str = "down"):
        if key not in ("down", "resid"):
            raise ValueError(f"key kind {key!r}")
        self.key = key
        self.needs_tap = key == "down"
        self.strength = float(strength)
        self.kind = edit["kind"]
        if self.kind == "dense":
            self.WT = (np.asarray(edit["W"], np.float32).T * np.float32(self.strength)).astype(np.float32)
            self.rank1 = False
        else:
            U, V = np.asarray(edit["U"], np.float32), np.asarray(edit["V"], np.float32)
            self.rank1 = U.shape[1] == 1
            if self.rank1:                      # LPDelta: self.u * self.scale (numpy float32 * python float)
                self.u = np.asarray(U[:, 0], np.float32) * self.strength
                self.v = np.asarray(V[:, 0], np.float32)
            else:
                self.Us = (U * np.float32(self.strength)).astype(np.float32)
                self.V = V
        self.s = None
        self._3d = False
        self._dev: Dict[str, Any] = {}

    def _arrays(self):
        import mlx.core as mx
        if not self._dev:
            if self.kind == "dense":
                self._dev["WT"] = mx.array(self.WT)
            elif self.rank1:
                self._dev["v"] = mx.array(self.v)
                self._dev["u"] = mx.array(self.u)
            else:
                self._dev["V"] = mx.array(self.V)
                self._dev["UsT"] = mx.array(np.ascontiguousarray(self.Us.T))
        return self._dev

    def _coef(self, x):
        import mlx.core as mx
        d = self._arrays()
        xf = x.astype(mx.float32)
        if self.kind == "dense":
            return xf @ d["WT"]
        return xf @ (d["v"] if self.rank1 else d["V"])

    def _out(self, s, dtype):
        d = self._arrays()
        if self.kind == "dense":
            return s.astype(dtype)
        if self.rank1:
            return (s[..., None] * d["u"]).astype(dtype)
        return (s @ d["UsT"]).astype(dtype)

    def tap(self, x):
        """down_proj input of this forward call (key 'down')."""
        self._3d = x.ndim == 3
        self.s = self._coef(x)

    def delta(self, h):
        if self.key == "resid":
            return self._out(self._coef(h), h.dtype)
        if self.s is None:
            raise RuntimeError("RidgeDelta(down): no down_proj input seen in this forward (tap not installed)")
        s = self.s[:, -h.shape[1]:] if self._3d else self.s
        return self._out(s, h.dtype)


def providers(layer_edits: Dict[int, dict], strength: float, key: str) -> Dict[int, RidgeDelta]:
    return {int(l): RidgeDelta(e, strength, key) for l, e in sorted(layer_edits.items())}


def install_taps(b, provs: Dict[int, RidgeDelta]) -> None:
    for l, p in provs.items():
        if p.needs_tap:
            M.add_tap(b, l, p.tap)


def tf_forward_multi(b, rows: Sequence[M.TFRow], on_chunk: Callable, cap_layers: Sequence[int] = (),
                     tap_layers: Sequence[int] = (), edits: Optional[Sequence[Tuple[int, Any]]] = None,
                     stop_at: Optional[int] = None, tok_budget: int = 8192, max_rows: int = 16,
                     chunk_tokens: int = 512, prefill_chunk: int = 2048, pad: int = 0, make_cache=None) -> dict:
    """te_mlx.tf_forward (same batching, prefill, chunking, masking and tap handling; a copy so te_mlx stays unchanged)
    with several edits [(layer, provider), ...] and an optional early stop: the forward stops after layer `stop_at`
    (default: the last layer), so layers above it never run (their KV caches are never read). With one edit and no
    stop_at it is te_mlx.tf_forward bit for bit (CPU test)."""
    import mlx.core as mx
    from steering.backends import mlx_backend as MB
    if make_cache is None:
        from mlx_vlm.models.cache import make_prompt_cache as make_cache
    last = b.num_layers - 1 if stop_at is None else int(stop_at)
    edits = list(edits or [])
    if any(int(l) > last for l, _ in edits) or any(int(l) > last for l in list(cap_layers) + list(tap_layers)):
        raise ValueError(f"tf_forward_multi: an edit / capture above stop_at={last}")
    caps = sorted(set(int(l) for l in cap_layers) | {last})
    stats = dict(batches=0, tokens=0)
    for idx in M.plan_batches([len(r.seq) for r in rows], tok_budget, max_rows):
        B = len(idx)
        L = max(len(rows[i].seq) for i in idx)
        toks = np.full((B, L), pad, np.int32)
        for k, i in enumerate(idx):
            toks[k, :len(rows[i].seq)] = rows[i].seq
            if rows[i].start + rows[i].n + 1 > len(rows[i].seq) or rows[i].n < 1:
                raise ValueError(f"row {i}: start {rows[i].start} + {rows[i].n} exceeds length {len(rows[i].seq)}")
        starts = np.array([rows[i].start for i in idx])
        lo, end = int(starts.min()), int(max(rows[i].start + rows[i].n for i in idx))
        b._clear_controls()
        M.clear_taps(b)
        cache = make_cache(b.lm)
        try:
            for s in range(0, lo, prefill_chunk):
                e = min(s + prefill_chunk, lo)
                b._control(last).capture = {"store": {}, "idx": last, "stop": True}
                try:
                    b.lm(mx.array(toks[:, s:e]), cache=cache)
                except MB._StopForward:
                    pass
                finally:
                    b._clear_controls()
                mx.eval([c.state for c in cache[:last + 1]])
            c = max(1, int(chunk_tokens) // B)
            for s in range(lo, end, c):
                e = min(s + c, end)
                H: Dict[int, Any] = {}
                A: Dict[int, Any] = {}
                for l in caps:
                    b._control(l).capture = {"store": H, "idx": l, "stop": l == last}
                for l in tap_layers:
                    M.add_tap(b, l, (lambda x, l=l: A.__setitem__(l, x)))
                if edits:
                    mask = mx.array(np.arange(s, e)[None, :] >= starts[:, None])
                    for el, prov in edits:
                        b._control(int(el)).intervention = M.MaskedEdit(provider=prov, mask=mask)
                        M.install_lp(b, int(el), prov)
                try:
                    b.lm(mx.array(toks[:, s:e]), cache=cache)
                except MB._StopForward:
                    pass
                finally:
                    b._clear_controls()
                    M.clear_taps(b)
                on_chunk(idx, s, e, H, A)
                del H, A
            stats["batches"] += 1
            stats["tokens"] += int(sum(len(rows[i].seq) for i in idx))
        finally:
            b._clear_controls()
            M.clear_taps(b)
            del cache
            mx.clear_cache()
    return stats


def to_bits(x) -> np.ndarray:
    import mlx.core as mx
    return np.array(x.astype(mx.bfloat16).view(mx.uint16))


def sel_want(sel_item: np.ndarray, sel_j: np.ndarray, ps: np.ndarray, keep: Optional[Sequence[int]] = None):
    """sel positions ps -> (want {local row: sorted j}, slot {(local row, j): index into ps})."""
    loc = {r: q for q, r in enumerate(keep)} if keep is not None else None
    want: Dict[int, List[int]] = {}
    slot = {}
    for q, p_ in enumerate(ps):
        r, j = int(sel_item[p_]), int(sel_j[p_])
        r = loc[r] if loc is not None else r
        want.setdefault(r, []).append(j)
        slot[(r, j)] = q
    return {k: np.asarray(sorted(v)) for k, v in want.items()}, slot


def capture_bits(b, rows: Sequence[M.TFRow], want: dict, slot: dict, n: int, h_layers: Sequence[int] = (),
                 a_layers: Sequence[int] = (), edits=None, stop_at: Optional[int] = None, fw: Optional[dict] = None
                 ) -> Dict[str, np.ndarray]:
    """bf16 bits (uint16) of layer outputs ("h<l>") and down_proj inputs ("a<l>") at the wanted positions, in slot
    order, with `edits` installed (positions >= start)."""
    out: Dict[str, np.ndarray] = {}
    seen = np.zeros(n, bool)

    def ch(idx, s, e, H, A):
        hs = M.chunk_hits(rows, idx, s, e, want)
        if not hs:
            return
        q = np.array([slot[(i, j)] for (_, i, j, _) in hs])
        seen[q] = True
        for l in h_layers:
            x = to_bits(M.gather(H[l], hs))
            out.setdefault(f"h{l}", np.zeros((n, x.shape[1]), np.uint16))[q] = x
        for l in a_layers:
            x = to_bits(M.gather(A[l], hs))
            out.setdefault(f"a{l}", np.zeros((n, x.shape[1]), np.uint16))[q] = x

    tf_forward_multi(b, rows, ch, cap_layers=h_layers, tap_layers=a_layers, edits=edits, stop_at=stop_at, **(fw or {}))
    if not seen.all():
        raise RuntimeError(f"capture_bits: {int((~seen).sum())} wanted positions were never reached")
    return out


def last_states(b, rows: Sequence[M.TFRow], want: dict, slot: dict, n: int, edits=None, fw: Optional[dict] = None):
    """Last-layer states (mx, model dtype, (n, D)) at the wanted positions in slot order (te.forward_last's role)."""
    import mlx.core as mx
    last = b.num_layers - 1
    got: List[Any] = [None] * n

    def ch(idx, s, e, H, A):
        hs = M.chunk_hits(rows, idx, s, e, want)
        if not hs:
            return
        X = M.gather(H[last], hs)
        mx.eval(X)
        for q, (_, i, j, _) in enumerate(hs):
            got[slot[(i, j)]] = X[q]

    tf_forward_multi(b, rows, ch, edits=edits, **(fw or {}))
    if any(x is None for x in got):
        raise RuntimeError("last_states: a wanted position was not reached")
    return mx.stack(got)


def cached_push_states(Hb, Kd, prov: RidgeDelta):
    """Last-layer edit from cached states (exact: the edit adds to the last layer's output and feeds only the head):
    Hb + delta with the provider's own arithmetic. Hb: mx (n, D) model dtype (the cached h_L, i.e. what the hook
    sees); Kd: the cached down_proj inputs at the same positions (mx float32 (n, F), or uint16 bits / float numpy;
    ignored for key 'resid', whose key is Hb itself)."""
    import mlx.core as mx
    if prov.key == "resid":
        return Hb + prov.delta(Hb)
    if isinstance(Kd, np.ndarray):
        Kd = mx.array((np.asarray(Kd, np.uint16).astype(np.uint32) << 16).view(np.float32) if Kd.dtype == np.uint16
                      else np.asarray(Kd, np.float32))
    prov.tap(Kd)
    return Hb + prov.delta(Hb)
