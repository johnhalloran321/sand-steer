"""think_followups MLX pieces: the new generation-time position policies, the teacher-forced score (V1-V5, item 5
checkpoint selection) and the gradient trainer of item 5.

Every push sits at the OUTPUT of decoder layer L (AGENTS.md "Steering point"), installed through the backend's own
per-layer control (mlx_backend._steerable_class). Policies (generation; mlx_backend tags each forward's phase):
    AnswerStartAdd   alpha * v at the answer-start position only = the last column of the prefill call that holds
                     the last prompt token (phase "final"); no chunk, no decode positions. Arithmetic = AddVector's
                     ((v * alpha) cast to h.dtype, then h + that), so it equals think_steer's oracle "answer_start"
                     path (AnswerStartRowAdd) fed the same vector for every row, bit for bit.
    FadingAdd        "generated" positions with a per-row weight w(k), k = generated-token offset (0 = answer start):
                     per-row counters reset at the row's "final" call and advanced at each decode call. Rows whose
                     weight is 1 get AddVector's exact vector, rows at weight 0 are left untouched (h + 0).
Both subclass AddVector so code that only knows AddVector (think_steer's CPU fake) still sees the vector.

Teacher forcing (score + training): right-padded rows, ONE no-cache forward per batch (causal mask; padding only after
each row's real tokens, so real positions are exact), pushes at positions start + k with weight w(k) (start = the
last prompt token = the answer-start position); log-probs of the forced thinking-ON answer tokens.

Training (item 5, user-approved gradient training; frozen weights): per layer l a unit direction u_l and a relative
strength r_l (push = r_l * mean||h_l|| * u_l / ||u_l||). The output of the EARLIEST steered layer L0 is captured in a
no-grad forward; layers L0+1 .. last run differentiably from it, so the backward graph covers only those layers.
Loss = CE toward the thinking-ON token at divergent positions + lam * KL(steered || base) at agreeing positions,
think_edit's RDO-style objective (te_mlx.rdo_loss's KL direction), here through the layers instead of the last layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from steering.interventions import AddVector, Intervention, Steering

import fu_core as F


# ------------------------------------------------------------------------------------------------ generation policies
@dataclass(eq=False)
class AnswerStartAdd(AddVector):
    """AddVector at the answer-start position ONLY (think_steer.AnswerStartRowAdd's span with a constant vector)."""

    def span(self, seq_len: int, phase: Optional[str] = None) -> Optional[str]:
        if phase == "final" or (phase is None and seq_len > 1):
            return "last"
        return None


@dataclass(eq=False)
class FadingAdd(AddVector):
    """AddVector at "generated" positions with weight fade_weight(k, decay, family); decay None = constant."""
    decay: Optional[float] = None
    family: str = "linear"
    buckets: Optional[tuple] = None          # item 2b position weights ([start, end, w], ...); overrides decay
    _count: Dict[Any, int] = field(default_factory=dict, repr=False)
    _wdev: Dict[Any, Any] = field(default_factory=dict, repr=False)

    def _vec(self, w: float, dtype):
        import mlx.core as mx
        key = ("w", dtype, float(w))
        if key not in self._wdev:
            if len(self._wdev) > 512:
                self._wdev.clear()
            # alpha * w computed in python first: for w == 1 this is exactly AddVector's (vector * alpha)
            self._wdev[key] = (mx.array(np.asarray(self.vector, dtype=np.float32)) * float(self.alpha * w)).astype(dtype)
        return self._wdev[key]

    def steer_mlx(self, h, rows=None, phase: Optional[str] = None, answer_mask=None):
        import mlx.core as mx
        if phase not in ("chunk", "final", "decode"):
            raise ValueError("FadingAdd needs the generation phase (chunk/final/decode) from the MLX backend")
        if phase == "chunk":
            return h
        if rows is None:
            raise ValueError("FadingAdd needs per-row keys (mlx_backend row tracking)")
        if phase == "final":
            for r in rows:
                self._count[r] = 0
            last = h[:, -1:] + self._vec(1.0, h.dtype)
            return last if h.shape[1] == 1 else mx.concatenate([h[:, :-1], last], axis=1)
        ws = []
        for r in rows:
            if r not in self._count:
                raise ValueError(f"FadingAdd: decode step for row {r!r} without its answer-start call")
            self._count[r] += 1
            ws.append(F.bucket_weight(self._count[r], self.buckets) if self.buckets is not None else
                      F.fade_weight(self._count[r], self.decay, self.family))
        if all(w == 1.0 for w in ws):
            return h + self._vec(1.0, h.dtype)                 # == AddVector at "generated" (bit for bit)
        if all(w == 0.0 for w in ws):
            return h
        V = mx.stack([self._vec(w, h.dtype) for w in ws])[:, None, :]
        return h + V

    def steer_torch(self, h, rows=None, phase=None):
        raise NotImplementedError("FadingAdd is implemented for the MLX backend only")


def build_steering(entries: Sequence[Tuple[int, np.ndarray, float]], policy: str, decay: Optional[float] = None,
                   family: str = "linear", buckets=None) -> List[Steering]:
    """[(layer, vector, alpha)] -> one Steering per layer with a NONZERO alpha (zero entries are dropped, so a
    multi-layer config with one nonzero layer IS the single-layer intervention)."""
    out = []
    for l, v, a in sorted(entries, key=lambda e: e[0]):
        if float(a) == 0.0:
            continue
        v = np.asarray(v, np.float32)
        if policy == "answer_start":
            iv = AnswerStartAdd(v, float(a), "generated")
        elif policy == "fading":
            iv = FadingAdd(v, float(a), "generated", decay=decay, family=family)
        elif policy == "pw":
            iv = FadingAdd(v, float(a), "generated", buckets=tuple(tuple(x) for x in buckets))
        elif policy == "generated":
            iv = AddVector(v, float(a), "generated")
        else:
            raise ValueError(f"unknown policy {policy!r}")
        out.append(Steering(int(l), iv))
    return out


# --------------------------------------------------------------------------------------------- teacher forcing
@dataclass
class TFRow:
    seq: List[int]
    start: int          # answer-start position (the last prompt token): predicts answer token 0
    n: int              # forced answer tokens: targets seq[start + 1 : start + 1 + n]


def plan_batches(lengths: Sequence[int], tok_budget: int, max_rows: int) -> List[List[int]]:
    order = sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i))
    out, cur = [], []
    for i in order:
        if cur and (len(cur) + 1 > max_rows or int(lengths[cur[0]]) * (len(cur) + 1) > tok_budget):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def weight_matrix(rows: Sequence[TFRow], idx: Sequence[int], L: int, sched: np.ndarray) -> np.ndarray:
    """(B, L) push weights: sched[t - start] at t >= start (within the row's real tokens), 0 elsewhere."""
    W = np.zeros((len(idx), L), np.float32)
    for k, i in enumerate(idx):
        r = rows[i]
        m = min(len(r.seq) - r.start, len(sched))
        W[k, r.start:r.start + m] = sched[:m]
    return W


class PosAdd(Intervention):
    """Teacher-forced application of a push: h + (W[..., None] * (alpha * v)) cast to h.dtype, where W > 0; h
    untouched elsewhere (mx.where). Phase is ignored (full-sequence forwards)."""
    positions = "all"

    def __init__(self, vec: np.ndarray, alpha: float, W):
        self.vec, self.alpha, self.W = np.asarray(vec, np.float32), float(alpha), W

    def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
        import mlx.core as mx
        d = (self.W[..., None] * (mx.array(self.vec) * self.alpha)).astype(h.dtype)
        return mx.where((self.W > 0)[..., None], h + d, h)


def head_logits(lm, X):
    import te_mlx as M
    return M.head_logits(lm, X)


def target_logprobs(lm, X, targets, chunk: int = 256) -> np.ndarray:
    """log p(target) at last-layer states X (P, D), chunked over positions (only (P,) leaves the device)."""
    import mlx.core as mx
    tg = mx.array(np.asarray(targets, np.int32))
    out = []
    for s in range(0, int(X.shape[0]), chunk):
        lg = head_logits(lm, X[s:s + chunk]).astype(mx.float32)
        lp = mx.take_along_axis(lg, tg[s:s + chunk][:, None], axis=-1)[:, 0] - mx.logsumexp(lg, axis=-1)
        mx.eval(lp)
        out.append(np.array(lp))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def _positions(rows, idx, max_j: Optional[int] = None):
    ks, ts, tg, owner = [], [], [], []
    for k, i in enumerate(idx):
        r = rows[i]
        n = r.n if max_j is None else min(r.n, max_j)
        for j in range(n):
            ks.append(k)
            ts.append(r.start + j)
            tg.append(r.seq[r.start + j + 1])
            owner.append(i)
    return np.asarray(ks, np.int32), np.asarray(ts, np.int32), np.asarray(tg, np.int32), np.asarray(owner)


def forward_capture(b, toks: np.ndarray, layers_iv: Dict[int, Intervention], cap_layers: Sequence[int]) -> dict:
    """One no-cache forward of right-padded `toks` (B, L) with interventions at layers; returns {layer: (B, L, D)}
    of the requested layers (stops after the deepest one)."""
    import mlx.core as mx
    from steering.backends import mlx_backend as MB
    caps = sorted(set(int(l) for l in cap_layers))
    store: dict = {}
    b._clear_controls()
    try:
        for l, iv in layers_iv.items():
            b._control(int(l)).intervention = iv
        for l in caps:
            b._control(l).capture = {"store": store, "idx": l, "stop": l == caps[-1]}
        try:
            b.lm(mx.array(toks))
        except MB._StopForward:
            pass
    finally:
        b._clear_controls()
    return store


def tf_scores(b, rows: Sequence[TFRow], entries: Sequence[Tuple[int, np.ndarray, float]], sched: np.ndarray,
              tok_budget: int = 8192, max_rows: int = 16, pad: int = 0) -> np.ndarray:
    """Per row: mean log-prob of its forced answer tokens under the pushes (entries = [(layer, vec, alpha)], weights
    `sched` by offset from the answer start). No generation."""
    import mlx.core as mx
    last = b.num_layers - 1
    out = np.zeros(len(rows), np.float64)
    for idx in plan_batches([len(r.seq) for r in rows], tok_budget, max_rows):
        L = max(len(rows[i].seq) for i in idx)
        toks = np.full((len(idx), L), pad, np.int32)
        for k, i in enumerate(idx):
            toks[k, :len(rows[i].seq)] = rows[i].seq
        Wm = mx.array(weight_matrix(rows, idx, L, sched))
        ivs = {int(l): PosAdd(v, a, Wm) for l, v, a in entries if float(a) != 0.0}
        H = forward_capture(b, toks, ivs, [last])[last]
        ks, ts, tg, owner = _positions(rows, idx)
        X = H[mx.array(ks), mx.array(ts)]
        lp = target_logprobs(b.lm, X, tg)
        for i in idx:
            m = owner == i
            out[i] = float(lp[m].mean()) if m.any() else 0.0
        del H, X
        mx.clear_cache()
    return out


def base_labels(b, rows: Sequence[TFRow], tok_budget: int = 8192, max_rows: int = 16, pad: int = 0,
                keep: Optional[Dict[int, np.ndarray]] = None):
    """Unsteered teacher-forced pass: off top-1 at every answer position (per row, (n,)) and, for `keep` (row ->
    answer indices), the last-layer states at those positions as bf16 bit patterns (uint16, (len, D))."""
    import mlx.core as mx
    import te_mlx as M
    last = b.num_layers - 1
    top1 = {i: np.zeros(r.n, np.int64) for i, r in enumerate(rows)}
    kept: Dict[int, np.ndarray] = {}
    for idx in plan_batches([len(r.seq) for r in rows], tok_budget, max_rows):
        L = max(len(rows[i].seq) for i in idx)
        toks = np.full((len(idx), L), pad, np.int32)
        for k, i in enumerate(idx):
            toks[k, :len(rows[i].seq)] = rows[i].seq
        H = forward_capture(b, toks, {}, [last])[last]
        ks, ts, tg, owner = _positions(rows, idx)
        X = H[mx.array(ks), mx.array(ts)]
        for s in range(0, len(ks), 256):
            lg = head_logits(b.lm, X[s:s + 256]).astype(mx.float32)
            t1, _ = M._top12(mx, lg)
            mx.eval(t1)
            t1 = np.array(t1)
            for q in range(len(t1)):
                i = int(owner[s + q])
                top1[i][int(ts[s + q]) - rows[i].start] = int(t1[q])
        if keep is not None:
            for k, i in enumerate(idx):
                js = keep.get(i)
                if js is None or len(js) == 0:
                    continue
                Xi = H[k, mx.array(rows[i].start + np.asarray(js, np.int32))]
                kept[i] = np.array(Xi.astype(mx.bfloat16).view(mx.uint16))
        del H, X
        mx.clear_cache()
    return top1, kept


def bits_to_mx(u: np.ndarray):
    import mlx.core as mx
    return mx.array(np.ascontiguousarray(np.asarray(u, np.uint16))).view(mx.bfloat16)


# ------------------------------------------------------------------------------------------------------- training
def attention_mask(h):
    from mlx_vlm.models.base import create_attention_mask
    return create_attention_mask(h, None)


def forward_from(b, h0, L0: int, pushes: Dict[int, Any], W):
    """Differentiable forward of decoder layers L0+1 .. last from h0 = the (unsteered) output of layer L0, adding
    (W[..., None] * push_l) cast to the state dtype at the output of every pushed layer (L0 included). Returns the
    last layer's output (B, L, D). The layers are called directly with the model's own mask (no cache)."""
    import mlx.core as mx

    def add(h, p):
        return h + (W[..., None] * p).astype(h.dtype)

    h = add(h0, pushes[L0]) if L0 in pushes else h0
    mask = attention_mask(h)
    for l in range(L0 + 1, b.num_layers):
        h = b.layers[l](h, mask, None)
        if l in pushes:
            h = add(h, pushes[l])
    return h


def pushes_of(mx, U, r, layers: Sequence[int], hn: Sequence[float]) -> Dict[int, Any]:
    """{layer: r_l * mean||h_l|| * U_l / ||U_l||} (fp32)."""
    out = {}
    for q, l in enumerate(layers):
        u = U[q]
        out[int(l)] = (r[q] * float(hn[q])) * (u / mx.sqrt(mx.sum(u * u)))
    return out


def steer_loss(mx, b, U, r, layers, hn, h0, W, div_kt, div_tg, agr_kt, lb_agr, lam: float):
    """CE(thinking-on token) at divergent positions + lam * KL(steered || base) at agreeing positions (means over
    positions); base log-probs lb_agr are constants."""
    L0 = min(layers)
    H = forward_from(b, h0, L0, pushes_of(mx, U, r, layers, hn), W)
    ce = mx.array(0.0)
    if div_kt[0].size:
        zd = head_logits(b.lm, H[div_kt[0], div_kt[1]]).astype(mx.float32)
        ce = mx.mean(mx.logsumexp(zd, axis=-1) - mx.take_along_axis(zd, div_tg[:, None], axis=-1)[:, 0])
    kl = mx.array(0.0)
    if lam and lb_agr is not None and agr_kt[0].size:
        za = head_logits(b.lm, H[agr_kt[0], agr_kt[1]]).astype(mx.float32)
        ls = za - mx.logsumexp(za, axis=-1, keepdims=True)
        kl = mx.mean(mx.sum(mx.exp(ls) * (ls - lb_agr), axis=-1))
    return ce + lam * kl, ce, kl


@dataclass
class TrainRow:
    row: TFRow
    div_j: np.ndarray            # answer indices with off top-1 != forced token (CE)
    agr_j: np.ndarray            # answer indices with off top-1 == forced token (KL)
    hb_agr: Optional[np.ndarray] = None   # unused (the KL reference is recomputed in-batch; kept for API stability)


def peak_gb() -> float:
    import mlx.core as mx
    f = getattr(mx, "get_peak_memory", None) or getattr(getattr(mx, "metal", None), "get_peak_memory", None)
    return float(f()) / 1e9 if f else 0.0


def reset_peak() -> None:
    import mlx.core as mx
    f = getattr(mx, "reset_peak_memory", None) or getattr(getattr(mx, "metal", None), "reset_peak_memory", None)
    if f:
        f()


class MemLimit(RuntimeError):
    pass


def train_pushes(b, data: Sequence[TrainRow], layers: Sequence[int], hn: Sequence[float], U0: np.ndarray,
                 r0: np.ndarray, sched: np.ndarray, lam: float, steps: int, lr: float, tok_budget: int,
                 max_rows: int, seed: int, eval_fn: Callable[[np.ndarray, np.ndarray], dict], eval_every: int,
                 pad: int = 0, clip: float = 10.0, betas=(0.9, 0.98), mem_limit_gb: float = 0.0,
                 log: Callable = print) -> dict:
    """Adam (AMSGrad, betas (0.9, 0.98), global-norm clip 10, as think_edit's train_rdo) on (U, r): U rows are
    renormalised to unit length after each step, r clamped at >= 0. Each step = one token-budget batch of rows
    sampled without replacement (cycling). Checkpoints every `eval_every` steps are scored by eval_fn (the val
    teacher-forced score); the best is kept. Peak memory above mem_limit_gb raises MemLimit."""
    import mlx.core as mx
    layers = [int(l) for l in layers]
    L0 = min(layers)
    rng = np.random.default_rng(seed)
    U = mx.array(np.asarray(U0, np.float32) / np.linalg.norm(U0, axis=1, keepdims=True))
    r = mx.array(np.asarray(r0, np.float32))
    st = {k: (mx.zeros_like(U), mx.zeros_like(r)) for k in ("m", "v", "vmax")}

    def lossf(U_, r_, h0, W, dkt, dtg, akt, lb):
        return steer_loss(mx, b, U_, r_, layers, hn, h0, W, dkt, dtg, akt, lb, lam)[0]

    vg = mx.value_and_grad(lossf, argnums=(0, 1))
    order: List[int] = []
    hist, best = [], None
    b1, b2 = betas
    reset_peak()
    for step in range(1, steps + 1):
        if not order:
            order = [int(x) for x in rng.permutation(len(data))]
        L = len(data[order[0]].row.seq)
        idx = [order.pop(0)]
        while order and len(idx) < max_rows and max(L, len(data[order[0]].row.seq)) * (len(idx) + 1) <= tok_budget:
            idx.append(order.pop(0))
            L = max(L, len(data[idx[-1]].row.seq))
        rows = [data[i].row for i in idx]
        toks = np.full((len(idx), L), pad, np.int32)
        for k, rw in enumerate(rows):
            toks[k, :len(rw.seq)] = rw.seq
        h0 = mx.stop_gradient(forward_capture(b, toks, {}, [L0])[L0])
        W = mx.array(weight_matrix(rows, list(range(len(rows))), L, sched))
        dk, dt, dg, ak, at = [], [], [], [], []
        for k, i in enumerate(idx):
            d = data[i]
            for j in d.div_j:
                dk.append(k)
                dt.append(d.row.start + int(j))
                dg.append(d.row.seq[d.row.start + int(j) + 1])
            if len(d.agr_j):
                ak += [k] * len(d.agr_j)
                at += [d.row.start + int(j) for j in d.agr_j]
        dkt = (mx.array(np.asarray(dk, np.int32)), mx.array(np.asarray(dt, np.int32)))
        akt = (mx.array(np.asarray(ak, np.int32)), mx.array(np.asarray(at, np.int32)))
        lb = None
        if at and lam:
            # KL reference from the SAME batch (same shapes -> no batch-shape noise): unsteered forward from h0
            Hb = forward_from(b, h0, L0, {}, W)
            zb = head_logits(b.lm, Hb[akt[0], akt[1]]).astype(mx.float32)
            lb = mx.stop_gradient(zb - mx.logsumexp(zb, axis=-1, keepdims=True))
            mx.eval(lb)
            del Hb
        loss, (gU, gr) = vg(U, r, h0, W, dkt, mx.array(np.asarray(dg, np.int32)), akt, lb)
        gn = mx.sqrt(mx.sum(gU * gU) + mx.sum(gr * gr))
        sc = mx.where(gn > clip, clip / gn, mx.array(1.0))
        gU, gr = gU * sc, gr * sc
        new = {}
        for name, p, g, q in (("U", U, gU, 0), ("r", r, gr, 1)):
            m = b1 * st["m"][q] + (1 - b1) * g
            v = b2 * st["v"][q] + (1 - b2) * g * g
            vmax = mx.maximum(st["vmax"][q], v)
            p = p - lr * (m / (1 - b1 ** step)) / (mx.sqrt(vmax / (1 - b2 ** step)) + 1e-8)
            new[name] = (p, m, v, vmax)
        U = new["U"][0] / mx.sqrt(mx.sum(new["U"][0] * new["U"][0], axis=1, keepdims=True))
        r = mx.maximum(new["r"][0], 0.0)
        st = {k: (new["U"][q + 1], new["r"][q + 1]) for q, k in enumerate(("m", "v", "vmax"))}
        mx.eval(U, r, loss, *[x for pr in st.values() for x in pr])
        pk = peak_gb()
        if mem_limit_gb and pk > mem_limit_gb:
            raise MemLimit(f"FU_MEM_FAIL train peak {pk:.2f} GB > {mem_limit_gb} GB at step {step} "
                           f"(rows {len(idx)}, length {L})")
        del h0, W, dkt, akt, lb, gU, gr
        mx.clear_cache()            # free the step's buffers so the peak check above sees each step, not the cache
        if step % eval_every == 0 or step == steps:
            Un, rn = np.array(U), np.array(r)
            ev = eval_fn(Un, rn)
            row = dict(step=step, train_loss=float(loss.item()), grad_norm=float(gn.item()), peak_gb=pk,
                       r=[float(x) for x in rn], **ev)
            hist.append(row)
            log(f"FU_TRAIN step {step} loss {row['train_loss']:.4f} val_tf {ev.get('tf_score')} r {row['r']} "
                f"peak {pk:.2f} GB")
            s = ev.get("tf_score")
            if s is not None and (best is None or s > best["tf_score"]):
                best = dict(step=step, tf_score=float(s), U=Un.copy(), r=rn.copy())
    return dict(history=hist, best=best, final=dict(U=np.array(U), r=np.array(r)), peak_gb=peak_gb())
