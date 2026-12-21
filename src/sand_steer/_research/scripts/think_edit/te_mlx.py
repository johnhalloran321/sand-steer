"""think_edit MLX pieces: the final head, edits (constant vector, LP push, masked application), the batched
teacher-forced forward with captures, the RDO loss / trainer and the J-lens readouts.

Hooks: every edit sits at the OUTPUT of decoder layer L (AGENTS.md "Steering point"), installed through the
backend's own per-layer control (`b._control(L).intervention`, mlx_backend._steerable_class); captures use the same
control's `capture` slot (`_StopForward` after the last layer, so no LM head runs over positions we do not need).
The LP push needs the MLP's down_proj INPUT at layer L: a class swap on that one Linear (`_tap_class`, the same
technique mlx_backend uses on decoder layers) calls registered taps with that input; nothing in src/ changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from steering.interventions import Intervention

# ------------------------------------------------------------------------------------------------------- head
def head_parts(lm):
    """(final norm module, weight getter (V, D), tied flag) of an mlx_vlm decoder-only LanguageModel."""
    inner = getattr(lm, "model", None)
    norm = getattr(inner, "norm", None)
    args = getattr(lm, "args", None) or getattr(lm, "config", None)
    tied = bool(getattr(args, "tie_word_embeddings", False))
    if norm is None:
        raise AttributeError("think_edit: cannot find the final norm (lm.model.norm)")
    if tied:
        emb = inner.embed_tokens
        return norm, (lambda: emb.weight), True, (lambda x: emb.as_linear(x))
    head = getattr(lm, "lm_head", None)
    if head is None:
        raise AttributeError("think_edit: untied model without lm_head")
    return norm, (lambda: head.weight), False, (lambda x: head(x))


def head_logits(lm, h):
    """Exactly the model's own final computation on states h (output of the last decoder layer)."""
    norm, _, _, lin = head_parts(lm)
    return lin(norm(h))


def _top12(mx, lg):
    V = lg.shape[-1]
    ar = mx.arange(V, dtype=mx.int32)
    m1 = mx.max(lg, axis=-1, keepdims=True)
    t1 = mx.min(mx.where(lg == m1, ar, V), axis=-1)
    lg2 = mx.where(ar == t1[..., None], -mx.inf, lg)
    m2 = mx.max(lg2, axis=-1, keepdims=True)
    t2 = mx.min(mx.where(lg2 == m2, ar, V), axis=-1)
    return t1, t2


def head_stats(lm, H, targets, H_base=None, chunk: int = 256, want_rank: bool = False,
               ids_b=None) -> Dict[str, np.ndarray]:
    """States H (P, D) of the last layer -> per position: top1 / top2 ids (ties -> lower id), log-probs of the target,
    top1, top2; with H_base (the unedited states): KL(base || edited) and dlogp = lp_t - lp_t(base); with ids_b the
    log-prob of those ids (lp_b). Chunked over positions; only (P,) arrays leave the device."""
    import mlx.core as mx
    P = int(H.shape[0])
    tg_all = mx.array(np.asarray(targets, np.int32))
    ib_all = mx.array(np.asarray(ids_b, np.int32)) if ids_b is not None else None
    keys = ["top1", "top2", "lp_t", "lp1", "lp2"] + (["rank"] if want_rank else []) + \
        (["kl", "dlogp"] if H_base is not None else []) + (["lp_b"] if ids_b is not None else [])
    out = {k: [] for k in keys}
    for s in range(0, P, chunk):
        e = min(P, s + chunk)
        lg = head_logits(lm, H[s:e]).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        tg = tg_all[s:e]
        t1, t2 = _top12(mx, lg)
        lpt = mx.take_along_axis(lp, tg[:, None], axis=-1)[:, 0]
        res = dict(top1=t1, top2=t2, lp_t=lpt, lp1=mx.take_along_axis(lp, t1[:, None], axis=-1)[:, 0],
                   lp2=mx.take_along_axis(lp, t2[:, None], axis=-1)[:, 0])
        if want_rank:
            lt = mx.take_along_axis(lg, tg[:, None], axis=-1)
            ar = mx.arange(lg.shape[-1], dtype=mx.int32)
            res["rank"] = mx.sum(lg > lt, axis=-1) + mx.sum(mx.logical_and(lg == lt, ar < tg[:, None]), axis=-1)
        if ib_all is not None:
            res["lp_b"] = mx.take_along_axis(lp, ib_all[s:e][:, None], axis=-1)[:, 0]
        if H_base is not None:
            lb = head_logits(lm, H_base[s:e]).astype(mx.float32)
            lpb = lb - mx.logsumexp(lb, axis=-1, keepdims=True)
            res["kl"] = mx.sum(mx.exp(lpb) * (lpb - lp), axis=-1)
            res["dlogp"] = lpt - mx.take_along_axis(lpb, tg[:, None], axis=-1)[:, 0]
        mx.eval(*res.values())
        for k in keys:
            out[k].append(np.array(res[k]))
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


# -------------------------------------------------------------------------------------------- down_proj taps
_TAP_CLASSES: Dict[type, type] = {}


def _tap_class(cls: type) -> type:
    if cls in _TAP_CLASSES.values():
        return cls
    if cls in _TAP_CLASSES:
        return _TAP_CLASSES[cls]

    def __call__(self, x):
        out = cls.__call__(self, x)
        taps = self.__dict__.get("_te_taps")
        if taps:
            for fn in taps:
                fn(x)
        return out

    sub = type(f"TETapped{cls.__name__}", (cls,), {"__call__": __call__})
    _TAP_CLASSES[cls] = sub
    return sub


def down_proj(b, layer: int):
    return b.layers[layer].mlp.down_proj


def add_tap(b, layer: int, fn: Callable) -> None:
    m = down_proj(b, layer)
    m.__class__ = _tap_class(type(m))
    taps = m.__dict__.get("_te_taps")
    if taps is None:
        taps = []
        object.__setattr__(m, "_te_taps", taps)
    taps.append(fn)


def clear_taps(b, layers: Optional[Sequence[int]] = None) -> None:
    for l in (range(b.num_layers) if layers is None else layers):
        m = down_proj(b, l)
        if m.__dict__.get("_te_taps"):
            m.__dict__["_te_taps"].clear()


# ------------------------------------------------------------------------------------------------------ edits
class ConstDelta:
    """Constant displacement alpha * vec (AddVector's arithmetic: (vec * alpha) cast to h.dtype, then h + that)."""
    needs_tap = False

    def __init__(self, vec: np.ndarray, alpha: float):
        self.vec = np.asarray(vec, np.float32)
        self.alpha = float(alpha)
        self._dev: Dict[Any, Any] = {}

    def delta(self, h):
        import mlx.core as mx
        k = h.dtype
        if k not in self._dev:
            self._dev[k] = (mx.array(self.vec) * self.alpha).astype(h.dtype)
        return self._dev[k]


class LPDelta:
    """Token-dependent push of the LP edit: scale * (a(t) . v) * u, a(t) = layer-L down_proj input at that position
    (= the rank-1 weight edit W_down += scale * u v^T applied at that layer's output). `tap` must be registered on
    the same layer's down_proj (install_lp)."""
    needs_tap = True

    def __init__(self, u: np.ndarray, v: np.ndarray, scale: float):
        self.u = np.asarray(u, np.float32)
        self.v = np.asarray(v, np.float32)
        self.scale = float(scale)
        self.s = None
        self._dev: Dict[Any, Any] = {}

    def tap(self, x):
        import mlx.core as mx
        if "v" not in self._dev:
            self._dev["v"] = mx.array(self.v)
            self._dev["u"] = mx.array(self.u * self.scale)
        self.s = x.astype(mx.float32) @ self._dev["v"]            # (B, T)

    def delta(self, h):
        if self.s is None:
            raise RuntimeError("LPDelta: no down_proj input seen in this forward (tap not installed)")
        s = self.s[:, -h.shape[1]:] if self.s.ndim == 2 else self.s
        return (s[..., None] * self._dev["u"]).astype(h.dtype)


def entropy_of(lm, H, chunk: int = 256) -> np.ndarray:
    """Next-token entropy (nats) of the model's own distribution at last-layer states H (P, D)."""
    import mlx.core as mx
    out = []
    for s in range(0, H.shape[0], chunk):
        lg = head_logits(lm, H[s:s + chunk]).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        e = -mx.sum(mx.exp(lp) * lp, axis=-1)
        mx.eval(e)
        out.append(np.array(e))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


class EntropyGated:
    """OPTIONAL E1 arm (last layer only): the inner displacement where the UNEDITED next-token entropy of this
    position exceeds tau, zero elsewhere. The entropy is read from h itself (the last layer's output, before the
    edit), so the gate costs one extra LM-head pass over the edited positions."""
    needs_tap = False

    def __init__(self, inner, lm, tau: float, count: bool = False):
        self.inner, self.lm, self.tau = inner, lm, float(tau)
        self.count, self.fired, self.total = bool(count), 0, 0

    def rate(self):
        return self.fired / self.total if self.total else None

    def delta(self, h):
        import mlx.core as mx
        lg = head_logits(self.lm, h).astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        g0 = -mx.sum(mx.exp(lp) * lp, axis=-1) > self.tau
        if self.count:                      # realised firing rate (audit 6); .item() syncs once per call
            self.fired += int(mx.sum(g0).item())
            self.total += int(g0.size)
        gate = g0[..., None]
        d = self.inner.delta(h)
        return mx.where(gate, d, mx.zeros_like(d)).astype(h.dtype) if d.ndim == h.ndim else \
            mx.where(gate, mx.broadcast_to(d, h.shape), mx.zeros(h.shape, h.dtype))


@dataclass(eq=False)
class GenEdit(Intervention):
    """A delta provider as a generation-time Intervention (positions policy as every repo method; default
    "generated" = last prompt token + every generated token)."""
    provider: Any = None
    positions: str = "generated"

    def apply_mlx(self, h, rows=None):
        return h + self.provider.delta(h)


@dataclass(eq=False)
class MaskedEdit(Intervention):
    """Teacher-forced application: h + delta where mask (B, T) is True (positions >= the row's answer start, i.e.
    exactly the positions "generated" steering edits in generation), h unchanged elsewhere (mx.where: bit-exact)."""
    provider: Any = None
    positions: str = "all"
    mask: Any = None

    def steer_mlx(self, h, rows=None, phase=None, answer_mask=None):
        import mlx.core as mx
        if self.mask is None:
            return h
        return mx.where(self.mask[..., None], h + self.provider.delta(h), h)


def install_lp(b, layer: int, provider) -> None:
    if getattr(provider, "needs_tap", False):
        add_tap(b, layer, provider.tap)


# --------------------------------------------------------------------------------------- teacher-forced forward
@dataclass
class TFRow:
    seq: List[int]
    start: int            # predictor position of answer token 0 (= last prompt token / last template token)
    n: int                # forced answer tokens: targets seq[start+1 : start+1+n]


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


def tf_forward(b, rows: Sequence[TFRow], on_chunk: Callable, cap_layers: Sequence[int] = (),
               tap_layers: Sequence[int] = (), edit=None, tok_budget: int = 8192, max_rows: int = 16,
               chunk_tokens: int = 512, prefill_chunk: int = 2048, pad: int = 0, make_cache=None) -> dict:
    """Right-padded batches; per batch a fresh KV cache: positions < min(start) are prefilled without captures (the
    forward stops after the last layer), then [min(start), max(start + n)) runs in chunks with captures of
    `cap_layers` (+ the last layer, always) and down_proj inputs of `tap_layers`. `edit` = (layer, provider) applies
    the provider at positions >= each row's start. Calls on_chunk(idx, s, e, H, A) with idx = the batch's row
    indices, [s, e) the chunk's absolute positions, H {layer: (B, e-s, D)}, A {layer: (B, e-s, F)}."""
    import mlx.core as mx
    from steering.backends import mlx_backend as MB
    if make_cache is None:
        from mlx_vlm.models.cache import make_prompt_cache as make_cache
    last = b.num_layers - 1
    caps = sorted(set(int(l) for l in cap_layers) | {last})
    stats = dict(batches=0, tokens=0)
    for idx in plan_batches([len(r.seq) for r in rows], tok_budget, max_rows):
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
        clear_taps(b)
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
                mx.eval([c.state for c in cache])
            c = max(1, int(chunk_tokens) // B)
            for s in range(lo, end, c):
                e = min(s + c, end)
                H: Dict[int, Any] = {}
                A: Dict[int, Any] = {}
                for l in caps:
                    b._control(l).capture = {"store": H, "idx": l, "stop": l == last}
                for l in tap_layers:
                    add_tap(b, l, (lambda x, l=l: A.__setitem__(l, x)))
                if edit is not None:
                    el, prov = edit
                    pos = np.arange(s, e)[None, :] >= starts[:, None]
                    b._control(el).intervention = MaskedEdit(provider=prov, mask=mx.array(pos))
                    install_lp(b, el, prov)
                try:
                    b.lm(mx.array(toks[:, s:e]), cache=cache)
                except MB._StopForward:
                    pass
                finally:
                    b._clear_controls()
                    clear_taps(b)
                on_chunk(idx, s, e, H, A)
                del H, A
            stats["batches"] += 1
            stats["tokens"] += int(sum(len(rows[i].seq) for i in idx))
        finally:
            b._clear_controls()
            clear_taps(b)
            del cache
            mx.clear_cache()
    return stats


def chunk_hits(rows: Sequence[TFRow], idx: Sequence[int], s: int, e: int, want: Dict[int, np.ndarray]):
    """For a chunk [s, e): (k = batch row, i = row index, j = answer index, t = local column) for every wanted answer
    index j of row i (want[i] = sorted answer indices) whose predictor position start + j lies in the chunk."""
    out = []
    for k, i in enumerate(idx):
        js = want.get(i)
        if js is None or len(js) == 0:
            continue
        p = rows[i].start + js
        m = (p >= s) & (p < e)
        for j, t in zip(js[m], (p[m] - s)):
            out.append((k, i, int(j), int(t)))
    return out


def gather(X, hits) -> Any:
    """Rows of X (B, c, D) at (k, t) of each hit -> (n, D) mx array (None if no hits)."""
    import mlx.core as mx
    if not hits:
        return None
    ks = mx.array(np.array([h[0] for h in hits], np.int32))
    ts = mx.array(np.array([h[3] for h in hits], np.int32))
    return X[ks, ts]


# ------------------------------------------------------------------------------------------------------------ RDO
def rmsnorm32(mx, x, gamma, eps: float):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + eps) * gamma


def rdo_loss(mx, r, alpha: float, hd, td, ha, W, gamma, eps: float, lam: float):
    """Loss of a unit direction r_hat = r / ||r|| added with fixed norm alpha to the cached last-layer states:
        CE(thinking-on token) averaged over change positions hd (n_d, D)
      + lam * KL(steered || base) averaged over leave-alone positions ha (n_a, D)
    (KL direction as the original kl_div_fn(baseline, steered): torch kl_div(log_softmax(base), softmax(steered)) =
    sum p_s (log p_s - log p_b); reduction: mean over positions, see README). Only final norm + unembedding."""
    rh = r / mx.sqrt(mx.sum(r * r))
    zd = rmsnorm32(mx, hd + alpha * rh, gamma, eps) @ W.T
    ce = mx.mean(mx.logsumexp(zd, axis=-1) - mx.take_along_axis(zd, td[:, None], axis=-1)[:, 0])
    if ha is None or lam == 0:
        return ce, ce, mx.array(0.0)
    za = rmsnorm32(mx, ha + alpha * rh, gamma, eps) @ W.T
    zb = mx.stop_gradient(rmsnorm32(mx, ha, gamma, eps) @ W.T)
    ls = za - mx.logsumexp(za, axis=-1, keepdims=True)
    lb = zb - mx.logsumexp(zb, axis=-1, keepdims=True)
    kl = mx.mean(mx.sum(mx.exp(ls) * (ls - lb), axis=-1))
    return ce + lam * kl, ce, kl


def head_f32(lm):
    """(W (V, D) float32, gamma (D,) float32, eps) of the final norm + unembedding."""
    import mlx.core as mx
    norm, getW, _, _ = head_parts(lm)
    return getW().astype(mx.float32), norm.weight.astype(mx.float32), float(getattr(norm, "eps", 1e-6))


def train_rdo(lm, Hd: np.ndarray, Td: np.ndarray, Ha: np.ndarray, alpha: float, lam: float, steps: int, lr: float,
              batch: int, seed: int, eval_fn: Callable, eval_every: int, init: Optional[np.ndarray] = None,
              clip: float = 10.0, betas=(0.9, 0.98), log: Callable = print) -> dict:
    """Re-implementation (no code copied) of the RDO optimisation of Wollschlaeger et al. (arXiv 2502.17420,
    rdo.py): a unit direction on the sphere, gradient projected to the tangent space (here implicit: the loss
    sees r / ||r|| and r is renormalised after each step, ||r|| = 1), global-norm clip 10, AMSGrad with betas
    (0.9, 0.98), weight decay 0, lr 1e-2 by default. Differences (README): minibatches of `batch` change + `batch`
    leave-alone positions instead of batch 1 x 16 accumulation; the checkpoint is chosen by eval_fn (held-out
    val tf_score), never by the lowest training loss."""
    import mlx.core as mx
    W, gamma, eps = head_f32(lm)
    rng = np.random.default_rng(seed)
    D = Hd.shape[1]
    r0 = (rng.standard_normal(D) if init is None else np.asarray(init, np.float64))
    r = mx.array((r0 / np.linalg.norm(r0)).astype(np.float32))
    m = mx.zeros_like(r)
    v = mx.zeros_like(r)
    vmax = mx.zeros_like(r)
    hd_all, ha_all = mx.array(Hd.astype(np.float32)), mx.array(Ha.astype(np.float32))
    td_all = mx.array(np.asarray(Td, np.int32))

    def f(rr, hd, td, ha):
        tot, ce, kl = rdo_loss(mx, rr, alpha, hd, td, ha, W, gamma, eps, lam)
        return tot, (ce, kl)

    vg = mx.value_and_grad(lambda rr, hd, td, ha: f(rr, hd, td, ha)[0])
    hist, best = [], None
    b1, b2 = betas
    for step in range(1, steps + 1):
        id_ = mx.array(rng.integers(0, Hd.shape[0], size=min(batch, Hd.shape[0])).astype(np.int32))
        ia = mx.array(rng.integers(0, Ha.shape[0], size=min(batch, Ha.shape[0])).astype(np.int32)) \
            if Ha.shape[0] else None
        loss, g = vg(r, hd_all[id_], td_all[id_], ha_all[ia] if ia is not None else None)
        gn = mx.sqrt(mx.sum(g * g))
        g = mx.where(gn > clip, g * (clip / gn), g)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        vmax = mx.maximum(vmax, v)
        mh = m / (1 - b1 ** step)
        vh = vmax / (1 - b2 ** step)
        r = r - lr * mh / (mx.sqrt(vh) + 1e-8)
        r = r / mx.sqrt(mx.sum(r * r))
        mx.eval(r, m, v, vmax, loss)
        if step % eval_every == 0 or step == steps:
            ru = np.array(r)
            ev = eval_fn(ru)
            row = dict(step=step, train_loss=float(loss.item()), grad_norm=float(gn.item()), **ev)
            hist.append(row)
            log(f"RDO step {step} loss {row['train_loss']:.4f} val tf_score {ev.get('tf_score')}")
            sc = ev.get("tf_score")
            if sc is not None and (best is None or sc > best["tf_score"]):
                best = dict(step=step, tf_score=sc, r=ru.copy())
    return dict(history=hist, best=best, final=np.array(r))


# ------------------------------------------------------------------------------------------------------- J-lens
def apply_J(mx, J, X, orient: str):
    """orient "Jh": J @ h per row (X @ J.T); "hJ": X @ J."""
    return X @ J.T if orient == "Jh" else X @ J


def lens_top1(lm, J, X, orient: str, chunk: int = 256) -> np.ndarray:
    """J-lens readout top-1: argmax softmax(W_U norm(J h)) with the model's own final norm."""
    import mlx.core as mx
    out = []
    for s in range(0, X.shape[0], chunk):
        lg = head_logits(lm, apply_J(mx, J, X[s:s + chunk], orient).astype(X.dtype)).astype(mx.float32)
        t1, _ = _top12(mx, lg)
        mx.eval(t1)
        out.append(np.array(t1))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def lens_grad_rows(lm, a_ids: np.ndarray, b_ids: np.ndarray):
    """w(t) = gamma * (W_U[a] - W_U[b]): the margin readout direction in normed space, (P, D) float32."""
    import mlx.core as mx
    norm, getW, _, _ = head_parts(lm)
    W = getW()
    g = norm.weight.astype(mx.float32)
    return (W[mx.array(np.asarray(a_ids, np.int32))].astype(mx.float32) -
            W[mx.array(np.asarray(b_ids, np.int32))].astype(mx.float32)) * g


def lens_margin_change(lm, J, H, dH, a_ids, b_ids, orient: str, radial: bool = True) -> np.ndarray:
    """Linearised J-lens margin change for displacements dH at states H (both (P, D)), x = J h, dx = J dH:
        d m(t) = [w . dx - (w . x)(x . dx) / (d rms^2)] / rms,  rms = sqrt(mean(x^2) + eps),
        w = gamma * (W_U[a] - W_U[b])
    i.e. the exact derivative of the margin of W_U RMSNorm(J h) (audit should-fix 2). radial=False drops the second
    (RMSNorm radial) term: the rev-1 approximation, kept as an ablation field."""
    import mlx.core as mx
    norm, _, _, _ = head_parts(lm)
    eps = float(getattr(norm, "eps", 1e-6))
    Hf, dHf, Jf = H.astype(mx.float32), dH.astype(mx.float32), J.astype(mx.float32)
    JH = apply_J(mx, Jf, Hf, orient)
    rms = mx.sqrt(mx.mean(JH * JH, axis=-1) + eps)
    w = lens_grad_rows(lm, a_ids, b_ids)
    dX = apply_J(mx, Jf, dHf, orient)
    num = mx.sum(w * dX, axis=-1)
    if radial:
        Dm = JH.shape[-1]
        num = num - mx.sum(w * JH, axis=-1) * mx.sum(JH * dX, axis=-1) / (Dm * rms * rms)
    out = num / rms
    mx.eval(out)
    return np.array(out)
