"""qk_backprop MLX pieces (follow-ups item 5b): low-rank attention weight deltas (Q/K, optionally V/O) learned by
backprop with a FROZEN backbone, item 5's loss / data / optimiser, own code (no PEFT framework).

Edit site (verified in mlx_vlm 0.8.0 models/qwen3/language.py, Attention.__call__):
    l.52  queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
    l.54  queries = self.q_norm(queries.reshape(B, L, self.n_heads, -1)).transpose(0, 2, 1, 3)
    l.57  keys = self.k_norm(keys.reshape(B, L, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
    l.63-65  RoPE on queries / keys, then keys, values = cache.update_and_fetch(keys, values)
    l.74  return self.o_proj(output)
A delta on q_proj / k_proj / v_proj / o_proj is therefore the projection's own output + (x @ A^T) @ B^T, BEFORE the
norms, RoPE and the KV cache: the cache holds the EDITED keys / values of edited positions (what a weight edit means).

Positions. Every edited projection of layer l uses one per-position weight w (the same weights as item 5's pushes,
fu_mlx.weight_matrix / the policy of item 3): out' = where(w > 0, out + (w * delta(x)).astype(out.dtype), out).
  * teacher forcing (mode "tf"): w = W[b, t] of the right-padded batch (answer start + offsets; 0 on the prompt and on
    padding);
  * generation (mode "gen"; mlx_backend's phase tags): "chunk" -> untouched; "final" -> last column only (the last
    prompt token = the answer start, weight w(0)); "decode" -> per-row counters, weight w(k) for the k-th generated
    token. Rows are mlx_vlm uids (unique within one BatchGenerator); counters reset at each row's "final" call.
K/V cache consistency (the pitfall): each position's cached key / value is computed ONCE, with that position's own
weight, and never recomputed. Prompt positions other than the answer start are prefilled in "chunk" / the non-last
columns of "final" -> UNEDITED keys / values in the cache; the answer start and every generated position are cached
EDITED (weight w(k)). The teacher-forced forward computes key / value of position s with W[s] as well (prompt
W = 0), so both see the same keys at every position (CPU test: cached chunk / final / decode == full forward).
A zero delta (B = 0) is bit-exact unedited: x @ 0 = 0, out + 0 = out, and mx.where keeps `out` elsewhere.

Install: class swap (te_mlx._tap_class / te_ridge_all_mlx._o_class technique) of the layer's Attention module (it
computes the position weights once per forward, `AttnSite.begin`) and of each edited projection Linear (`apply`).
With no site attached the swapped classes call straight through, so after `uninstall` every forward (item 5's
forward_from / train_pushes included) is the original computation.

Training forward (`forward_from_attn`): starts from h_{L0-1} (the unsteered OUTPUT of layer L0-1, captured without
grad; L0 = 0 -> the token embeddings) and runs layers L0 .. last differentiably, so layer L0's attention (and its
deltas) is in the graph. item 5's fu_mlx.forward_from starts from h_L0 (fu_mlx.py:302-305) and is NOT changed.
"""
from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import fu_mlx as FM

PROJS = ("q", "k", "v", "o")


# ----------------------------------------------------------------------------------------------------- weights
def weight_fn(policy: str, decay: Optional[float] = None, family: str = "linear", buckets=None) -> Callable[[int], float]:
    """Generation weight at generated-token offset k (k = 0: the answer start); the same function fu_core.schedule
    tabulates for teacher forcing (answer_start = [1, 0, ...]; fading = fade_weight; pw = bucket_weight)."""
    import fu_core as F
    if policy == "answer_start":
        return lambda k: 1.0 if k == 0 else 0.0
    if policy == "fading":
        return lambda k: F.fade_weight(k, decay, family)
    if policy == "pw":
        return lambda k: F.bucket_weight(k, buckets)
    if policy == "generated":
        return lambda k: 1.0
    raise ValueError(f"unknown positions policy {policy!r}")


def lowrank_delta(x, A, B):
    """(x @ A^T) @ B^T in fp32 (A: (r, in), B: (out, r)); x is cast to fp32 first (as item 5's pushes are fp32)."""
    import mlx.core as mx
    return (x.astype(mx.float32) @ A.T) @ B.T


def masked_add(out, x, A, B, W):
    """where(W > 0, out + (W * delta(x)) cast to out.dtype, out); W broadcasts over the batch / positions of out."""
    import mlx.core as mx
    d = lowrank_delta(x, A, B)
    return mx.where((W > 0)[..., None], out + (W[..., None] * d).astype(out.dtype), out)


# ------------------------------------------------------------------------------------------------------ the site
class AttnSite:
    """Per-layer state: deltas {proj: (A, B)} (mx fp32), the position weights of the current forward (`cur`)."""

    def __init__(self, layer: int, deltas: Optional[Dict[str, Tuple[Any, Any]]] = None,
                 wfn: Optional[Callable[[int], float]] = None, mode: str = "tf", projs: Optional[Sequence[str]] = None):
        self.projs = tuple(projs) if projs is not None else tuple(sorted(deltas or {}))   # wired at install
        bad = sorted((set(deltas or {}) | set(self.projs)) - set(PROJS))
        if bad:
            raise ValueError(f"unknown projections {bad}")
        miss = sorted(set(deltas or {}) - set(self.projs))
        if miss:
            raise ValueError(f"deltas for projections {miss} that are not wired (projs {self.projs})")
        self.layer, self.deltas, self.wfn, self.mode = int(layer), dict(deltas or {}), wfn, mode
        self.W = None                      # tf mode: (B, L) weights of the batch (None = untouched)
        self.cur = None                    # weights of the forward in progress (None = untouched)
        self.count: Dict[Any, int] = {}    # gen mode: generated-token offset per row (uid)
        self.n_begin = 0

    def begin(self, x) -> None:
        import mlx.core as mx
        self.n_begin += 1
        Bsz, L = int(x.shape[0]), int(x.shape[1])
        if self.mode == "tf":
            if self.W is not None and tuple(self.W.shape) != (Bsz, L):
                raise ValueError(f"AttnSite L{self.layer}: weights {tuple(self.W.shape)} for input {(Bsz, L)}")
            self.cur = self.W
            return
        if self.mode != "gen":
            raise ValueError(f"AttnSite mode {self.mode!r}")
        from steering.backends import mlx_backend as MB
        phase, rows = MB._CURRENT_PHASE, MB._CURRENT_ROWS
        if phase not in ("chunk", "final", "decode"):
            raise ValueError("AttnSite (gen) needs the generation phase (chunk/final/decode) from the MLX backend")
        if phase == "chunk":
            self.cur = None
            return
        if rows is None or len(rows) != Bsz:
            raise ValueError(f"AttnSite (gen) needs one row key per batch row (rows {rows}, batch {Bsz})")
        if phase == "final":
            for r in rows:
                self.count[r] = 0
            w0 = float(self.wfn(0))
            if w0 == 0.0:
                self.cur = None
                return
            Wn = np.zeros((Bsz, L), np.float32)
            Wn[:, -1] = w0
        else:
            if L != 1:
                raise ValueError(f"AttnSite (gen): decode forward with {L} columns")
            ws = []
            for r in rows:
                if r not in self.count:
                    raise ValueError(f"AttnSite: decode step for row {r!r} without its answer-start call")
                self.count[r] += 1
                ws.append(float(self.wfn(self.count[r])))
            if all(w == 0.0 for w in ws):
                self.cur = None
                return
            Wn = np.asarray(ws, np.float32)[:, None]
        self.cur = mx.array(Wn)

    def end(self) -> None:
        self.cur = None

    def apply(self, proj: str, out, x):
        if self.cur is None:
            return out
        ab = self.deltas.get(proj)
        if ab is None:
            return out
        return masked_add(out, x, ab[0], ab[1], self.cur)


_ATT: Dict[type, type] = {}
_PRJ: Dict[type, type] = {}


def _attn_class(cls: type) -> type:
    if cls in _ATT.values():
        return cls
    if cls in _ATT:
        return _ATT[cls]

    def __call__(self, x, *args, **kwargs):
        st = self.__dict__.get("_qk_site")
        if st is None:
            return cls.__call__(self, x, *args, **kwargs)
        st.begin(x)
        try:
            return cls.__call__(self, x, *args, **kwargs)
        finally:
            st.end()

    sub = type(f"QKSite{cls.__name__}", (cls,), {"__call__": __call__})
    _ATT[cls] = sub
    return sub


def _proj_class(cls: type) -> type:
    if cls in _PRJ.values():
        return cls
    if cls in _PRJ:
        return _PRJ[cls]

    def __call__(self, x):
        out = cls.__call__(self, x)
        ref = self.__dict__.get("_qk_proj")
        if ref is None:
            return out
        return ref[0].apply(ref[1], out, x)

    sub = type(f"QKEdited{cls.__name__}", (cls,), {"__call__": __call__})
    _PRJ[cls] = sub
    return sub


def attn(b, layer: int):
    a = b.layers[int(layer)].self_attn
    for p in PROJS:
        if not hasattr(a, f"{p}_proj"):
            raise ValueError(f"layer {layer}: attention has no {p}_proj (qwen3-style attention only)")
    return a


def install(b, sites: Dict[int, AttnSite]) -> None:
    """Attach each site to its layer's attention and edited projections (class swap; previous qk sites replaced)."""
    for l, st in sites.items():
        a = attn(b, l)
        a.__class__ = _attn_class(type(a))
        object.__setattr__(a, "_qk_site", st)
        for p in PROJS:
            m = getattr(a, f"{p}_proj")
            m.__dict__.pop("_qk_proj", None)
            if p in st.projs:
                m.__class__ = _proj_class(type(m))
                object.__setattr__(m, "_qk_proj", (st, p))


def uninstall(b, layers: Optional[Sequence[int]] = None) -> None:
    """Detach every qk site (the classes stay swapped; with no state they call straight through)."""
    for l in (range(b.num_layers) if layers is None else layers):
        a = b.layers[int(l)].self_attn
        a.__dict__.pop("_qk_site", None)
        for p in PROJS:
            m = getattr(a, f"{p}_proj", None)
            if m is not None:
                m.__dict__.pop("_qk_proj", None)


def _attached(b, layers) -> dict:
    """What is attached now at `layers`: {l: (site or None, {proj: ref or None})}."""
    out = {}
    for l in layers:
        a = b.layers[int(l)].self_attn
        out[int(l)] = (a.__dict__.get("_qk_site"),
                       {p: getattr(a, f"{p}_proj").__dict__.get("_qk_proj") for p in PROJS if hasattr(a, f"{p}_proj")})
    return out


@contextlib.contextmanager
def installed(b, sites: Dict[int, AttnSite]):
    """Install `sites` for the block and RESTORE whatever was attached before at those layers on exit (review rev 1,
    M1: a nested install, e.g. the val TF eval inside training, must not detach the outer training sites)."""
    prev = _attached(b, list(sites))
    install(b, sites)
    try:
        yield sites
    finally:
        for l, (site, refs) in prev.items():
            a = b.layers[l].self_attn
            if site is None:
                a.__dict__.pop("_qk_site", None)
            else:
                object.__setattr__(a, "_qk_site", site)
            for pj, ref in refs.items():
                m = getattr(a, f"{pj}_proj")
                if ref is None:
                    m.__dict__.pop("_qk_proj", None)
                else:
                    m.__class__ = _proj_class(type(m))
                    object.__setattr__(m, "_qk_proj", ref)


def sites_from_state(state: dict, wfn=None, mode: str = "tf") -> Dict[int, AttnSite]:
    """numpy state {"A": {"L<l>": {p: (r, in)}}, "B": {...: (out, r)}} -> {l: AttnSite} with fp32 mx arrays."""
    import mlx.core as mx
    out = {}
    for lk, d in state.get("A", {}).items():
        l = int(lk[1:])
        out[l] = AttnSite(l, {p: (mx.array(np.asarray(d[p], np.float32)), mx.array(np.asarray(state["B"][lk][p],
                                                                                               np.float32)))
                              for p in d}, wfn=wfn, mode=mode)
    return out


def set_tf(sites: Dict[int, AttnSite], W) -> None:
    for st in sites.values():
        st.mode, st.W = "tf", W


# ------------------------------------------------------------------------------------------------------ forwards
def capture_input(b, toks: np.ndarray, L0: int):
    """h_{L0-1}: the unsteered output of layer L0-1 (no grad), or the token embeddings for L0 = 0."""
    import mlx.core as mx
    if int(L0) == 0:
        return mx.stop_gradient(b.lm.model.embed_tokens(mx.array(toks)))
    return mx.stop_gradient(FM.forward_capture(b, toks, {}, [int(L0) - 1])[int(L0) - 1])


def forward_from_attn(b, h_in, L0: int, pushes: Dict[int, Any], W, sites: Dict[int, AttnSite]):
    """Differentiable forward of layers L0 .. last from h_in = h_{L0-1}, with the installed qk sites at weights W and
    item 5's pushes (W[..., None] * push_l cast to the state dtype) at the output of every pushed layer. Returns the
    last layer's output (B, L, D). Model's own causal mask, no cache. Sites must be installed (`installed`)."""
    set_tf(sites, W)

    def add(h, p):
        return h + (W[..., None] * p).astype(h.dtype)

    h = h_in
    mask = FM.attention_mask(h)
    for l in range(int(L0), b.num_layers):
        h = b.layers[l](h, mask, None)
        if l in pushes:
            h = add(h, pushes[l])
    return h


def _ce_kl(mx, b, H, div_kt, div_tg, agr_kt, lb_agr, lam: float):
    """Item 5's objective (fu_mlx.steer_loss, same formulas): CE toward the thinking-ON token at divergent positions
    + lam * KL(steered || base) at agreeing positions (means over positions)."""
    ce = mx.array(0.0)
    if div_kt[0].size:
        zd = FM.head_logits(b.lm, H[div_kt[0], div_kt[1]]).astype(mx.float32)
        ce = mx.mean(mx.logsumexp(zd, axis=-1) - mx.take_along_axis(zd, div_tg[:, None], axis=-1)[:, 0])
    kl = mx.array(0.0)
    if lam and lb_agr is not None and agr_kt[0].size:
        za = FM.head_logits(b.lm, H[agr_kt[0], agr_kt[1]]).astype(mx.float32)
        ls = za - mx.logsumexp(za, axis=-1, keepdims=True)
        kl = mx.mean(mx.sum(mx.exp(ls) * (ls - lb_agr), axis=-1))
    return ce + lam * kl, ce, kl


@contextlib.contextmanager
def _sites_params(sites: Dict[int, AttnSite], params: dict):
    """Point the installed sites at the (traced) factor arrays of `params` for one forward."""
    old = {l: st.deltas for l, st in sites.items()}
    try:
        for l, st in sites.items():
            lk = f"L{l}"
            miss = sorted(set(params["A"][lk]) - set(st.projs))
            if miss:
                raise ValueError(f"L{l}: parameters for unwired projections {miss} (site projs {st.projs})")
            st.deltas = {p: (params["A"][lk][p], params["B"][lk][p]) for p in params["A"][lk]}
        yield
    finally:
        for l, st in sites.items():
            st.deltas = old[l]


def qk_loss(mx, b, params: dict, sites: Dict[int, AttnSite], L0: int, push_layers, hn, h_in, W, div_kt, div_tg,
            agr_kt, lb_agr, lam: float):
    """Loss of one batch with deltas (params["A"/"B"]) and, if params holds "U" / "r", item 5's pushes."""
    pushes = FM.pushes_of(mx, params["U"], params["r"], push_layers, hn) if "U" in params else {}
    with _sites_params(sites, params):
        H = forward_from_attn(b, h_in, L0, pushes, W, sites)
        return _ce_kl(mx, b, H, div_kt, div_tg, agr_kt, lb_agr, lam)


# ------------------------------------------------------------------------------------------------ teacher forcing
def tf_scores_attn(b, rows: Sequence[FM.TFRow], entries: Sequence[Tuple[int, np.ndarray, float]],
                   sites: Dict[int, AttnSite], sched: np.ndarray, tok_budget: int = 8192, max_rows: int = 16,
                   pad: int = 0) -> np.ndarray:
    """fu_mlx.tf_scores with qk sites: per row, the mean log-prob of its forced answer tokens under the pushes
    (entries) AND the deltas, both at weights `sched` by offset from the answer start. Same batching / arithmetic as
    fu_mlx.tf_scores (CPU test: no sites -> bit-identical)."""
    import mlx.core as mx
    last = b.num_layers - 1
    out = np.zeros(len(rows), np.float64)
    with installed(b, sites):
        for idx in FM.plan_batches([len(r.seq) for r in rows], tok_budget, max_rows):
            L = max(len(rows[i].seq) for i in idx)
            toks = np.full((len(idx), L), pad, np.int32)
            for k, i in enumerate(idx):
                toks[k, :len(rows[i].seq)] = rows[i].seq
            Wm = mx.array(FM.weight_matrix(rows, idx, L, sched))
            set_tf(sites, Wm)
            ivs = {int(l): FM.PosAdd(v, a, Wm) for l, v, a in entries if float(a) != 0.0}
            H = FM.forward_capture(b, toks, ivs, [last])[last]
            ks, ts, tg, owner = FM._positions(rows, idx)
            X = H[mx.array(ks), mx.array(ts)]
            lp = FM.target_logprobs(b.lm, X, tg)
            for i in idx:
                m = owner == i
                out[i] = float(lp[m].mean()) if m.any() else 0.0
            set_tf(sites, None)
            del H, X
            mx.clear_cache()
    return out


# ------------------------------------------------------------------------------------------------------- params
def init_factors(b, layers: Sequence[int], projs: Sequence[str], rank: int, seed: int,
                 init_std: float = 0.0) -> dict:
    """{"A": {"L<l>": {p: (r, in)}}, "B": {"L<l>": {p: (out, r) zeros}}} (numpy fp32). A ~ N(0, s^2) with
    s = init_std or 1/sqrt(in) (so |A x| ~ |x| / sqrt(in) per rank component); B = 0 -> the edit starts at zero."""
    rng = np.random.default_rng(int(seed))
    A, B = {}, {}
    for l in sorted(int(x) for x in layers):
        a = attn(b, l)
        A[f"L{l}"], B[f"L{l}"] = {}, {}
        for p in projs:
            w = getattr(a, f"{p}_proj").weight            # (out, in)
            o, i = int(w.shape[0]), int(w.shape[1])
            s = float(init_std) if init_std else 1.0 / math.sqrt(i)
            A[f"L{l}"][p] = (rng.standard_normal((int(rank), i)) * s).astype(np.float32)
            B[f"L{l}"][p] = np.zeros((o, int(rank)), np.float32)
    return dict(A=A, B=B)


def delta_fro(A: np.ndarray, B: np.ndarray) -> float:
    """||B A||_F without forming B A: sqrt(trace((A A^T)(B^T B)))."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    return float(math.sqrt(max(0.0, float(np.trace((A @ A.T) @ (B.T @ B))))))


def base_fro(b, layers: Sequence[int], projs: Sequence[str]) -> Dict[str, float]:
    import mlx.core as mx
    out = {}
    for l in layers:
        a = attn(b, l)
        for p in projs:
            w = getattr(a, f"{p}_proj").weight.astype(mx.float32)
            out[f"L{l}.{p}"] = float(mx.sqrt(mx.sum(w * w)).item())
    return out


def rel_norms(state: dict, wfro: Dict[str, float]) -> Dict[str, float]:
    return {f"{lk}.{p}": delta_fro(state["A"][lk][p], state["B"][lk][p]) / max(wfro.get(f"{lk}.{p}", 1.0), 1e-12)
            for lk in state.get("A", {}) for p in state["A"][lk]}


def random_like(state: dict, seed: int) -> dict:
    """Matched-norm random low-rank control (PROPOSAL): per (layer, projection) Gaussian factors of the same shapes,
    rescaled so ||B_r A_r||_F == ||B A||_F (a zero delta stays zero). Pushes ("U", "r") are copied unchanged."""
    rng = np.random.default_rng(int(seed))
    A, B = {}, {}
    for lk in sorted(state["A"]):
        A[lk], B[lk] = {}, {}
        for p in sorted(state["A"][lk]):
            a0, b0 = np.asarray(state["A"][lk][p]), np.asarray(state["B"][lk][p])
            ar = rng.standard_normal(a0.shape)
            br = rng.standard_normal(b0.shape)
            n0, nr = delta_fro(a0, b0), delta_fro(ar, br)
            s = math.sqrt(n0 / nr) if nr > 0 and n0 > 0 else 0.0
            A[lk][p] = (ar * s).astype(np.float32)
            B[lk][p] = (br * s).astype(np.float32)
    out = dict(A=A, B=B)
    for k in ("U", "r"):
        if k in state:
            out[k] = np.asarray(state[k], np.float32).copy()
    return out


def state_sha(state: dict) -> str:
    """Content hash of a state (factor values in a canonical order)."""
    import hashlib
    h = hashlib.sha1()
    for k in ("U", "r"):
        if k in state:
            h.update(k.encode())
            h.update(np.ascontiguousarray(np.asarray(state[k], np.float32)).tobytes())
    for part in ("A", "B"):
        for lk in sorted(state.get(part, {}), key=lambda s: int(s[1:])):
            for p in sorted(state[part][lk]):
                h.update(f"{part}{lk}{p}".encode())
                h.update(np.ascontiguousarray(np.asarray(state[part][lk][p], np.float32)).tobytes())
    return h.hexdigest()[:16]


def flat_state(state: dict) -> Dict[str, np.ndarray]:
    out = {}
    for k in ("U", "r"):
        if k in state:
            out[k] = np.asarray(state[k], np.float32)
    for part in ("A", "B"):
        for lk in state.get(part, {}):
            for p in state[part][lk]:
                out[f"{part}/{lk}/{p}"] = np.asarray(state[part][lk][p], np.float32)
    return out


def unflat_state(z) -> dict:
    out: dict = {}
    for k in z:
        if k in ("U", "r"):
            out[k] = np.asarray(z[k], np.float32)
        elif k.startswith(("A/", "B/")):
            part, lk, p = k.split("/")
            out.setdefault(part, {}).setdefault(lk, {})[p] = np.asarray(z[k], np.float32)
    return out


# ------------------------------------------------------------------------------------------------------ training
class MemLimit(RuntimeError):
    pass


def train_attn(b, data: Sequence[FM.TrainRow], layers: Sequence[int], projs: Sequence[str], rank: int,
               sched: np.ndarray, lam: float, steps: int, lr: float, qk_lr: float, tok_budget: int, max_rows: int,
               seed: int, eval_fn: Callable[[dict], dict], eval_every: int, pad: int = 0,
               push: Optional[Tuple[np.ndarray, np.ndarray, Sequence[float]]] = None, init_seed: int = 0,
               init_std: float = 0.0, clip: float = 10.0, betas=(0.9, 0.98), mem_limit_gb: float = 0.0,
               log: Callable = print) -> dict:
    """Item 5's trainer (fu_mlx.train_pushes: AMSGrad, betas (0.9, 0.98), global-norm clip 10, the same row
    sampling / batch packing / KL reference / checkpointing) on rank-`rank` deltas of `projs` at `layers` (+ item 5's
    pushes when `push` = (U0, r0, hn), rows of U0 / r0 / hn IN THE ORDER OF `layers` as given (item 3(c)'s rank
    order; review rev 1, M2): U rows renormalised, r clamped >= 0, lr `lr`). Factor lr = `qk_lr`. The clip is applied
    PER GROUP (pushes U, r as item 5 does; factors separately), so the push updates see item 5's clipping. B starts
    at 0, so step 0 is item 5's start (push) or nosteer (no push). The graph starts at h_{L0-1} (L0 = min layer).
    Peak memory above mem_limit_gb raises MemLimit (QK_MEM_FAIL); the peak is reset after each checkpoint eval."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten
    push_layers = [int(l) for l in layers]               # given order: row q of U / r / hn belongs to push_layers[q]
    layers = sorted(push_layers)
    L0 = min(layers)
    rng = np.random.default_rng(seed)
    st0 = init_factors(b, layers, projs, rank, init_seed, init_std)
    params: dict = {"A": {lk: {p: mx.array(v) for p, v in d.items()} for lk, d in st0["A"].items()},
                    "B": {lk: {p: mx.array(v) for p, v in d.items()} for lk, d in st0["B"].items()}}
    hn: Sequence[float] = ()
    if push is not None:
        U0, r0, hn = push
        params["U"] = mx.array(np.asarray(U0, np.float32) / np.linalg.norm(U0, axis=1, keepdims=True))
        params["r"] = mx.array(np.asarray(r0, np.float32))
    sites = {l: AttnSite(l, {}, mode="tf", projs=projs) for l in layers}
    keys = [k for k, _ in tree_flatten(params)]
    zeros = lambda: [mx.zeros_like(v) for _, v in tree_flatten(params)]   # noqa: E731
    m_, v_, vmax_ = zeros(), zeros(), zeros()
    is_push = [k.split(".")[0] in ("U", "r") for k in keys]
    lr_of = [lr if ip else qk_lr for ip in is_push]

    def lossf(p, h_in, W, dkt, dtg, akt, lb):
        return qk_loss(mx, b, p, sites, L0, push_layers, hn, h_in, W, dkt, dtg, akt, lb, lam)[0]

    vg = mx.value_and_grad(lossf)
    order: List[int] = []
    hist, best = [], None
    b1, b2 = betas
    wfro = base_fro(b, layers, projs)
    FM.reset_peak()
    max_pk, max_eval_pk = 0.0, 0.0
    with installed(b, sites):
        for step in range(1, steps + 1):
            install(b, sites)                            # (re)attach: nothing may have detached the training sites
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
            set_tf(sites, None)
            h_in = capture_input(b, toks, L0)
            W = mx.array(FM.weight_matrix(rows, list(range(len(rows))), L, sched))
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
                # KL reference from the SAME batch: the unedited, unpushed forward from h_{L0-1}
                Hb = forward_from_attn(b, h_in, L0, {}, None, {})
                zb = FM.head_logits(b.lm, Hb[akt[0], akt[1]]).astype(mx.float32)
                lb = mx.stop_gradient(zb - mx.logsumexp(zb, axis=-1, keepdims=True))
                mx.eval(lb)
                del Hb
            loss, grads = vg(params, h_in, W, dkt, mx.array(np.asarray(dg, np.int32)), akt, lb)
            set_tf(sites, None)
            g = [v for _, v in tree_flatten(grads)]
            gns, scs = {}, {}
            for grp in (True, False):
                sq = [mx.sum(x * x) for x, ip in zip(g, is_push) if ip == grp]
                if sq:
                    gns[grp] = mx.sqrt(sum(sq))
                    scs[grp] = mx.where(gns[grp] > clip, clip / gns[grp], mx.array(1.0))
            gn = mx.sqrt(sum(x * x for x in gns.values()))
            pv = [v for _, v in tree_flatten(params)]
            newp = []
            for q, (p_, g_) in enumerate(zip(pv, g)):
                g_ = g_ * scs[is_push[q]]
                m_[q] = b1 * m_[q] + (1 - b1) * g_
                v_[q] = b2 * v_[q] + (1 - b2) * g_ * g_
                vmax_[q] = mx.maximum(vmax_[q], v_[q])
                newp.append(p_ - lr_of[q] * (m_[q] / (1 - b1 ** step)) / (mx.sqrt(vmax_[q] / (1 - b2 ** step)) + 1e-8))
            params = tree_unflatten(list(zip(keys, newp)))
            if "U" in params:
                params["U"] = params["U"] / mx.sqrt(mx.sum(params["U"] * params["U"], axis=1, keepdims=True))
                params["r"] = mx.maximum(params["r"], 0.0)
            mx.eval(loss, gn, *[v for _, v in tree_flatten(params)], *m_, *v_, *vmax_)
            pk = FM.peak_gb()
            max_pk = max(max_pk, pk)
            if mem_limit_gb and pk > mem_limit_gb:
                raise MemLimit(f"QK_MEM_FAIL train peak {pk:.2f} GB > {mem_limit_gb} GB at step {step} "
                               f"(rows {len(idx)}, length {L}, L0 {L0})")
            del h_in, W, dkt, akt, lb, grads, g
            mx.clear_cache()        # free the step's buffers so the peak check above sees each step, not the cache
            if step % eval_every == 0 or step == steps:
                stn = to_numpy(params)
                ev = eval_fn(stn)
                eval_pk = FM.peak_gb()
                max_eval_pk = max(max_eval_pk, eval_pk)
                if mem_limit_gb and eval_pk > mem_limit_gb:      # rev 3: the checkpoint eval has the same stop line
                    raise MemLimit(f"QK_MEM_FAIL checkpoint-eval peak {eval_pk:.2f} GB > {mem_limit_gb} GB at step "
                                   f"{step}")
                FM.reset_peak()                          # the next step's check sees training, not the TF eval
                row = dict(step=step, train_loss=float(loss.item()), grad_norm=float(gn.item()),
                           grad_norm_factors=float(gns[False].item()) if False in gns else None,
                           grad_norm_push=float(gns[True].item()) if True in gns else None, peak_gb=pk,
                           eval_peak_gb=eval_pk,
                           rel_norm=rel_norms(stn, wfro), **ev)
                if "r" in stn:
                    row["r"] = [float(x) for x in stn["r"]]
                hist.append(row)
                log(f"QK_TRAIN step {step} loss {row['train_loss']:.4f} val_tf {ev.get('tf_score')} "
                    f"max_rel_norm {max(row['rel_norm'].values()) if row['rel_norm'] else 0:.4g} peak {pk:.2f} GB")
                s = ev.get("tf_score")
                if s is not None and (best is None or s > best["tf_score"]):
                    best = dict(step=step, tf_score=float(s), state=stn)
    return dict(history=hist, best=best, final=to_numpy(params), peak_gb=max(max_pk, FM.peak_gb()),
                eval_peak_gb=max_eval_pk)


def to_numpy(params: dict) -> dict:
    out = {k: np.array(params[k]) for k in ("U", "r") if k in params}
    for part in ("A", "B"):
        out[part] = {lk: {p: np.array(v) for p, v in d.items()} for lk, d in params[part].items()}
    return out
