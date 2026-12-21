"""onpolicy_v MLX pieces: the v_proj edit site, the o_proj comparison site (ridge_edit_all's OEdit, reused), the z_h
capture (explicit attention probabilities, edited positions only), vectorised J-lens coefficients, teacher-forced
states / generation with a site edit installed. Everything else is imported (te_mlx, te_ridge_mlx, te_ridge_all_mlx).

v_proj site. In Qwen3 (mlx_vlm models/qwen3/language.py, Attention.__call__):
    queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)        # x = input_layernorm(h)
    values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)     # no norm, no RoPE, no bias
    keys, values = cache.update_and_fetch(keys, values)                           # V is cached AFTER v_proj
so an edit inside v_proj is what every later position (and every later decode step) reads. The site is a class swap
on that one Linear (te_mlx._tap_class technique, as ridge_edit_all's o_proj site): out = W x + push(x) at the edited
positions, push(x) = s (x.float32 @ V) @ U^T cast to the output dtype (te_ridge_mlx.RidgeDelta's factor arithmetic).

Positions. Exactly ridge_edit_all's o_proj rule (te_ridge_all_mlx.OEdit): the site reads the intervention installed on
its layer's control. A V-only arm has no layer-output edit, so every edited layer carries a ZERO layer-output edit
(Carrier: h + 0, bit-exact) whose only job is to publish the position policy:
  * teacher forcing (te_ridge_mlx.tf_forward_multi): te_mlx.MaskedEdit with the chunk mask (positions >= the row's
    answer start) -> where(mask, out + push, out);
  * generation (te_mlx.GenEdit, positions "generated"): its span() for the forward phase (mlx_backend._CURRENT_PHASE):
    chunk -> untouched, final -> last column only (the last prompt token), decode -> every column;
  * no intervention (prefill below the earliest start; unsteered forwards) -> untouched.
Generation's "generated" positions (last prompt token + every generated token) are exactly the teacher-forced
positions >= start, so the cached edited values agree between the fit (z_h over s >= start) and the apply.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import te_mlx as M
import te_ridge_all_mlx as RAM
import te_ridge_mlx as RM

SITES = ("down", "v", "vdown", "o")    # rev 4: down = onpolicy_edit's jlp site (MLP), vdown = V + MLP in one LP
SID_V = 1000                           # vdown rows key their V edits by 1000 + layer (the down edits by the layer)


# ------------------------------------------------------------------------------------------------------- modules
def attn(b, layer: int):
    return b.layers[layer].self_attn


def check_attn(b, layer: int) -> None:
    """The site code assumes mlx_vlm's qwen3 Attention with plain (unquantized) projections; anything else fails
    loudly instead of being edited silently wrong."""
    a = attn(b, layer)
    for k in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "rope", "scale", "n_heads", "n_kv_heads"):
        if not hasattr(a, k):
            raise RuntimeError(f"layer {layer}: attention lacks {k!r} (onpolicy_v supports mlx_vlm qwen3 attention)")
    for k in ("v_proj", "o_proj"):
        m = getattr(a, k)
        if "scales" in m or not hasattr(m, "weight") or "bias" in m:
            raise RuntimeError(f"layer {layer}: {k} is not a plain bias-free Linear (quantized?)")


def dims(b, layer: int = 0) -> dict:
    """n_heads, n_kv, head_dim, Dm (v_proj input width), D (residual width) of one layer."""
    a = attn(b, layer)
    W = a.v_proj.weight
    n_kv = int(a.n_kv_heads)
    return dict(n_heads=int(a.n_heads), n_kv=n_kv, hd=int(W.shape[0]) // n_kv, Dm=int(W.shape[1]),
                D=int(a.o_proj.weight.shape[0]), o_in=int(a.o_proj.weight.shape[1]))


def wo_f32(b, layer: int) -> np.ndarray:
    import mlx.core as mx
    return np.array(attn(b, layer).o_proj.weight.astype(mx.float32))


# ---------------------------------------------------------------------------------------------------- providers
class Carrier:
    """Zero layer-output edit: carries the position policy of its layer (MaskedEdit mask / GenEdit span) to the
    v_proj / o_proj site. h + 0 (and where(mask, h + 0, h)) is bit-exact."""
    needs_tap = False

    def delta(self, h):
        import mlx.core as mx
        return mx.zeros_like(h)


class VDelta:
    """push(x) = strength * dW_v x for the v_proj input x; dW_v = factors U (n_kv*hd, r), V (Dm, r) or dense W
    (n_kv*hd, Dm). Arithmetic as te_ridge_mlx.RidgeDelta: x.astype(float32) @ V (or W^T), then @ (s U)^T, cast to the
    output dtype."""

    def __init__(self, edit: dict, strength: float = 1.0):
        self.strength = float(strength)
        self.kind = edit["kind"]
        if self.kind == "dense":
            self.WT = (np.asarray(edit["W"], np.float32).T * np.float32(self.strength)).astype(np.float32)
        else:
            self.V = np.asarray(edit["V"], np.float32)
            self.UsT = np.ascontiguousarray((np.asarray(edit["U"], np.float32) * np.float32(self.strength)).T)
        self._dev: Dict[str, Any] = {}

    def _arrays(self):
        import mlx.core as mx
        if not self._dev:
            if self.kind == "dense":
                self._dev["WT"] = mx.array(self.WT)
            else:
                self._dev["V"], self._dev["UsT"] = mx.array(self.V), mx.array(self.UsT)
        return self._dev

    def delta(self, x, dtype=None):
        import mlx.core as mx
        d = self._arrays()
        xf = x.astype(mx.float32)
        out = xf @ d["WT"] if self.kind == "dense" else (xf @ d["V"]) @ d["UsT"]
        return out.astype(dtype if dtype is not None else x.dtype)


class SiteEdit:
    """push applied to a projection's output at the positions of layer `ctl`'s installed intervention
    (te_ridge_all_mlx.OEdit's rule, see the module docstring). prov.delta(x, dtype) gives the push for input x."""

    def __init__(self, prov, ctl):
        self.prov, self.ctl = prov, ctl

    def apply(self, out, x):
        import mlx.core as mx
        from steering.backends import mlx_backend as MB
        iv = self.ctl.intervention
        if iv is None:
            return out
        if isinstance(iv, M.MaskedEdit):
            if iv.mask is None:
                return out
            return mx.where(iv.mask[..., None], out + self.prov.delta(x, out.dtype), out)
        sp = iv.span(out.shape[1], MB._CURRENT_PHASE)
        if sp is None:
            return out
        if sp == "all" or out.shape[1] == 1:
            return out + self.prov.delta(x, out.dtype)
        if sp == "last":
            return mx.concatenate([out[:, :-1], out[:, -1:] + self.prov.delta(x[:, -1:], out.dtype)], axis=1)
        raise ValueError(f"v_proj edit: position span {sp!r} is not supported")


_V_CLASSES: Dict[type, type] = {}


def _v_class(cls: type) -> type:
    if cls in _V_CLASSES.values():
        return cls
    if cls in _V_CLASSES:
        return _V_CLASSES[cls]

    def __call__(self, x):
        out = cls.__call__(self, x)
        st = self.__dict__.get("_opv")
        if not st:
            return out
        for fn in st["taps"]:
            fn(x)
        if st["edit"] is not None:
            out = st["edit"].apply(out, x)
        return out

    sub = type(f"OPVEdited{cls.__name__}", (cls,), {"__call__": __call__})
    _V_CLASSES[cls] = sub
    return sub


def _v_state(b, layer: int) -> dict:
    m = attn(b, layer).v_proj
    m.__class__ = _v_class(type(m))
    st = m.__dict__.get("_opv")
    if st is None:
        st = dict(taps=[], edit=None)
        object.__setattr__(m, "_opv", st)
    return st


def clear_v(b, layers: Optional[Sequence[int]] = None) -> None:
    for l in (range(b.num_layers) if layers is None else layers):
        st = attn(b, l).v_proj.__dict__.get("_opv")
        if st:
            st["taps"].clear()
            st["edit"] = None


class _ODelta:
    """o_proj push with SiteEdit's signature: RidgeDelta(key 'resid') reads its own input (the o_proj input)."""

    def __init__(self, edit: dict, strength: float):
        self.p = RM.RidgeDelta(edit, strength, "resid")

    def delta(self, x, dtype=None):
        d = self.p.delta(x)                           # RidgeDelta casts to x.dtype (= the o_proj output dtype)
        return d if dtype is None else d.astype(dtype)


class Bundle:
    """One row's providers by site: lay {layer: te_ridge_mlx.RidgeDelta 'down'} (layer-output edits, the jlp site),
    v {layer: VDelta}, o {layer: _ODelta}."""

    def __init__(self, lay=None, v=None, o=None):
        self.lay, self.v, self.o = dict(lay or {}), dict(v or {}), dict(o or {})

    @property
    def layers(self) -> List[int]:
        return sorted(set(self.lay) | set(self.v) | set(self.o))

    def carriers(self):
        """[(layer, provider)] for tf_forward_multi: the layer-output edit where there is one, else a zero Carrier
        (it publishes the layer's position policy to the v_proj / o_proj site)."""
        return [(l, self.lay.get(l) or Carrier()) for l in self.layers]

    def steering(self):
        from steering.interventions import Steering
        return [Steering(l, M.GenEdit(provider=p, positions="generated")) for l, p in self.carriers()]


def providers(site: str, edits: Optional[Dict[int, dict]], strength: float) -> Bundle:
    """Edit dict of a row (keys = layers; for vdown the V edits under SID_V + layer) -> Bundle."""
    if site not in SITES:
        raise ValueError(f"site {site!r} not in {SITES}")
    bd = Bundle()
    for sid, e in sorted((edits or {}).items()):
        sid = int(sid)
        if site == "down" or (site == "vdown" and sid < SID_V):
            bd.lay[sid] = RM.RidgeDelta(e, strength, "down")
        elif site in ("v", "vdown"):
            bd.v[sid % SID_V] = VDelta(e, strength)
        else:
            bd.o[sid] = _ODelta(e, strength)
    return bd


def uninstall(b) -> None:
    clear_v(b)
    RAM.clear_o(b)
    clear_z(b)
    M.clear_taps(b)


class Installed:
    """Context: site edits installed at their projection (v_proj class swap, or the o_proj class swap of
    te_ridge_all_mlx with its state reused), every site/tap/capture state removed on exit. .carriers = the zero
    layer-output edits [(layer, Carrier)] the caller passes to tf_forward_multi (edits=) or turns into GenEdit
    steering; they carry the position policy."""

    def __init__(self, b, site: str, provs):
        self.b, self.site = b, site
        self.bd = provs if isinstance(provs, Bundle) else (Bundle(v=provs) if site == "v" else Bundle(o=provs))
        self.carriers = self.bd.carriers()

    def __enter__(self):
        if self.b.__dict__.get("_opv_installed"):
            raise RuntimeError("te_opv_mlx.Installed: nested installation (the inner exit would remove the outer edit)")
        uninstall(self.b)
        self.b.__dict__["_opv_installed"] = True
        for l, p in self.bd.v.items():
            _v_state(self.b, l)["edit"] = SiteEdit(p, self.b._control(int(l)))
        for l, p in self.bd.o.items():
            RAM._state(self.b, l)["edit"] = SiteEdit(p, self.b._control(int(l)))
        RM.install_taps(self.b, self.bd.lay)          # generation (teacher forcing re-installs them per chunk)
        return self

    def __exit__(self, *exc):
        uninstall(self.b)
        self.b.__dict__["_opv_installed"] = False
        return False


def _not_installed(b, what: str) -> None:
    if b.__dict__.get("_opv_installed"):
        raise RuntimeError(f"te_opv_mlx.{what}: called inside Installed (it would remove the installed edit)")


def last_states(b, rows, want, slot, n, site: str, edits: Optional[Dict[int, dict]], strength: float, fw: dict):
    """te_ridge_mlx.last_states with a site edit installed (positions >= start, via the carriers)."""
    if not edits:
        return RM.last_states(b, rows, want, slot, n, fw=fw)
    with Installed(b, site, providers(site, edits, strength)) as ins:
        return RM.last_states(b, rows, want, slot, n, edits=ins.carriers, fw=fw)


def attn_out(b, rows, want, slot, n, layer: int, site: str = "v", edits: Optional[Dict[int, dict]] = None,
             strength: float = 1.0, fw: Optional[dict] = None) -> np.ndarray:
    """The o_proj OUTPUT (= the attention output added to the residual) of `layer` at the wanted positions (slot
    order, float32 (n, D)), with a site edit installed (positions >= start); the forward stops after `layer`. For
    parity checks: predicted vs actual push (gpu_check c3, tests). An o-site edit at `layer` is included in the
    captured output (the capture wraps it)."""
    import mlx.core as mx
    D = int(attn(b, layer).o_proj.weight.shape[0])
    got = np.zeros((n, D), np.float32)
    seen = np.zeros(n, bool)
    caps: Dict[str, Any] = {}

    class _Cap:
        def __init__(self, inner):
            self.inner = inner

        def apply(self, out, x):
            out = self.inner.apply(out, x) if self.inner is not None else out
            caps["o"] = out
            return out
    provs = providers(site, edits, strength) if edits else Bundle()
    with Installed(b, site, provs) as ins:
        st = RAM._state(b, layer)
        st["edit"] = _Cap(st["edit"])
        carriers = ins.carriers if any(l == layer for l, _ in ins.carriers) else ins.carriers + [(layer, Carrier())]

        def ch(idx, s, e, Hs, A):
            hs = M.chunk_hits(rows, idx, s, e, want)
            if hs:
                X = M.gather(caps["o"], hs).astype(mx.float32)
                mx.eval(X)
                q = np.array([slot[(i, j)] for (_, i, j, _) in hs])
                got[q] = np.array(X)
                seen[q] = True
        RM.tf_forward_multi(b, rows, ch, edits=carriers, stop_at=max([layer] + [l for l, _ in carriers]),
                            **(fw or {}))
    if not seen.all():
        raise RuntimeError("attn_out: a wanted position was not reached")
    return got


def layer_push(b, rows, want, slot, n, layer: int, site: str, edit: dict, o0: np.ndarray, fw: dict) -> float:
    """mean_t ||attention push|| of one layer's site edit alone at the wanted positions (o0 = unedited attn_out);
    site 'v' or 'o'."""
    o1 = attn_out(b, rows, want, slot, n, layer, site, {layer: edit}, 1.0, fw)
    return float(np.mean(np.linalg.norm(o1.astype(np.float64) - o0, axis=1)))


def calibrate_layers(b, rows, want, slot, n, site: str, pick: Dict[int, dict], ctrl: Dict[int, dict], fw: dict,
                     base: Optional[Dict[int, np.ndarray]] = None, pick_push: Optional[Dict[int, float]] = None):
    """Rescale every layer of a random control so that its REALISED attention push (mean over the wanted positions,
    that layer's edit alone) equals the pick's (rev 3, audit M1). Exact for a V or o edit: the attention push of a
    single-layer site edit is linear in V. -> (scaled control edits, {layer: dict(pick, before, factor)}); `base` /
    `pick_push` caches across controls."""
    base = {} if base is None else base
    pick_push = {} if pick_push is None else pick_push
    out, info = {}, {}
    for l in sorted(ctrl):
        if l not in base:
            base[l] = attn_out(b, rows, want, slot, n, l, fw=fw).astype(np.float64)
        if l not in pick_push:
            pick_push[l] = layer_push(b, rows, want, slot, n, l, site, pick[l], base[l], fw)
        before = layer_push(b, rows, want, slot, n, l, site, ctrl[l], base[l], fw)
        f = pick_push[l] / before if before > 0 else 1.0
        out[l] = dict(ctrl[l], V=(np.asarray(ctrl[l]["V"], np.float64) * f).astype(np.float32))
        info[str(l)] = dict(pick=pick_push[l], before=before, factor=float(f))
    return out, info


class WeightEdit:
    """Reference form for parity tests / GPU check c3: v_proj.weight += s * dW_v for the whole forward (every
    position), restored on exit. Equals the tap form when every position is edited (rows with start 0)."""

    def __init__(self, b, layer: int, edit: dict, strength: float = 1.0):
        self.b, self.l, self.e, self.s = b, int(layer), edit, float(strength)

    def __enter__(self):
        import mlx.core as mx
        lin = attn(self.b, self.l).v_proj
        self.W0 = lin.weight
        dW = (np.asarray(self.e["U"], np.float64) @ np.asarray(self.e["V"], np.float64).T if self.e["kind"] ==
              "factors" else np.asarray(self.e["W"], np.float64)) * self.s
        lin.weight = (self.W0.astype(mx.float32) + mx.array(dW.astype(np.float32))).astype(self.W0.dtype)
        return self

    def __exit__(self, *exc):
        attn(self.b, self.l).v_proj.weight = self.W0
        return False


# ------------------------------------------------------------------------------------------------------ z capture
_A_CLASSES: Dict[type, type] = {}


def _mask5(mask):
    """An attention mask array (L, S) / (B, 1, L, S) -> broadcastable to (B, n_kv, rep, L, S)."""
    import mlx.core as mx
    m = mask
    if m.ndim == 4:
        m = mx.expand_dims(m, 2)
    return m


def _z_step(mod, st: dict, x, mask, cache, off: int, emask) -> None:
    """z_h(t) = sum_{s >= start, s <= t} a_h(t, s) x~(s) for every query head of this chunk (float32, (B, L, H, Dm)),
    with a_h = softmax(q_h k^T * scale + causal) over ALL cached keys (prompt included: the normaliser) and x~ the v_proj
    input history of this batch restricted to edited positions (emask = the carrier's chunk mask)."""
    import mlx.core as mx
    B, L, _ = x.shape
    if st.get("cache") is not cache:                       # a new teacher-forced batch (fresh KV cache)
        st.update(cache=cache, X=None, h0=off)
    have = 0 if st["X"] is None else int(st["X"].shape[1])
    if off != st["h0"] + have:
        raise RuntimeError(f"z capture: chunk at {off} does not follow the captured history ({st['h0']} + {have})")
    xm = mx.where(emask[..., None], x, mx.zeros_like(x))
    st["X"] = xm if st["X"] is None else mx.concatenate([st["X"], xm], axis=1)
    nh, nkv = int(mod.n_heads), int(mod.n_kv_heads)
    rep = nh // nkv
    q = mod.q_norm(mod.q_proj(x).reshape(B, L, nh, -1)).transpose(0, 2, 1, 3)
    q = mod.rope(q, offset=off)
    k_all = cache.state[0]
    S = int(k_all.shape[2])
    if S != off + L:
        raise RuntimeError(f"z capture: cache holds {S} keys, expected {off} + {L}")
    hd = int(q.shape[-1])
    qf = q.astype(mx.float32).reshape(B, nkv, rep, L, hd)
    kf = mx.expand_dims(k_all.astype(mx.float32), 2)                       # (B, nkv, 1, S, hd)
    sc = (qf * mod.scale) @ kf.swapaxes(-1, -2)                             # (B, nkv, rep, L, S)
    allowed = mx.arange(S)[None, :] <= (off + mx.arange(L))[:, None]       # causal (L, S)
    if isinstance(mask, mx.array):
        m5 = _mask5(mask)
        if m5.dtype == mx.bool_:
            allowed = allowed & m5
        else:
            sc = sc + m5.astype(mx.float32)
    sc = mx.where(allowed, sc, mx.array(-np.inf, mx.float32))
    p = mx.softmax(sc, axis=-1, precise=True)[..., st["h0"]:]              # only s >= h0 can be edited
    Xf = st["X"].astype(mx.float32)[:, None, None]                         # (B, 1, 1, S - h0, Dm)
    z = (p @ Xf).reshape(B, nh, L, -1).transpose(0, 2, 1, 3)               # (B, L, H, Dm)
    st["store"][st["layer"]] = z


def _attn_class(cls: type) -> type:
    if cls in _A_CLASSES.values():
        return cls
    if cls in _A_CLASSES:
        return _A_CLASSES[cls]

    def __call__(self, x, mask=None, cache=None):
        st = self.__dict__.get("_opv_z")
        iv = st["ctl"].intervention if st else None
        if not st or not isinstance(iv, M.MaskedEdit) or iv.mask is None:
            return cls.__call__(self, x, mask, cache)
        if cache is None:
            raise RuntimeError("z capture needs the KV cache (te_ridge_mlx.tf_forward_multi)")
        off = int(cache.offset)
        out = cls.__call__(self, x, mask, cache)                           # the forward itself is untouched
        _z_step(self, st, x, mask, cache, off, iv.mask)
        return out

    sub = type(f"OPVZ{cls.__name__}", (cls,), {"__call__": __call__})
    _A_CLASSES[cls] = sub
    return sub


def clear_z(b) -> None:
    for l in range(b.num_layers):
        a = attn(b, l)
        if a.__dict__.get("_opv_z") is not None:
            object.__setattr__(a, "_opv_z", None)


def capture_z(b, rows: Sequence[M.TFRow], want: dict, slot: dict, n: int, layers: Sequence[int],
              coef: Optional[Dict[int, np.ndarray]] = None, fw: Optional[dict] = None) -> Dict[str, np.ndarray]:
    """One teacher-forced pass on the UNEDITED model (zero carriers only, stopping after the top layer), z_h at the
    wanted positions (slot order) of every layer in `layers`:
      coef None   -> "z<l>": float32 (n, H * Dm), every query head's z (tests / checks);
      coef {l: c} -> "z<l>": bf16 bits (n, n_kv * Dm) of the LP rows R_g = sum_{h in g} c_h z_h, c (n, H) float32 in
                     slot order (combined on device, so only n_kv * Dm values per position leave it).
    Loud failure on an unreached position."""
    import mlx.core as mx
    _not_installed(b, "capture_z")
    ls = sorted(set(int(l) for l in layers))
    for l in ls:
        check_attn(b, l)
    dm = dims(b, ls[0])
    H, G, Dm = dm["n_heads"], dm["n_kv"], dm["Dm"]
    out: Dict[str, np.ndarray] = {}
    seen = np.zeros(n, bool)
    store: Dict[int, Any] = {}
    carriers = [(l, Carrier()) for l in ls]

    def ch(idx, s, e, Hs, A):
        hs = M.chunk_hits(rows, idx, s, e, want)
        if hs:
            q = np.array([slot[(i, j)] for (_, i, j, _) in hs])
            seen[q] = True
            for l in ls:
                Z = store[l]
                X = M.gather(Z.reshape(Z.shape[0], Z.shape[1], H * Dm), hs)            # (nh, H * Dm) float32
                if coef is None:
                    mx.eval(X)
                    out.setdefault(f"z{l}", np.zeros((n, H * Dm), np.float32))[q] = np.array(X)
                else:
                    cq = mx.array(np.asarray(coef[l], np.float32)[q])                    # (nh, H)
                    R = (X.reshape(len(q), H, Dm) * cq[..., None]).reshape(len(q), G, H // G, Dm).sum(2)
                    x = RM.to_bits(R.reshape(len(q), G * Dm))
                    out.setdefault(f"z{l}", np.zeros((n, G * Dm), np.uint16))[q] = x
        store.clear()
        end = max(rows[i].start + rows[i].n for i in idx)
        for l in ls:
            st = attn(b, l).__dict__["_opv_z"]
            if e >= end:                    # the batch is done: release its KV cache and history now (review s-f 4)
                st.update(cache=None, X=None)
            else:
                mx.eval(st["X"])            # keep the lazy history graph short

    uninstall(b)
    try:
        for l in ls:
            a = attn(b, l)
            a.__class__ = _attn_class(type(a))
            object.__setattr__(a, "_opv_z", dict(ctl=b._control(l), layer=l, store=store, cache=None, X=None, h0=0))
        RM.tf_forward_multi(b, rows, ch, edits=carriers, stop_at=max(ls), **(fw or {}))
    finally:
        uninstall(b)
    if not seen.all():
        raise RuntimeError(f"capture_z: {int((~seen).sum())} wanted positions were never reached")
    return out


def capture_o(b, rows: Sequence[M.TFRow], want: dict, slot: dict, n: int, layers: Sequence[int],
              fw: Optional[dict] = None) -> Dict[str, np.ndarray]:
    """bf16 bits "o<l>" of the o_proj inputs at the wanted positions (unedited model, stops after the top layer)."""
    _not_installed(b, "capture_o")
    ls = sorted(set(int(l) for l in layers))
    out: Dict[str, np.ndarray] = {}
    seen = np.zeros(n, bool)
    O: Dict[int, Any] = {}

    def ch(idx, s, e, Hs, A):
        hs = M.chunk_hits(rows, idx, s, e, want)
        if hs:
            q = np.array([slot[(i, j)] for (_, i, j, _) in hs])
            seen[q] = True
            for l in ls:
                x = RM.to_bits(M.gather(O[l], hs))
                out.setdefault(f"o{l}", np.zeros((n, x.shape[1]), np.uint16))[q] = x
        O.clear()

    uninstall(b)
    try:
        for l in ls:
            RAM.add_o_tap(b, l, (lambda x, l=l: O.__setitem__(l, x)))
        RM.tf_forward_multi(b, rows, ch, stop_at=max(ls), **(fw or {}))
    finally:
        uninstall(b)
    if not seen.all():
        raise RuntimeError(f"capture_o: {int((~seen).sum())} wanted positions were never reached")
    return out


# ------------------------------------------------------------------------------------------------ J-lens coefficients
def lens_coef_dirs(lm, J, H, dirs: np.ndarray, a_ids, b_ids, orient: str, chunk: int = 1024) -> np.ndarray:
    """te_mlx.lens_margin_change for several fixed displacement directions at once: H (P, D) mx states, dirs (k, D)
    -> (P, k) float64, column i = lens_margin_change(lm, J, H, broadcast(dirs[i]), a_ids, b_ids, orient) (the same
    formula, radial term included; the function is linear in dH)."""
    import mlx.core as mx
    norm, _, _, _ = M.head_parts(lm)
    eps = float(getattr(norm, "eps", 1e-6))
    Jf = J.astype(mx.float32) if isinstance(J, mx.array) else mx.array(np.asarray(J, np.float32))
    dX = M.apply_J(mx, Jf, mx.array(np.asarray(dirs, np.float32)), orient)            # (k, D)
    P = int(H.shape[0])
    out = []
    a_ids, b_ids = np.asarray(a_ids), np.asarray(b_ids)
    for s in range(0, P, chunk):
        e = min(P, s + chunk)
        Hf = H[s:e].astype(mx.float32)
        JH = M.apply_J(mx, Jf, Hf, orient)
        Dm = JH.shape[-1]
        rms = mx.sqrt(mx.mean(JH * JH, axis=-1) + eps)
        w = M.lens_grad_rows(lm, a_ids[s:e], b_ids[s:e])
        num = w @ dX.T - (mx.sum(w * JH, axis=-1) / (Dm * rms * rms))[:, None] * (JH @ dX.T)
        c = num / rms[:, None]
        mx.eval(c)
        out.append(np.array(c).astype(np.float64))
    return np.concatenate(out) if out else np.zeros((0, len(dirs)))


# --------------------------------------------------------------------------------------------------- generation
def steering_for(site: str, row: dict):
    """Generation: (Bundle, Steering list: te_mlx.GenEdit positions "generated" with the layer-output edit or a zero
    carrier at every edited layer). Install the Bundle with Installed (it also installs the down_proj taps)."""
    bd = providers(site, row["edits"], row["strength"])
    return bd, bd.steering()
