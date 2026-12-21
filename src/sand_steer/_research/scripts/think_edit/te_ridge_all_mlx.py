"""ridge_edit_all MLX pieces: the o_proj edit site (the one module ridge_edit has no hook for), edit installation for
a whole arm, and the block capture pass. Everything else is ridge_edit's (te_ridge_mlx.RidgeDelta, tf_forward_multi,
last_states) or think_edit's (te_mlx taps / gathers), imported.

Why o_proj needs its own hook. In Qwen3 (mlx_vlm models/qwen3/language.py, TransformerBlock.__call__):
    r = self.self_attn(self.input_layernorm(x), mask, cache); h = x + r
    r = self.mlp(self.post_attention_layernorm(h));            out = h + r
and Attention.__call__ ends "output = output.transpose(0, 2, 1, 3).reshape(B, L, -1); return self.o_proj(output)",
o_proj = nn.Linear(n_heads * head_dim, dim) (Qwen3-1.7B: 16 x 128 = 2048 -> 2048). The o_proj output enters the
residual BEFORE the same layer's MLP reads it, so an o_proj edit cannot be moved to the layer-output hook (it would skip
the MLP's response). down_proj's output is the last thing added in the layer, so ridge_edit's layer-output push
(tap on down_proj input + hook at the layer output) IS the weight edit there; o_proj is edited in place instead: a
class swap on that one Linear (the te_mlx._tap_class technique) returns W x + push(x) at the edited positions.

Positions. The o_proj site uses EXACTLY the position policy of its layer's layer-output site (every arm with an o_proj
site at layer l also has the down_proj site at layer l): it reads the intervention installed on layer l's control
  * te_mlx.MaskedEdit (teacher forcing, tf_forward_multi): where(mask, out + push, out) with the same chunk mask;
  * any other Intervention (generation, te_mlx.GenEdit positions "generated"): its own span() for the current forward
    phase (mlx_backend._CURRENT_PHASE): "chunk" -> untouched, "final" -> last column only, "decode" -> every column;
  * no intervention on the layer (prefill below the earliest answer start in tf_forward_multi; any unsteered forward)
    -> untouched.
So o_proj and down_proj of one layer are always edited at the same positions, and a zero edit is bit-exact unedited
(out + 0 and mx.where are exact).
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import te_mlx as M
import te_ridge as RG
import te_ridge_all as RA
import te_ridge_mlx as RM

_O_CLASSES: Dict[type, type] = {}


def _o_class(cls: type) -> type:
    if cls in _O_CLASSES.values():
        return cls
    if cls in _O_CLASSES:
        return _O_CLASSES[cls]

    def __call__(self, x):
        out = cls.__call__(self, x)
        st = self.__dict__.get("_rea")
        if not st:
            return out
        for fn in st["taps"]:
            fn(x)
        if st["edit"] is not None:
            out = st["edit"].apply(out, x)
        return out

    sub = type(f"REAEdited{cls.__name__}", (cls,), {"__call__": __call__})
    _O_CLASSES[cls] = sub
    return sub


def o_proj(b, layer: int):
    return b.layers[layer].self_attn.o_proj


def _state(b, layer: int) -> dict:
    m = o_proj(b, layer)
    m.__class__ = _o_class(type(m))
    st = m.__dict__.get("_rea")
    if st is None:
        st = dict(taps=[], edit=None)
        object.__setattr__(m, "_rea", st)
    return st


class OEdit:
    """push(x) = strength * dW x for the o_proj input x (te_ridge_mlx.RidgeDelta arithmetic with the 'resid' reading,
    i.e. the provider's input is the module input: x.astype(float32) @ V, @ (s U)^T, cast to the output dtype), applied
    at the positions of layer `layer`'s installed intervention (module docstring)."""

    def __init__(self, prov: RM.RidgeDelta, ctl):
        if prov.key != "resid":
            raise ValueError("OEdit needs a RidgeDelta with key 'resid' (it reads its own input)")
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
            return mx.where(iv.mask[..., None], out + self.prov.delta(x), out)
        sp = iv.span(out.shape[1], MB._CURRENT_PHASE)
        if sp is None:
            return out
        if sp == "all" or out.shape[1] == 1:
            return out + self.prov.delta(x)
        if sp == "last":
            return mx.concatenate([out[:, :-1], out[:, -1:] + self.prov.delta(x[:, -1:])], axis=1)
        raise ValueError(f"o_proj edit: position span {sp!r} is not supported")


def add_o_tap(b, layer: int, fn: Callable) -> None:
    _state(b, layer)["taps"].append(fn)


def clear_o(b, layers: Optional[Sequence[int]] = None) -> None:
    """Remove every o_proj tap and edit (the class stays swapped; with no state it calls straight through)."""
    for l in (range(b.num_layers) if layers is None else layers):
        st = o_proj(b, l).__dict__.get("_rea")
        if st:
            st["taps"].clear()
            st["edit"] = None


def arm_providers(arm: str, edits: Dict[int, dict], strength: float):
    """-> (layer-output edits [(layer, RidgeDelta)], o_proj edits {layer: RidgeDelta}) for one row's site edits."""
    lay: List[Tuple[int, Any]] = []
    oed: Dict[int, Any] = {}
    for sid, e in sorted(edits.items()):
        l, mod = RA.site_of(sid, arm)
        if mod == "o":
            oed[l] = RM.RidgeDelta(e, strength, "resid")
        else:
            lay.append((l, RM.RidgeDelta(e, strength, mod)))
    have = {l for l, _ in lay}
    miss = sorted(set(oed) - have)
    if miss:
        raise ValueError(f"o_proj edits at layers {miss} without the layer's own layer-output site (no position policy)")
    return lay, oed


def uninstall(b) -> None:
    M.clear_taps(b)
    clear_o(b)


class Installed:
    """Context manager: o_proj edits installed on entry, every o_proj / down_proj tap and edit removed on exit.
    Down_proj taps are NOT installed here: tf_forward_multi clears down_proj taps after every
    chunk, so down taps are re-installed per forward by tf_forward_multi itself (te_mlx.install_lp); the o_proj state
    is not touched by it and lives for the whole context. Generation installs its down taps itself (rea_gen)."""

    def __init__(self, b, lay, oed):
        self.b, self.lay, self.oed = b, lay, oed

    def __enter__(self):
        clear_o(self.b)
        for l, p in self.oed.items():
            _state(self.b, l)["edit"] = OEdit(p, self.b._control(l))
        return self

    def __exit__(self, *exc):
        uninstall(self.b)
        return False


def last_states(b, arm: str, rows, want, slot, n, edits: Optional[Dict[int, dict]], strength: float, fw: dict):
    """te_ridge_mlx.last_states with a whole arm's edits (layer-output sites + o_proj sites)."""
    if not edits:
        return RM.last_states(b, rows, want, slot, n, fw=fw)
    lay, oed = arm_providers(arm, edits, strength)
    with Installed(b, lay, oed):
        return RM.last_states(b, rows, want, slot, n, edits=lay, fw=fw)


def capture_block(b, rows: Sequence[M.TFRow], want: dict, slot: dict, n: int, arm: str, layers: Sequence[int],
                  top: int, edits: Optional[Dict[int, dict]] = None, fw: Optional[dict] = None
                  ) -> Dict[str, np.ndarray]:
    """One teacher-forced pass (tf_forward_multi; positions >= start edited) with `edits` (the arm's earlier blocks,
    strength 1) installed: bf16 bits (uint16) at the wanted positions, slot order, of
      "o<l>"     o_proj inputs at `layers` (arm downo),
      "down<l>"  down_proj inputs at `layers` (arms down / downo),
      "resid<l>" layer outputs at `layers` (arm resid; captured before any edit at that layer -- none is installed),
      "h<top>"   the top layer's output (the residual's current state).
    arm None = every key kind (the shared unedited block-0 capture)."""
    kinds = {"down", "o", "resid"} if arm is None else ({"down", "o"} if arm == "downo" else {RA.out_kind(arm)})
    if edits and arm is None:
        raise ValueError("capture_block: edits need an arm")
    lay, oed = arm_providers(arm, edits, 1.0) if edits else ([], {})
    out: Dict[str, np.ndarray] = {}
    seen = np.zeros(n, bool)
    O: Dict[int, Any] = {}
    h_layers = sorted(layers) if "resid" in kinds else []
    a_layers = sorted(layers) if "down" in kinds else []

    def put(key, X, q):
        x = RM.to_bits(X)
        out.setdefault(key, np.zeros((n, x.shape[1]), np.uint16))[q] = x

    def ch(idx, s, e, H, A):
        hs = M.chunk_hits(rows, idx, s, e, want)
        if not hs:
            return
        q = np.array([slot[(i, j)] for (_, i, j, _) in hs])
        seen[q] = True
        put(f"h{top}", M.gather(H[top], hs), q)
        for l in h_layers:
            put(f"resid{l}", M.gather(H[l], hs), q)
        for l in a_layers:
            put(f"down{l}", M.gather(A[l], hs), q)
        if "o" in kinds:
            for l in layers:
                put(f"o{l}", M.gather(O[l], hs), q)

    with Installed(b, lay, oed):
        if "o" in kinds:
            for l in layers:
                add_o_tap(b, l, (lambda x, l=l: O.__setitem__(l, x)))
        RM.tf_forward_multi(b, rows, ch, cap_layers=sorted(set(h_layers) | {top}), tap_layers=a_layers, edits=lay,
                            stop_at=top, **(fw or {}))
    if not seen.all():
        raise RuntimeError(f"capture_block: {int((~seen).sum())} wanted positions were never reached")
    return out


def steering_for(arm: str, row: dict):
    """Generation: (layer-output providers {layer: RidgeDelta}, Steering list with te_mlx.GenEdit positions
    "generated", o_proj providers {layer: RidgeDelta})."""
    from steering.interventions import Steering
    lay, oed = arm_providers(arm, row["edits"], row["strength"])
    return dict(lay), [Steering(l, M.GenEdit(provider=p, positions="generated")) for l, p in lay], oed
