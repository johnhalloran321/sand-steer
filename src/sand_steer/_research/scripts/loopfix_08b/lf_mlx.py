"""loopfix_08b MLX layer: the edited-weights OVERLAY (applied in memory at load; the snapshot files are never written)
and the teacher-forced captures (down_proj input h and decoder-layer output resid at layers 15 / 19).

Overlay kinds (lf_core.save_overlay):
  rank1  down_proj.weight <- bf16(W0 + u v^T)  (his edits.write / model.rank1_edit). At token t the layer's write
         changes by (v . h_t) u, exactly (in real arithmetic); bf16 rounding of the stored weight as his checkpoints.
  bias   down_proj -> BiasDown(down_proj, vec): MLP output + vec (bf16), every position. His steering plugin
         (src/wslp/eval/steer.py) adds the vector to Qwen3_5DecoderLayer's hidden_states = the MLP output before the
         residual add, in the layer's dtype: the same quantity.
  replace  (rev 3) down_proj.weight <- the released edit's bf16 tensor, bit for bit (float32 holds every bf16 value
         exactly, so f32 -> bf16 is lossless); the layout is [out, in] in both HF and MLX.
All live INSIDE the MLP, so SAND's own residual pushes (MLXBackend._control on decoder-layer outputs) are unaffected.
Qwen3.5 in mlx_vlm 0.8.0: Qwen3_5MLP.__call__ = down_proj(swiglu(gate_proj(x), up_proj(x))) (qwen3_5/language.py
1097-1105); Qwen3_5DecoderLayer returns h + mlp(post_attention_layernorm(h)) (1291-1292).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

import lf_core as LC


def _nn():
    import mlx.nn as nn
    return nn


def make_bias_down():
    nn = _nn()

    class BiasDown(nn.Module):
        def __init__(self, inner, vec):
            super().__init__()
            self.inner = inner
            self.lf_bias = vec

        def __call__(self, x):
            return self.inner(x) + self.lf_bias
    return BiasDown


def make_cap_down():
    nn = _nn()

    class CapDown(nn.Module):
        def __init__(self, inner, store, key):
            super().__init__()
            self.inner = inner
            object.__setattr__(self, "_lf_store", store)
            object.__setattr__(self, "_lf_key", key)

        def __call__(self, x):
            self._lf_store[self._lf_key] = x
            return self.inner(x)
    return CapDown


def mlp_of(layers, L: int):
    return layers[int(L)].mlp


class OverlayManager:
    """Applies one overlay at a time to decoder layers (a list of mlx_vlm layers, e.g. MLXBackend.layers); clear()
    restores the exact original arrays / modules (bit-identical to never applying)."""

    def __init__(self, layers):
        import mlx.core as mx
        self.mx = mx
        self.layers = layers
        self.w0 = {}            # L -> original weight array (rank1)
        self.mod0 = {}          # L -> original down_proj module (bias)
        self.current: Optional[dict] = None

    def clear(self):
        for L, w in self.w0.items():
            mlp_of(self.layers, L).down_proj.weight = w
        for L, m in self.mod0.items():
            mlp_of(self.layers, L).down_proj = m
        self.w0, self.mod0, self.current = {}, {}, None

    def apply(self, ov: Optional[dict]):
        mx = self.mx
        self.clear()
        if ov is None:
            return
        for L, x in ov["layers"].items():
            mlp = mlp_of(self.layers, L)
            if ov["kind"] == "rank1":
                W = mlp.down_proj.weight
                self.w0[int(L)] = W
                W0 = np.array(W.astype(mx.float32))
                new = mx.array(LC.rank1_weight(W0, x[0], x[1])).astype(W.dtype)
                mlp.down_proj.weight = new
            elif ov["kind"] == "replace":           # rev 3: the released edit's exact bf16 tensor (lf_astra)
                W = mlp.down_proj.weight
                if W.dtype != mx.bfloat16 or tuple(W.shape) != tuple(np.shape(x)):
                    raise ValueError(f"LOOPFIX_FAIL replace L{L}: model {W.dtype} {tuple(W.shape)} vs {np.shape(x)}")
                self.w0[int(L)] = W
                mlp.down_proj.weight = mx.array(LC.bf16_bits_to_f32(x)).astype(mx.bfloat16)   # exact (bf16 values)
            elif ov["kind"] == "bias":
                orig = mlp.down_proj
                self.mod0[int(L)] = orig
                dt = orig.weight.dtype
                mlp.down_proj = make_bias_down()(orig, mx.array(np.asarray(x, np.float32)).astype(dt))
            else:
                raise ValueError(f"LOOPFIX_FAIL overlay kind {ov['kind']}")
        mx.eval([mlp_of(self.layers, L).parameters() for L in ov["layers"]])
        self.current = ov


def capture(b, ids: Sequence[int], positions: Sequence[int], layers: Sequence[int] = LC.LAYERS,
            chunk: int = 2048) -> Dict[int, Dict[str, np.ndarray]]:
    """Teacher-forced forward of `ids` (batch 1, chunked prefill with a prompt cache, the MLXBackend._prefill_cache
    path) recording, at the absolute `positions` (in the order given), the down_proj input h and the decoder-layer
    output resid at each layer (his collect.py / model.capture: forward_pre_hook on mlp.down_proj, forward_hook on the
    layer), stored float16 as his cache. The model must carry no overlay."""
    mx = b.mx
    from mlx_vlm.models.cache import make_prompt_cache
    pos = np.asarray(positions, np.int64)
    order = np.argsort(pos, kind="stable")
    sp = pos[order]
    b._clear_controls()
    hs: Dict[int, object] = {}
    rs: Dict[int, object] = {}
    CapDown = make_cap_down()
    saved = {}
    for L in layers:
        mlp = mlp_of(b.layers, L)
        saved[L] = mlp.down_proj
        mlp.down_proj = CapDown(saved[L], hs, int(L))
        b._control(int(L)).capture = {"store": rs, "idx": int(L), "stop": False}
    outH = {L: [] for L in layers}
    outR = {L: [] for L in layers}
    try:
        cache = make_prompt_cache(b.lm)
        x = np.asarray(ids, np.int32)
        for s in range(0, len(x), chunk):
            e = min(s + chunk, len(x))
            b.lm(mx.array(x[None, s:e]), cache=cache, logits_to_keep=1)
            sel = sp[(sp >= s) & (sp < e)] - s
            if len(sel):
                ia = mx.array(sel.astype(np.int32))
                for L in layers:
                    outH[L].append(np.array(hs[L][0][ia].astype(mx.float32)).astype(np.float16))
                    outR[L].append(np.array(rs[L][0][ia].astype(mx.float32)).astype(np.float16))
            mx.eval([c.state for c in cache])
            hs.clear()
            rs.clear()
    finally:
        for L in layers:
            mlp_of(b.layers, L).down_proj = saved[L]
        b._clear_controls()
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    res = {}
    for L in layers:
        H = np.concatenate(outH[L]) if outH[L] else np.zeros((0, 0), np.float16)
        R = np.concatenate(outR[L]) if outR[L] else np.zeros((0, 0), np.float16)
        res[int(L)] = dict(h=H[inv], resid=R[inv])
    return res


def final_logits(b, ids: Sequence[int]) -> np.ndarray:
    """Next-token logits after `ids` (prefill ids[:-1], one forward of the last token), float32."""
    mx = b.mx
    cache = b._prefill_cache(list(ids[:-1]))
    out = b.lm(mx.array([[int(ids[-1])]]), cache=cache)
    logits = getattr(out, "logits", out)
    return np.array(logits[0, -1].astype(mx.float32))
