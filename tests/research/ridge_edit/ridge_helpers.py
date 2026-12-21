"""Shared CPU test helpers: a tiny random-weight mlx_vlm Qwen3 on MLX's CPU device (the think_edit tests' setup)."""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in (os.path.join(ROOT, "scripts", "think_edit"), os.path.join(ROOT, "scripts", "think")):
    if p not in sys.path:
        sys.path.insert(0, p)

import mlx.core as mx   # noqa: E402

mx.set_default_device(mx.cpu)
import te_mlx as M      # noqa: E402

D, NL, F, V = 32, 3, 48, 64


class Tok:
    pad_token_id = 0
    all_special_ids = [60, 61, 62, 63]

    def convert_tokens_to_ids(self, s):
        return {"<think>": 60, "</think>": 61, "<|im_start|>": 62, "<|im_end|>": 63}.get(s, 1)


def tiny(dtype, seed=0, tied=True, d=None, nl=None, v=None):
    from mlx_vlm.models.qwen3.language import LanguageModel
    from mlx_vlm.models.qwen3.config import ModelConfig
    from steering.backends import mlx_backend as MB
    mx.random.seed(seed)
    d, nl, v = d or D, nl or NL, v or V
    lm = LanguageModel(ModelConfig(model_type="qwen3", hidden_size=d, num_hidden_layers=nl, intermediate_size=F,
                                   num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=v, num_key_value_heads=2,
                                   max_position_embeddings=512, rope_theta=10000.0, head_dim=8,
                                   tie_word_embeddings=tied))
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    b = object.__new__(MB.MLXBackend)
    b.mx, b.lm, b.layers = mx, lm, lm.model.layers
    b.num_layers, b.hidden_size, b._controls, b.segment_log = nl, d, {}, []
    b.tokenizer = Tok()
    return b


def rows_for(rng, n=5, lo=6, hi=20):
    out = []
    for _ in range(n):
        L = int(rng.integers(lo, hi))
        seq = [int(x) for x in rng.integers(1, 59, size=L)]
        st = int(rng.integers(1, L - 3))
        out.append(M.TFRow(seq, st, int(rng.integers(1, L - st - 1))))
    return out


def make_cache(lm):
    from mlx_vlm.models.cache import make_prompt_cache
    return make_prompt_cache(lm)


def full_states(b, seq, layer, ivs=None):
    """One no-cache forward of a single sequence -> output of `layer` (L, D) float32; ivs = {layer: intervention}."""
    from steering.backends import mlx_backend as MB
    st = {}
    b._clear_controls()
    for l, iv in (ivs or {}).items():
        b._control(l).intervention = iv
    b._control(layer).capture = {"store": st, "idx": layer, "stop": True}
    try:
        b.lm(mx.array([seq]))
    except MB._StopForward:
        pass
    finally:
        b._clear_controls()
    return np.array(st[layer][0].astype(mx.float32))
