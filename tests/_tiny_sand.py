"""Tiny random-weight mlx_vlm Qwen3 / Llama behind a bare MLXBackend, and a SAND Setup over it (MLX on CPU)."""
from __future__ import annotations

import numpy as np

from sand_steer import _research

_research.activate()
import mlx.core as mx  # noqa: E402

mx.set_default_device(mx.cpu)
mx.set_cache_limit(32 * 1024 * 1024)

V, EOS = 64, 63
OPEN, END = 20, 21
DIGITS = {i: str(i - 1).encode() for i in range(1, 11)}
EXTRA = {11: b"=", 12: b" ", 13: b"\n", 14: b"+", 15: b"x", 22: b"\n\n"}


def piece(t):
    t = int(t)
    return DIGITS.get(t) or EXTRA.get(t) or b"a"


class Tok:
    pad_token_id = 0
    eos_token_id = EOS

    def decode(self, ids, skip_special_tokens=True):
        return b"".join(piece(i) for i in ids).decode()


def _bare(lm, nl, d):
    from steering.backends import mlx_backend as MB
    b = object.__new__(MB.MLXBackend)
    b.mx, b.lm, b.layers = mx, lm, lm.model.layers
    b.num_layers, b.hidden_size, b._controls, b.segment_log = nl, d, {}, []
    b.tokenizer = Tok()
    b.stop_tokens = {EOS}
    b.model_id = "tiny"
    b.enable_thinking = False
    return b


def tiny(family="qwen3", head_dim=64, dtype=mx.float32, seed=0):
    mx.random.seed(seed)
    if family == "qwen3":
        from mlx_vlm.models.qwen3.config import ModelConfig
        from mlx_vlm.models.qwen3.language import LanguageModel
        lm = LanguageModel(ModelConfig(model_type="qwen3", hidden_size=64, num_hidden_layers=4, intermediate_size=96,
                                       num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=V, num_key_value_heads=1,
                                       max_position_embeddings=1024, rope_theta=10000.0, head_dim=head_dim,
                                       tie_word_embeddings=True))
    else:
        from mlx_vlm.models.llama.config import ModelConfig
        from mlx_vlm.models.llama.language import LanguageModel
        lm = LanguageModel(ModelConfig(model_type="llama", hidden_size=128, num_hidden_layers=4, intermediate_size=192,
                                       num_attention_heads=8, rms_norm_eps=1e-6, vocab_size=V, num_key_value_heads=1,
                                       head_dim=64, max_position_embeddings=512, tie_word_embeddings=True))
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    return _bare(lm, 4, int(lm.model.layers[0].self_attn.q_proj.weight.shape[1]))


def prompts(n, seed=0, lo=6, hi=14):
    rng = np.random.default_rng(seed)
    return {f"q{i}": [int(x) for x in rng.integers(1, 60, size=int(rng.integers(lo, hi)))] for i in range(n)}


def setup(b=None, n=4, cap_off=24, cap_on=40, greedy=False, family="qwen3", seed=0, lo=6, hi=14):
    import think_core as C
    from sand_steer.sand.runner import Setup
    b = b or tiny(family)
    P = prompts(n, seed, lo, hi)
    t = 0.0 if greedy else None
    smp = dict(off=dict(temperature=0.7 if t is None else t, top_p=0.8, top_k=20),
               on=dict(temperature=0.6 if t is None else t, top_p=0.95, top_k=20))

    def render(q, thinking):
        return P[q] + ([OPEN] if thinking else [OPEN, END, 22])
    return Setup(b=b, piece=piece, style=C.ThinkStyle("think_tag", OPEN, END, False), stop_ids=[EOS], sampling=smp,
                 render=render, gold=lambda q: "5", family=family, seed=7, caps=dict(off=cap_off, on=cap_on),
                 decode=lambda ids: Tok().decode(ids)), sorted(P)


def nudge(b, layer=1, alpha=1.0, scale=1.0, seed=3):
    v = np.random.default_rng(seed).standard_normal(b.hidden_size).astype(np.float32) * scale
    return dict(layer=layer, alpha=alpha, vector=v)


def opts(engine="padded", kv_cache="bf16", **kw):
    from sand_steer.sand.engines import EngineOpts
    d = dict(engine=engine, kv_cache=kv_cache, rows=12, admit_rows=12, kv_budget=6000, kv_fail_token_rows=9000,
             prefill_step=64)
    d.update(kw)
    return EngineOpts(**d)
