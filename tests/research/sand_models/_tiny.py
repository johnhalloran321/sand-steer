"""Shared CPU fixtures: tiny random-weight mlx_vlm Qwen3 (4 layers) and Qwen3.5 (8 layers: GDN at 0,1,2,4,5,6,
attention at 3,7) behind a bare MLXBackend (no weights loaded, MLX default device = CPU). Nothing here loads a real
model."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
LIVE = os.environ.get("SANDM_REPO", os.environ["SAND_TEST_ROOT"])
os.environ.setdefault("SANDM_REPO", LIVE)
for _r in (ROOT, LIVE):
    for _p in ("scripts/sand_models", "scripts/qwen35_gdn", "scripts/branch_compare", "scripts/think",
               "scripts/think_followups", "scripts/syco", "src", "logs"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)
sys.path.insert(0, os.path.join(ROOT, "scripts", "sand_models"))

import mlx.core as mx        # noqa: E402

mx.set_default_device(mx.cpu)
mx.set_cache_limit(32 * 1024 * 1024)       # rev 12: keep each CPU test process under ~500 MB RSS

V, EOS = 64, 63
OPEN, END, NL, NL2 = 20, 21, 13, 22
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


def tiny3(dtype=mx.float32, seed=0):
    from mlx_vlm.models.qwen3.language import LanguageModel
    from mlx_vlm.models.qwen3.config import ModelConfig
    mx.random.seed(seed)
    lm = LanguageModel(ModelConfig(model_type="qwen3", hidden_size=32, num_hidden_layers=4, intermediate_size=48,
                                   num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=V, num_key_value_heads=2,
                                   max_position_embeddings=512, rope_theta=10000.0, head_dim=8,
                                   tie_word_embeddings=True))
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    return _bare(lm, 4, 32)


def tiny35(dtype=mx.float32, seed=0):
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    mx.random.seed(seed)
    cfg = TextConfig(model_type="qwen3_5_text", hidden_size=64, intermediate_size=96, linear_num_value_heads=4,
                     linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                     linear_conv_kernel_dim=4, num_hidden_layers=8, num_attention_heads=4, rms_norm_eps=1e-6,
                     vocab_size=V, num_key_value_heads=2, max_position_embeddings=4096, tie_word_embeddings=True,
                     head_dim=16, rope_parameters=dict(mrope_interleaved=True, mrope_section=[1, 1, 0],
                                                       rope_type="default", rope_theta=10000.0,
                                                       partial_rotary_factor=0.25))
    lm = LanguageModel(cfg, NS(vision_config=NS(spatial_merge_size=2), image_token_id=60, video_token_id=61,
                               vision_start_token_id=62))
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    return _bare(lm, 8, 64)


def qwen3_chat(b):
    """Qwen3-style prompts on the tiny backend: off = ... OPEN NL2 END NL2 (the template's empty block), on = the
    user turn only (the MODEL opens the block itself)."""
    def chat_tokens(msgs, add_generation_prompt=True):
        q = msgs[0]["content"]
        base = [1 + (ord(c) % 40) for c in q[:5 + len(q) % 4]] + [12]
        return base + ([] if b.enable_thinking else [OPEN, NL2, END, NL2])
    b.chat_tokens = chat_tokens
    return b


def rec_fn(live):
    return dict(key=live.spec.key, cfg=live.spec.meta.get("cfg"), stream=live.spec.stream,
                token_ids=list(live.gen), n_gen=len(live.gen), finish_reason=live.finish, pred=None, correct=False,
                loop=False, cap_hit=live.finish == "length", n_dec=live.n_dec)


def quantize8(b, group_size=32):
    """rev 10: quantize a tiny backend's model like an MLX 8-bit checkpoint (mlx.nn.quantize -> QuantizedLinear /
    QuantizedEmbedding; layers whose input width is not a multiple of the group stay as they are, as mlx_lm's predicate)."""
    import mlx.nn as nn

    def pred(path, m):
        w = getattr(m, "weight", None)
        return hasattr(m, "to_quantized") and w is not None and w.shape[-1] % group_size == 0
    nn.quantize(b.lm, group_size=group_size, bits=8, class_predicate=pred)
    mx.eval(b.lm.parameters())
    return b


def tiny3w(dtype=mx.bfloat16, seed=0):
    """A tiny Qwen3 whose widths are multiples of 32 (quantizable)."""
    from mlx_vlm.models.qwen3.language import LanguageModel
    from mlx_vlm.models.qwen3.config import ModelConfig
    mx.random.seed(seed)
    lm = LanguageModel(ModelConfig(model_type="qwen3", hidden_size=64, num_hidden_layers=4, intermediate_size=128,
                                   num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=V, num_key_value_heads=2,
                                   max_position_embeddings=512, rope_theta=10000.0, head_dim=16,
                                   tie_word_embeddings=True))
    lm.set_dtype(dtype)
    mx.eval(lm.parameters())
    return _bare(lm, 4, 64)
