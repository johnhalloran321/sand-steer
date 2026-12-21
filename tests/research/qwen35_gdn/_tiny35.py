"""Shared CPU fixtures: a tiny random-weight mlx_vlm Qwen3.5 (8 layers: GDN at 0,1,2,4,5,6, attention at 3,7) behind a
bare MLXBackend (no weights loaded, MLX default device = CPU)."""
from __future__ import annotations

import os
import sys
from types import SimpleNamespace as NS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("Q35_REPO") or os.environ["SAND_TEST_ROOT"]
os.environ.setdefault("Q35_REPO", LIVE)
for _r in (ROOT, LIVE):
    for _p in ("scripts/qwen35_gdn", "scripts/branch_compare", "scripts/think", "scripts/think_followups",
               "scripts/syco", "src", "logs"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)

import mlx.core as mx        # noqa: E402

mx.set_default_device(mx.cpu)
mx.set_cache_limit(0)        # rev 6: freed MLX buffers go back at once (keeps every CPU test process <= 500 MB RSS)

V, EOS = 64, 63
DIGITS = {i: str(i - 1).encode() for i in range(1, 11)}
EXTRA = {11: b"=", 12: b" ", 13: b"\n", 14: b"+", 15: b"x"}


def piece(t):
    t = int(t)
    return DIGITS.get(t) or EXTRA.get(t) or b"a"


class Tok:
    pad_token_id = 0
    eos_token_id = EOS

    def decode(self, ids, skip_special_tokens=True):
        return b"".join(piece(i) for i in ids).decode()


def tiny(dtype=mx.float32, seed=0):
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel
    from steering.backends import mlx_backend as MB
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
    b = object.__new__(MB.MLXBackend)
    b.mx, b.lm, b.layers = mx, lm, lm.model.layers
    b.num_layers, b.hidden_size, b._controls, b.segment_log = 8, 64, {}, []
    b.tokenizer = Tok()
    b.stop_tokens = {EOS}
    b.model_id = "tiny"
    return b


def full_greedy(b, seq, n, stop=EOS):
    """Reference: greedy by repeated no-cache full forwards through the LanguageModel."""
    seq, out = list(seq), []
    for _ in range(n):
        b.lm._rope_deltas = None
        b.lm._position_ids = None
        o = b.lm(mx.array([seq]))
        t = int(mx.argmax((o.logits if hasattr(o, "logits") else o)[0, -1]).item())
        if t == stop:
            break
        out.append(t)
        seq.append(t)
    return out
