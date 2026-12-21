"""The overlay is a WEIGHT edit: it acts at EVERY position of the forward pass (prompt / prefill and decode alike),
as Barry's rank-1 down_proj edit (src/wslp/model.py rank1_edit, edits.write: W <- bf16(W0 + u v^T)). Tiny randomly
initialised mlx_vlm Qwen3_5Model (hybrid GDN + full attention, CPU, no weights loaded):
  * zero overlay: full-prefill hidden states / logits bit-identical;
  * rank-1 overlay: the hidden state changes at the FIRST prompt position already (not only at generated positions),
    the prefill logits at every position change, and the result equals an every-position fp32 (v.h)u hook (fp32);
  * bias overlay (his steering vector) likewise changes position 0."""
import unittest

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
mx = _paths.mx_cpu()
import mlx.nn as nn                                                     # noqa: E402
from mlx_vlm.models.qwen3_5.config import TextConfig                    # noqa: E402
from mlx_vlm.models.qwen3_5.language import Qwen3_5Model                # noqa: E402
import lf_core as LC                                                    # noqa: E402
import lf_mlx as LM                                                     # noqa: E402

H, I, V, NL = 32, 64, 61, 4


def tiny():
    cfg = TextConfig(model_type="qwen3_5_text", hidden_size=H, intermediate_size=I, linear_num_value_heads=2,
                     linear_num_key_heads=2, linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
                     num_hidden_layers=NL, num_attention_heads=2, rms_norm_eps=1e-6, vocab_size=V,
                     num_key_value_heads=1, max_position_embeddings=256, head_dim=16, tie_word_embeddings=True,
                     rope_parameters={"type": "default", "mrope_section": [1, 1, 0], "rope_theta": 10000,
                                      "partial_rotary_factor": 0.25}, full_attention_interval=4)
    mx.random.seed(0)
    m = Qwen3_5Model(cfg)
    m.set_dtype(mx.float32)
    mx.eval(m.parameters())
    return m


def run(m, ids):
    from mlx_vlm.models.cache import ArraysCache, KVCache
    cache = [ArraysCache(size=2) if l.is_linear else KVCache() for l in m.layers]   # language.py make_cache
    h = m(mx.array([ids]), cache=cache)
    return np.array(h), np.array(m.embed_tokens.as_linear(h))


class T(unittest.TestCase):
    def setUp(self):
        self.m = tiny()
        self.ids = [3, 17, 5, 42, 8, 29, 11]
        self.base_h, self.base_l = run(self.m, self.ids)
        self.Ls = {1: self.m.layers[1], 3: self.m.layers[3]}          # one GDN layer, one full-attention layer

    def test_zero_overlay_bit_exact_prefill(self):
        M = LM.OverlayManager(self.Ls)
        for kind in ("rank1", "bias"):
            z = LC.zero_overlay(kind, H, I)
            z["layers"] = {L: x for L, x in zip(self.Ls, z["layers"].values())}
            M.apply(z)
            h, lg = run(self.m, self.ids)
            np.testing.assert_array_equal(h, self.base_h)
            np.testing.assert_array_equal(lg, self.base_l)
        M.clear()

    def test_rank1_acts_at_every_prompt_position(self):
        rng = np.random.default_rng(0)
        ov = {}
        for L in self.Ls:
            u = rng.standard_normal(H).astype(np.float32)
            u /= np.linalg.norm(u)
            v = np.zeros(I, np.float32)
            v[rng.choice(I, 8, replace=False)] = 3.0 * rng.standard_normal(8)
            ov[L] = (u, v)
        M = LM.OverlayManager(self.Ls)
        M.apply(dict(kind="rank1", layers=ov))
        h, lg = run(self.m, self.ids)
        M.clear()
        d_pos = np.abs(h - self.base_h)[0].max(-1)
        self.assertTrue(np.all(d_pos > 1e-4), d_pos)                    # position 0 (first prompt token) included
        self.assertTrue(np.all(np.abs(lg - self.base_l)[0].max(-1) > 1e-4))   # prefill logits at every position
        # == an every-position hook adding (v.h)u to the MLP write
        saved = {}

        class Hook(nn.Module):
            def __init__(self, inner, u, v):
                super().__init__()
                self.inner, self.hu, self.hv = inner, mx.array(u), mx.array(v)

            def __call__(self, x):
                return self.inner(x) + (x @ self.hv)[..., None] * self.hu
        for L, (u, v) in ov.items():
            saved[L] = self.Ls[L].mlp.down_proj
            self.Ls[L].mlp.down_proj = Hook(saved[L], u, v)
        h2, lg2 = run(self.m, self.ids)
        for L, mod in saved.items():
            self.Ls[L].mlp.down_proj = mod
        np.testing.assert_allclose(h, h2, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(lg, lg2, rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(run(self.m, self.ids)[0], self.base_h)     # cleared == base

    def test_bias_acts_at_every_prompt_position(self):
        M = LM.OverlayManager(self.Ls)
        M.apply(dict(kind="bias", layers={L: np.full(H, 0.5, np.float32) for L in self.Ls}))
        h, lg = run(self.m, self.ids)
        M.clear()
        self.assertTrue(np.all(np.abs(h - self.base_h)[0].max(-1) > 1e-4))


if __name__ == "__main__":
    unittest.main()
