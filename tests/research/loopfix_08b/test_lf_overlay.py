"""Overlay parity on CPU toy dims (MLX pinned to mx.cpu; no model load): mlx_vlm's own Qwen3_5MLP class.
  zero rank-1 / zero bias overlay == base, bit-exact (bf16); clear() restores bit-exact;
  rank-1 weight overlay == base MLP output + (v . h) u (fp32: allclose; h = swiglu(gate x, up x));
  bias overlay == base MLP output + vec, exact."""
import unittest

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
mx = _paths.mx_cpu()
import mlx.nn as nn                                         # noqa: E402
from mlx_vlm.models.qwen3_5.language import Qwen3_5MLP      # noqa: E402
from mlx_vlm.models.qwen3_5 import language as QL           # noqa: E402
import lf_core as LC                                        # noqa: E402
import lf_mlx as LM                                         # noqa: E402

D, Hd = 8, 16


class Holder(nn.Module):
    def __init__(self, dt):
        super().__init__()
        self.mlp = Qwen3_5MLP(D, Hd)
        self.mlp.set_dtype(dt)


def layers(dt):
    mx.random.seed(0)
    return {15: Holder(dt), 19: Holder(dt)}


class T(unittest.TestCase):
    def test_zero_and_restore_bf16(self):
        Ls = layers(mx.bfloat16)
        x = mx.random.normal((2, 5, D)).astype(mx.bfloat16)
        base = {L: np.array(Ls[L].mlp(x).astype(mx.float32)) for L in Ls}
        M = LM.OverlayManager(Ls)
        for kind in ("rank1", "bias"):
            M.apply(LC.zero_overlay(kind, D, Hd))
            for L in Ls:
                self.assertTrue(np.array_equal(np.array(Ls[L].mlp(x).astype(mx.float32)), base[L]), kind)
        rng = np.random.default_rng(0)
        M.apply(dict(kind="rank1", layers={L: (rng.standard_normal(D), rng.standard_normal(Hd)) for L in Ls}))
        self.assertFalse(np.array_equal(np.array(Ls[15].mlp(x).astype(mx.float32)), base[15]))
        M.clear()
        for L in Ls:
            self.assertTrue(np.array_equal(np.array(Ls[L].mlp(x).astype(mx.float32)), base[L]))
            self.assertIsInstance(Ls[L].mlp.down_proj, nn.Linear)

    def test_rank1_equals_residual_add_fp32(self):
        Ls = layers(mx.float32)
        x = mx.random.normal((2, 5, D))
        rng = np.random.default_rng(1)
        u = rng.standard_normal(D).astype(np.float32)
        u /= np.linalg.norm(u)
        v = np.zeros(Hd, np.float32)
        v[[1, 4, 9]] = rng.standard_normal(3)
        mlp = Ls[15].mlp
        h = np.array(QL.swiglu(mlp.gate_proj(x), mlp.up_proj(x)))
        base = np.array(mlp(x))
        M = LM.OverlayManager(Ls)
        M.apply(dict(kind="rank1", layers={15: (u, v)}))
        got = np.array(mlp(x))
        want = base + (h @ v)[..., None] * u
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)
        # the decoder layer adds the MLP output to the residual: layer_out' = layer_out + (v.h) u
        M.apply(dict(kind="bias", layers={15: u}))
        np.testing.assert_array_equal(np.array(mlp(x)), base + u)

    def test_replace_overlay_bit_exact(self):
        """rev 3: the onboarded edit replaces the bf16 tensor bit for bit; identity replace == base; clear restores."""
        Ls = layers(mx.bfloat16)
        x = mx.random.normal((2, 5, D)).astype(mx.bfloat16)
        base = np.array(Ls[15].mlp(x).astype(mx.float32))

        def bits(L):
            w = np.array(Ls[L].mlp.down_proj.weight.astype(mx.float32))
            return (w.view(np.uint32) >> 16).astype(np.uint16)
        M = LM.OverlayManager(Ls)
        M.apply(dict(kind="replace", layers={15: bits(15)}))
        np.testing.assert_array_equal(np.array(Ls[15].mlp(x).astype(mx.float32)), base)
        rng = np.random.default_rng(3)
        new = LC.bf16_round(rng.standard_normal((D, Hd)).astype(np.float32))
        nb = (new.view(np.uint32) >> 16).astype(np.uint16)
        M.apply(dict(kind="replace", layers={15: nb}))
        np.testing.assert_array_equal(bits(15), nb)
        self.assertFalse(np.array_equal(np.array(Ls[15].mlp(x).astype(mx.float32)), base))
        M.clear()
        np.testing.assert_array_equal(np.array(Ls[15].mlp(x).astype(mx.float32)), base)
        with self.assertRaises(ValueError):
            M.apply(dict(kind="replace", layers={15: nb[:, :4]}))

    def test_rank1_weight_matches_his_formula(self):
        rng = np.random.default_rng(2)
        W0 = rng.standard_normal((D, Hd)).astype(np.float32)
        u, v = rng.standard_normal(D), rng.standard_normal(Hd)
        np.testing.assert_allclose(LC.rank1_weight(W0, u, v), (W0.astype(np.float64) + np.outer(u, v)).astype(np.float32))
        mxb = np.array(mx.array(LC.rank1_weight(W0, u, v)).astype(mx.bfloat16).astype(mx.float32))
        np.testing.assert_array_equal(mxb, LC.bf16_round(LC.rank1_weight(W0, u, v)))


if __name__ == "__main__":
    unittest.main()
