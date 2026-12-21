"""rev 4e2 (test fix only: bf16 logits are cast to float32 before numpy; v4e called test_lf_prefill.run, which
converts a bf16 array directly). rev 4e: reproduces the 4c gpu_check crash path on CPU (tiny randomly initialised mlx_vlm Qwen3_5Model, no weights):
the zero BIAS overlay leaves down_proj wrapped in BiasDown, so `mlp.down_proj.weight` raises AttributeError (the 4c
bug); loopfix.down_linear reads the real Linear through the wrapper; the fixed gpu_check sequence (zero rank1, zero
bias, clear, identity replace, onboarded-style replace, clear) is bit-exact where it must be. Imports tree_4e first."""
import os
import sys
import unittest

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
T4E = os.path.join(_paths.PATCH, "tree_4e")
for p in ("scripts/sand_models", "scripts/loopfix_08b"):
    sys.path.insert(0, os.path.join(T4E, p))
mx = _paths.mx_cpu()
import lf_core as LC          # noqa: E402
import lf_mlx as LM           # noqa: E402
import loopfix as LF          # noqa: E402
import test_lf_prefill as TP  # noqa: E402  (the tiny model)


def run(m, ids):
    """test_lf_prefill.run for a bf16 model: numpy has no bfloat16, so cast the logits to float32 first (exact)."""
    from mlx_vlm.models.cache import ArraysCache, KVCache
    cache = [ArraysCache(size=2) if l.is_linear else KVCache() for l in m.layers]
    h = m(mx.array([ids]), cache=cache)
    return np.array(m.embed_tokens.as_linear(h).astype(mx.float32))


def bits(lin):
    w = np.array(lin.weight.astype(mx.float32))
    return (w.view(np.uint32) >> 16).astype(np.uint16)


class T(unittest.TestCase):
    def test_imports_are_4e(self):
        self.assertTrue(LF.__file__.startswith(T4E), LF.__file__)

    def test_gpu_check_sequence_through_wrapper(self):
        m = TP.tiny()
        m.set_dtype(mx.bfloat16)
        Ls = {1: m.layers[1], 3: m.layers[3]}
        ids = [3, 17, 5, 42, 8]
        base = run(m, ids)
        W0 = {L: bits(LF.down_linear(Ls[L].mlp)) for L in Ls}
        M = LM.OverlayManager(Ls)
        for kind in ("rank1", "bias"):
            z = LC.zero_overlay(kind, TP.H, TP.I)
            z["layers"] = {L: x for L, x in zip(Ls, z["layers"].values())}
            M.apply(z)
            for L in Ls:
                np.testing.assert_array_equal(bits(LF.down_linear(Ls[L].mlp)), W0[L])
        with self.assertRaises(AttributeError):             # the 4c crash: the BiasDown wrapper has no .weight
            Ls[1].mlp.down_proj.weight
        self.assertIsNot(LF.down_linear(Ls[1].mlp), Ls[1].mlp.down_proj)
        M.apply(None)                                        # the 4e fix in gpu_check: clear before reading
        np.testing.assert_array_equal(run(m, ids), base)
        M.apply(dict(kind="replace", layers={L: bits(LF.down_linear(Ls[L].mlp)) for L in Ls}))   # identity
        np.testing.assert_array_equal(run(m, ids), base)
        rng = np.random.default_rng(0)
        new = {L: W0[L] ^ (rng.integers(0, 2, W0[L].shape).astype(np.uint16) << 3) for L in Ls}
        M.apply(dict(kind="replace", layers=new))
        for L in Ls:
            np.testing.assert_array_equal(bits(LF.down_linear(Ls[L].mlp)), new[L])
        self.assertFalse(np.array_equal(run(m, ids), base))
        M.apply(None)
        np.testing.assert_array_equal(run(m, ids), base)


if __name__ == "__main__":
    unittest.main()
