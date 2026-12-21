"""rev 3 onboarding (lf_astra) on synthetic safetensors shards served through an injected range reader (no network):
header / range arithmetic, the card-sha check, base(pinned) == our snapshot, header-diff, replace overlay round trip."""
import json
import os
import struct
import tempfile
import unittest

import numpy as np

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))  # -I drops the script dir
import _paths  # noqa: E402
import lf_astra as LA  # noqa: E402
import lf_core as LC  # noqa: E402

SH = (4, 6)


def shard(tensors, meta=None):
    """safetensors bytes: {name: uint16 array}."""
    h, off, blobs = {}, 0, []
    for k, a in tensors.items():
        b = np.ascontiguousarray(a, "<u2").tobytes()
        h[k] = dict(dtype="BF16", shape=list(a.shape), data_offsets=[off, off + len(b)])
        off += len(b)
        blobs.append(b)
    if meta:
        h["__metadata__"] = meta
    hj = json.dumps(h).encode()
    return struct.pack("<Q", len(hj)) + hj + b"".join(blobs)


class T(unittest.TestCase):
    def setUp(self):
        self.old = (LA.SHAPE, dict(LA.CARD_SHA), LA.mlx_snapshot_file)
        LA.SHAPE = SH
        rng = np.random.default_rng(0)
        self.base = {L: rng.integers(0, 2 ** 16, SH).astype(np.uint16) for L in LA.LAYERS}
        self.edit = {L: self.base[L].copy() for L in LA.LAYERS}
        for L in LA.LAYERS:
            self.edit[L][:, 1] ^= 7                     # one column changed
        other = rng.integers(0, 2 ** 16, (3, 3)).astype(np.uint16)
        hf = lambda d: {**{LA.HF_NAME.format(L=L): d[L] for L in LA.LAYERS}, "model.x": other}      # noqa: E731
        self.files = {LA.url(LA.EDIT_REPO, LA.EDIT_REV): shard(hf(self.edit), {"format": "pt"}),
                      LA.url(LA.BASE_REPO, LA.BASE_REV): shard(hf(self.base))}
        self.d = tempfile.mkdtemp()
        self.local = os.path.join(self.d, "model.safetensors")
        open(self.local, "wb").write(shard({**{LA.MLX_NAME.format(L=L): self.base[L] for L in LA.LAYERS},
                                            "lm.y": other}, {"format": "mlx"}))
        LA.mlx_snapshot_file = lambda repo: self.local
        for L in LA.LAYERS:
            LA.CARD_SHA[L] = LA.sha(self.edit[L].astype("<u2").tobytes())

    def tearDown(self):
        LA.SHAPE, cs, LA.mlx_snapshot_file = self.old
        LA.CARD_SHA.clear()
        LA.CARD_SHA.update(cs)

    def fetch(self, u, a, b):
        return self.files[u][a:b + 1]

    def test_ok_and_overlay(self):
        r = LA.onboard("x", fetch=self.fetch)
        self.assertTrue(r["report"]["ok"], r["report"])
        for L in LA.LAYERS:
            np.testing.assert_array_equal(r["overlay"]["layers"][L], self.edit[L])
            self.assertEqual(r["report"]["layers"][str(L)]["changed_columns"], 1)
            self.assertEqual(r["report"]["layers"][str(L)]["changed_weights"], SH[0])
        p = os.path.join(self.d, "ov.npz")
        sha = LC.save_overlay(p, r["overlay"])
        back = LC.load_overlay(p, want_sha=sha)
        self.assertEqual(back["kind"], "replace")
        np.testing.assert_array_equal(back["layers"][15], self.edit[15])
        self.assertEqual(back["layers"][15].dtype, np.uint16)
        np.testing.assert_array_equal(LC.bf16_bits_to_f32(np.array([0x3F80], np.uint16)), np.array([1.0], np.float32))

    def test_detects_wrong_card_sha_and_base_mismatch(self):
        LA.CARD_SHA[15] = "0" * 64
        self.assertFalse(LA.onboard("x", fetch=self.fetch)["report"]["ok"])
        LA.CARD_SHA[15] = LA.sha(self.edit[15].astype("<u2").tobytes())
        self.assertTrue(LA.onboard("x", fetch=self.fetch)["report"]["ok"])
        bad = self.base[19].copy()
        bad[0, 0] ^= 1
        open(self.local, "wb").write(shard({LA.MLX_NAME.format(L=15): self.base[15], LA.MLX_NAME.format(L=19): bad}))
        r = LA.onboard("x", fetch=self.fetch)
        self.assertFalse(r["report"]["layers"]["19"]["base_eq_local"])
        self.assertFalse(r["report"]["ok"])

    def test_header_diff(self):
        self.assertEqual(LA.header_diff({"a": dict(dtype="BF16", shape=[1])}, {"a": dict(dtype="F32", shape=[1])}), ["a"])
        self.assertEqual(LA.header_diff({"a": 1, "__metadata__": {}}, {"b": 1}), ["a", "b"])

    def test_card_values(self):
        self.assertEqual(LA.CARD["settings"], dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5,
                                                   max_tokens=32768))
        card = open(os.path.join(_paths.PATCH, "ext", "hf_astra", "README_card.md")).read()   # text only
        for L, h in self.old[1].items():
            self.assertIn(h, card)
        self.assertIn(LA.BASE_REV, card)


if __name__ == "__main__":
    unittest.main()
