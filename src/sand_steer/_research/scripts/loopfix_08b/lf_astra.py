"""loopfix_08b rev 3: ONBOARD the released loop fix (Astra's 50-pass edit, Experiment 8 of "Sparks of Weight-Space
Programming") from Hugging Face RikiyaT/Qwen3.5-0.8B-weight-space-programming (Apache-2.0) as an in-memory overlay on
our MLX Qwen3.5-0.8B. No model load here: HTTP range reads of two tensors + byte checks (CPU, network).

The model card (ext/hf_astra/README_card.md, "Verifying the weights"): "Only these two tensors differ from
Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17" with the sha256 of the raw bfloat16 bytes below.
Both checkpoints are ONE safetensors shard (1.75 GB), so instead of a full download we read the shard header (8-byte
length + JSON) and then exactly the two tensors' byte ranges (2 x 7,340,032 bytes per repo) with HTTP Range requests,
from the EDIT repo at its pinned commit and from the BASE repo at the card's pinned revision, and verify:
  1. edit tensors: sha256 == the card's values;
  2. base originals (pinned revision) == our MLX snapshot's tensors byte for byte (mlx-community/Qwen3.5-0.8B-bf16:
     language_model.model.layers.{15,19}.mlp.down_proj.weight, BF16 [1024, 3584] = the HF layout [out, in]; MLX
     nn.Linear stores [out, in] too, so no transpose);
  3. the edit differs from the base ONLY in those two tensors' declared shapes / dtypes (header check: every other
     language-model tensor has the same name, dtype and shape; the bytes of the other tensors are not re-read).
The overlay is then {kind "replace", layers {15: bits, 19: bits}} (uint16 bf16 bit patterns), applied by
lf_mlx.OverlayManager in memory; files on disk are never written.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import urllib.request
from typing import Dict, Optional, Tuple

import numpy as np

EDIT_REPO = "RikiyaT/Qwen3.5-0.8B-weight-space-programming"
EDIT_REV = "d1671a178705bcab7644806d23c535517f35723b"        # HF API sha, 2026-12-13 (ext/hf_astra/model_info.json)
BASE_REPO = "Qwen/Qwen3.5-0.8B"
BASE_REV = "2fc06364715b967f1860aea9cf38778875588b17"
SHARD = "model.safetensors-00001-of-00001.safetensors"
LAYERS = (15, 19)
HF_NAME = "model.language_model.layers.{L}.mlp.down_proj.weight"
MLX_NAME = "language_model.model.layers.{L}.mlp.down_proj.weight"
CARD_SHA = {15: "82e2d733ea64feaeb4af93a1e065641d3df98b494a8b7576ef2f52e90fe2ee53",
            19: "8ef3c61bc36af113ad58e89dbb0a4a14dcba5a45cb750c15ab515c82ddd12eb2"}
SHAPE = (1024, 3584)
CARD = dict(math500=48.1, gsm8k=67.1, ifeval=62.3, hit_limit=33.1, rerun_math500=51.0, rerun_hit_limit=31.6,
            settings=dict(temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=32768))
UA = "loopfix-onboard/1.0"


def url(repo: str, rev: str, f: str = SHARD) -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{f}"


def http_range(u: str, start: int, end: int, timeout: float = 120.0) -> bytes:
    """Bytes [start, end] inclusive (HTTP Range); refuses a short or full-body answer."""
    req = urllib.request.Request(u, headers={"Range": f"bytes={start}-{end}", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    if len(data) != end - start + 1:
        raise RuntimeError(f"LOOPFIX_FAIL range {start}-{end} of {u}: got {len(data)} bytes")
    return data


def header_remote(u: str) -> Tuple[dict, int]:
    n = struct.unpack("<Q", http_range(u, 0, 7))[0]
    h = json.loads(http_range(u, 8, 8 + n - 1))
    return h, 8 + n


def header_local(path: str) -> Tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def tensor_bytes_remote(u: str, h: dict, base: int, name: str) -> bytes:
    a, b = h[name]["data_offsets"]
    return http_range(u, base + a, base + b - 1)


def tensor_bytes_local(path: str, h: dict, base: int, name: str) -> bytes:
    a, b = h[name]["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + a)
        return f.read(b - a)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def header_diff(he: dict, hb: dict) -> list:
    """Tensors whose presence / dtype / shape differ between edit and base headers (metadata ignored)."""
    ke, kb = set(he) - {"__metadata__"}, set(hb) - {"__metadata__"}
    out = sorted(ke ^ kb)
    out += sorted(k for k in ke & kb if (he[k]["dtype"], he[k]["shape"]) != (hb[k]["dtype"], hb[k]["shape"]))
    return out


def bits(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<u2").reshape(SHAPE).copy()


def mlx_snapshot_file(repo: str) -> str:
    from huggingface_hub import snapshot_download
    d = snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"], local_files_only=True)
    return os.path.join(d, "model.safetensors")


def onboard(local_repo: str, fetch=None) -> dict:
    """-> dict(overlay, report). fetch(u, start, end) is injectable for tests (default http_range)."""
    global http_range
    real = http_range
    if fetch is not None:
        http_range = fetch
    try:
        ue, ub = url(EDIT_REPO, EDIT_REV), url(BASE_REPO, BASE_REV)
        he, oe = header_remote(ue)
        hb, ob = header_remote(ub)
        lp = mlx_snapshot_file(local_repo)
        hl, ol = header_local(lp)
        rep = dict(edit=dict(repo=EDIT_REPO, rev=EDIT_REV), base=dict(repo=BASE_REPO, rev=BASE_REV),
                   local=dict(repo=local_repo, file=os.path.basename(os.path.realpath(lp))), layers={},
                   header_diff=header_diff(he, hb), card=CARD)
        layers = {}
        for L in LAYERS:
            n, m = HF_NAME.format(L=L), MLX_NAME.format(L=L)
            for h, who in ((he, "edit"), (hb, "base")):
                if h[n]["dtype"] != "BF16" or tuple(h[n]["shape"]) != SHAPE:
                    raise RuntimeError(f"LOOPFIX_FAIL {who} {n}: {h[n]['dtype']} {h[n]['shape']}")
            if hl[m]["dtype"] != "BF16" or tuple(hl[m]["shape"]) != SHAPE:
                raise RuntimeError(f"LOOPFIX_FAIL local {m}: {hl[m]['dtype']} {hl[m]['shape']} (layout / transpose?)")
            eb = tensor_bytes_remote(ue, he, oe, n)
            bb = tensor_bytes_remote(ub, hb, ob, n)
            lb = tensor_bytes_local(lp, hl, ol, m)
            r = dict(edit_sha=sha(eb), card_sha=CARD_SHA[L], base_sha=sha(bb), local_sha=sha(lb),
                     edit_ok=sha(eb) == CARD_SHA[L], base_eq_local=bb == lb, edit_ne_base=eb != bb)
            E, B_ = bits(eb), bits(bb)
            ch = E != B_
            r.update(changed_weights=int(ch.sum()), changed_columns=int(ch.any(0).sum()))
            rep["layers"][str(L)] = r
            layers[L] = E
        rep["only_two_differ_in_header"] = rep["header_diff"] == []
        rep["ok"] = bool(all(x["edit_ok"] and x["base_eq_local"] and x["edit_ne_base"]
                             for x in rep["layers"].values()) and rep["only_two_differ_in_header"])
        ov = dict(kind="replace", name="astra_p50c", layers=layers)
        return dict(overlay=ov, report=rep)
    finally:
        http_range = real
