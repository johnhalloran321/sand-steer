"""
Memory reductions for running MLX models on 16 GB Apple Silicon machines.

1. Per-layer-embedding (PLE) offload. Gemma 3n / Gemma 4 "E" models carry a huge
   lookup-only table `embed_tokens_per_layer` (Gemma-4-E2B: 262144 x 8960 bf16 = 4.7 GB of
   its 10.2 GB). Each token reads one row, so the table never needs to be resident:
   we gather rows straight from the memory-mapped safetensors file (the OS page cache
   keeps hot rows) and hand MLX only the (tokens, 8960) slice. This is what on-device
   Gemma deployments do (PLE in flash). Results are bit-identical.
   Only tables that are pure lookups are eligible -- NOT `embed_tokens`, which is tied
   to the LM head.

2. Text-only mode: replace the vision/audio towers with empty stubs (~1 GB on E2B).
   They are only invoked when pixel/audio inputs are present; leave text_only=False to
   keep them for multimodal runs.
"""
from __future__ import annotations

import json
import os
import struct
from typing import Dict, Iterable, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

OFFLOADABLE = ("embed_tokens_per_layer",)
TOWERS = ("audio_tower", "vision_tower", "embed_audio", "embed_vision")
_ST_DTYPES = {"BF16": (np.uint16, mx.bfloat16), "F16": (np.float16, None), "F32": (np.float32, None)}


def _safetensors_memmap(path: str, key: str) -> Tuple[np.memmap, Optional[mx.Dtype]]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    info = header[key]
    np_dtype, view_as = _ST_DTYPES[info["dtype"]]
    start, end = info["data_offsets"]
    mm = np.memmap(path, dtype=np_dtype, mode="r", offset=8 + n + start, shape=tuple(info["shape"]))
    assert mm.nbytes == end - start
    return mm, view_as


def _find_tensor(model_dir: str, suffix: str) -> Optional[Tuple[str, str]]:
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx) as f:
            wm = json.load(f)["weight_map"]
        for k, fname in wm.items():
            if k.endswith(suffix):
                return os.path.join(model_dir, fname), k
        return None
    for fname in os.listdir(model_dir):
        if fname.endswith(".safetensors"):
            p = os.path.join(model_dir, fname)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                for k in json.loads(f.read(n)):
                    if k.endswith(suffix):
                        return p, k
    return None


class MemmapEmbedding(nn.Module):
    """Drop-in for nn.Embedding whose table lives in a memory-mapped file."""

    def __init__(self, mm: np.memmap, view_as: Optional[mx.Dtype]):
        super().__init__()
        object.__setattr__(self, "_mm", mm)
        object.__setattr__(self, "_view", view_as)

    def __call__(self, ids: mx.array) -> mx.array:
        rows = self._mm[np.asarray(ids, dtype=np.int64)]
        out = mx.array(rows)
        return out.view(self._view) if self._view is not None else out


class _Dropped(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        object.__setattr__(self, "_name", name)

    def __call__(self, *a, **k):
        raise RuntimeError(f"{self._name} was dropped (text_only=True); load with text_only=False for multimodal input")


def _get_parent(root, dotted: str):
    parts = dotted.split(".")
    obj = root
    for p in parts[:-1]:
        obj = getattr(obj, p)
    return obj, parts[-1]


def apply(model, model_dir: str, offload: Iterable[str] = OFFLOADABLE, text_only: bool = True) -> Dict[str, float]:
    """Mutates `model` in place (call on a lazily-loaded model, before evaluating weights).
    Returns {what: GB saved}."""
    saved: Dict[str, float] = {}
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    for name in offload:
        mod = getattr(inner, name, None)
        if not isinstance(mod, nn.Embedding):
            continue
        hit = _find_tensor(model_dir, f"{name}.weight")
        if hit is None:
            continue
        mm, view = _safetensors_memmap(*hit)
        if tuple(mm.shape) != tuple(mod.weight.shape):
            continue
        setattr(inner, name, MemmapEmbedding(mm, view))
        saved[name] = mm.nbytes / 1e9
    if text_only:
        for t in TOWERS:
            mod = getattr(model, t, None)
            if isinstance(mod, nn.Module) and not isinstance(mod, _Dropped):
                from mlx.utils import tree_flatten
                nbytes = sum(v.nbytes for _, v in tree_flatten(mod.parameters()))
                setattr(model, t, _Dropped(t))
                saved[t] = nbytes / 1e9
    return saved
