"""Fitted-artifact format.

A SAND nudge artifact is a directory ``<work>/artifacts/<model>/<name>/`` with

* ``nudge.npz``: ``vector`` (float32, shape (hidden,)) -- the raw v_hard at ``layer``; and
* ``manifest.json``: ``{"format": "sand-nudge/1", "model", "repo", "layer", "strength", "alpha", "vec_sha",
  "source", "selected_by", "run_key", "created"}``. ``alpha`` is the multiplier actually added
  (``h_L <- h_L + alpha * vector`` at the answer-start token; strength "raw" = alpha 1, else
  alpha = s * mean||h_off||_L / ||v||, sm_core.resid_alpha).

``run_key`` is the sha1 of the canonical JSON of everything that determines the artifact (model, repo, layer,
strength, alpha, vector sha, source files' keys). The WSP methods' fitted edits stay in their stage's own stores
(``<work>/outputs/<stage>/...``; each driver documents its format) and are read back by that driver.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Optional

import numpy as np

FORMAT = "sand-nudge/1"


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def run_key(obj) -> str:
    return hashlib.sha1(canon(obj).encode()).hexdigest()[:12]


def vec_sha(v) -> str:
    """sm_core.vec_sha (sha1 of the float32 bytes, 16 hex)."""
    return hashlib.sha1(np.ascontiguousarray(np.asarray(v, np.float32)).tobytes()).hexdigest()[:16]


def save_nudge(path: str, vector, model: str, repo: str, layer: int, strength, alpha: float, source: dict,
               selected_by: str) -> dict:
    os.makedirs(path, exist_ok=True)
    v = np.asarray(vector, np.float32)
    man = dict(format=FORMAT, model=model, repo=repo, layer=int(layer), strength=str(strength), alpha=float(alpha),
               vec_sha=vec_sha(v), hidden=int(v.shape[0]), source=source, selected_by=selected_by)
    man["run_key"] = run_key(man)
    man["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    np.savez(os.path.join(path, "nudge.npz"), vector=v)
    tmp = os.path.join(path, "manifest.json.tmp")
    with open(tmp, "w") as f:
        json.dump(man, f, indent=1, sort_keys=True)
    os.replace(tmp, os.path.join(path, "manifest.json"))
    return man


def load_nudge(path: str, model: Optional[str] = None) -> dict:
    man = json.load(open(os.path.join(path, "manifest.json")))
    if man.get("format") != FORMAT:
        raise SystemExit(f"SAND_FAIL {path}: not a {FORMAT} artifact")
    v = np.load(os.path.join(path, "nudge.npz"))["vector"].astype(np.float32)
    if vec_sha(v) != man["vec_sha"]:
        raise SystemExit(f"SAND_FAIL {path}: nudge.npz does not match the manifest's vec_sha")
    if model is not None and man["model"] != model:
        raise SystemExit(f"SAND_FAIL {path}: artifact is for {man['model']}, not {model}")
    return dict(man, vector=v)


HUB_FILES = ["nudge.npz", "manifest.json"]


def fetch_hub_nudge(repo_id: str, model: str, revision: Optional[str] = None) -> str:
    """Download a released nudge (a Hugging Face model repo holding nudge.npz + manifest.json, e.g.
    sand-steer/qwen3-1.7b-sand-nudge) and check it (format, vec_sha, model) before any model loads; returns the
    local artifact directory."""
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=list(HUB_FILES))
    for f in HUB_FILES:
        if not os.path.exists(os.path.join(path, f)):
            raise SystemExit(f"SAND_FAIL {repo_id}: no {f} in the repo")
    load_nudge(path, model=model)
    return path


def zero_nudge(model: str, layer: int, hidden: int) -> dict:
    """The plain second sample (v = 0): SAND's nudge ablation (sm_core.PLAIN)."""
    return dict(format=FORMAT, model=model, layer=int(layer), strength="0", alpha=0.0,
                vector=np.zeros(int(hidden), np.float32), vec_sha=None, run_key="plain")
