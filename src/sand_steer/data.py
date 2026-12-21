"""Datasets, fetched from the Hugging Face Hub AT RUN TIME (nothing is vendored) at the revisions the paper used
(research queue logs/queue_think_steer.sh, the `hf download --revision` lines), then converted by the vendored
scripts/think/build_data.py into the jsonl files every stage reads (data/think/... under the work directory)."""
from __future__ import annotations

import os

from . import paths

PINNED = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "hendrycks_math": ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3"),
}


def ready(work: str) -> bool:
    return all(os.path.exists(os.path.join(work, p)) for p in (paths.GSM8K_TRAIN, paths.GSM8K_TEST,
                                                                paths.MATH500_TEST, paths.MATH_TRAIN))


def fetch(work: str, force: bool = False) -> None:
    """Download the pinned dataset snapshots into <work>/data/think/raw/ and build the jsonl files."""
    if ready(work) and not force:
        print("SAND_DATA ready", flush=True)
        return
    from huggingface_hub import snapshot_download
    raw = os.path.join(work, paths.DATA_REL, "raw")
    dirs = {}
    for k, (repo, rev) in PINNED.items():
        dirs[k] = snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=os.path.join(raw, k))
    from . import research
    rc = research.run("build_data", ["--gsm8k-dir", dirs["gsm8k"], "--math500-dir", dirs["math500"],
                                     "--math-dir", dirs["hendrycks_math"], "--out", paths.DATA_REL], work)
    if rc != 0:
        raise SystemExit(f"SAND_DATA build_data failed (rc {rc})")
