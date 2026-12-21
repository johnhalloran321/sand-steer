"""The pre-fitted Jacobian lens used by the J-lens methods (dim_jlens, lp_jlens, lp_jlens_attn_o, ase_jlp).

The research code never fitted a lens: it used Neuronpedia's pre-fitted Qwen3-1.7B Jacobian lens (Apache-2.0;
Gurnee et al. 2026), pinned by commit and sha256 (research queue logs/queue_think_edit.sh, TE_JLENS_*), converted
once by scripts/think_edit/jlens_convert.py (torch.load(weights_only=True)) into an npz of per-layer (d, d) matrices.
`sand-jlens` repeats exactly that: fetch at run time, check the sha256, convert. Only Qwen3-1.7B has a pinned lens;
for another model, pass your own converted npz with --jlens (same format: arrays L<l> of shape (d, d))."""
from __future__ import annotations

import os

from . import research

PIN = dict(repo="neuronpedia/jacobian-lens", revision="d2527c3cdbaa60dd4b65cbca1604921f044e989a",
           path="qwen3-1.7b/jlens/Salesforce-wikitext/Qwen3-1.7B_jacobian_lens.pt",
           sha256="6fcc79011bd921ffd87612255e2e99950a124fa519470ee44ebaf161c39be9d6", n_layers=28, d=2048)
SUPPORTED = {"qwen3-1.7b": PIN}


def npz_path(work: str, model: str = "qwen3-1.7b") -> str:
    return os.path.join(work, "data", "jlens", f"{SUPPORTED[model]['sha256']}.npz")


def fetch(work: str, model: str = "qwen3-1.7b", dry: bool = False) -> str:
    if model not in SUPPORTED:
        raise SystemExit(f"SAND_FAIL no pinned J-lens for {model}; supply your own npz with --jlens")
    p = SUPPORTED[model]
    out = npz_path(work, model)
    if os.path.exists(out):
        return out
    if dry:
        return out
    from huggingface_hub import hf_hub_download
    raw = hf_hub_download(p["repo"], p["path"], revision=p["revision"],
                          local_dir=os.path.join(work, "data", "jlens", "raw"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rc = research.run("jlens_convert", ["--pt", raw, "--sha256", p["sha256"], "--n-layers", str(p["n_layers"]),
                                        "--d", str(p["d"]), "--out", out], work)
    if rc != 0:
        raise SystemExit("SAND_FAIL jlens_convert failed (see JLENS_CONVERT_FAIL above)")
    return out
