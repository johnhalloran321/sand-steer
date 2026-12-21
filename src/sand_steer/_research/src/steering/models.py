"""
Model registry: short name -> MLX (default backend) and HF (CUDA backend) repos.

MLX repos are the mlx-community bf16 conversions of the instruction/reasoning-tuned
checkpoints. Gemma-4 and Qwen3.5 are natively multimodal (vision weights load too);
everything here runs text-only for now via mlx_vlm, which also serves text-only
architectures (llama), so one library covers all five models.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    name: str
    mlx_repo: str
    hf_repo: str
    supports_thinking: bool = False


MODELS = {
    "gemma-4-e2b-it": ModelSpec("gemma-4-e2b-it", "mlx-community/gemma-4-e2b-it-bf16", "google/gemma-4-E2B-it", True),
    "gemma-4-e4b-it": ModelSpec("gemma-4-e4b-it", "mlx-community/gemma-4-e4b-it-bf16", "google/gemma-4-E4B-it", True),
    # bf16 E4B is 15.9 GB (does not fit a 16 GB Mac); the 8-bit MLX conversion (8.9 GB) is the runnable variant
    "gemma-4-e4b-it-8bit": ModelSpec("gemma-4-e4b-it-8bit", "mlx-community/gemma-4-e4b-it-8bit", "google/gemma-4-E4B-it",
                                     True),
    "qwen3.5-4b": ModelSpec("qwen3.5-4b", "mlx-community/Qwen3.5-4B-bf16", "Qwen/Qwen3.5-4B", True),
    "qwen3.5-2b": ModelSpec("qwen3.5-2b", "mlx-community/Qwen3.5-2B-bf16", "Qwen/Qwen3.5-2B", True),
    "llama-3.2-1b-instruct": ModelSpec("llama-3.2-1b-instruct", "mlx-community/Llama-3.2-1B-Instruct-bf16",
                                       "meta-llama/Llama-3.2-1B-Instruct", False),
}


def resolve(name_or_repo: str) -> ModelSpec:
    """Accept a registry short name, an MLX repo, an HF repo, or a local path."""
    key = name_or_repo.lower()
    if key in MODELS:
        return MODELS[key]
    for spec in MODELS.values():
        if name_or_repo in (spec.mlx_repo, spec.hf_repo):
            return spec
    short = name_or_repo.rstrip("/").split("/")[-1]
    return ModelSpec(short, name_or_repo, name_or_repo, False)
