"""Backend factory. MLX (mlx_vlm) is the default; "hf" is the torch/CUDA path."""
from __future__ import annotations

from ..models import resolve
from .base import Backend, GenerationOutput, RunStats, SamplingConfig  # noqa: F401


def load_backend(model: str, backend: str = "mlx", **kwargs) -> Backend:
    spec = resolve(model)
    if backend == "mlx":
        from .mlx_backend import MLXBackend
        return MLXBackend(spec.mlx_repo, **kwargs)
    if backend == "hf":
        from .hf_backend import HFBackend
        return HFBackend(spec.hf_repo, **kwargs)
    raise ValueError(f"unknown backend {backend!r} (mlx | hf)")
