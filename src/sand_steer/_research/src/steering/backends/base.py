"""Backend interface shared by the MLX (default) and HF/torch (CUDA) backends."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np

from ..interventions import Steering

Message = Dict[str, str]
Conversation = List[Message]


@dataclass
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    max_new_tokens: int = 1024
    seed: int = 123


@dataclass
class GenerationOutput:
    text: str                      # answer with any reasoning block removed
    raw_text: str                  # full decoded completion
    reasoning: Optional[str]
    n_prompt_tokens: int
    n_generated_tokens: int
    finish_reason: Optional[str] = None
    token_ids: Optional[List[int]] = None   # generated token ids (MLX), for bit-exact comparisons (tok_sha1)


@dataclass
class RunStats:
    wall_s: float = 0.0
    prompt_tokens: int = 0
    generated_tokens: int = 0
    peak_memory_mb: float = 0.0
    n_sequences: int = 0
    extra: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        d = dict(wall_s=self.wall_s, prompt_tokens=self.prompt_tokens, generated_tokens=self.generated_tokens,
                 peak_memory_mb=self.peak_memory_mb, n_sequences=self.n_sequences,
                 gen_tok_per_s=self.generated_tokens / self.wall_s if self.wall_s else 0.0,
                 s_per_sequence=self.wall_s / self.n_sequences if self.n_sequences else 0.0)
        d.update(self.extra)
        return d


# Reasoning-block formats of the supported model families.
_THINK_PATTERNS = [
    re.compile(r"<think>(.*?)</think>", re.S),                         # Qwen3 / Qwen3.5
    re.compile(r"<\|channel\>thought(.*?)<channel\|>", re.S),            # Gemma 4
]


def split_reasoning(text: str) -> Tuple[str, Optional[str]]:
    for pat in _THINK_PATTERNS:
        m = pat.search(text)
        if m:
            return (text[:m.start()] + text[m.end():]).strip(), m.group(1).strip()
    # An unterminated block (hit max tokens mid-reasoning): no answer produced.
    for opener in ("<think>", "<|channel>thought"):
        if text.lstrip().startswith(opener):
            return "", text.lstrip()[len(opener):].strip()
    return text.strip(), None


class Backend:
    """Load once, then generate / extract many times."""

    name: str = "base"
    num_layers: int
    hidden_size: int

    # ----------------------------------------------------------------- chat
    def __init__(self, enable_thinking: bool = False):
        self.enable_thinking = enable_thinking

    def chat_tokens(self, messages: Conversation, add_generation_prompt: bool = True) -> List[int]:
        raise NotImplementedError

    def chat_text(self, messages: Conversation, add_generation_prompt: bool = True) -> str:
        raise NotImplementedError

    # ------------------------------------------------------------- generate
    def generate(self, conversations: Sequence[Conversation], sampling: SamplingConfig,
                 steering: Optional[Steering] = None, row_keys: Optional[Sequence[Hashable]] = None,
                 desc: str = "generate") -> List[GenerationOutput]:
        """Generate one completion per conversation. `row_keys[i]` identifies row i
        for per-row interventions (defaults to the conversation index)."""
        raise NotImplementedError

    # -------------------------------------------------------------- extract
    def extract(self, token_lists: Sequence[Sequence[int]], layers: Sequence[int],
                spans: Optional[Sequence[Tuple[int, int]]] = None,
                max_tokens_per_batch: int = 8192, show_progress: bool = True) -> Dict[int, np.ndarray]:
        """Hidden states at the OUTPUT of each layer in `layers`, pooled per row as the
        mean over token positions [start, end) of `spans[i]` (default: last token).
        Returns {layer: (N, hidden) float32}."""
        raise NotImplementedError

    # -------------------------------------------------------------- scoring
    def score_continuations(self, prefix: Sequence[int], suffix: Sequence[int],
                            groups: Sequence[Tuple[Optional[int], Sequence[Optional["Intervention"]]]],
                            targets: Sequence[int]) -> List[np.ndarray]:
        """Log-probs of `targets` at the last position of prefix+suffix for many steering configs
        sharing an unsteered prefix; steered rows steer every suffix position. See MLXBackend."""
        raise NotImplementedError

    def score_sequences(self, prefix: Sequence[int], suffixes: Sequence[Sequence[int]],
                        groups: Sequence[Tuple[Optional[int], Sequence[Optional["Intervention"]]]]
                        ) -> List[np.ndarray]:
        """Summed log-prob of each suffix's tokens after its first, per steering row. See MLXBackend."""
        raise NotImplementedError

    # --------------------------------------------------------------- stats
    def reset_peak_memory(self) -> None:
        pass

    def peak_memory_mb(self) -> float:
        return 0.0

    def timed(self) -> "_Timer":
        return _Timer(self)


class _Timer:
    def __init__(self, backend: Backend):
        self.b = backend
        self.stats = RunStats()

    def __enter__(self):
        self.b.reset_peak_memory()
        self._t = time.perf_counter()
        return self.stats

    def __exit__(self, *exc):
        self.stats.wall_s = time.perf_counter() - self._t
        self.stats.peak_memory_mb = self.b.peak_memory_mb()
