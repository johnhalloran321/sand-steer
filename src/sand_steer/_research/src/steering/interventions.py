"""
Backend-agnostic residual-stream interventions, applied to the OUTPUT of one
decoder layer (the same point every method here is fit on: extraction reads the
output of layer L, steering edits the output of layer L).

    AddVector         h + alpha * v                    (CAA, ActAdd, RepE, RAG-Pref-steer)
    PerRowAddVector   h[b] + alpha * v[key(b)]         (clustered / per-query variants, batched)

Each implements `apply_mlx(h, rows)` and `apply_torch(h, rows)` where `rows` is the
list of row keys for the current batch (only per-row interventions use it).

Position policy (`positions`):
    "generated"  (default) the LAST PROMPT TOKEN plus every generated token -- ODESteer's
                 protocol: the first sampled token is conditioned on a steered state, and the
                 prompt's KV cache is left unsteered.
    "all"        every position, prefill and decode (original steer-align behaviour)
    "answer"     thinking on: only the forwards that FEED the thinking block's close token or any later token,
                 per row (rows still thinking get exactly the unsteered computation, mx.where per row). Prefill
                 ("chunk" and "final") is never steered. Needs the backend's per-row segment state (MLX only:
                 mlx_backend installs it for a generate() call that uses this policy and passes `answer_mask`);
                 any other caller raises. Close ids per model: steering/think_tokens.py (verified, unknown = error).

Backends report the forward-call phase so "generated" is exact:
    phase "chunk"   a prefill chunk that never contains the last prompt token -> not steered
    phase "final"   the prefill call that contains the last prompt token as its final column
                    (mlx_vlm: the remaining prompt columns -- one OR SEVERAL, since mlx_vlm skips
                    chunking when the remainder is <= prefill_step_size; HF: the whole left-padded
                    prompt) -> only the final column h[:, -1:] is steered
    phase "decode"  generation steps -> steered
    phase None      unknown caller: seq_len 1 is treated as decode, longer as "final" ("answer" raises)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Hashable, Optional, Sequence

import numpy as np

# SCRUBBED (sand_steer packaging): ODESteer removed (unused here; upstream ships no license).

POSITIONS = ("generated", "all", "answer")
SEGMENT_POSITIONS = ("answer",)            # policies that need the backend's per-row segment state
DEFAULT_POSITIONS = "generated"


def uses_segments(intervention) -> bool:
    """True if this intervention uses a segment policy. Only the top level counts (a RowStack's own `positions`
    decides its span); a RowStack mixing in "answer" items is refused rather than silently steering the trace."""
    items = [iv for iv in (getattr(intervention, "items", None) or ()) if iv is not None]
    top = getattr(intervention, "positions", None) in SEGMENT_POSITIONS
    if any(getattr(iv, "positions", None) in SEGMENT_POSITIONS for iv in items) and not top:
        raise ValueError("RowStack items use positions='answer' but the RowStack itself does not")
    return top


class Intervention:
    positions: str = DEFAULT_POSITIONS

    def span(self, seq_len: int, phase: Optional[str] = None) -> Optional[str]:
        """Which part of this forward call's positions to steer: "all", "last", "segment" (per-row answer mask,
        decode only) or None."""
        if self.positions == "all":
            return "all"
        if self.positions == "answer":
            if phase in ("chunk", "final"):
                return None
            if phase == "decode":
                return "segment"
            raise ValueError("positions='answer' needs the generation phase (chunk/final/decode) from the MLX "
                             f"backend; got phase {phase!r} (scoring / extraction / HF paths do not support it)")
        if self.positions != "generated":
            raise ValueError(f"unknown positions policy {self.positions!r}; expected one of {POSITIONS}")
        if phase == "decode":
            return "all"
        if phase == "chunk":
            return None
        if phase == "final":
            return "last"
        return "all" if seq_len == 1 else "last"

    def steer_mlx(self, h, rows=None, phase: Optional[str] = None, answer_mask=None):
        sp = self.span(h.shape[1], phase)
        if sp is None:
            return h
        if sp == "segment":
            # answer_mask: mx bool [B], True = this row's thinking block is closed (the close token is fed now or
            # was fed earlier). where() is exact for both kinds of rows (no h + mask * delta rounding in bf16).
            if answer_mask is None:
                raise ValueError("positions='answer' at decode without a per-row answer mask: the backend did not "
                                 "install segment tracking for this generate() call")
            import mlx.core as mx
            return mx.where(answer_mask.reshape((-1,) + (1,) * (h.ndim - 1)), self.apply_mlx(h, rows), h)
        if sp == "all" or h.shape[1] == 1:
            return self.apply_mlx(h, rows)
        import mlx.core as mx
        return mx.concatenate([h[:, :-1], self.apply_mlx(h[:, -1:], rows)], axis=1)

    def steer_torch(self, h, rows=None, phase: Optional[str] = None):
        sp = self.span(h.shape[1], phase)
        if sp is None:
            return h
        if sp == "segment":
            raise NotImplementedError("positions='answer' (segment steering) is implemented for the MLX backend only")
        if sp == "all" or h.shape[1] == 1:
            return self.apply_torch(h, rows)
        import torch
        return torch.cat([h[:, :-1], self.apply_torch(h[:, -1:], rows)], dim=1)

    def apply_mlx(self, h, rows: Optional[Sequence[Hashable]]):
        raise NotImplementedError

    def apply_torch(self, h, rows: Optional[Sequence[Hashable]]):
        raise NotImplementedError


@dataclass
class AddVector(Intervention):
    vector: np.ndarray
    alpha: float = 1.0
    positions: str = DEFAULT_POSITIONS
    _dev: Dict[Any, Any] = field(default_factory=dict, repr=False)

    def apply_mlx(self, h, rows=None):
        import mlx.core as mx
        key = ("mlx", h.dtype)
        if key not in self._dev:
            self._dev[key] = (mx.array(np.asarray(self.vector, dtype=np.float32)) * self.alpha).astype(h.dtype)
        return h + self._dev[key]

    def apply_torch(self, h, rows=None):
        import torch
        key = ("torch", h.device, h.dtype)
        if key not in self._dev:
            self._dev[key] = (torch.as_tensor(np.asarray(self.vector, dtype=np.float32), device=h.device)
                              * self.alpha).to(h.dtype)
        return h + self._dev[key]


@dataclass
class PerRowAddVector(Intervention):
    """`vectors[key]` per row; rows whose key is missing get no steering."""
    vectors: Dict[Hashable, np.ndarray]
    alpha: float = 1.0
    positions: str = DEFAULT_POSITIONS
    _dev: Dict[Any, Any] = field(default_factory=dict, repr=False)

    def _stack_np(self, rows):
        D = len(next(iter(self.vectors.values())))
        zero = np.zeros(D, dtype=np.float32)
        return np.stack([np.asarray(self.vectors.get(r, zero), dtype=np.float32) for r in rows]) * self.alpha

    def apply_mlx(self, h, rows):
        import mlx.core as mx
        key = ("mlx", h.dtype, tuple(rows))
        V = self._dev.get(key)
        if V is None:
            if len(self._dev) > 4096:
                self._dev.clear()
            V = self._dev[key] = mx.array(self._stack_np(rows)).astype(h.dtype)[:, None, :]
        return h + V

    def apply_torch(self, h, rows):
        import torch
        key = ("torch", h.device, h.dtype, tuple(rows))
        V = self._dev.get(key)
        if V is None:
            if len(self._dev) > 4096:
                self._dev.clear()
            V = self._dev[key] = torch.as_tensor(self._stack_np(rows), device=h.device).to(h.dtype)[:, None, :]
        return h + V


@dataclass
class RowStack(Intervention):
    """Row i of the batch gets `items[i]` (None = unsteered). Lets one forward pass score many
    steering configs that share a layer (AlignEval grid search over a shared prompt cache)."""
    items: Sequence[Optional[Intervention]] = ()
    positions: str = DEFAULT_POSITIONS
    _ode_plan: Any = field(default=None, repr=False)

    def _ode_batch(self):
        """SCRUBBED (sand_steer packaging): the batched-ODESteer path is removed with ODESteer; always per-row."""
        return False

    def apply_mlx(self, h, rows=None):
        import mlx.core as mx
        assert h.shape[0] == len(self.items), (h.shape, len(self.items))
        plan = self._ode_batch()
        if plan:
            model, idx, Ts, perm = plan
            if len(idx) == len(self.items):
                return model.steer_mlx_batched(h, Ts, flow="fast")
            out = model.steer_mlx_batched(h[mx.array(idx)], Ts, flow="fast")
            return mx.take(mx.concatenate([out, h], axis=0), mx.array(perm), axis=0)
        return mx.concatenate([h[i:i + 1] if iv is None else iv.apply_mlx(h[i:i + 1], None)
                               for i, iv in enumerate(self.items)], axis=0)

    def apply_torch(self, h, rows=None):
        import torch
        assert h.shape[0] == len(self.items), (h.shape, len(self.items))
        plan = self._ode_batch()
        if plan:
            model, idx, Ts, perm = plan
            if len(idx) == len(self.items):
                return model.steer_torch_batched(h, Ts, flow="fast")
            out = model.steer_torch_batched(h[torch.as_tensor(idx, device=h.device)], Ts, flow="fast")
            return torch.cat([out, h], dim=0)[torch.as_tensor(perm, device=h.device)]
        return torch.cat([h[i:i + 1] if iv is None else iv.apply_torch(h[i:i + 1], None)
                          for i, iv in enumerate(self.items)], dim=0)


@dataclass
class Steering:
    """What to apply where: `intervention` at the output of decoder layer `layer`."""
    layer: int
    intervention: Intervention


def as_steering_list(steering) -> list:
    """None | Steering | sequence of Steering (multi-layer methods, e.g. CAST's ActAdd) -> list."""
    if steering is None:
        return []
    if isinstance(steering, Steering):
        return [steering]
    out = list(steering)
    if len({s.layer for s in out}) != len(out):
        raise ValueError("at most one intervention per layer")
    return out
