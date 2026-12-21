"""rev 20 (decision 2026-12-07): Qwen3.5-4B-8bit at its MODEL CARD's settings (README "Qwen3.5-4B card
settings": quotes + URL). Only Qwen3.5-4B-8bit (registry `card_settings`) uses this module; it enters only that
model's decode key (Q35CardSt._extra_decode_files), so every other model's keys are unchanged.

Per-MODE presence penalty, per ROW, OpenAI / vLLM semantics: subtract p ONCE from the logit of every distinct token id
the row has GENERATED so far (prompt tokens never count), before top-p / top-k / temperature. NOT a new implementation:
the methods are qwen35_gdn's audited q35_sched.Q35EngineX ones (row_presence, _seen_ids, _sample = think_steer's
`--penalties card_openai` arithmetic, vectorised), bound onto sm_mlx's SandQ35Engine (residual pushes + restarts).
Row penalty = the engine default for the row's MODE (RowSpec.thinking): every thinking-off row -- the base off row AND
the nudge / plain draft rows -- gets the off value (card 2.0), the thinking-on rows the on value (card 1.5); so a draft
row and its off row are sampled with identical settings (temperature / top-p / top-k / penalty), and the agree /
disagree test compares like with like. A restarted row starts from an empty seen-set (q35_sched._seen_ids rebuilds it
from the row's own `gen`). Q35EngineX's `_sample_k` (per-row top-k) is NOT borrowed: in SAND the two modes never share
a batch (top-k 40 / 20), and bc_mlx's _sample refuses a mixed batch loudly.
Rev 21 (rev 20 audit M2): the engine also carries qwen35_gdn rev 21's in-process memory guard (sm_memguard).
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import sm_memguard as MG
import sm_mlx as SM
import sm_park as PK

HERE = os.path.dirname(os.path.abspath(__file__))
# Qwen/Qwen3.5-4B README, "Best Practices" 1 (README "Qwen3.5-4B card settings"):
CARD_PRESENCE = {"off": 2.0, "on": 1.5}
CARD_SAMPLING = {"off": dict(temperature=1.0, top_p=1.0, top_k=40), "on": dict(temperature=1.0, top_p=0.95, top_k=20)}
CARD_MAX_TOKENS = 32768        # Best Practices 2: "an output length of 32,768 tokens for most queries"
CARD_MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."   # Best Practices 3
# rev 23: per upstream card (README "2B models": Qwen/Qwen3.5-2B "Best Practices" 1, text tasks): (sampling, presence)
CARDS = {
    "Qwen/Qwen3.5-4B": (CARD_SAMPLING, CARD_PRESENCE),
    "Qwen/Qwen3.5-2B": ({"off": dict(temperature=1.0, top_p=1.0, top_k=20), "on": dict(temperature=1.0, top_p=0.95, top_k=20)},
                        {"off": 2.0, "on": 1.5}),
}
CARDS["Qwen/Qwen3.5-0.8B"] = CARDS["Qwen/Qwen3.5-2B"]          # the 0.8B card's Best Practices = the 2B's, verbatim


def _qs():
    import q35_sched as QS                  # scripts/qwen35_gdn (live, audited); imported only for this model
    return QS


def files():
    """This module and q35_sched.py (the borrowed methods): the decode files Qwen3.5-4B-8bit adds to its key."""
    QS = _qs()
    return [os.path.join(HERE, "sm_q35.py"), os.path.join(HERE, "sm_memguard.py"), os.path.join(HERE, "sm_park.py"),
            os.path.abspath(QS.__file__)]


def engine_class():
    QS = _qs()
    Base = SM.engine_class("qwen3.5")
    X = QS.Q35EngineX

    class SandQ35CardEngine(MG.MemGuardMixin, PK.ParkBoundMixin, Base):    # rev 25: + the bounded park path
        """SandQ35Engine + q35_sched.Q35EngineX's per-row presence penalty (module docstring) + rev 21: qwen35_gdn rev
        21's in-process memory guard (sm_memguard; mem_soft_gib / mem_hard_gib / mem_every / min_budget)."""
        row_presence = X.__dict__["row_presence"]
        _seen_ids = X.__dict__["_seen_ids"]          # staticmethod object, kept as one
        _sample = X.__dict__["_sample"]

        def __init__(self, *a, presence: Optional[Dict[str, float]] = None, **kw):
            super().__init__(*a, **kw)
            self.presence = {k: float(v or 0.0) for k, v in (presence or {}).items()}
            self._pen_keys: set = set()
            self.stats.update(penalised_rows=0)

        def _sample_k(self, rows, logits):
            return Base._sample(self, rows, logits)      # one top-k per batch (bc_mlx refuses a mixed one)

        def _pred_cap(self, n):
            """rev 26 (audit M2): Qwen3.5 post-prefill capacity = (n - 1) prefilled slots + one 256-slot growth step at
            the final column = n + 255 slots, + the GDN state (measured: n 300 -> 555 slots)."""
            return int(n) + 255 + int(self.d["state_tok"])
    return SandQ35CardEngine


def make_engine(b, piece, stop_ids, seed, make_rec, vecs=None, presence=None, **kw):
    return engine_class()(b, piece, stop_ids, seed, make_rec, vecs=vecs, presence=presence, **kw)
