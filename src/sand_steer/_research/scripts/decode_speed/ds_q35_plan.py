"""decode_speed A1 fix for Qwen3.5 (SPEEDUP, opt-in, not used by any existing stage): keep left-padded decode batches
on mlx_vlm's ragged Metal kernel.

mlx_vlm 0.8.0 (qwen3_5/language.py:780-880, _qwen3_5_ragged_decode_attention) picks a plan PER ROW from the row's
logical KV length (k_size - pad): ("two_pass", blocks) at >= 1024 keys on 'd' / 's' GPUs (>= 4096 elsewhere with GQA),
else ("one_pass", 0); `if len(set(plans)) != 1: return None`, and the caller then runs a per-pad-group loop: for every
distinct pad, mx.take copies of the group's K and V and one mask-free SDPA call (qwen3_5/language.py
_qwen3_5_left_padded_attention). In thinking-on batches rows straddle 1024 most of the time, so every full-attention
layer copies the whole KV each step and dispatches one SDPA per distinct pad.

Fix: while `uniform_plan()` is active, the plan function sees max(seq_len, threshold) (threshold 1024 on 'd' / 's',
4096 elsewhere), so every row gets the two-pass plan (blocks depend on seq_len only above the threshold, and for
Qwen3.5's GQA factor 4 they are constant on 's' / 'd': 64 / 128). The SAME ragged kernel then serves every batch.
Numerics: a short row's attention is summed by the two-pass kernel instead of the one-pass one (fp re-association,
fp32 accumulation in both); the GPU check measures the difference and the speed.

fp32: F2 does NOTHING for float32 models. The ragged kernel accepts only bf16 / fp16 queries ("queries.dtype not in
(mx.bfloat16, mx.float16) ... return None", qwen3_5/language.py:775-779), so fp32 runs (precision_2b's fp32 phase)
always take the per-pad-group loop, with or without F2. It helps bf16 / fp16 runs only."""
from __future__ import annotations

import sys
from contextlib import contextmanager

MOD = "mlx_vlm.models.qwen3_5.language"
STATS = dict(calls=0, raised=0)          # rev 4 (audit S3): positive control -- plan calls, and those the patch raised


def _mod():
    if MOD not in sys.modules:
        __import__(MOD)
    return sys.modules[MOD]


def threshold(devc: str) -> int:
    return 1024 if devc in ("d", "s") else 4096


@contextmanager
def uniform_plan():
    m = _mod()
    orig = m._qwen3_5_sdpa_vector_plan
    if getattr(orig, "_ds_uniform", False):
        yield
        return

    def plan(seq_len, q_heads, kv_heads, _orig=orig):
        t = threshold(m._qwen3_5_device_arch_suffix())
        STATS["calls"] += 1
        STATS["raised"] += int(int(seq_len) < t)
        return _orig(max(int(seq_len), t), q_heads, kv_heads)
    plan._ds_uniform = True
    m._qwen3_5_sdpa_vector_plan = plan
    try:
        yield
    finally:
        m._qwen3_5_sdpa_vector_plan = orig
