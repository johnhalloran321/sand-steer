"""sand_models core (stage sand_models): model-free pieces of SAND (steerable activation nudge decoding; code name
"d2s" in scripts/branch_compare) on other Qwen models. No MLX, no model: numpy, the pair's scorer (scripts/think/tasks.py)
and branch_compare's model-free core (scripts/branch_compare/bc_core.py).

SAND per question: a shared prefill; a thinking-off row (stream b0), a NUDGED thinking-off row (stream nudge: alpha *
v_hard[L] added once at the output of decoder layer L on the answer-start column = the last prompt token, phase "final"
only) and a thinking-on row (stream on). If the off and nudge final answers (raw pred strings) agree -> off's answer and
thinking-on is cut at max(len_off, len_nudge); else thinking-on's answer. Every row is decoded in full and SAND is
derived on CPU (d_full mode, bc_core.d_reference(strings=True) == bc_core.derive_d(.., "d2s", ..); tested).
v_hard[L] = mean over HARD fit questions (off wrong, on right) of h_L(on prompt + trace + "</think>\\n\\n") - h_L(off
prompt) at the answer start (R/research/question_set_loss.md).

The plain second sample (v = 0, the SAME stream "nudge", decoded next to the nudge configs) is the nudge ablation of
every model. No random baselines or random comparisons of any kind: thinking-off is the comparison row, thinking-on a
reference row.
"""
from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("SANDM_REPO", ROOT)       # tests run from the patch tree: the live repo holds the rest
for _r in (ROOT, LIVE):
    for _p in ("scripts/branch_compare", "scripts/think", "scripts/think_followups", "scripts/qwen35_gdn",
               "scripts/syco", "src"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)
import bc_core as B          # noqa: E402
import think_core as C       # noqa: E402

STAGE = "sand_models"
VERSION = 1
TASK = "gsm8k"

# ---- the Qwen3-1.7B think_steer pair (READ ONLY): GSM8K ids, data files, prompt suffix, loop rule, gen seed
PAIR_DIR = "outputs/think_steer/qwen3-1.7b/gsm8k"
# ---- the Qwen3-1.7B SAND reference (READ ONLY): stored d_full rows (refcheck seeding parity) and the qset vector
REF_DIR = "outputs/branch_compare/qwen3-1.7b/gsm8k"
QSET_DIR = "outputs/qset_nudge/qwen3-1.7b/gsm8k"
REF_MODEL = "qwen3-1.7b"
REF_NUDGE = dict(key="hard_L11", layer=11, alpha=1.0)      # branch_compare's nudge (as|L11:raw/qhard)

CAP_OFF = 8192                 # thinking-off cap (every split)
CAP_ON = 8192                  # thinking-on cap (every split; the matched cap of the brief: no 16384 rows)
DEFAULT_CAPS = dict(off=CAP_OFF, on=CAP_ON)


def set_caps(caps: Optional[dict] = None) -> None:
    """rev 20: a model's own caps (registry `caps`, Qwen3.5-4B-8bit only) replace CAP_OFF / CAP_ON for the process;
    every other model restores the caps in force before the override (the defaults; a test's patched values). Called first in St.__init__ (one model per process; tests that
    build several states get each model's caps). CAP_OFF / CAP_ON are read at call time by row(), pass_spec(),
    decode_consts() (so the caps are in that model's decode and store keys), memory_estimate() and the checks."""
    global CAP_OFF, CAP_ON, _CAPS_BASE
    if caps:
        if _CAPS_BASE is None:
            _CAPS_BASE = (CAP_OFF, CAP_ON)          # the process's caps before any model override (tests patch them)
        CAP_OFF, CAP_ON = int(caps["off"]), int(caps["on"])
    elif _CAPS_BASE is not None:
        CAP_OFF, CAP_ON = _CAPS_BASE
        _CAPS_BASE = None


_CAPS_BASE = None
GATE = dict(at=800, n=20, min_repeats=3)       # loop_gate.flag's rule at token 800: VAL thinking-off-mode rows only
SPLIT_N = dict(fit=500, val=150, test=300)
CLASSES = ("H", "W", "R")       # rev 3 cascade: thinking-on is decoded on off-WRONG fit items only (R = off right)
CAP_RATE_MAX = 0.15            # step0 stops a model whose val thinking-on cap rate exceeds this ...
CLOSED_MIN = 0.85              # ... or whose think-closed rate is below this (rev 3, audit S2)
PROBE_ITEMS = 24               # hold_q1 models: thinking-on probe on the first 24 val items before the full step0
STEP0_MARGIN = 0.03            # continue only if thinking-on beats thinking-off on val by >= this (point estimate)

# ---- grid: the Qwen3-1.7B candidates {7, 11, 15, 19} of 28 layers scaled by depth; qset_nudge's answer-start strengths
REF_LAYERS = (7, 11, 15, 19)
REF_N_LAYERS = 28
STRENGTHS = ("raw", 0.2, 0.4)  # raw = alpha 1 (the mean delta itself); s = ||alpha v|| / mean ||h_off||_L


def _s(t, p, k):
    return dict(temperature=t, top_p=p, top_k=k)


# ---- per-model facts. Every value: README "Model facts" (quotes + URLs); preflight re-checks the LOCAL snapshot.
#   weights_bytes  sum of the snapshot's *.safetensors (HF API `?blobs=true` sizes; Qwen3.5-4B: local `ls -laL`).
#   weights_gb     resident weights after MLXBackend's load (text_only drops the Qwen3.5 vision tower: IFBench
#                  measured "IFB_LOADED qwen3.5-4b ... peak 8022 MB", logs/ifbench_qwen3.5-4b.log).
#   on_rows        rev 3 cascade: max rows of the SEPARATE thinking-on passes (narrow, length-sorted batches)
#   hold_q1        rev 3 (audit S2): the full step0 waits for the user's presence-penalty decision (Q1); before it only
#                  a 24-item thinking-on probe runs (SANDM_HOLD_USER). Rev 20: no model holds for Q1 (decided).
#   hold_ack       rev 21: the 24-item probe runs first; unhealthy -> STOP, healthy -> HOLD until --q35-step0-ack
#   caps           rev 20: the model's own caps (set_caps); card_settings / card_presence: the card's per-mode presence
#   decoder        token-row budgets (rows x allocated KV slots [+ the GDN state in KV-token equivalents]): see
#                  memory_estimate; "retry" = the memory-abort retry profile (half the rows / budget, 0.75x the fail line).
MODELS: Dict[str, dict] = {
    # rev 10 (decision): every model of 4B and up runs in 8-bit MLX weights; the registry NAME carries the precision
    # (-8bit), so its out dir, stores, queue markers and gates are disjoint from the abandoned bf16 runs (never reused).
    #   card_ref   the think_steer.MODEL_SAMPLING entry whose card sampling / stop ids this model shares
    #   quant      the snapshot config's "quantization" (preflight checks it)
    #   community  the quantization is NOT the model owner's (flagged in every report)
    "qwen3-4b-8bit": dict(                 # decision: Qwen's OFFICIAL 8-bit MLX checkpoint
        family="qwen3", repo="Qwen/Qwen3-4B-MLX-8bit", upstream="Qwen/Qwen3-4B", on_rows=8, card_ref="qwen3-4b",
        quant=dict(group_size=128, bits=8), community=False, fallback="qwen3-4b-8bit-mlxc",
        n_layers=36, hidden=2560, kv_heads=8, head_dim=128, vocab=151936, tie=True,
        sampling=dict(off=_s(0.7, 0.8, 20), on=_s(0.6, 0.95, 20)),
        extra_stop_ids=[151645, 151643], stop_ids=[151643, 151645],
        ids={"<|im_end|>": 151645, "<|endoftext|>": 151643, "<think>": 151667, "</think>": 151668},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n",
        on_prompt_opens=False, weights_bytes=4148462901, weights_gb=4.15,      # HF API ?blobs=true; header: 4,148,360,192 B tensors
        decoder=dict(main=dict(max_rows=32, admit_rows=32, kv_budget=20000, kv_fail_token_rows=26000),
                     retry=dict(max_rows=16, admit_rows=16, kv_budget=10000, kv_fail_token_rows=19500)),
        kv_eff=1.26),          # bf16 rev 5 measurement (MLX 9.62 GB at 8,192 token-rows), kept until gpu_check re-measures
    # FALLBACK ONLY (not in ORDER; SM_MODELS=... qwen3-4b-8bit-mlxc): used only if the official repo fails verification
    # (load, template / stop ids, files); the README logs which and why. Different weights hash and out dir.
    "qwen3-4b-8bit-mlxc": dict(
        family="qwen3", repo="mlx-community/Qwen3-4B-8bit", upstream="Qwen/Qwen3-4B", on_rows=8, card_ref="qwen3-4b",
        quant=dict(group_size=64, bits=8), community=True,
        n_layers=36, hidden=2560, kv_heads=8, head_dim=128, vocab=151936, tie=True,
        sampling=dict(off=_s(0.7, 0.8, 20), on=_s(0.6, 0.95, 20)),
        extra_stop_ids=[151645, 151643], stop_ids=[151643, 151645],
        ids={"<|im_end|>": 151645, "<|endoftext|>": 151643, "<think>": 151667, "</think>": 151668},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n",
        on_prompt_opens=False, weights_bytes=4274158987, weights_gb=4.27,
        decoder=dict(main=dict(max_rows=32, admit_rows=32, kv_budget=20000, kv_fail_token_rows=26000),
                     retry=dict(max_rows=16, admit_rows=16, kv_budget=10000, kv_fail_token_rows=19500)),
        kv_eff=1.26),
    "qwen3-0.6b": dict(
        family="qwen3", repo="mlx-community/Qwen3-0.6B-bf16", upstream="Qwen/Qwen3-0.6B", on_rows=16,
        batched_rule="margin",  # rev 9, decision 2026-12-06: batched one-branch judged by the margin rule alone
        n_layers=28, hidden=1024, kv_heads=8, head_dim=128, vocab=151936, tie=True,
        sampling=dict(off=_s(0.7, 0.8, 20), on=_s(0.6, 0.95, 20)),
        extra_stop_ids=[151645, 151643], stop_ids=[151643, 151645],
        ids={"<|im_end|>": 151645, "<|endoftext|>": 151643, "<think>": 151667, "</think>": 151668},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n",
        on_prompt_opens=False, weights_bytes=1192134983, weights_gb=1.19,
        # rev 32.1 (audit M1): back to its rev 31 profile (the raise did not fit the uncapped-wave worst case)
        decoder=dict(main=dict(max_rows=64, admit_rows=32, kv_budget=42000, kv_fail_token_rows=56000),
                     retry=dict(max_rows=32, admit_rows=16, kv_budget=21000, kv_fail_token_rows=42000)),
        kv_eff=1.16),          # rev 7: measured MLX 10.11 GB at 65,536 token-rows (rev 5) -> resized to ~9.5 GB
    # COMMUNITY-QUANTIZED (no official Qwen3.5-4B MLX 8-bit: Qwen/Qwen3.5-4B-MLX-8bit -> HF API 401). The two mlx-community
    # repos hold BYTE-IDENTICAL weights (same LFS sha256 87c362fd...); this one has the provenance card (base_model
    # Qwen/Qwen3.5-4B, converter and command); README "Model facts".
    "qwen3.5-4b-8bit": dict(
        # rev 20 (decision 2026-12-07): a fresh model, run at its MODEL CARD's settings (README "Qwen3.5-4B card
        # settings", quotes): presence penalty per mode (off 2.0 = "Instruct ... reasoning tasks", on 1.5 = "Thinking
        # mode for general tasks"; card_settings -> Q35CardSt / sm_q35), output length 32,768 in both modes. The Q1
        # question is decided; rev 21 (audit M1): the 24-item probe still HOLDS (hold_ack) until the user approves the
        # full step0 (> 4 GPU-h): --q35-step0-ack / SM_Q35_STEP0_ACK=1, in its step0 key.
        family="qwen3.5", repo="mlx-community/Qwen3.5-4B-MLX-8bit", upstream="Qwen/Qwen3.5-4B", on_rows=8,
        hold_ack=True, card_settings=True, card_presence=dict(off=2.0, on=1.5), caps=dict(off=32768, on=32768),
        card_ref="qwen3.5-4b", quant=dict(group_size=64, bits=8, mode="affine"), community=True,
        n_layers=32, hidden=2560, kv_heads=4, head_dim=256, vocab=248320, tie=True, full_attention_interval=4,
        linear_heads=32, linear_key_heads=16, linear_dk=128, linear_dv=128, conv_k=4,
        sampling=dict(off=_s(1.0, 1.0, 40), on=_s(1.0, 0.95, 20)),      # top_k differs: modes never share a batch
        extra_stop_ids=[248044], stop_ids=[248044, 248046],
        ids={"<|im_end|>": 248046, "<|endoftext|>": 248044, "<think>": 248068, "</think>": 248069},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n<think>\n",
        # file 5,136,696,107 B (HF API); text weights 4,469,513,728 B from the safetensors header (vision 667,028,480 B is
        # dropped by MLXBackend text_only)
        on_prompt_opens=True, weights_bytes=5136696107, weights_gb=4.47,
        # rev 20: sized for 32,768-token rows from the MEASURED 8-bit gpu_check (2026-12-06 23:40, cap 8192):
        # footprint 7.60 GiB at 59,730 token-rows over a 4.73 GiB loaded base (5.09 in the growth probe) = 50.4 KiB
        # per token-row (1.54 x the 32 KiB nominal KV). One row at the cap = cap_round(32,768 + 512) + 1,572 state
        # = 34,852 token-rows: main fail line 84,000 = 2 rows at the cap (2.4), predicted 5.09 + 84,000 x 50.4 KiB =
        # 9.13 GiB measured-slope / 9.66 GiB by memory_estimate (kv_eff 1.6); 3 rows (104.6k) would be 10.1 GiB: no.
        # rev 22 (rev 21 audit context: qwen35_gdn's 4B onprobe footprint grew to 12.5 GiB outside what was sized):
        # main = the MEASURED-SAFE regime of the 8-bit gpu_check (8 rows, budget 48,000, fail 64,000: peak 7.63 GiB
        # at 61,872 allocated token-rows) instead of rev 20's unmeasured 84,000: one row at the 32,768 cap (34,852)
        # at a time, the others shorter; retry 4 rows / 36,000 / 48,000 (still one row at the cap).
        decoder=dict(main=dict(max_rows=8, admit_rows=8, kv_budget=48000, kv_fail_token_rows=64000),
                     retry=dict(max_rows=4, admit_rows=4, kv_budget=36000, kv_fail_token_rows=48000)),
        kv_eff=1.6),           # rev 20: the 8-bit measurement above (1.54), rounded up
    # rev 13: Gemma-4-E4B-it, 8-bit, mlx-community conversion (COMMUNITY-QUANTIZED). NOT in ORDER: runs only when named;
    # probe-and-hold (hold="step0_only"; --gemma-release / SM_GEMMA_RELEASE=1 runs the full step0). README "Gemma-4-E4B".
    "gemma-4-e4b-8bit": dict(
        family="gemma4", repo="mlx-community/gemma-4-e4b-it-8bit", upstream="google/gemma-4-E4B-it", on_rows=8,
        hold="step0_only", community=True, quant=dict(group_size=64, bits=8, mode="affine"),
        n_layers=42, hidden=2560, kv_heads=2, head_dim=256, global_head_dim=512, num_kv_shared=18, sliding_window=512,
        full_layers=[5, 11, 17, 23], vocab=262144, tie=True,
        sampling=dict(off=_s(1.0, 0.95, 64), on=_s(1.0, 0.95, 64)),       # card: one setting "across all use cases"
        extra_stop_ids=[1, 106, 50], stop_ids=[1, 50, 106],              # generation_config.json "eos_token_id"
        ids={"<eos>": 1, "<turn|>": 106, "<|tool_response>": 50, "<|think|>": 98, "<|channel>": 100,
             "<channel|>": 101, "<|turn>": 105},
        think_token="<|think|>", off_suffix="<|turn>model\n", on_suffix="<|turn>model\n", on_prompt_opens=False,
        weights_bytes=4906172928 + 3974804036, weights_gb=7.93,  # resident: IFB_LOADED peak 7565 MiB = 7.93 GB (measured)
        # rev 15: a nudge on layer L persists only if some LATER layer writes KV from it: layers >= the kv-shared
        # boundary (24) reuse layer 22/23's K/V and write none, so L23 and L29 touch only the first answer token. Safe:
        # L <= boundary - 2 = 22 (gemma_safe_max_layer; asserted in layers_for). Grid 11, 17, 21, 22.
        layers=[11, 17, 21, 22],
        # rev 18: the rev 17 MAIN profile (8 rows, 24,000 / 32,000) passed gpu_check (9.98 GiB) but the real step0
        # thinking-on pass hit MEM_ABORT at 11.33 GiB; the retry profile passed at 9.61 GiB (MLX 8.78 GB, peak_rows 4).
        # That measured regime is now MAIN; retry halves it. gpu_check probes the on-pass shape (memory_on_pass).
        decoder=dict(main=dict(max_rows=4, admit_rows=4, kv_budget=12000, kv_fail_token_rows=24000),
                     retry=dict(max_rows=2, admit_rows=2, kv_budget=6000, kv_fail_token_rows=12000)),
        kv_eff=2.0),           # ASSUMED (no Gemma engine measurement yet); gpu_check measures
    # ---- rev 23 (decisions 2026-12-07): the 2B models, default order. Common protocol (README "2B models"):
    #   step0_split="test"  the thinking gap is measured on ALL 300 test questions (paired on - off CI must exclude 0
    #                       AND the margin rule); those rows ARE the SAND test baselines (off row, on pass), stored once
    #                       and reused by the test step; selection stays on val.
    #   preapproved         the 24-item thinking-on health probe (on test ids, rows reused) runs first; healthy -> the
    #                       full step0 runs (logged SANDM_STEP0_PREAPPROVED); unhealthy -> STOP.
    #   post_step0_ack      after a passing step0 the model HOLDS: fit / val / test need the user
    #                       (SM_POST_STEP0_ACK=1 / --post-step0-ack, in the step0 key).
    #   mem_guard           qwen35_gdn rev 21's in-process guard with memguard's footprint (sm_memguard).
    # Qwen3.5-2B, bf16 (local snapshot), at its MODEL CARD's settings (Q35CardSt / sm_q35; README quotes): Best
    # Practices "Thinking mode for text tasks" T 1.0 / top_p 0.95 / top_k 20 / presence 1.5; "Non-thinking mode for
    # text tasks" T 1.0 / top_p 1.00 / top_k 20 / presence 2.0 (the 2B card has no "reasoning tasks" row and top_k 20,
    # not the 4B card's 40); output 32,768. Facts: local config.json text_config.
    "qwen3.5-2b": dict(
        family="qwen3.5", repo="mlx-community/Qwen3.5-2B-bf16", upstream="Qwen/Qwen3.5-2B", on_rows=8,
        card_settings=True, card_presence=dict(off=2.0, on=1.5), caps=dict(off=32768, on=32768),
        step0_split="test", preapproved=True, post_step0_ack=True, mem_guard=True,
        n_layers=24, hidden=2048, kv_heads=2, head_dim=256, vocab=248320, tie=True, full_attention_interval=4,
        linear_heads=16, linear_key_heads=16, linear_dk=128, linear_dv=128, conv_k=4,
        sampling=dict(off=_s(1.0, 1.0, 20), on=_s(1.0, 0.95, 20)),
        extra_stop_ids=[248044], stop_ids=[248044, 248046],
        ids={"<|im_end|>": 248046, "<|endoftext|>": 248044, "<think>": 248068, "</think>": 248069},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n<think>\n",
        on_prompt_opens=True, weights_bytes=4426559145, weights_gb=4.3,    # q35_core's 2B entry (vision dropped)
        # MEASURED (qwen35_gdn, cap 8192): the 32-row / 120,000 fail-line retry profile peaked 7.17 / 7.20 GiB
        # (qg_onprobe); the 64-row / 230,000 main climbed to 12.0-12.5 GiB (MEM_ABORT). Low-row default: 8 rows on
        # the measured 120,000 line (one 32,768 row = 34,870 token-rows: 3 at the cap); retry 4 / 60,000 / 90,000.
        # rev 32 (decision 2026-12-09: sizing line 11.0 GiB): re-sized with mem_peak (MEM_CAL; decode_speed's live
        # model: 13.5 KB per token-row, 0.042 GiB per row, admission waves of 2 rows). Was main 8 / 8 / 90,000 /
        # 120,000 (on_rows 8), retry 4 / 4 / 60,000 / 90,000, kv_eff 2.25. SPEEDUP knobs only: in no data key.
        # rev 32.3 (10.0 GiB line, no upcoming sand_models run): back to the rev 31 profile (calibrated 9.36 GiB uncapped)
        decoder=dict(main=dict(max_rows=8, admit_rows=8, kv_budget=90000, kv_fail_token_rows=120000),
                     retry=dict(max_rows=4, admit_rows=4, kv_budget=60000, kv_fail_token_rows=90000)),
        kv_eff=1.1),           # rev 32: the live footprint slope (13.5 KB / 12,288 B); was 2.25 (64-row wave-inflated)
    # Qwen3.5-0.8B, bf16 (mlx-community, NOT cached: the queue downloads ~1.7 GB). Card = the 2B card's Best Practices
    # verbatim (README "2B models"); template byte-identical to the 2B's; config.json text_config: 24 layers, hidden
    # 1024, 2 KV heads x 256, the 2B's GDN dims -> same KV / state per row as Qwen3.5-2B. No measurement: the 2B's
    # low-row profile (same per-row memory, weights 1.7 vs 4.3 GB).
    # rev 28 (decision 2026-12-08, "Use different setting, perhaps what we used for Qwen3."): Qwen3-STYLE
    # sampling, NOT the model card's. The card-settings step0 probe (rev 27: presence 1.5 thinking-on, cap 32,768)
    # stopped the model: 14 / 24 thinking-on rows ran to the 32k cap without closing their block (cap rate 0.583,
    # think-closed 0.417; gpu_check passed every check: model behaviour, not a fault). Now exactly qwen3-0.6b's
    # registry sampling (off T 0.7 / top_p 0.8 / top_k 20, on T 0.6 / top_p 0.95 / top_k 20, min_p 0), presence 0 in
    # both modes (no card_settings / card_presence path), caps 8192 / 8192 (the GSM8K default, no `caps` entry).
    # Everything Qwen3.5-specific is unchanged (template / enable_thinking, stop ids, GDN state, park / memory
    # accounting: Q35StyleSt = Q35CardSt's engine with presence 0). card_values: the card's, for the record only.
    "qwen3.5-0.8b": dict(
        family="qwen3.5", repo="mlx-community/Qwen3.5-0.8B-bf16", upstream="Qwen/Qwen3.5-0.8B", on_rows=32,
        qwen3_style=True, settings_label="Qwen3-style sampling (user decision; not the model card's)",
        card_values=dict(off=dict(temperature=1.0, top_p=1.0, top_k=20, presence_penalty=2.0),
                         on=dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5), caps=32768,
                         failed_probe=dict(n=24, capped_unclosed=14, on_cap=0.583, on_think_closed=0.417)),
        step0_split="test", preapproved=True, post_step0_ack=True, mem_guard=True,
        n_layers=24, hidden=1024, kv_heads=2, head_dim=256, vocab=248320, tie=True, full_attention_interval=4,
        linear_heads=16, linear_key_heads=16, linear_dk=128, linear_dv=128, conv_k=4,
        sampling=dict(off=_s(0.7, 0.8, 20), on=_s(0.6, 0.95, 20)),      # == MODELS["qwen3-0.6b"]["sampling"]
        extra_stop_ids=[248044], stop_ids=[248044, 248046],
        ids={"<|im_end|>": 248046, "<|endoftext|>": 248044, "<think>": 248068, "</think>": 248069},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n<think>\n",
        on_prompt_opens=True, weights_bytes=1706030684, weights_gb=1.71,     # file size (upper bound; vision dropped)
        weights_sha256="46179bc9809bd667",
        # rev 32: re-sized to the 11.0 GiB line with mem_peak (was main 8 / 8 / 90,000 / 120,000, on_rows 8, retry
        # 4 / 4 / 60,000 / 90,000, kv_eff 2.25); speedup knobs only
        # rev 32.3 (10.0 GiB line): main 32 / 4 / 124,000 / 156,000 (calibrated 9.97 GiB uncapped; rev 32.1: 154k /
        # 192k, 10.96), retry 16 / 2 / 96,000 / 120,000 (8.31; rev 32.1: 120k / 160k, 9.41)
        decoder=dict(main=dict(max_rows=32, admit_rows=4, kv_budget=124000, kv_fail_token_rows=156000),
                     retry=dict(max_rows=16, admit_rows=2, kv_budget=96000, kv_fail_token_rows=120000)),
        kv_eff=1.1),
    # Granite-3.3-2B-Instruct (mlx-community/granite-3.3-2b-instruct-fp16): facts verified (README "2B models"), but
    # BLOCKED (flagged, not in ORDER): its reasoning is PLAIN TEXT "<think>...</think><response>...</response>" asked
    # for by a system prompt (chat-template kwarg `thinking=True`), not special tokens; think_core's id-based thinking
    # split / answer start / health gate cannot read it. Needs a decision (a text-tag thinking style) before it runs.
    "granite-3.3-2b": dict(
        family="granite", repo="mlx-community/granite-3.3-2b-instruct-fp16", upstream="ibm-granite/granite-3.3-2b-instruct",
        blocked="reasoning tags are plain text (<think>/<response> are not special tokens) and the thinking switch is "
                "the template kwarg `thinking`, not enable_thinking: needs a text-tag thinking style (user decision)",
        n_layers=40, hidden=2048, kv_heads=8, head_dim=64, vocab=49159, tie=True,
        sampling=dict(off=_s(1.0, 1.0, 0), on=_s(1.0, 1.0, 0)),       # the card gives no sampling recommendation
        extra_stop_ids=[0], stop_ids=[0], ids={"<|end_of_text|>": 0, "<|start_of_role|>": 49152, "<|end_of_role|>": 49153},
        weights_bytes=5067121128, weights_gb=5.07, weights_sha256="fd7aefc719bf8995",
        decoder=dict(main=dict(max_rows=8, admit_rows=8, kv_budget=24000, kv_fail_token_rows=32000),
                     retry=dict(max_rows=4, admit_rows=4, kv_budget=16000, kv_fail_token_rows=24000)),
        kv_eff=1.6),
    # Gemma-4-E2B-it, bf16 (local snapshot): the Gemma card's one setting "across all use cases" (T 1.0, top_p 0.95,
    # top_k 64, no penalty); no output length in the card -> the default caps 8192 (as E4B). Same template as E4B
    # (byte-identical chat_template.jinja). All Gemma code (GemmaSt; G1; no-block vs unclosed; memory_on_pass).
    "gemma-4-e2b": dict(
        family="gemma4", repo="mlx-community/gemma-4-e2b-it-bf16", upstream="google/gemma-4-E2B-it", on_rows=4,
        step0_split="test", preapproved=True, post_step0_ack=True, mem_guard=True,
        n_layers=35, hidden=1536, kv_heads=1, head_dim=256, global_head_dim=512, num_kv_shared=20, sliding_window=512,
        full_layers=[4, 9, 14], vocab=262144, tie=True,       # full_attention layers below the kv-shared boundary 15
        sampling=dict(off=_s(1.0, 0.95, 64), on=_s(1.0, 0.95, 64)),
        extra_stop_ids=[1, 106, 50], stop_ids=[1, 50, 106],
        ids={"<eos>": 1, "<turn|>": 106, "<|tool_response>": 50, "<|think|>": 98, "<|channel>": 100,
             "<channel|>": 101, "<|turn>": 105},
        think_token="<|think|>", off_suffix="<|turn>model\n", on_suffix="<|turn>model\n", on_prompt_opens=False,
        weights_bytes=4532062820 + 5366705816 + 310074778, weights_gb=4.56,   # IFB_LOADED peak 4348 MiB (measured)
        # safe max = 35 - 20 - 2 = 13 (gemma_safe_max_layer); depth-scaled 7/28 -> 9 kept, the rest (14, 19, 24) are
        # past it -> the last three safe layers, as E4B's [11, 17, 21, 22]
        layers=[9, 11, 12, 13],
        # E4B's measured-safe 4-row regime (9.61 GiB at 7.93 GB weights), scaled down: E2B weights 4.56 GB and a
        # 6,144 B / token growing KV (E4B 16,384): predicted 5.9 GiB
        # rev 32: main re-sized to the 11.0 GiB line with mem_peak (was 4 / 4 / 12,000 / 24,000, on_rows 4); admission
        # waves of 2 rows (unfused D512 / D256 prefill scores); RETRY UNCHANGED (2 / 2 / 6,000 / 12,000: rev 31's
        # park_storm_long_on GPU check builds the live attempt-2 storm shape from it)
        # rev 32.3: main back to rev 31 (4 / 4 / 12,000 / 24,000; fits 10.0); retry unchanged
        decoder=dict(main=dict(max_rows=4, admit_rows=4, kv_budget=12000, kv_fail_token_rows=24000),
                     retry=dict(max_rows=2, admit_rows=2, kv_budget=6000, kv_fail_token_rows=12000)),
        kv_eff=2.0),
    # MiniCPM5 (openbmb, ORIGINAL bf16 HF safetensors; LlamaForCausalLM, model_type llama, no auto_map; apache-2.0;
    # mlx_vlm 0.8.0 models/llama loads them with its in-memory sanitize). <think> template as Qwen3.5 (off prompt ends
    # with an empty block, on prompt opens it). Cards (README quotes): 2B "temperature=1.0, top_p=0.95, min_p=0.0"
    # (repetition_penalty=1.05 only "If you encounter repetitive outputs": NOT applied); 1B Think T 0.9 / top_p 0.95,
    # No Think T 0.7 / top_p 0.95. No top_k, no output length -> top_k off, caps 8192. Stops: config eos [1, 130073].
    "minicpm5-2b": dict(
        family="llama", repo="openbmb/MiniCPM5-2B", upstream="openbmb/MiniCPM5-2B", on_rows=8, card_ref="minicpm5-2b",
        step0_split="test", preapproved=True, post_step0_ack=True, mem_guard=True, minicpm=True,
        n_layers=42, hidden=2048, kv_heads=2, head_dim=128, vocab=130560, tie=False,
        sampling=dict(off=_s(1.0, 0.95, 0), on=_s(1.0, 0.95, 0)),
        extra_stop_ids=[1, 130073], stop_ids=[1, 130073],
        ids={"</s>": 1, "<|im_end|>": 130073, "<|im_start|>": 130072, "<think>": 8, "</think>": 9},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n<think>\n",
        on_prompt_opens=True, weights_bytes=5033557096, weights_gb=5.03,
        weights_sha256="14fb8e7f0a18d53d",        # LFS oid prefix (HF API tree); model_key records the full sha256
        # no measurement yet: 43,008 B / token (42 x 2 x 2 x 128 x 2); low-row 8 / 36,000 / 48,000 (5 rows at 8,704)
        # rev 32: re-sized to the 11.0 GiB line (was main 8 / 8 / 36,000 / 48,000, on_rows 8, retry 4 / 4 / 24,000 /
        # 36,000); retry = the old main (its gpu_check-probed regime, 7.93 GiB measured)
        # rev 32.3: back to rev 31 (fits 10.0)
        decoder=dict(main=dict(max_rows=8, admit_rows=8, kv_budget=36000, kv_fail_token_rows=48000),
                     retry=dict(max_rows=4, admit_rows=4, kv_budget=24000, kv_fail_token_rows=36000)),
        kv_eff=1.6),           # ASSUMED; gpu_check measures
    "minicpm5-1b": dict(
        family="llama", repo="openbmb/MiniCPM5-1B", upstream="openbmb/MiniCPM5-1B", on_rows=8, card_ref="minicpm5-1b",
        step0_split="test", preapproved=True, post_step0_ack=True, mem_guard=True, minicpm=True,
        n_layers=24, hidden=1536, kv_heads=2, head_dim=128, vocab=130560, tie=False,
        sampling=dict(off=_s(0.7, 0.95, 0), on=_s(0.9, 0.95, 0)),
        extra_stop_ids=[1, 130073], stop_ids=[1, 130073],
        ids={"</s>": 1, "<|im_end|>": 130073, "<|im_start|>": 130072, "<think>": 8, "</think>": 9},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n<think>\n",
        on_prompt_opens=True, weights_bytes=2161290912, weights_gb=2.16, weights_sha256="7ab8fd8656312592",
        # 24,576 B / token; low-row 8 / 60,000 / 80,000 (9 rows at 8,704)
        # rev 32: re-sized to the 11.0 GiB line (was main 8 / 8 / 60,000 / 80,000, on_rows 8, retry 4 / 4 / 40,000 /
        # 60,000); 22 rows at 8,704 under the fail line
        # rev 32.3: back to rev 31 (fits 10.0)
        decoder=dict(main=dict(max_rows=8, admit_rows=8, kv_budget=60000, kv_fail_token_rows=80000),
                     retry=dict(max_rows=4, admit_rows=4, kv_budget=40000, kv_fail_token_rows=60000)),
        kv_eff=1.6),
    # the reference model: refcheck only (never in ORDER)
    "qwen3-1.7b": dict(
        family="qwen3", repo="mlx-community/Qwen3-1.7B-bf16", upstream="Qwen/Qwen3-1.7B", on_rows=16,
        n_layers=28, hidden=2048, kv_heads=8, head_dim=128, vocab=151936, tie=True,
        sampling=dict(off=_s(0.7, 0.8, 20), on=_s(0.6, 0.95, 20)),
        extra_stop_ids=[151645, 151643], stop_ids=[151643, 151645],
        ids={"<|im_end|>": 151645, "<|endoftext|>": 151643, "<think>": 151667, "</think>": 151668},
        off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n", on_suffix="<|im_start|>assistant\n",
        on_prompt_opens=False, weights_bytes=3441185437, weights_gb=3.44,
        decoder=dict(main=dict(max_rows=48, admit_rows=24, kv_budget=40000, kv_fail_token_rows=52000),
                     retry=dict(max_rows=24, admit_rows=12, kv_budget=20000, kv_fail_token_rows=39000))),
}
# rev 23 (decision): the 4B models leave the default order (code and keys kept; run by naming them in SM_MODELS)
# rev 23 addendum 2 (USER): by size, smallest first; Granite-3.3-2B (2.53B params by its bf16 bytes) would be last but
# is BLOCKED (registry `blocked`); 0.6B (finished) last
ORDER = ("qwen3.5-0.8b", "minicpm5-1b", "gemma-4-e2b", "qwen3.5-2b", "minicpm5-2b", "qwen3-0.6b")
LEGACY_ORDER = ("qwen3-4b-8bit", "qwen3.5-4b-8bit", "qwen3-0.6b")
MLX_FLOOR_GB = 0.7             # footprint above weights + KV + sampling: Qwen3-1.7B bc_test_dfull memguard 10.18 GB vs
                               # 3.44 weights + 5.96 fail-line KV + 0.18 sampling (logs/memguard.log 2026-12-05)
MAX_GB = 11.0                  # legacy name (decimal-looking); the gate is MAX_GIB
# rev 32 (decision 2026-12-09, "stop sizing conservatively"): pass / sizing line 11.0 GiB (was 10.5): the gpu_check
# memory gate (--gc-max-gib), the preflight estimate and SM_PROBE_MAX_GB; the in-process guard's hard line 11.5 GiB
# (BC_MEM_FAIL, --mem-hard-gib; was 10.5) and soft line 10.5 (--mem-soft-gib; was 9.5) [rev 32; SUPERSEDED by rev 32.3
# below: run gate GATE_GIB 10.0, hard 10.5, soft 9.5]. memguard (12.5 GB cap + its 1 GB swap-growth abort) is unchanged.
MAX_GIB = 11.0                 # the registry's sizing ceiling (rev 32; the profiles of finished runs were sized to it)
# rev 32.3 (decision 2026-12-10: on this 16 GB Mac swap grew once a single job passed ~9.8-10.3 GB): every RUN
# from now is gated at GATE_GIB 10.0 (gpu_check --gc-max-gib, the preflight's calibrated check, SM_PROBE_MAX_GB); the
# in-process guard's hard line 10.5 (BC_MEM_FAIL), soft 9.5; memguard 12.5 + swap rule unchanged. A profile whose
# worst case exceeds 10.0 is REFUSED at preflight (re-size it before its next run); the upcoming one (qwen3.5-0.8b,
# GSM8K q08) is re-sized below.
GATE_GIB = 10.0
HARD_GIB = 10.5
SOFT_GIB = 9.5
MLX_FLOOR_GIB = 0.7            # rev 8: floor of the non-MLX overhead in the gate (GiB)
MLX_OVERHEAD_GB = 1.45         # rev 8: measured footprint - MLX peak (rev 5, Qwen3-4B: memguard 10.30 GiB = 11.06 GB vs
                               # MLX 9.62 GB; the reviewer's range 1.4-1.7 GB); used by memory_estimate


class SandFail(SystemExit):
    pass


def fail(msg: str):
    raise SandFail(f"SANDM_FAIL {msg}")


def model(name: str) -> dict:
    if name not in MODELS:
        fail(f"unknown model {name!r} (known: {sorted(MODELS)})")
    return MODELS[name]


# ------------------------------------------------------------------------------------------------- grid
def scale_layer(l: int, n_layers: int) -> int:
    """Qwen3-1.7B candidate layer l (of 28) at the same relative depth of an n-layer model (round half up)."""
    return int(math.floor(l * n_layers / REF_N_LAYERS + 0.5))


def gemma_safe_max_layer(m: dict) -> int:
    """rev 15: the last Gemma-4 layer whose output is still written into a KV cache by a later layer. Layers >=
    n_layers - num_kv_shared reuse earlier K/V and write none; the last KV-writing layer (boundary - 1) writes K/V from
    its INPUT, i.e. layer boundary - 2's output. So a nudge on L persists iff L <= boundary - 2."""
    return int(m["n_layers"] - m["num_kv_shared"] - 2)


def layers_for(name: str) -> List[int]:
    n = model(name)["n_layers"]
    out = list(model(name)["layers"]) if "layers" in model(name) else [scale_layer(l, n) for l in REF_LAYERS]
    if model(name)["family"] == "gemma4" and max(out) > gemma_safe_max_layer(model(name)):
        fail(f"Gemma grid layer {max(out)} > {gemma_safe_max_layer(model(name))}: its nudge would write no KV")
    if len(set(out)) != len(out) or not all(0 <= x < n for x in out):
        fail(f"layer grid {out} invalid for {n} layers")
    return out


def fmt_s(s) -> str:
    return "raw" if s == "raw" else f"s{float(s):g}"


def grid(name: str) -> List[dict]:
    """The val nudge grid in a fixed order (layers x strengths). name = the config's identity in every store."""
    return [dict(arm="nudge", name=f"n|L{L}|{fmt_s(s)}", layer=int(L), strength=s)
            for L in layers_for(name) for s in STRENGTHS]


PLAIN = dict(arm="plain", name="plain")


def resid_alpha(strength, v_norm: float, mean_h_norm: float) -> float:
    """raw -> 1 (the mean delta itself); s -> alpha with ||alpha v|| = s * mean ||h_off||_L (qset_nudge convention)."""
    if strength == "raw":
        return 1.0
    if v_norm <= 0:
        fail("zero v_hard norm")
    return float(strength) * float(mean_h_norm) / float(v_norm)


def classes(off_ok: Dict[str, bool], on_ok: Dict[str, bool], ids: Sequence[str]) -> Dict[str, str]:
    """Cascade labels (rev 3): R off right (thinking-on not decoded), H off wrong & on right (hard), W both wrong.
    on_ok needs only the off-wrong items."""
    out = {}
    for i in ids:
        if bool(off_ok[i]):
            out[i] = "R"
        else:
            out[i] = "H" if bool(on_ok[i]) else "W"
    return out


def on_health(recs: Sequence[dict]) -> dict:
    """Thinking-on cap rate and think-closed rate (a runaway-thinking model is no oracle for SAND's routing).
    rev 18: three kinds of thinking-on row (think_core.split_generated): think_closed True (a block opened and closed),
    False (a block opened and NEVER closed: runaway thinking, no answer) and None (no block at all: the model answered
    directly; Gemma-4-E4B did this on 4 of 24 probe rows, every one answered and stopped normally). Only UNCLOSED
    blocks are runaway thinking: the gate is 1 - unclosed rate >= CLOSED_MIN (rev 3-17 counted None as unclosed).
    on_think_closed (True only) and on_no_block are reported."""
    n = len(recs)
    cap = float(np.mean([bool(r.get("cap_hit")) for r in recs])) if recs else 0.0
    closed = float(np.mean([r.get("think_closed") is True for r in recs])) if recs else 0.0
    unclosed = float(np.mean([r.get("think_closed") is False for r in recs])) if recs else 0.0
    no_block = float(np.mean([r.get("think_closed") is None for r in recs])) if recs else 0.0
    why = []
    if cap > CAP_RATE_MAX + 1e-12:
        why.append(f"thinking-on cap rate {cap:.3f} > {CAP_RATE_MAX}")
    if 1.0 - unclosed < CLOSED_MIN - 1e-12:
        why.append(f"unclosed-thought rate {unclosed:.3f} > {1.0 - CLOSED_MIN:.2f}")
    n_un = sum(1 for r in recs if r.get("think_closed") is False)
    n_nb = sum(1 for r in recs if r.get("think_closed") is None)
    return dict(on_cap=cap, on_think_closed=closed, on_unclosed=unclosed, on_no_block=no_block, n=n, n_unclosed=n_un,
                n_no_block=n_nb, counts=f"unclosed {n_un}/{n}, no-block {n_nb}/{n}", stop_reasons=why)


def vec_sha(v) -> str:
    import hashlib
    return hashlib.sha1(np.ascontiguousarray(np.asarray(v, np.float32)).tobytes()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------- per-item results
def single_res(rec: dict) -> dict:
    """A single-pass row (thinking-off / nudge alone / thinking-on) as option_row's per-item result (+ decode steps)."""
    return dict(correct=bool(rec["correct"]), tokens=int(rec["n_gen"]), steps=int(rec["n_gen"]), fired=False,
                loop=bool(rec.get("loop")), cap_hit=bool(rec.get("cap_hit")))


def on_at(rec: dict, cap: int, loop_cfg: dict) -> dict:
    """A thinking-on record seen at `cap` (bc_core.cap_rec: think_steer's derived-cap rule; a no-op at the generated
    cap)."""
    return B.cap_rec(rec, cap, loop_cfg)


def sand_res(off: dict, nudge: dict, on: dict) -> dict:
    """SAND (d2s) from three FULL records: correctness / fire / loop / cap from bc_core.d_reference(strings=True)
    (== derive_d(.., "d2s", ..), tested). Accounting PER THE CASCADE (rev 3, the user's cascaded inference): off and
    nudge decode together (shared prefill); thinking-on runs only where they disagree, after them:
        tokens = len_off + len_nudge + (len_on if fired)      steps = max(len_off, len_nudge) + (len_on if fired)
    The parallel lockstep accounting (thinking-on cut at max(len_off, len_nudge) on agreement) is kept as
    tokens_par / steps_par."""
    r = B.d_reference(off, nudge, on, strings=True)
    t = max(int(off["n_gen"]), int(nudge["n_gen"]))
    lo = int(on["n_gen"])
    r["tokens_par"] = r["tokens"]
    r["steps_par"] = t if not r["fired"] else max(t, lo)
    r["tokens"] = int(off["n_gen"]) + int(nudge["n_gen"]) + (lo if r["fired"] else 0)
    r["steps"] = t + (lo if r["fired"] else 0)
    return r


def oracle_res(off: dict, arm: dict) -> dict:
    """Perfect-gate existence (reported, never selects): right iff off or the arm is right."""
    return dict(correct=bool(off["correct"]) or bool(arm["correct"]), tokens=int(off["n_gen"]) + int(arm["n_gen"]),
                steps=max(int(off["n_gen"]), int(arm["n_gen"])), fired=False, loop=False, cap_hit=False)


def table_row(name: str, ids: Sequence[str], res: Dict[str, dict], off_ok: Dict[str, float], n_boot: int = 10000,
              **extra) -> dict:
    """bc_core.option_row (acc, diff vs off with the paired item bootstrap CI (10k, seed 0), gains / losses, trigger
    = fire rate, loop / cap rates, token stats) + decode-step stats."""
    r = B.option_row(name, ids, res, off_ok, n_boot=n_boot, **extra)
    r["steps"] = B.tok_stats([float(res[i].get("steps", res[i]["tokens"])) for i in ids])
    if all("tokens_par" in res[i] for i in ids):
        r["tokens_par"] = B.tok_stats([float(res[i]["tokens_par"]) for i in ids])
        r["steps_par"] = B.tok_stats([float(res[i]["steps_par"]) for i in ids])
    return r


# ------------------------------------------------------------------------------------------------- step 0
def step0_gate(off_ok: Sequence[float], on_ok: Sequence[float], margin: float = None, n_boot: int = 10000) -> dict:
    """Continue only if thinking-on beats thinking-off on val by >= margin (point estimate of the paired difference;
    the CI is reported). No gap -> nothing to bridge: the model stops."""
    margin = STEP0_MARGIN if margin is None else float(margin)
    ci = C.bootstrap_diff(np.asarray(on_ok, float), np.asarray(off_ok, float), n_boot=n_boot, seed=0)
    gap = float(ci["diff"])
    return dict(off_acc=float(np.mean(off_ok)), on_acc=float(np.mean(on_ok)), gap=gap, lo=ci["lo"], hi=ci["hi"],
                margin=margin, cont=bool(gap >= margin - 1e-12), n=int(len(off_ok)))


# ------------------------------------------------------------------------------------------------- selection
def rule0_nudge(row: dict, base: dict) -> List[str]:
    """The nudge alone (single pass): strictly above off, loop <= off, cap <= off, mean tokens <= 1.15x off."""
    return B.rule0_reasons(row, base, token_cut=True)


def rule0_sand(row: dict, base: dict) -> List[str]:
    """A SAND row (routing option): cap clause WAIVED (user-approved: thinking-on's own cap hits are scored wrong), no
    token cut; loop <= off and strictly above off remain."""
    return [r for r in B.rule0_reasons(row, base, token_cut=False) if r != "cap"]


def _best(rows: Sequence[dict]) -> Optional[dict]:
    if not rows:
        return None
    return sorted(rows, key=lambda r: (-r["acc"], r["tokens"]["mean"], r["_order"]))[0]


def select_nudge(rows: Sequence[dict], base: dict) -> Optional[dict]:
    """Rule 0 on the nudge-alone rows: max val acc; ties -> fewer mean tokens, then grid order. None = no pick."""
    for i, r in enumerate(rows):
        r["_order"] = i
    pk = _best([r for r in rows if not rule0_nudge(r, base)])
    for r in rows:
        r.pop("_order", None)
    return pk


def select_sand(rows: Sequence[dict], base: dict, plain: dict) -> Optional[dict]:
    """The best SAND row over the grid configs: passes rule0_sand AND acc STRICTLY above the plain-sample SAND row's
    (v = 0); max val acc, ties -> fewer mean tokens, then grid order. None = no SAND pick."""
    for i, r in enumerate(rows):
        r["_order"] = i
    ok = [r for r in rows if not rule0_sand(r, base) and r["acc"] > plain["acc"] + 1e-12]
    pk = _best(ok)
    for r in rows:
        r.pop("_order", None)
    return pk


def sand_reasons(row: dict, base: dict, plain: dict) -> List[str]:
    why = rule0_sand(row, base)
    if not row["acc"] > plain["acc"] + 1e-12:
        why.append("not_above_plain")
    return why


def picks_from(nudge_pick: Optional[dict], sand_pick: Optional[dict]) -> dict:
    """Pick labels. The SAND pick is labelled FALLBACK when the nudge alone has no rule-0 pick (user decision Q2)."""
    return dict(nudge=None if nudge_pick is None else nudge_pick["cfg"]["name"],
                sand=None if sand_pick is None else sand_pick["cfg"]["name"],
                sand_label=None if sand_pick is None else ("val SAND pick" if nudge_pick is not None
                                                           else "FALLBACK: no rule-0 nudge pick (user decision)"))


def test_cfgs(picks: dict, grid_rows: Sequence[dict]) -> List[dict]:
    """The test group per question: the nudge pick, the SAND pick (if different) and the plain branch (always)."""
    G = {g["name"]: g for g in grid_rows}
    out, seen = [], set()
    for nm in (picks.get("nudge"), picks.get("sand")):
        if nm is not None and nm not in seen:
            out.append(G[nm])
            seen.add(nm)
    return out + [PLAIN]


# ------------------------------------------------------------------------------------------------- memory / cost
def kv_token_bytes(m: dict) -> int:
    """KV bytes per token-row (bf16): attention layers x (K, V) x kv heads x head dim x 2. Gemma-4 (rev 13): only the
    GROWING caches, i.e. the full-attention layers before the kv-shared boundary (global head dim)."""
    if m["family"] == "gemma4":
        return int(len(m["full_layers"]) * 2 * m["kv_heads"] * m["global_head_dim"] * 2)
    n_attn = m["n_layers"] if m["family"] in ("qwen3", "llama", "granite") else m["n_layers"] // m["full_attention_interval"]
    return int(n_attn * 2 * m["kv_heads"] * m["head_dim"] * 2)


def state_bytes(m: dict) -> int:
    """Qwen3.5 fixed per-row GDN state (fp32 S + bf16 conv window), q35_mlx.dims_of's formula; 0 for Qwen3."""
    if m["family"] == "gemma4":            # rev 13: the fixed sliding-window KV of the non-shared sliding layers
        n_slide = (m["n_layers"] - m["num_kv_shared"]) - len(m["full_layers"])
        return int(n_slide * m["sliding_window"] * 2 * m["kv_heads"] * m["head_dim"] * 2)
    if m["family"] != "qwen3.5":
        return 0
    n_gdn = m["n_layers"] - m["n_layers"] // m["full_attention_interval"]
    conv_dim = 2 * m["linear_key_heads"] * m["linear_dk"] + m["linear_heads"] * m["linear_dv"]
    return int(n_gdn * (m["linear_heads"] * m["linear_dv"] * m["linear_dk"] * 4 + (m["conv_k"] - 1) * conv_dim * 2))


# rev 32 (decision 2026-12-09): the CALIBRATED footprint model the profiles are sized with (GiB, memguard's
# footprint), decode_speed's measured live model (ds_speedups.MEM_MODEL, Qwen3.5-2B) generalised per model:
#   peak = base + kv_tr * fail_line + row * max_rows + wave * min(fail_line, max_rows * wave_prompt) + pf * max_rows
#          + MEM_CACHE_GIB + margin
#   rev 32.1 (audit M1): bc_mlx.run caps only FRESH groups at admit_rows; the first group into an empty batch, parked
#   re-admissions and restarts are uncapped, so the wave term is the uncapped worst case: up to max_rows rows whose
#   prefilled keys together stay under the fail line (rev 32 used min(admit_rows, max_rows) rows at wave_prompt).
#   base   the largest loaded footprint of the model's gpu_check probes (Qwen3.5: decode_speed's fitted intercepts, or
#          the probe's if larger)
#   kv_tr  per allocated token-row (incl. the per-row state in token equivalents): Qwen3.5 the live footprint slope
#          13.5 KB; every other model MEM_KV_FACTOR x its config KV bytes per token (1.1 = 13.5 KB / 12,288 B)
#   row    per decoding row: sampling temporaries (vocab x fp32 x 6); Qwen3.5 0.042 (GDN state double buffer, fitted)
#   wave   per admitted row and prompt key in ONE admission wave: unfused prefill scores (D 256 / 512 fall back from the
#          fused SDPA kernel): q heads x 512-column chunk x 2 buffers x 2 B (bf16; Qwen3.5 fitted 1.49e-5) or 4 B (Gemma,
#          fp32 softmax); 0 for the fused D 128 kernel (Qwen3, MiniCPM5)
#   wave_prompt  the longest key of a wave: a re-admitted row at the largest cap of any stage using this registry
#          (GSM8K 8,192 / 32,768; sand_math500_models thinking-on 16,384) + 256
#   pf     per row of a wave: one 512-token chunk's hidden + MLP activations (fp32)
#   MEM_CACHE_GIB the MLX buffer cache (live: ~0.93-1.04 GiB above the active memory, uncapped), margin model error
#          (+0.25 for Gemma: its on-pass probe sat 0.17 GiB above the generic model).
# Checked against every gpu_check probe on record (it over-predicts each one: tests/sand_models/test_sm_rev32.py).
MEM_CACHE_GIB = 1.05
MEM_KV_FACTOR = 1.1
_G = float(2 ** 30)
MEM_CAL: Dict[str, dict] = {
    "qwen3.5-2b": dict(base=4.38, kv_tr=13.5e3 / _G, row=0.042, wave=1.49e-5, pf=0.0, wave_prompt=32768 + 256,
                       margin=0.3),
    "qwen3.5-0.8b": dict(base=2.99, kv_tr=13.5e3 / _G, row=0.042, wave=1.49e-5, pf=0.0, wave_prompt=16384 + 256,
                         margin=0.3),
    "gemma-4-e2b": dict(base=5.02, wave=8 * 512 * 2 * 4 / _G, inter=12288,     # double-wide MLP (layers >= 15)
                        wave_prompt=16384 + 256, margin=0.55),
    "minicpm5-1b": dict(base=2.48, wave=0.0, inter=4608, wave_prompt=16384 + 256, margin=0.3),
    "minicpm5-2b": dict(base=5.19, wave=0.0, inter=6144, wave_prompt=16384 + 256, margin=0.3),
    "qwen3-0.6b": dict(base=1.68, wave=0.0, inter=3072, wave_prompt=16384 + 256, margin=0.3),
}


def mem_terms(name: str) -> Optional[dict]:
    """rev 32: the calibrated model's per-model terms (GiB); None for a model without a calibration (unchanged sizes)."""
    if name not in MEM_CAL:
        return None
    m, c = model(name), dict(MEM_CAL[name])
    c.setdefault("kv_tr", MEM_KV_FACTOR * kv_token_bytes(m) / _G)
    c.setdefault("row", m["vocab"] * 4 * 6 / _G)
    if "pf" not in c:
        c["pf"] = 512 * (m["hidden"] + 2 * c["inter"]) * 4 / _G
    return c


def ds_profile_state(name: str) -> Optional[dict]:
    """rev 32.2: decode_speed's Qwen3.5 profile switch (q35prof / q35xl), read-only, if it is active in this process:
    inside ds_speedups.q35_profile / q35xl_profile, q35_mlx.Q35Engine._prefill carries `_ds_cap` (admission_cap: EVERY
    admission -- fresh, re-admitted, restarted -- is prefilled in chunks of <= k distinct prompts) and
    ds_speedups._CACHE["target"] is the enforced MLX cache clamp (cache_limit, bytes). None outside the switch."""
    if model(name).get("family") != "qwen3.5":
        return None
    qm, ds = sys.modules.get("q35_mlx"), sys.modules.get("ds_speedups")
    cap = getattr(getattr(getattr(qm, "Q35Engine", None), "_prefill", None), "_ds_cap", None)
    tgt = (getattr(ds, "_CACHE", None) or {}).get("target") if ds is not None else None
    if cap is None or tgt is None:
        return None
    return dict(cap=int(cap), cache_gib=float(tgt) / _G)


def mem_peak(name: str, profile: str = "main", dec: Optional[dict] = None,
             ds: Optional[dict] = None) -> Optional[float]:
    """rev 32: predicted worst-case footprint (GiB) of a decoder profile under the calibrated model: the fail line full,
    max_rows decoding, one UNCAPPED admission wave (rev 32.1: up to max_rows rows, keys <= the fail line). None if
    uncalibrated."""
    c = mem_terms(name)
    if c is None:
        return None
    d = dict(model(name)["decoder"][profile], **(dec or {}))
    r, f = int(d["max_rows"]), int(d["kv_fail_token_rows"])
    ds = ds if ds is not None else ds_profile_state(name)        # rev 32.2: decode_speed's switch caps every wave
    w = min(r, int(ds["cap"])) if ds else r
    cache = min(MEM_CACHE_GIB, float(ds["cache_gib"])) if ds else MEM_CACHE_GIB
    return float(c["base"] + c["kv_tr"] * f + c["row"] * r + c["wave"] * min(f, w * c["wave_prompt"]) + c["pf"] * w
                 + cache + c["margin"])


def memory_estimate(name: str, profile: str = "main", dec: Optional[dict] = None, ds: Optional[dict] = None) -> dict:
    """Predicted peak footprint (GB) at the decoder's absolute fail line (rows x allocated slots never exceed it, the
    engine restarts pinned rows above it): weights + fail-line KV (+ GDN state, counted in the token-rows) + sampling
    temporaries (rows x vocab x fp32 x 6) + MLX_FLOOR_GB."""
    m = model(name)
    d = dict(m["decoder"][profile], **(dec or {}))
    kv = kv_token_bytes(m)
    st_tok = int(math.ceil(state_bytes(m) / kv)) if state_bytes(m) else 0
    kvst = d["kv_fail_token_rows"] * kv * float(m.get("kv_eff", 1.0)) / 1e9   # rev 5: Qwen3.5 measured factor
    samp = d["max_rows"] * m["vocab"] * 4 * 6 / 1e9
    tot = m["weights_gb"] + kvst + samp + MLX_FLOOR_GB
    mlx = m["weights_gb"] + kvst + samp                          # predicted MLX peak (GB, decimal)
    fp_gib = (mlx + MLX_OVERHEAD_GB) * 1e9 / 2 ** 30               # predicted footprint (GiB), what the gate reads
    cap_row = (_cap_round(CAP_ON + 256 + 256) + st_tok)      # one row at the cap (prompt <= 256)
    cal = mem_peak(name, profile, dec, ds)                     # rev 32: both models must fit the line
    return dict(weights_gb=m["weights_gb"], kv_kb_per_token=round(kv / 1e3, 2), state_tok=st_tok,
                fail_line_gb=round(kvst, 3), sampling_gb=round(samp, 3), floor_gb=MLX_FLOOR_GB,
                total_gb=round(tot, 2), rows_at_cap=int(d["kv_fail_token_rows"] // cap_row), decoder=d,
                mlx_peak_gb_pred=round(mlx, 2), footprint_gib_pred=round(fp_gib, 2),
                units="weights / KV / total_gb: decimal GB; footprint_gib_pred, peak_gib_cal: GiB (the gate)",
                peak_gib_cal=None if cal is None else round(cal, 3),         # rev 32: the calibrated model (mem_peak)
                ok=fp_gib <= MAX_GIB + 1e-9 and (cal is None or cal <= MAX_GIB + 1e-9))


def _cap_round(n: int, step: int = 256) -> int:
    return ((int(n) + step - 1) // step) * step


# ------------------------------------------------------------------------------------------------- report helpers
def f3(x, nd=3):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


HDR = ("| row | n | acc | diff vs off [95% CI] | gains / losses | mean tok | mean steps | fire | loop / cap | note |\n"
       "|---|---|---|---|---|---|---|---|---|---|")


def row_md(r: dict, note: str = "") -> str:
    ci = "" if r.get("lo") is None else f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    st = r.get("steps", {}).get("mean")
    fire = r.get("fire_show", f3(r.get("trigger_rate")))
    return (f"| {r['name']} | {r['n']} | {r['acc']:.3f} | {ci} | {r.get('gains', '')} / {r.get('losses', '')} | "
            f"{r['tokens']['mean']:.0f} | {'' if st is None else f'{st:.0f}'} | {fire} | "
            f"{r['loop_rate']:.3f} / {r['cap_rate']:.3f} | {note or r.get('note', '')} |")


def canon(obj) -> str:
    return B.canon(obj)


def chash(obj, n: int = 12) -> str:
    return B.chash(obj, n)


def write_json(path: str, obj) -> None:
    B.write_json(path, obj)


# ------------------------------------------------------------------------------------------------- stored-row parity
STORED_K_SHORT, STORED_MIN_SHORT = 16, 0.75    # rev 4 (reviewer, nudge_lp rev 7's audited criterion): first 16 tokens
STORED_K_LONG, STORED_MIN_LONG = 64, 0.375     # identical in >= 0.75 of rows AND first 64 in >= 0.375, per stream


def first_diff(a: Sequence[int], b: Sequence[int]) -> int:
    """First position where two token lists differ; the shorter length if one is a prefix of the other."""
    n = min(len(a), len(b))
    for i in range(n):
        if int(a[i]) != int(b[i]):
            return i
    return n


def stored_verdict(got: Dict[str, Sequence[int]], stored: Dict[str, Sequence[int]], keys: Sequence[str],
                   k_short: int = None, k_long: int = None, min_short: float = None, min_long: float = None) -> dict:
    """Parity of freshly decoded rows vs STORED rows of another run (different batch shapes, so bf16 drift is expected
    late in a row; the same-batch checks stay bit-exact). Identical over the first k tokens = got[:k] == stored[:k]."""
    ks = STORED_K_SHORT if k_short is None else k_short
    kl = STORED_K_LONG if k_long is None else k_long
    ms = STORED_MIN_SHORT if min_short is None else min_short
    ml = STORED_MIN_LONG if min_long is None else min_long
    s = [list(got[q])[:ks] == list(stored[q])[:ks] for q in keys]
    l_ = [list(got[q])[:kl] == list(stored[q])[:kl] for q in keys]
    fd = [first_diff(got[q], stored[q]) for q in keys]
    fs, fl = float(np.mean(s)), float(np.mean(l_))
    return dict(n=len(keys), k_short=ks, k_long=kl, first_short_identical=fs, first_long_identical=fl,
                median_first_diff=float(np.median(fd)), first_diff=fd, ok=bool(fs >= ms - 1e-12 and fl >= ml - 1e-12))


def restart_verdict(got: Dict[str, Sequence[int]], solo: Dict[str, Sequence[int]], ref: Dict[str, Sequence[int]],
                    log: Sequence[dict], greedy: bool, prefix_ref: Optional[Dict[str, Sequence[int]]] = None) -> dict:
    """rev 5: restart == uninterrupted, split by what each comparison can prove.
      * restarted rows vs the SAME row decoded ALONE (batch 1 = the restarted row's own final decode shape): must be
        token-IDENTICAL; a divergence here is a real bug (RNG position, the re-applied nudge, the KV rebuild).
      * greedy: the discarded pre-restart tokens must equal prefix_ref's first tokens EXACTLY, prefix_ref being the
        same rows decoded WITHOUT restarts in the SAME wave shape (rev 6: rev 5 compared them with the final batch-1
        row, a different shape, where a bf16 near-tie can flip a greedy token). Without prefix_ref: the final row.
      * every row vs the uninterrupted BATCHED decode (other batch shapes: bf16 drift is expected late in a row):
        the audited stored-row rule on the tokens AFTER each row's restart point (stored_verdict), median offset.
    got / solo / ref: {row key: tokens}; log: the engine's restart_log [{key, at, gen}]."""
    at = {}
    pre = {}
    for d in log:
        at[d["key"]] = max(at.get(d["key"], 0), int(d["at"]))
        pre.setdefault(d["key"], []).append(list(d["gen"]))
    rk = sorted(at)
    ex = [list(got[k]) == list(solo[k]) for k in rk]
    exact_fd = [first_diff(got[k], solo[k]) for k in rk]
    pr = got if prefix_ref is None else prefix_ref
    pfx = [all(list(pr[k])[:len(g)] == g for g in pre[k]) for k in rk]
    keys = sorted(got)
    par = stored_verdict({k: list(got[k])[at.get(k, 0):] for k in keys}, {k: list(ref[k])[at.get(k, 0):] for k in keys},
                         keys)
    restarted_exact = float(np.mean(ex)) if rk else None
    prefix_exact = float(np.mean(pfx)) if rk else None
    ok = bool(rk) and restarted_exact == 1.0 and (prefix_exact == 1.0 or not greedy) and par["ok"]
    return dict(restarted=len(rk), restarted_exact_vs_alone=restarted_exact, restarted_first_diff_vs_alone=exact_fd,
                restart_points=[at[k] for k in rk], prefix_exact=prefix_exact, after_restart_vs_batched=par, ok=ok)


def batched_ok(rule: str, tolerance_ok: bool, bug_suspects: Sequence) -> bool:
    """One-branch batched verdict (rev 9). "tolerance" (default, Qwen3-4B / Qwen3.5-4B): the audited stored-row rule AND
    no margin-rule bug suspect. "margin" (Qwen3-0.6B only; user decision 2026-12-06): bf16 batch-shape drift is noise,
    only a divergence (any position) with batch-1 logit margin >= --gc-bug-margin fails."""
    if rule == "margin":
        return not bug_suspects
    if rule == "tolerance":
        return bool(tolerance_ok) and not bug_suspects
    fail(f"unknown batched_rule {rule!r}")
