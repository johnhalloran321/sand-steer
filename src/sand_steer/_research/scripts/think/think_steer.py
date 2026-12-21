"""Steering instead of thinking (pilot; research/think_steer_plan.md): can an activation-steering vector give a
reasoning model thinking-on accuracy with thinking OFF? Auto-scored tasks only (GSM8K, MATH-500); steering only (no
retrieval, no weight edits).

Stages (each resumable; outputs/think_steer/<model>/<task>[_<tag>]/):
  0  gap     thinking-on vs thinking-off on the TEST split at the model's recommended sampling, generated once at the
             larger cap of each mode; the smaller caps are DERIVED by truncating the same generations (a cap-c run is
             the first c tokens of an uncapped sample, so the derived run has the same distribution; not bitwise the
             same RNG stream). Per item: answer, correctness, generated / thinking / answer tokens, cap hit, loop flag,
             finish_reason. Paired bootstrap CI of the gap; gate = gap > 0 and CI excluding 0 at the primary (larger)
             caps. -> step0.json
  1  cache   thinking-on and thinking-off generations on fit + val; per-item deltas at the answer-start position
             d_i^L = h_L(on prompt + trace + end-of-thinking [+ template suffix]) - h_L(off prompt), last position,
             for fit, val and test (test traces = step-0 thinking-on runs). -> gens/*.jsonl, deltas_<split>.npz
  2  geom    judge-free: how much of the per-item deltas a constant (fit-mean) vector explains, per layer, held out on
             val. -> step2.json
  3  oracle  inject each val item's OWN delta, thinking off (PerRowAddVector, alpha 1), per layer and positions policy;
             gap recovered R = (oracle - off) / (on - off); stop flag if the best R < 0.25. -> step3.json
  4  arms    select on val: constant fit-mean delta over layer x strength (relative, strength.py convention; "raw" =
             the mean delta itself), best accuracy among configs with mean tokens <= 1.15x thinking-off; then test:
             thinking-off, thinking-on (step 0), the pick, >= 3 norm-matched random directions at the pick's layer and
             alpha, oracle at the val-best oracle config. -> step4.json
  5  report  R with CI, tokens vs thinking-off, vs random directions, success flag (R >= 0.5, CI excluding 0,
             <= 1.15x thinking-off tokens, beats every random direction and their mean with a CI excluding 0).
             -> report.json

Positions: steering arms use positions="generated" = the LAST PROMPT TOKEN of the thinking-off prompt plus every
generated token (interventions.py; mlx_backend tags the prefill call that carries the last prompt token as phase
"final" and steers only its last column). That last prompt token IS the answer-start position used for extraction
(think_core.answer_start_sequences: off_seq == the exact thinking-off generation prompt). The oracle can also use
"answer_start" (that position only, no generated tokens).

    python scripts/think/think_steer.py --model qwen3.5-2b --task gsm8k \\
        --fit-data data/think/gsm8k/train.jsonl --test-data data/think/gsm8k/test.jsonl --stages 0
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as T          # noqa: E402
import think_core as C     # noqa: E402

from steering.backends.base import SamplingConfig     # noqa: E402
from steering.interventions import AddVector, PerRowAddVector, Steering   # noqa: E402

STAGES = (0, 1, 2, 3, 4, 5)
ORACLE_POSITIONS = ("generated", "answer_start")

# Per-model facts (exact registry name; no family fallback: an unknown model fails loudly). Every value is quoted with
# its URL in README.md "Models"; unverifiable values -> the model is not in this table / is skipped by the queue.
#   repo       the checkpoint actually loaded (bf16 MLX conversion where one exists, else the bf16 HF repo).
#   on/off     card sampling per mode. top_k 0 / top_p 1.0 = disabled (the card gives none). presence_penalty: the
#              card value, applied ONLY with --penalties card_openai; None = the card gives no value (card_openai is
#              refused). repetition_penalty (HF semantics, RepetitionPenaltyProcessor) is part of the card's
#              recommended sampling where given (LFM2.5) and always applied; 1.0 = off.
#   steer      stages 1-5 allowed (else step 0 only; --allow-gemma-steering overrides for one-checkpoint models).
#   cross      thinking-on and thinking-off are two sibling checkpoints (on_repo / off_repo): step 0 only, never
#              steerable within one model.
#   notes      flags reported in step0.json (e.g. thinking-off not documented by the card).
def _s(t, p, k, pp=None, rp=1.0):
    return dict(temperature=t, top_p=p, top_k=k, presence_penalty=pp, repetition_penalty=rp)


MODEL_SAMPLING = {
    "qwen3-1.7b": dict(family="qwen3", repo="mlx-community/Qwen3-1.7B-bf16", verified=True, extra_stop_ids=[151645, 151643], steer=True,
                       off=_s(0.7, 0.8, 20), on=_s(0.6, 0.95, 20)),
    "qwen3-4b": dict(family="qwen3", repo="mlx-community/Qwen3-4B-bf16", verified=True, extra_stop_ids=[151645, 151643], steer=True,
                     off=_s(0.7, 0.8, 20), on=_s(0.6, 0.95, 20)),
    "qwen3.5-2b": dict(family="qwen3.5", repo="mlx-community/Qwen3.5-2B-bf16", verified=True, extra_stop_ids=[248044], steer=True,
                       off=_s(1.0, 1.0, 20, 2.0), on=_s(1.0, 0.95, 20, 1.5)),
    # user-verified 2026-11-28 from the card's "Best Practices" (thinking; thinking-off reasoning); the Quickstart
    # block conflicts (README); no presence value adopted
    "qwen3.5-4b": dict(family="qwen3.5", repo="mlx-community/Qwen3.5-4B-bf16", verified=True, extra_stop_ids=[248044], steer=True,
                       off=_s(1.0, 1.0, 40), on=_s(1.0, 0.95, 20)),
    "granite-4.2-3b": dict(family="granite", repo="ibm-granite/granite-4.2-3b", verified=True, extra_stop_ids=[100257], steer=True,
                           off=_s(1.0, 0.95, 0), on=_s(1.0, 0.95, 0)),
    "minicpm5-1b": dict(family="minicpm5", repo="openbmb/MiniCPM5-1B", verified=True, extra_stop_ids=[1, 130073], steer=False,
                        off=_s(0.7, 0.95, 0), on=_s(0.9, 0.95, 0)),
    "minicpm5-2b": dict(family="minicpm5", repo="mlx-community/MiniCPM5-2B-bf16", verified=True, extra_stop_ids=[1, 130073], steer=False,
                        off=_s(1.0, 0.95, 0), on=_s(1.0, 0.95, 0),
                        notes=["thinking-off not documented by the card (template supports enable_thinking=False)"]),
    "lfm2.5-1.2b": dict(family="lfm2.5", cross=True, on_repo="mlx-community/LFM2.5-1.2B-Thinking-bf16",
                        off_repo="mlx-community/LFM2.5-1.2B-Instruct-bf16", verified=True, steer=False,
                        extra_stop_ids=dict(on=[7], off=[7]),
                        off=_s(0.1, 1.0, 50, None, 1.05), on=_s(0.05, 1.0, 50, None, 1.05),
                        notes=["cross-checkpoint gap (Thinking vs Instruct): not steerable within one model"]),
    # R1-Distill (thinking; template always opens "<think>\n") vs its base family's instruct model (off). Cards:
    # R1 "0.6 is recommended", eval "top-p value of 0.95", no system prompt, directive in the user prompt;
    # Qwen2.5-Math-Instruct: no card sampling, generation_config "do_sample": false (greedy), CoT directive as SYSTEM.
    "r1-distill-qwen-1.5b": dict(family="r1-distill", cross=True,
                                 on_repo="mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-bf16",
                                 off_repo="mlx-community/Qwen2.5-Math-1.5B-Instruct-bf16", verified=True, steer=False,
                                 extra_stop_ids=dict(on=[151643], off=[151645, 151643]),
                                 off=_s(0.0, 1.0, 0), on=_s(0.6, 0.95, 0),
                                 prompt_format=dict(on="user", off="system"),
                                 # Qwen2.5-Math-1.5B-Instruct config: "max_position_embeddings": 4096 -> matched cap
                                 # 4096 (off generated to 4096; on caps include 4096 so the gate's matched cap is 4096)
                                 caps=dict(off="4096", on="4096,8192,16384"), max_context_off=4096,
                                 notes=["cross-checkpoint gap (DeepSeek-R1-Distill-Qwen-1.5B vs Qwen2.5-Math-1.5B-"
                                        "Instruct): not steerable within one model",
                                        "each model uses its own recommended prompt format and decoding (R1: directive "
                                        "in the user prompt, T 0.6; Qwen2.5-Math: directive as system prompt, greedy): "
                                        "confounds the gap",
                                        "matched cap 4096: Qwen2.5-Math-1.5B-Instruct has max_position_embeddings 4096; "
                                        "prompt + generation can still exceed 4096 (share reported as "
                                        "off_over_max_context)"]),
    "gemma-4-e2b-it": dict(family="gemma-4", repo="mlx-community/gemma-4-e2b-it-bf16", verified=True, extra_stop_ids=[1, 106, 50], steer=False,
                           off=_s(1.0, 0.95, 64, 0.0), on=_s(1.0, 0.95, 64, 0.0)),
}
PENALTIES = ("none", "card_openai")
# extra_stop_ids (rev 14, re-audit M1): the upstream eos ids (generation_config.json, or config.json where the repo has
# none), unioned into the backend's stop set, because several mlx-community repos ship no generation_config.json and
# MLXBackend._stop_tokens then only has the tokenizer eos. Sources (quoted in README "Stop tokens"): Qwen3-1.7B/4B and
# Qwen2.5-Math-1.5B-Instruct generation_config "eos_token_id": [151645, 151643]; Qwen3.5-2B/4B config.json text_config
# "eos_token_id": 248044 (no upstream generation_config); Granite generation_config "eos_token_id": 100257; MiniCPM5
# generation_config [1, 130073]; LFM2.5 Thinking/Instruct generation_config 7; R1-Distill generation_config 151643;
# Gemma-4-E2B (cached mlx repo) generation_config [1, 106, 50].


def extra_stops(model: str, thinking_on: bool) -> List[int]:
    v = model_entry(model).get("extra_stop_ids")
    if v is None:
        raise SystemExit(f"THINK_FAIL {model}: no verified extra_stop_ids")
    if isinstance(v, dict):
        v = v["on" if thinking_on else "off"]
    return [int(x) for x in v]
DEFAULT_CAPS = dict(off="4096,8192", on="8192,16384")


def model_entry(model: str) -> dict:
    if model not in MODEL_SAMPLING:
        raise SystemExit(f"THINK_FAIL no sampling entry for model {model!r} (known: {sorted(MODEL_SAMPLING)}); "
                         "add one to MODEL_SAMPLING from its model card")
    return MODEL_SAMPLING[model]


def model_family(model: str) -> str:
    return model_entry(model)["family"]


def is_cross(model: str) -> bool:
    return bool(model_entry(model).get("cross"))


# ------------------------------------------------------------------------------------------------------------- args
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True, choices=T.TASKS)
    ap.add_argument("--fit-data", required=True, help="local fit/val pool file (GSM8K train / MATH train)")
    ap.add_argument("--test-data", required=True, help="local test pool file (GSM8K test / MATH-500 / MATH test)")
    ap.add_argument("--exclude-data", default="",
                    help="math_l5: the MATH-500 file; test items whose problem text matches one are excluded")
    ap.add_argument("--stages", default="0", help="comma list of stages 0-5")
    ap.add_argument("--out-root", default="outputs/think_steer")
    ap.add_argument("--tag", default="", help="suffix of the output dir (a different config needs a new tag)")
    ap.add_argument("--seed", type=int, default=0, help="split seed")
    ap.add_argument("--n-fit", type=int, default=500)
    ap.add_argument("--n-val", type=int, default=150)
    ap.add_argument("--n-test", type=int, default=300, help="<= 0: the whole test pool")
    ap.add_argument("--n-samples", type=int, default=1, help="samples per item (accuracy = item mean)")
    ap.add_argument("--gen-seed", type=int, default=123)
    ap.add_argument("--caps-off", default=None, help="thinking-off token caps; the largest is generated (default "
                    "4096,8192, or the model entry's caps)")
    ap.add_argument("--caps-on", default=None, help="thinking-on token caps; the largest is generated (default "
                    "8192,16384, or the model entry's caps)")
    ap.add_argument("--prompt-suffix", default=T.DEFAULT_PROMPT_SUFFIX)
    for mode in ("off", "on"):
        ap.add_argument(f"--temperature-{mode}", type=float, default=None)
        ap.add_argument(f"--top-p-{mode}", type=float, default=None)
        ap.add_argument(f"--top-k-{mode}", type=int, default=None)
    ap.add_argument("--penalties", choices=PENALTIES, default="none",
                    help="card_openai: the card's presence_penalty per mode with OpenAI/vLLM semantics (every "
                         "distinct GENERATED token so far, no prompt tokens); default none. mlx_vlm's built-in "
                         "presence penalty is never used")
    ap.add_argument("--accept-unverified-sampling", action="store_true",
                    help="run a model whose MODEL_SAMPLING entry is verified=False")
    ap.add_argument("--allow-gemma-steering", action="store_true",
                    help="override: allow stages 1-5 on a step-0-only single-checkpoint model (Gemma-4, MiniCPM5); never "
                         "for cross-checkpoint models")
    ap.add_argument("--gemma-anchor", choices=C.GEMMA_ANCHORS, default="native")
    ap.add_argument("--extract-layers", default="", help="default: every 2nd layer from 1 (plus the arm layers)")
    ap.add_argument("--arm-layers", default="", help="default: layers at 0.25/0.4/0.55/0.7 depth")
    ap.add_argument("--strengths", default="raw,0.025,0.05,0.1,0.2",
                    help="relative strengths (fraction of mean ||h||); 'raw' = the mean delta at alpha 1")
    ap.add_argument("--oracle-layers", default="", help="default: the arm layers")
    ap.add_argument("--oracle-positions", default="generated,answer_start")
    ap.add_argument("--n-random", type=int, default=3)
    ap.add_argument("--random-seed", type=int, default=1000)
    ap.add_argument("--token-ratio-max", type=float, default=1.15)
    ap.add_argument("--oracle-stop", type=float, default=0.25)
    ap.add_argument("--success-R", type=float, default=0.5)
    ap.add_argument("--loop-n", type=int, default=20)
    ap.add_argument("--loop-window", type=int, default=4096)
    ap.add_argument("--loop-min-repeats", type=int, default=4)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--extract-mode", choices=["chunked", "full"], default="chunked",
                    help="chunked: prefill all but the last token into a KV cache, capture the last (bounded memory "
                         "at 16k tokens); full: backend.extract (one full-width forward)")
    ap.add_argument("--ignore-gate", action="store_true")
    ap.add_argument("--ignore-stop", action="store_true")
    ap.add_argument("--cache-fit-off", action="store_true",
                    help="stage 1: also generate thinking-off on fit (cache only; nothing reads it)")
    ap.add_argument("--chunk-rows", type=int, default=64,
                    help="rows per generate call; fixed partition of each arm's rows (one resumable chunk, one seed); "
                         "part of the config")
    ap.add_argument("--extract-chunk", type=int, default=32, help="items per extraction checkpoint (runtime only)")
    ap.add_argument("--allow-single-subject", action="store_true",
                    help="math500: allow a fit/val pool file whose items all share one MATH subject")
    # runtime only (not part of the config)
    ap.add_argument("--completion-batch-size", type=int, default=16)
    ap.add_argument("--prefill-batch-size", type=int, default=8)
    ap.add_argument("--off-completion-batch-size", type=int, default=0,
                    help="thinking-off generation only: completion batch (0 = --completion-batch-size). Runtime only: "
                         "not in the config hash; each generate call's batch is logged to gens/batch_log.jsonl")
    ap.add_argument("--off-test-batch-short", type=int, default=0,
                    help="stage-4 test runs only: thinking-off batch for a setting whose own val run is short (no cap "
                         "hits, no loops, max generated tokens <= --off-test-short-frac x cap); 0 = off. Settings "
                         "without a val run (random, const_fmt) keep the persisted batch. Runtime only; each choice "
                         "and its basis is logged to gens/test_batch_choice.jsonl")
    ap.add_argument("--off-test-short-frac", type=float, default=0.25,
                    help="'well below the cap' for --off-test-batch-short: val max generated tokens <= frac x cap")
    ap.add_argument("--backend", default="mlx")
    # length_batching (opt-in, runtime only; scripts/think/length_batch.py). default=SUPPRESS: when a flag is not
    # given its attribute does not exist, so the namespace (and think_edit / think_followups settings hashes built
    # from vars(a)) is byte-identical to a run without this feature.
    lb = ap.add_argument_group("length batching (thinking-off runs; off unless a --length-batch-* split flag is given)")
    lb.add_argument("--length-batch-test", action="store_true", default=argparse.SUPPRESS,
                    help="TEST thinking-off runs: order rows by predicted length (thinking-on visible-answer length; "
                         "fallback prompt length) and size the batch per chunk (short / long)")
    lb.add_argument("--length-batch-val", action="store_true", default=argparse.SUPPRESS,
                    help="the same for VAL thinking-off runs (short batch only while the 800-token loop gate is active)")
    lb.add_argument("--length-short-batch", type=int, default=argparse.SUPPRESS,
                    help="short-chunk batch (default: --off-test-batch-short, else --test-big-batch; none -> base)")
    lb.add_argument("--length-long-batch", type=int, default=argparse.SUPPRESS,
                    help="long-chunk batch cap (default: --off-completion-batch-size)")
    lb.add_argument("--length-short-quantile", type=float, default=argparse.SUPPRESS,
                    help="short = predictor <= this quantile of the fit+val predictor (default 0.75)")
    lb.add_argument("--length-retry-batch", type=int, default=argparse.SUPPRESS,
                    help="a call whose base batch is <= this is a memory-abort retry: no short batch (default 4)")
    lb.add_argument("--length-pred-dir", default=argparse.SUPPRESS,
                    help="gens dir holding <split>_on.jsonl / fit_on / val_on (default: the run's, then the pair's)")
    return ap


def _ints(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def sampling_for(a, mode: str) -> dict:
    """Per-model card values, overridable per mode on the CLI. presence_penalty: the card value iff
    --penalties card_openai, else 0. An unverified entry is refused unless --accept-unverified-sampling, or unless
    temperature, top_p and top_k are all given on the CLI for this mode (the penalty then still needs the flag)."""
    e = model_entry(a.model)
    base = dict(e[mode])
    cli = {k: getattr(a, f"{k}_{mode}") for k in ("temperature", "top_p", "top_k")}
    for k, v in cli.items():
        if v is not None:
            base[k] = v
    all_cli = all(v is not None for v in cli.values())
    card_pp = e[mode].get("presence_penalty")
    if a.penalties == "card_openai" and card_pp is None:
        raise SystemExit(f"THINK_FAIL --penalties card_openai: the {a.model} card gives no presence_penalty value "
                         f"for {mode}")
    needs_card_pp = a.penalties == "card_openai" and float(card_pp) != 0.0
    if not e["verified"] and not a.accept_unverified_sampling and (not all_cli or needs_card_pp):
        raise SystemExit(f"THINK_FAIL sampling for {a.model!r} ({mode}) is TO VERIFY against its model card; pass "
                         f"--accept-unverified-sampling or all of --temperature-{mode}/--top-p-{mode}/--top-k-{mode}")
    base.pop("presence_penalty", None)
    base["presence_penalty"] = float(card_pp) if a.penalties == "card_openai" else 0.0
    base["repetition_penalty"] = float(e[mode].get("repetition_penalty", 1.0))
    return base


# Stage-level parameters: NOT part of config.json (which defines generations / extractions), validated per stage
# (stage<k>_config.json), so changing e.g. the stage-4 grid refuses only stage 4, never regenerates stages 0-1.
STAGE_KEYS = {3: ("oracle_layers", "oracle_positions", "oracle_stop", "n_boot"),
              4: ("arm_layers", "strengths", "n_random", "random_seed", "token_ratio_max", "n_boot")}
NON_GEN_KEYS = {"oracle_layers", "oracle_positions", "oracle_stop", "n_boot", "arm_layers", "strengths", "n_random",
                "random_seed", "token_ratio_max", "success_R"}


def gen_config(cfg: dict) -> dict:
    """The part of the config that defines generations and extractions (config.json, arm headers, deltas)."""
    return {k: v for k, v in cfg.items() if k not in NON_GEN_KEYS}


def stage_config(cfg: dict, stage: int, step3: Optional[dict] = None) -> dict:
    """Stage 4 also records a hash of the step-3 result it builds on (the oracle pick), so redoing stage 3 with a
    different outcome refuses a stale stage 4."""
    out = dict(gen=C.config_hash(gen_config(cfg)), **{k: cfg[k] for k in STAGE_KEYS[stage]})
    if stage == 4:
        out["step3_sha"] = C.config_hash(step3) if step3 is not None else None
    return out


def matched_cap(cfg: dict) -> int:
    """Largest cap present in BOTH modes: the gate and R compare thinking-on and thinking-off at this cap."""
    common = set(cfg["caps_off"]) & set(cfg["caps_on"])
    if not common:
        raise SystemExit("THINK_FAIL --caps-off and --caps-on share no cap (the gate needs a matched cap)")
    return max(common)


def _repos(model: str) -> dict:
    e = model_entry(model)
    return dict(on=e["on_repo"], off=e["off_repo"]) if e.get("cross") else dict(on=e["repo"], off=e["repo"])


def make_config(a, data_sha: Dict[str, str]) -> dict:
    ec = model_entry(a.model).get("caps", {})
    caps_off = sorted(_ints(a.caps_off or ec.get("off", DEFAULT_CAPS["off"])))
    caps_on = sorted(_ints(a.caps_on or ec.get("on", DEFAULT_CAPS["on"])))
    pos = [p for p in a.oracle_positions.split(",") if p]
    bad = [p for p in pos if p not in ORACLE_POSITIONS]
    if bad:
        raise SystemExit(f"THINK_FAIL unknown oracle positions {bad}")
    if a.n_random < 3:
        raise SystemExit("THINK_FAIL --n-random must be >= 3 (plan)")
    if a.gemma_anchor != "native" and model_family(a.model) != "gemma-4":
        raise SystemExit("THINK_FAIL --gemma-anchor applies to Gemma-4 only")
    cfg = dict(version=2, backend=a.backend, scorer_sha1=T.file_sha1(T.__file__), model=a.model, task=a.task, data_sha1=data_sha, seed=a.seed, n_fit=a.n_fit, n_val=a.n_val,
                n_test=a.n_test, n_samples=a.n_samples, gen_seed=a.gen_seed, caps_off=caps_off, caps_on=caps_on,
                prompt_suffix=a.prompt_suffix, sampling={m: sampling_for(a, m) for m in ("off", "on")},
                penalties=a.penalties, sampling_verified=bool(model_entry(a.model)["verified"]),
                repos=_repos(a.model), exclude_data_sha1=data_sha.get("exclude"),
                extra_stop_ids=dict(on=extra_stops(a.model, True), off=extra_stops(a.model, False)),
                gemma_anchor=a.gemma_anchor,
                extract_layers=a.extract_layers, arm_layers=a.arm_layers, strengths=C.parse_strengths(a.strengths),
                oracle_layers=a.oracle_layers, oracle_positions=pos, n_random=a.n_random, random_seed=a.random_seed,
                token_ratio_max=a.token_ratio_max, oracle_stop=a.oracle_stop, success_R=a.success_R,
                loop=dict(n=a.loop_n, window=a.loop_window, min_repeats=a.loop_min_repeats), n_boot=a.n_boot,
                extract_mode=a.extract_mode, positions="generated", chunk_rows=a.chunk_rows)
    matched_cap(cfg)
    return cfg


# ------------------------------------------------------------------------------------------------------------ setup
@dataclass
class Ctx:
    a: argparse.Namespace
    cfg: dict
    out: str
    items: Dict[str, dict]
    splits: dict
    b: object = None                     # the (thinking-on) backend; also thinking-off unless cross-checkpoint
    style: Optional[C.ThinkStyle] = None
    off_prefill: Tuple[int, ...] = ()
    b_off: object = None                 # cross-checkpoint models only: the thinking-off sibling checkpoint
    style_off: Optional[C.ThinkStyle] = None

    @property
    def gen_hash(self) -> str:
        return C.config_hash(gen_config(self.cfg))

    @property
    def cap_m(self) -> int:
        return matched_cap(self.cfg)

    def p(self, *parts) -> str:
        return os.path.join(self.out, *parts)


def out_dir(a) -> str:
    """<out_root>/<model>/<task>[_<tag>][_pen-<penalties>]: a penalised run never shares a dir with the main one."""
    name = a.task + (f"_{a.tag}" if a.tag else "") + (f"_pen-{a.penalties}" if a.penalties != "none" else "")
    return os.path.join(a.out_root, a.model, name)


def setup(a) -> Ctx:
    data_sha = {"fit": T.file_sha1(a.fit_data), "test": T.file_sha1(a.test_data)}
    if a.exclude_data:
        data_sha["exclude"] = T.file_sha1(a.exclude_data)
    if a.task == "math_l5" and not a.exclude_data:
        raise SystemExit("THINK_FAIL math_l5 needs --exclude-data (the MATH-500 file whose problems are excluded)")
    cfg = make_config(a, data_sha)
    out = out_dir(a)
    # validate BEFORE anything is written (refuse a mismatched resume)
    C.check_or_init_config(os.path.join(out, "config.json"), gen_config(cfg), write=False)
    if a.task in T.MATH_LIKE and not a.allow_single_subject:
        subj = T.subjects(a.fit_data)
        if subj is not None and len(subj) < 2:
            raise SystemExit(f"THINK_FAIL --fit-data has a single MATH subject {sorted(subj)}; concatenate all train "
                             "subjects or pass --allow-single-subject")
    fit_pool = T.load_items(a.task, a.fit_data, "fitval")
    test_pool = T.load_items(a.task, a.test_data, "test")
    n_excl = 0
    if a.exclude_data:
        test_pool, n_excl = T.exclude_overlap(test_pool, T.load_items("math500", a.exclude_data, "exclude"))
        if a.task == "math_l5":
            # MATH-500 is a subset of the MATH test split (PRM800K README), so EVERY Level-5 MATH-500 problem must be
            # found and dropped from the Level-5 test pool; a shortfall means the text match failed -> refuse
            want = T.count_level(a.exclude_data, 5)
            if n_excl < want:
                raise SystemExit(f"THINK_FAIL math_l5: only {n_excl} of the {want} Level-5 MATH-500 problems were "
                                 "matched in the MATH test file (exclusion by problem text failed)")
            if n_excl > want:
                print(f"WARN math_l5: {n_excl} test items excluded > {want} Level-5 MATH-500 problems "
                      "(duplicate problem texts in the MATH test file)", flush=True)
    splits = T.make_splits(fit_pool, test_pool, a.n_fit, a.n_val, a.n_test, a.seed)
    splits["data_sha1"] = data_sha
    splits["n_excluded_by_exclude_data"] = n_excl
    sp_path = os.path.join(a.out_root, "splits", f"{a.task}_seed{a.seed}_{a.n_fit}_{a.n_val}_{a.n_test}.json")
    C.check_or_init_config(sp_path, splits, write=False)   # model-independent; must match across models
    C.check_or_init_config(sp_path, splits)
    C.check_or_init_config(os.path.join(out, "config.json"), gen_config(cfg))
    C.atomic_write_json(os.path.join(out, "splits.json"), splits)
    items = {it["id"]: it for it in fit_pool + test_pool}
    return Ctx(a, cfg, out, items, splits)


def _load(ctx: Ctx, repo: str):
    from steering.backends import load_backend as LB
    kw = dict(enable_thinking=False)
    if ctx.a.backend == "mlx":
        kw.update(completion_batch_size=ctx.a.completion_batch_size, prefill_batch_size=ctx.a.prefill_batch_size)
    return LB(repo, ctx.a.backend, **kw)


def load_backend(ctx: Ctx, thinking_on: bool = True):
    """The backend generating mode `thinking_on` (one checkpoint for both modes, except cross-checkpoint models)."""
    if is_cross(ctx.cfg["model"]):
        # one checkpoint in memory at a time: switching mode frees the other sibling first (its style is kept)
        if thinking_on:
            if ctx.b is None:
                _free(ctx, "b_off")
                attach_cross(ctx, _load(ctx, ctx.cfg["repos"]["on"]), True)
            return ctx.b
        if ctx.b_off is None:
            _free(ctx, "b")
            attach_cross(ctx, _load(ctx, ctx.cfg["repos"]["off"]), False)
        return ctx.b_off
    if ctx.b is None:
        attach(ctx, _load(ctx, ctx.cfg["repos"]["on"]))
    return ctx.b


def _free(ctx: Ctx, attr: str) -> None:
    """Drop a loaded backend (cross-checkpoint models): del + gc, then mx.clear_cache() for the mlx backend only."""
    b = getattr(ctx, attr)
    if b is None:
        return
    is_mlx = getattr(b, "name", "") == "mlx"
    setattr(ctx, attr, None)
    del b
    import gc
    gc.collect()
    if is_mlx:
        try:
            import mlx.core as mx
            mx.clear_cache()
        except Exception:                      # never fail a run on a cache-clear problem
            pass
    print(f"FREE {attr}", flush=True)


def style_for(ctx: Ctx, thinking_on: bool) -> C.ThinkStyle:
    return ctx.style_off if (is_cross(ctx.cfg["model"]) and not thinking_on) else ctx.style


def attach_cross(ctx: Ctx, b, thinking_on: bool) -> None:
    """Cross-checkpoint model (e.g. LFM2.5 Thinking vs Instruct): no thinking switch in the template, so the style
    comes from the tokenizer: <think> / </think> ids, block opened by the MODEL (on_prompt_opens=False). A
    checkpoint whose tokenizer lacks the tags (possible for the Instruct sibling) gets end_id=-1 (never matches)."""
    tok = b.tokenizer
    with prompt_mode(b, thinking_on):
        rendered = b.chat_text([{"role": "user", "content": "x"}])
    apply_stop_ids(ctx, b, thinking_on)
    check_stop_tokens(b, rendered)
    ids = [tok.convert_tokens_to_ids(t) for t in ("<think>", "</think>")]
    unk = getattr(tok, "unk_token_id", None)
    ok = all(i is not None and i != unk and i >= 0 for i in ids) and \
        all(list(tok.encode(t, add_special_tokens=False)) == [i] for t, i in zip(("<think>", "</think>"), ids))
    if thinking_on and not ok:
        raise SystemExit("THINK_FAIL cross-checkpoint thinking model: <think>/</think> are not single real tokens")
    # R1-Distill: the template itself opens the block ("<｜Assistant｜><think>\n"): thinking starts at generated
    # token 0 and the model emits </think>; LFM2.5 Thinking: the model writes <think> itself
    opens = bool(thinking_on and ok and rendered.rstrip().endswith("<think>"))
    st = C.ThinkStyle("think_tag", ids[0] if ok else None, ids[1] if ok else -1, opens)
    if thinking_on:
        ctx.b, ctx.style = b, st
    else:
        ctx.b_off, ctx.style_off = b, st


def check_style_ids(tok, style: C.ThinkStyle) -> None:
    """The thinking open / end tags must be real single tokens of this tokenizer (not unk, not split), else the
    id-level thinking/answer split and the answer-start position would silently be wrong -> fail loudly."""
    tags = {"think_tag": ("<think>", "</think>"), "channel": ("<|channel>", "<channel|>")}[style.name]
    unk = getattr(tok, "unk_token_id", None)
    for tag, i in zip(tags, (style.open_id, style.end_id)):
        enc = list(tok.encode(tag, add_special_tokens=False))
        if i is None or i == unk or (isinstance(i, int) and i < 0) or enc != [i]:
            raise SystemExit(f"THINK_FAIL tokenizer: {tag!r} is not a single real token (id {i}, encodes to {enc})")


def apply_stop_ids(ctx: Ctx, b, thinking_on: bool) -> None:
    """Union the model's verified extra_stop_ids into the backend's stop set (backends that expose `stop_tokens`),
    then record the FINAL stop set per mode in <out>/stop_tokens.json; a resume with a different final set is refused
    (so one pair never mixes stop sets)."""
    if getattr(b, "stop_tokens", None) is None:
        return
    b.stop_tokens = set(int(x) for x in b.stop_tokens) | set(extra_stops(ctx.cfg["model"], thinking_on))
    mode = "on" if thinking_on else "off"
    path = ctx.p("stop_tokens.json")
    rec = json.load(open(path)) if os.path.exists(path) else {}
    final = sorted(b.stop_tokens)
    if mode in rec and rec[mode] != final:
        raise C.ConfigMismatch(f"THINK_CONFIG_MISMATCH {path}: the {mode} stop set {final} differs from the stored "
                               f"{rec[mode]}")
    if rec.get(mode) != final:
        rec[mode] = final
        C.atomic_write_json(path, rec)


def check_stop_tokens(b, rendered: str) -> None:
    """Audit G1: the template's end-of-turn token must be a generation stop token, else every row runs to the cap and
    scores wrong silently (MLXBackend._stop_tokens swallows a missing generation_config.json). Checked for backends
    that expose `stop_tokens` (MLXBackend); `<|im_end|>` (Qwen / Granite / MiniCPM5 / LFM) or `<turn|>` (Gemma-4)."""
    stops = getattr(b, "stop_tokens", None)
    if stops is None:
        return
    for tag in ("<|im_end|>", "<turn|>"):
        if tag in rendered:
            i = b.tokenizer.convert_tokens_to_ids(tag)
            if i not in stops:
                raise SystemExit(f"THINK_FAIL stop tokens {sorted(stops)} lack the end-of-turn token {tag!r} (id {i})")
            return
    eos = getattr(b.tokenizer, "eos_token_id", None)    # e.g. R1-Distill: "<｜end▁of▁sentence｜>" (151643)
    if eos is not None and eos not in stops:
        raise SystemExit(f"THINK_FAIL stop tokens {sorted(stops)} lack the tokenizer eos id {eos}")


def attach(ctx: Ctx, b) -> None:
    """Detect the template style from the model's own chat template; build the Gemma empty_channel prefill."""
    ctx.b = b
    msgs = [{"role": "user", "content": "x"}]
    with prompt_mode(b, False):
        off_text = b.chat_text(msgs)
    with prompt_mode(b, True):
        on_text = b.chat_text(msgs)
    tok = b.tokenizer
    ctx.style = C.detect_style(off_text, on_text, tok.convert_tokens_to_ids)
    check_style_ids(tok, ctx.style)
    apply_stop_ids(ctx, b, True)
    apply_stop_ids(ctx, b, False)
    check_stop_tokens(b, off_text)
    ctx.b_off, ctx.style_off = b, ctx.style
    if ctx.style.name == "channel" and ctx.cfg["gemma_anchor"] == "empty_channel":
        ids = tuple(tok.encode(C.EMPTY_CHANNEL, add_special_tokens=False))
        if not ids or ids[0] != ctx.style.open_id or ids[-1] != ctx.style.end_id:
            raise RuntimeError(f"empty_channel prefill tokenises unexpectedly: {ids}")
        ctx.off_prefill = ids
    if ctx.style.name == "think_tag" and ctx.cfg["gemma_anchor"] != "native":
        raise SystemExit("THINK_FAIL --gemma-anchor applies to Gemma-4 only")


@contextlib.contextmanager
def prompt_mode(b, thinking: bool, prefill: Sequence[int] = ()):
    """Thinking on/off for chat_text/chat_tokens/generate (Backend.enable_thinking), optionally appending `prefill`
    ids to every generation prompt (instance-level chat_tokens override; restored on exit)."""
    old = b.enable_thinking
    b.enable_thinking = thinking
    if prefill:
        orig = type(b).chat_tokens
        b.chat_tokens = lambda msgs, add_generation_prompt=True: list(orig(b, msgs, add_generation_prompt)) + list(prefill)
    try:
        yield
    finally:
        b.enable_thinking = old
        if prefill:
            del b.__dict__["chat_tokens"]


class OpenAIPresencePenalty:
    """Per-row, stateful presence penalty with OpenAI / vLLM semantics: subtract `penalty` ONCE from the logit of every
    distinct token id GENERATED so far; prompt tokens never count.

    mlx_vlm 0.8.0 API (generate/ar.py, read as text):
      * prompt step, PromptProcessingBatch (l.2490-2498): `processor(mx.array(self._token_context[i]), logits)` with
        the PROMPT ids as context -> __call__ is a no-op here (nothing generated yet);
      * decode, GenerationBatch (l.1230-1247): `if hasattr(processor, "process_last_token"): sample_logits =
        processor.process_last_token(last_tokens[i], sample_logits)`, where last_tokens are this step's inputs, i.e.
        the token generated at the previous step -> accumulate it, then penalise every seen id;
      * per-row lists come from BatchGenerator.insert(logits_processors=[...]) (l.3279-3310; one list per prompt);
        `_clone_or_share_logits_processor` (l.3910) uses clone() where mlx_vlm copies processors.
    Works on numpy arrays too (CPU tests); mlx is imported only for mlx arrays."""

    def __init__(self, penalty: float):
        self.penalty = float(penalty)
        self.seen: set = set()

    def clone(self) -> "OpenAIPresencePenalty":
        return OpenAIPresencePenalty(self.penalty)

    def __call__(self, tokens, logits):            # prompt-only step: prompt ids are never penalised
        return self._apply(logits)

    def process_last_token(self, token, logits):
        if isinstance(token, (list, tuple)):        # defensive: a (1,)-shaped row from inputs.tolist()
            token = token[-1]
        self.seen.add(int(token))
        return self._apply(logits)

    def _apply(self, logits):
        if not self.seen or not self.penalty:
            return logits
        ids = sorted(self.seen)
        if isinstance(logits, np.ndarray):
            out = logits.copy()
            out[:, ids] -= self.penalty
            return out
        import mlx.core as mx
        logits[:, mx.array(ids, dtype=mx.int32)] -= self.penalty   # idiom of mlx_vlm sample_utils.py l.475
        return logits


class RepetitionPenaltyProcessor:
    """Per-row HF-semantics repetition penalty, as transformers 5.23.0 generation/logits_process.py
    RepetitionPenaltyLogitsProcessor (read as text; class at l.306): "applied at most once per token", "the considered
    tokens include the prompt by default", and `torch.where(score < 0, score * penalty, score / penalty)` (l.416).
    So: every distinct id in the PROMPT and in the output so far; positive logits divided, negative multiplied.
    mlx_vlm API as for OpenAIPresencePenalty: the prompt step calls __call__(prompt ids, logits) -> seed + apply;
    decode calls process_last_token(previous generated token, logits) -> add + apply. clone() = fresh state."""

    def __init__(self, penalty: float):
        self.penalty = float(penalty)
        self.seen: set = set()

    def clone(self) -> "RepetitionPenaltyProcessor":
        return RepetitionPenaltyProcessor(self.penalty)

    def __call__(self, tokens, logits):
        self.seen.update(int(t) for t in np.asarray(tokens).reshape(-1).tolist())
        return self._apply(logits)

    def process_last_token(self, token, logits):
        if isinstance(token, (list, tuple)):
            token = token[-1]
        self.seen.add(int(token))
        return self._apply(logits)

    def _apply(self, logits):
        if not self.seen or self.penalty == 1.0:
            return logits
        ids = sorted(self.seen)
        if isinstance(logits, np.ndarray):
            out = logits.copy()
            sc = out[:, ids]
            out[:, ids] = np.where(sc < 0, sc * self.penalty, sc / self.penalty)
            return out
        import mlx.core as mx
        idx = mx.array(ids, dtype=mx.int32)
        sc = logits[:, idx]
        logits[:, idx] = mx.where(sc < 0, sc * self.penalty, sc / self.penalty)
        return logits


@contextlib.contextmanager
def sampler_penalties(b, presence: float, repetition: float = 1.0):
    """Opt-in OpenAI-semantics presence penalty for MLXBackend.generate (which inserts prompts without logits
    processors): ar.BatchGenerator is swapped, inside this block only, for a subclass whose insert() gives EACH
    prompt its own fresh OpenAIPresencePenalty (no shared state across rows). mlx_vlm's own presence penalty
    (sample_utils.make_presence_penalty: a 20-token window over prompt + output) is never used."""
    protos = ([OpenAIPresencePenalty(presence)] if presence else []) + \
        ([RepetitionPenaltyProcessor(repetition)] if repetition not in (None, 1.0) else [])
    if not protos:
        yield
        return
    if getattr(b, "name", "") != "mlx":
        raise SystemExit("THINK_FAIL sampler penalties (presence / repetition) are implemented for the mlx backend only")
    from mlx_vlm.generate import ar
    Orig = ar.BatchGenerator

    class _BG(Orig):
        def insert(self, prompts, *args, **kw):
            if kw.get("logits_processors") is None and len(args) < 3:
                kw["logits_processors"] = [[p.clone() for p in protos] for _ in range(len(prompts))]
            return super().insert(prompts, *args, **kw)

    ar.BatchGenerator = _BG
    try:
        yield
    finally:
        ar.BatchGenerator = Orig


def prompt_format(ctx: Ctx, thinking_on: bool) -> str:
    """"user" (default: the directive appended to the user prompt) or "system" (the directive as the system prompt,
    the question alone as the user prompt; e.g. the Qwen2.5-Math-Instruct card's CoT format)."""
    return model_entry(ctx.cfg["model"]).get("prompt_format", {}).get("on" if thinking_on else "off", "user")


def convs(ctx: Ctx, ids: Sequence[str], thinking_on: bool = True) -> List[list]:
    if prompt_format(ctx, thinking_on) == "system":
        return [[{"role": "system", "content": ctx.cfg["prompt_suffix"]},
                 {"role": "user", "content": ctx.items[i]["question"].rstrip()}] for i in ids]
    return [[{"role": "user", "content": T.user_prompt(ctx.items[i]["question"], ctx.cfg["prompt_suffix"])}]
            for i in ids]


# ------------------------------------------------------------------------------------------------------- generation
def make_record(ctx: Ctx, iid: str, sample: int, o, thinking_on: bool, cap: int, derived_caps: Sequence[int]) -> dict:
    tok = load_backend(ctx, thinking_on).tokenizer
    style = style_for(ctx, thinking_on)
    lp = ctx.cfg["loop"]
    gold = ctx.items[iid]["gold"]
    ids = list(o.token_ids) if o.token_ids is not None else tok.encode(o.raw_text, add_special_tokens=False)

    def view(t: List[int], cap_hit: bool, finish: Optional[str]) -> dict:
        sp = C.split_generated(t, style, thinking_on)
        ans = None if sp["answer_ids"] is None else tok.decode(sp["answer_ids"], skip_special_tokens=True).strip()
        sc = T.score(ctx.cfg["task"], ans, gold)
        ls = C.loop_stats(t, lp["n"], lp["window"], lp["min_repeats"])
        # cap hits count as WRONG (WSP control); correct_raw keeps the scorer's verdict on the truncated text
        return dict(answer_text=ans, pred=sc["pred"], extract=sc["extract"], correct=bool(sc["correct"] and not cap_hit),
                    correct_raw=bool(sc["correct"]), n_gen=len(t),
                    n_think=int(sp["n_think"]), n_answer=0 if sp["answer_ids"] is None else len(sp["answer_ids"]),
                    think_closed=sp["think_closed"], think_start=sp["think_start"], think_end=sp["think_end"],
                    cap_hit=bool(cap_hit), finish_reason=finish, loop=ls["loop"], max_ngram_count=ls["max_ngram_count"])

    hit = (o.finish_reason == "length") if o.finish_reason is not None else len(ids) >= cap
    rec = dict(id=iid, sample=sample, gold=gold, prompt=T.user_prompt(ctx.items[iid]["question"],
                                                                       ctx.cfg["prompt_suffix"]),
               raw_text=o.raw_text, token_ids=ids, n_prompt=o.n_prompt_tokens, **view(ids, hit, o.finish_reason))
    rec["caps"] = {}
    for c in derived_caps:
        if c >= cap:
            continue
        if len(ids) < c and not hit:
            rec["caps"][str(c)] = {k: rec[k] for k in ("answer_text", "pred", "extract", "correct", "correct_raw", "n_gen", "n_think",
                                                       "n_answer", "think_closed", "think_start", "think_end", "cap_hit",
                                                       "finish_reason", "loop", "max_ngram_count")}
        else:
            rec["caps"][str(c)] = view(ids[:c], True, "length(derived)")
    return rec


def _chunk_seed(base: int, arm: str, split: str, chunk_index: int) -> int:
    """Seed of chunk `chunk_index` of the FIXED partition of an arm's rows (independent of what is already done)."""
    h = hashlib.sha1(f"{arm}|{split}|{chunk_index}".encode()).hexdigest()
    return base + int(h[:6], 16)


def _length_on(ctx: Ctx, split: str, thinking_on: bool) -> bool:
    """length_batching is opt-in: False (and length_batch.py never imported) unless a --length-batch-<split> flag."""
    return not thinking_on and bool(getattr(ctx.a, f"length_batch_{split}", False))


def _jnum(x: float):
    return x if np.isfinite(x) else "inf"


def _length_plan(ctx: Ctx, arm: str, split: str, keys, thinking_on: bool, b, prefill) -> dict:
    """The length-ordered partition of ALL of this arm's rows (scripts/think/length_batch.py); logged to
    gens/length_batch_log.jsonl and the console."""
    import length_batch as LB

    def prompt_lens(item_ids):
        with prompt_mode(b, thinking_on, prefill):
            return [len(b.chat_tokens(cv)) for cv in convs(ctx, item_ids, thinking_on)]

    q = float(getattr(ctx.a, "length_short_quantile", LB.DEFAULT_Q))
    if not 0.0 < q <= 1.0:
        raise SystemExit(f"THINK_FAIL --length-short-quantile {q} not in (0, 1]")
    if hasattr(ctx.a, "test_big_batch") and not hasattr(ctx.a, "length_long_batch"):
        # think_followups writes its per-run batch INTO --off-completion-batch-size: the long cap must be explicit
        raise SystemExit("THINK_FAIL length batching in think_followups needs --length-long-batch (the persisted off "
                         "batch, e.g. 6)")
    pr = LB.predictor(ctx, split, [k[0] for k in keys], prompt_lens, out_dir, q)
    ok, ref = LB.short_ok(ctx, arm, split, pr, int(max(ctx.cfg["caps_off"])), out_dir)
    parts = LB.partition(keys, pr["pred"], pr["threshold"], ctx.cfg["chunk_rows"])
    sha = LB.partition_sha(parts)
    ns = sum(len(p["keys"]) for p in parts if p["regime"] == "short")
    info = dict(split=split, arm=arm, source=pr["source"], basis=pr["basis"], threshold=pr["threshold"], q=q,
                n_threshold=pr["n_threshold"], n_inf_dropped=pr["n_inf_dropped"], short_allowed=ok, reference=ref,
                pred_dir=pr["dir"], rows=len(keys), short_rows=ns,
                long_rows=len(keys) - ns, chunks=[[p["regime"], len(p["keys"])] for p in parts], partition=sha,
                time=time.strftime("%Y-%m-%d %H:%M:%S"))
    LB.log_plan(ctx.p("gens", "length_batch_log.jsonl"), info)
    print(f"LENGTH_BATCH {split}/{arm} source={pr['source']} threshold={pr['threshold']:.1f} (q {q:g}, fit+val "
          f"n {pr['n_threshold']}) short {ns} long {len(keys) - ns} chunks {len(parts)} partition {sha}"
          + ("" if pr["source"] == "on_answer" else f" (fallback: {pr['basis']})") + f"; short batch: {ref['why']}",
          flush=True)
    return dict(parts=parts, pred=pr["pred"], source=pr["source"], sha=sha, LB=LB, short_ok=ok)


def run_arm(ctx: Ctx, arm: str, split: str, ids: Sequence[str], thinking_on: bool, steering_spec: dict,
            steering=None, derived_caps: Sequence[int] = (), cap: Optional[int] = None,
            off_batch: Optional[int] = None) -> C.RecordStore:
    """Generate (resumably) one arm on `ids`. `steering_spec` is the JSON identity of the intervention (stored in the
    jsonl header; a different spec under the same arm name refuses to resume). `steering(rows)` -> Steering|None."""
    mode = "on" if thinking_on else "off"
    smp = dict(ctx.cfg["sampling"][mode])          # copy: presence_penalty is popped below
    cap = cap or max(ctx.cfg["caps_on" if thinking_on else "caps_off"])
    prefill = () if thinking_on else ctx.off_prefill
    spec = dict(arm=arm, split=split, mode=mode, cap=cap, sampling=dict(smp), prefill=list(prefill), steering=steering_spec,
                derived_caps=sorted(derived_caps), config=ctx.gen_hash, chunk_rows=ctx.cfg["chunk_rows"])
    store = C.RecordStore(ctx.p("gens", f"{split}_{arm}.jsonl"), spec)
    keys = [(i, s) for i in ids for s in range(ctx.cfg["n_samples"])]
    todo = store.missing(keys)
    if not todo:
        return store
    b = load_backend(ctx, thinking_on)
    pres = smp.pop("presence_penalty", 0.0)
    repp = smp.pop("repetition_penalty", 1.0)
    t0 = time.time()
    R = ctx.cfg["chunk_rows"]
    done = 0
    lplan = _length_plan(ctx, arm, split, keys, thinking_on, b, prefill) if _length_on(ctx, split, thinking_on) else None
    parts = lplan["parts"] if lplan is not None else range(0, (len(keys) + R - 1) // R)
    for c in parts:                                       # fixed partition of ALL rows -> stable seed per chunk
        lp = None
        if lplan is not None:
            lp, c = c, c["index"]
            chunk = store.missing(lp["keys"])
        else:
            chunk = store.missing(keys[c * R:(c + 1) * R])
        if not chunk:
            continue
        sampling = SamplingConfig(max_new_tokens=cap, seed=_chunk_seed(ctx.cfg["gen_seed"], arm,
                                                                       split if lp is None else split + "|lb", c), **smp)
        cv = convs(ctx, [k[0] for k in chunk], thinking_on)
        rows = [k[0] for k in chunk]
        st = steering(rows) if steering is not None else None
        cb0 = getattr(b, "completion_batch_size", None)   # per-mode batch (runtime only; the backend reads it per call)
        cb = cb0 if thinking_on or cb0 is None else (off_batch or getattr(ctx.a, "off_completion_batch_size", 0) or cb0)
        if lp is not None:
            cb, lp["why"] = lplan["LB"].chunk_batch(lp["regime"], cb, ctx.a, split, lplan["LB"].is_gated(b),
                                                    lplan["short_ok"])
        tc = time.time()
        try:
            if cb0 is not None:
                b.completion_batch_size = cb
            with prompt_mode(b, thinking_on, prefill), sampler_penalties(b, pres, repp):
                outs = b.generate(cv, sampling, steering=st, row_keys=rows, desc=f"{split}/{arm}")
        finally:
            if cb0 is not None:
                b.completion_batch_size = cb0
        store.append([make_record(ctx, k[0], k[1], o, thinking_on, cap, derived_caps) for k, o in zip(chunk, outs)])
        with open(ctx.p("gens", "batch_log.jsonl"), "a", encoding="utf-8") as f:   # batch sizes per arm and chunk
            lrec = dict(split=split, arm=arm, mode=mode, chunk=c, rows=len(chunk), completion_batch=cb,
                        prefill_batch=getattr(b, "prefill_batch_size", None), secs=round(time.time() - tc, 1),
                        time=time.strftime("%Y-%m-%d %H:%M:%S"))
            if lp is not None:                            # length_batching only (off: the line is unchanged)
                pv = [lplan["pred"][k[0]] for k in chunk]
                lrec.update(order="length", regime=lp["regime"], batch_why=lp["why"], pred_source=lplan["source"],
                            pred_min=_jnum(min(pv)), pred_max=_jnum(max(pv)), partition=lplan["sha"],
                            max_gen=max((int(o.n_generated_tokens) for o in outs), default=0))
            f.write(json.dumps(lrec) + "\n")
        done += len(chunk)
        print(f"GEN {split}/{arm} {done}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    return store


def baseline(ctx: Ctx, split: str, ids: Sequence[str], thinking_on: bool) -> C.RecordStore:
    caps = ctx.cfg["caps_on" if thinking_on else "caps_off"]
    return run_arm(ctx, "on" if thinking_on else "off", split, ids, thinking_on, {"type": "none"}, None, caps)


# ------------------------------------------------------------------------------------------------------- extraction
def extract_last(b, seqs: Sequence[Sequence[int]], layers: Sequence[int], mode: str = "chunked") -> Dict[int, np.ndarray]:
    """Output of each layer at the LAST position of each sequence -> {layer: (N, H) float32}."""
    layers = sorted(set(int(l) for l in layers))
    if mode == "full" or getattr(b, "name", "") != "mlx":
        return b.extract([list(s) for s in seqs], layers, show_progress=False)
    import mlx.core as mx
    from steering.backends import mlx_backend as MB
    deepest = layers[-1]
    out = {l: np.zeros((len(seqs), b.hidden_size), np.float32) for l in layers}
    for n, t in enumerate(seqs):
        t = list(t)
        cache = b._prefill_cache(t[:-1])            # unsteered, chunked prefill of all but the last token
        store: dict = {}
        for l in layers:
            b._control(l).capture = {"store": store, "idx": l, "stop": l == deepest}
        try:
            b.lm(mx.array([t[-1:]], dtype=mx.int32), cache=cache)
        except MB._StopForward:
            pass
        finally:
            b._clear_controls()
        vals = [store[l][0, -1].astype(mx.float32) for l in layers]
        mx.eval(vals)
        for l, v in zip(layers, vals):
            out[l][n] = np.array(v)
        del cache
        if n % 32 == 31:
            mx.clear_cache()
    mx.clear_cache()
    return out


def layer_sets(ctx: Ctx) -> Tuple[List[int], List[int], List[int]]:
    nl = ctx.b.num_layers if ctx.b is not None else None
    cfg = ctx.cfg
    if nl is None:
        meta = json.load(open(ctx.p("deltas_meta.json")))
        nl = meta["num_layers"]
    arm = _ints(cfg["arm_layers"]) or C.default_layer_grid(nl)
    orc = _ints(cfg["oracle_layers"]) or arm
    # the extraction grid (config.json) does NOT depend on the stage-3/4 grids; those must be subsets of it
    ext = sorted(set(_ints(cfg["extract_layers"])) or
                 (set(C.extract_layer_grid(nl)) | set(C.default_layer_grid(nl))))
    if max(ext) >= nl or min(ext) < 0:
        raise SystemExit(f"THINK_FAIL layer out of range for {nl} layers")
    missing = sorted((set(arm) | set(orc)) - set(ext))
    if missing:
        raise SystemExit(f"THINK_FAIL arm/oracle layers {missing} are not in the extraction grid {ext}; "
                         "add them to --extract-layers (a new config / --tag)")
    return ext, arm, orc


def build_delta_inputs(ctx: Ctx, store: C.RecordStore, ids: Sequence[str]):
    """Sample-0 thinking-on trace per item -> (kept ids, on seqs, off seqs, fmt seqs, infos)."""
    b = ctx.b
    keep, on_s, off_s, fmt_s, infos = [], [], [], [], []
    enc = lambda t: b.tokenizer.encode(t, add_special_tokens=False)
    for i in ids:
        r = store.records[(i, 0)]
        cv = convs(ctx, [i])[0]
        with prompt_mode(b, True):
            on_p = b.chat_tokens(cv)
            on_text = b.chat_text(cv)
        with prompt_mode(b, False, ctx.off_prefill):
            off_p = b.chat_tokens(cv)
        with prompt_mode(b, False):
            off_text = b.chat_text(cv)
        if r["n_prompt"] != len(on_p):
            raise RuntimeError(f"{i}: on prompt length {len(on_p)} != generation prompt {r['n_prompt']}")
        res = C.answer_start_sequences(on_p, r["token_ids"], off_p, ctx.style)
        if res is None:
            continue
        fmt = C.fmt_prompt_ids(ctx.style, on_text, off_text, on_p, enc)
        info = dict(res[2], fmt_identical=bool(fmt == list(res[1])), n_fmt=len(fmt),
                    fmt_token_identity=bool(fmt[-1] == res[0][-1]))
        keep.append(i)
        on_s.append(res[0])
        off_s.append(res[1])
        fmt_s.append(fmt)
        infos.append(info)
    return keep, on_s, off_s, fmt_s, infos


def stage_extract(ctx: Ctx, split: str, store: C.RecordStore, ids: Sequence[str]) -> None:
    """Deltas for one split, checkpointed every --extract-chunk items (deltas_<split>.part<k>.npz, each validated
    by ids + layers + config hash on resume), then merged into deltas_<split>.npz and the parts removed.
    Stored per layer: d (total = on - off), dfmt (fmt - off; 0 where fmt == off, without an extra extraction) and
    dtrace (on - fmt)."""
    path = ctx.p(f"deltas_{split}.npz")
    ext, _, _ = layer_sets(ctx)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        if list(z["layers"]) == ext and str(z["config"]) == ctx.gen_hash:
            return
        raise C.ConfigMismatch(f"THINK_CONFIG_MISMATCH {path}")
    keep, on_s, off_s, fmt_s, infos = build_delta_inputs(ctx, store, ids)
    n_same = sum(x["fmt_identical"] for x in infos)
    if infos and n_same == len(infos):
        print(f"FMT {split}: the format-control prompt is token-identical to the thinking-off prompt for all "
              f"{len(infos)} items -> d_fmt = 0, no fmt extraction", flush=True)
    t0 = time.time()
    E = max(1, int(getattr(ctx.a, "extract_chunk", 32) or 32))
    parts = []
    for k in range(0, len(keep), E):
        pp = ctx.p(f"deltas_{split}.part{k // E}.npz")
        cid = keep[k:k + E]
        if os.path.exists(pp):
            z = np.load(pp, allow_pickle=False)
            if [str(x) for x in z["ids"]] == cid and list(z["layers"]) == ext and str(z["config"]) == ctx.gen_hash:
                parts.append(pp)
                continue
            raise C.ConfigMismatch(f"THINK_CONFIG_MISMATCH {pp}")
        H_on = extract_last(ctx.b, on_s[k:k + E], ext, ctx.cfg["extract_mode"])
        H_off = extract_last(ctx.b, off_s[k:k + E], ext, ctx.cfg["extract_mode"])
        need = [n for n in range(len(cid)) if not infos[k + n]["fmt_identical"]]
        H_fmt = {l: H_off[l].copy() for l in ext}
        if need:
            Hn = extract_last(ctx.b, [fmt_s[k + n] for n in need], ext, ctx.cfg["extract_mode"])
            for l in ext:
                H_fmt[l][need] = Hn[l]
        arrs = {"ids": np.array(cid), "layers": np.array(ext), "config": np.array(ctx.gen_hash)}
        for l in ext:
            arrs[f"d_{l}"] = (H_on[l] - H_off[l]).astype(np.float32)
            arrs[f"dfmt_{l}"] = (H_fmt[l] - H_off[l]).astype(np.float32)
            arrs[f"dtrace_{l}"] = (H_on[l] - H_fmt[l]).astype(np.float32)
            arrs[f"hoff_norm_{l}"] = np.linalg.norm(H_off[l], axis=1)
            arrs[f"hon_norm_{l}"] = np.linalg.norm(H_on[l], axis=1)
        tmp = pp + ".tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, pp)
        parts.append(pp)
        print(f"EXTRACT {split} {k + len(cid)}/{len(keep)} {time.time() - t0:.0f}s", flush=True)
    zs = [np.load(pp, allow_pickle=False) for pp in parts]
    arrs = {"ids": np.array(keep), "layers": np.array(ext), "config": np.array(ctx.gen_hash),
            "token_identity": np.array([x["token_identity"] for x in infos], bool),
            "fmt_identical": np.array([x["fmt_identical"] for x in infos], bool),
            "fmt_token_identity": np.array([x["fmt_token_identity"] for x in infos], bool),
            "n_on": np.array([x["n_on"] for x in infos], int), "n_off": np.array([x["n_off"] for x in infos], int)}
    for l in ext:
        for f in ("d", "dfmt", "dtrace", "hoff_norm", "hon_norm"):
            arrs[f"{f}_{l}"] = (np.concatenate([z[f"{f}_{l}"] for z in zs]) if zs else
                                np.zeros((0, 1), np.float32) if f.startswith("d") else np.zeros(0))
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)
    for pp in parts:
        os.remove(pp)
    print(f"EXTRACT {split} kept {len(keep)}/{len(ids)} (no closed trace: {len(ids) - len(keep)}; fmt == off: "
          f"{n_same}) {time.time() - t0:.0f}s", flush=True)


def load_deltas(ctx: Ctx, split: str) -> dict:
    z = np.load(ctx.p(f"deltas_{split}.npz"), allow_pickle=False)
    layers = [int(l) for l in z["layers"]]
    return dict(ids=[str(i) for i in z["ids"]], layers=layers, d={l: z[f"d_{l}"] for l in layers},
                dfmt={l: z[f"dfmt_{l}"] for l in layers}, dtrace={l: z[f"dtrace_{l}"] for l in layers},
                hoff={l: z[f"hoff_norm_{l}"] for l in layers}, token_identity=z["token_identity"],
                fmt_identical=z["fmt_identical"])


# ----------------------------------------------------------------------------------------------------------- stages
def _acc(store: C.RecordStore, ctx: Ctx, ids, cap=None):
    return C.per_item(store.records, ids, ctx.cfg["n_samples"], "correct", cap)


def _tok(store: C.RecordStore, ctx: Ctx, ids, cap=None):
    return C.per_item(store.records, ids, ctx.cfg["n_samples"], "n_gen", cap)


def stage0(ctx: Ctx) -> dict:
    ids = ctx.splits["test"]
    off = baseline(ctx, "test", ids, False)
    on = baseline(ctx, "test", ids, True)
    cfg = ctx.cfg
    res = dict(stage=0, split="test", n_items=len(ids), config=ctx.gen_hash, summaries={}, gaps={},
               model_notes=list(model_entry(cfg["model"]).get("notes", [])), repos=cfg["repos"],
               cross_checkpoint=is_cross(cfg["model"]))
    for c in cfg["caps_off"]:
        res["summaries"][f"off@{c}"] = C.summarize(off.records, ids, cfg["n_samples"], c)
    for c in cfg["caps_on"]:
        res["summaries"][f"on@{c}"] = C.summarize(on.records, ids, cfg["n_samples"], c)
    for co in cfg["caps_off"]:
        for cn in cfg["caps_on"]:
            res["gaps"][f"on@{cn}-off@{co}"] = C.gate(_acc(on, ctx, ids, cn), _acc(off, ctx, ids, co), cfg["n_boot"])
    cm = ctx.cap_m
    matched = f"on@{cm}-off@{cm}"
    unmatched = f"on@{max(cfg['caps_on'])}-off@{max(cfg['caps_off'])}"
    hit = {m: dict(cap_hit_rate=res["summaries"][f"{m}@{cm}"]["cap_hit_rate"],
                   loop_rate=res["summaries"][f"{m}@{cm}"]["loop_rate"]) for m in ("on", "off")}
    # matched caps: weight_space_programming.md ("at a matched cap"); cap-hit / loop rates of both cells alongside
    res["gate"] = dict(primary=matched, matched_cap=cm, rates=hit, **res["gaps"][matched])
    res["gate_unmatched"] = dict(primary=unmatched, **res["gaps"][unmatched])        # reported, not used
    res["n_boot"] = cfg["n_boot"]
    mx_ctx = model_entry(cfg["model"]).get("max_context_off")
    if mx_ctx:      # share of thinking-off rows whose prompt + generated tokens exceed the off model's context
        rows = [off.records[(i, s)] for i in ids for s in range(cfg["n_samples"])]
        res["off_over_max_context"] = dict(max_context=int(mx_ctx), share=float(np.mean(
            [r["n_prompt"] + r["n_gen"] > mx_ctx for r in rows])) if rows else None)
    C.atomic_write_json(ctx.p("step0.json"), res)
    g = res["gate"]
    print(f"STEP0 {cfg['model']} {cfg['task']} gap {g['gap']['diff']:+.3f} [{g['gap']['lo']:+.3f},{g['gap']['hi']:+.3f}] "
          f"gate={'PASS' if g['passed'] else 'CLOSED'} (matched cap {cm}; unmatched {unmatched}: "
          f"{res['gate_unmatched']['gap']['diff']:+.3f}) cap_hit on/off {hit['on']['cap_hit_rate']:.3f}/"
          f"{hit['off']['cap_hit_rate']:.3f} loop on/off {hit['on']['loop_rate']:.3f}/{hit['off']['loop_rate']:.3f}",
          flush=True)
    return res


def require_gate(ctx: Ctx) -> None:
    p = ctx.p("step0.json")
    if not os.path.exists(p):
        raise SystemExit("THINK_FAIL stage 0 has not run")
    if not json.load(open(p))["gate"]["passed"] and not ctx.a.ignore_gate:
        print("THINK_GATE_CLOSED (step-0 gap not positive with CI excluding 0); --ignore-gate overrides", flush=True)
        raise SystemExit(3)


def stage1(ctx: Ctx) -> None:
    require_gate(ctx)
    sp = ctx.splits
    load_backend(ctx)
    if ctx.a.cache_fit_off:                       # opt-in: nothing downstream reads fit thinking-off completions
        baseline(ctx, "fit", sp["fit"], False)
    baseline(ctx, "val", sp["val"], False)        # val thinking-off = the reference for stages 3-4
    # one split at a time: each on-store (token ids of 16k-token traces) is released after its extraction
    # thinking-on traces generate to max(caps_on); a trace still open at that cap gives no delta (dropped from the
    # fit / val / test deltas): counted per split -> step1.json + the STEP1 line
    unclosed = {}
    for split in ("fit", "val", "test"):          # test = the step-0 thinking-on runs (already complete)
        store = baseline(ctx, split, sp[split], True)
        stage_extract(ctx, split, store, sp[split])
        kept = set(load_deltas(ctx, split)["ids"])
        unclosed[split] = dict(unclosed=len([i for i in sp[split] if i not in kept]), total=len(sp[split]),
                               max_cap_on=max(ctx.cfg["caps_on"]))
        del store
    C.atomic_write_json(ctx.p("step1.json"), dict(stage=1, config=ctx.gen_hash, unclosed_traces=unclosed))
    print("STEP1 unclosed traces (no delta) " + " ".join(f"{k}={v['unclosed']}/{v['total']}" for k, v in
                                                          unclosed.items()) +
          f" at on-cap {max(ctx.cfg['caps_on'])}", flush=True)
    C.atomic_write_json(ctx.p("deltas_meta.json"), dict(num_layers=ctx.b.num_layers, hidden=ctx.b.hidden_size,
                                                        style=ctx.style.name, gemma_anchor=ctx.cfg["gemma_anchor"],
                                                        off_prefill=list(ctx.off_prefill)))
    print("STEP1_DONE", flush=True)


def require_deltas(d: dict, split: str) -> None:
    if not d["ids"]:
        raise SystemExit(f"THINK_FAIL no closed thinking-on traces on {split} (no deltas)")


def stage2(ctx: Ctx) -> dict:
    fit, val = load_deltas(ctx, "fit"), load_deltas(ctx, "val")
    require_deltas(fit, "fit")
    require_deltas(val, "val")
    res = dict(stage=2, config=ctx.gen_hash, n_fit=len(fit["ids"]), n_val=len(val["ids"]),
               token_identity_rate=float(np.mean(fit["token_identity"])) if len(fit["ids"]) else None, layers={})
    res["fmt_identical_rate"] = float(np.mean(fit["fmt_identical"]))
    res["fmt"] = {}
    for l in fit["layers"]:
        res["layers"][str(l)] = C.delta_geometry(fit["d"][l], val["d"][l], float(np.mean(fit["hoff"][l])))
        res["fmt"][str(l)] = C.fmt_geometry(fit["d"][l], fit["dfmt"][l])
    C.atomic_write_json(ctx.p("step2.json"), res)
    for l, g in res["layers"].items():
        print(f"STEP2 L{l} shared_fit {g['shared_frac_fit']:.3f} r2_val {g.get('r2_const_val', float('nan')):.3f} "
              f"cos_val {g.get('mean_cos_val', float('nan')):.3f}", flush=True)
    return res


class AnswerStartRowAdd(PerRowAddVector):
    """PerRowAddVector at the answer-start position ONLY: the last column of the prefill call that holds the last
    prompt token (phase "final"); no chunk, no decode positions."""

    def span(self, seq_len: int, phase: Optional[str] = None) -> Optional[str]:
        if phase == "final" or (phase is None and seq_len > 1):
            return "last"
        return None


def oracle_steering(deltas: dict, layer: int, positions: str):
    vecs = {i: deltas["d"][layer][k] for k, i in enumerate(deltas["ids"])}
    if positions == "generated":
        iv = PerRowAddVector(vecs, 1.0, "generated")
    else:
        iv = AnswerStartRowAdd(vecs, 1.0, "generated")
    st = Steering(layer, iv)
    return lambda rows: st


def check_stage_config(ctx: Ctx, stage: int, step3: Optional[dict] = None) -> dict:
    """Validate this stage's own grid / thresholds before it writes anything; refuses only this stage."""
    spec = stage_config(ctx.cfg, stage, step3)
    try:
        return C.check_or_init_config(ctx.p(f"stage{stage}_config.json"), spec)
    except C.ConfigMismatch as e:
        raise C.ConfigMismatch(str(e).replace("THINK_CONFIG_MISMATCH", "THINK_STAGE_MISMATCH") +
                               f" (delete step{stage}.json and stage{stage}_config.json to redo stage {stage}; "
                               "generations of unchanged arms are reused)")


def recovery(ctx: Ctx, arm_store, off_store, on_store, ids, cap_off=None, cap_on=None) -> dict:
    """R at the MATCHED cap by default (arm and thinking-off at cap_off, thinking-on at cap_on)."""
    cap_off = cap_off or ctx.cap_m
    cap_on = cap_on or ctx.cap_m
    a = _acc(arm_store, ctx, ids, cap_off)
    f = _acc(off_store, ctx, ids, cap_off)
    n = _acc(on_store, ctx, ids, cap_on)
    rec = C.bootstrap_recovery(a, f, n, ctx.cfg["n_boot"])
    rec["vs_off"] = C.bootstrap_diff(a, f, ctx.cfg["n_boot"])
    rec["acc"] = float(a.mean())
    rec["token_ratio_vs_off"] = float(_tok(arm_store, ctx, ids, cap_off).mean() / max(_tok(off_store, ctx, ids,
                                                                                           cap_off).mean(), 1e-9))
    return rec


def stage3(ctx: Ctx) -> dict:
    require_gate(ctx)
    val_ids = ctx.splits["val"]
    off = baseline(ctx, "val", val_ids, False)
    on = baseline(ctx, "val", val_ids, True)
    dv = load_deltas(ctx, "val")
    require_deltas(dv, "val")
    _, _, orc = layer_sets(ctx)
    check_stage_config(ctx, 3)
    cm = ctx.cap_m
    res = dict(stage=3, config=ctx.gen_hash, stage_config=stage_config(ctx.cfg, 3), matched_cap=cm,
               n_val=len(val_ids), n_with_delta=len(dv["ids"]),
               off=C.summarize(off.records, val_ids, ctx.cfg["n_samples"], cm),
               on=C.summarize(on.records, val_ids, ctx.cfg["n_samples"], cm), arms={})
    for l in orc:
        for pos in ctx.cfg["oracle_positions"]:
            arm = f"oracle_L{l}_{pos}"
            st = run_arm(ctx, arm, "val", val_ids, False, dict(type="oracle", layer=l, positions=pos, alpha=1.0),
                         oracle_steering(dv, l, pos), ctx.cfg["caps_off"])
            res["arms"][arm] = dict(layer=l, positions=pos, summary=C.summarize(st.records, val_ids,
                                                                                ctx.cfg["n_samples"], cm),
                                    recovery=recovery(ctx, st, off, on, val_ids))
    Rs = {k: v["recovery"]["R"] for k, v in res["arms"].items() if v["recovery"]["R"] is not None}
    best = max(Rs, key=Rs.get) if Rs else None
    res["best"] = best
    res["best_R"] = Rs.get(best) if best else None
    res["stop"] = bool(best is None or Rs[best] < ctx.cfg["oracle_stop"])
    res["stop_reason"] = (None if not res["stop"] else
                          "no oracle arm has a defined R (val gap <= 0)" if best is None else
                          f"best oracle R < {ctx.cfg['oracle_stop']}")
    C.atomic_write_json(ctx.p("step3.json"), res)
    fb = res["arms"][best]["recovery"]["frac_bad_gap"] if best else None
    print(f"STEP3 best {best} R={res['best_R']} stop={res['stop']} frac_bad_gap={fb} "
          f"(R CI is conditional on bootstrap gap > 0)", flush=True)
    if res["stop"]:
        print("THINK_STOP oracle", flush=True)
    return res


def const_steering(vec: np.ndarray, layer: int, alpha: float):
    st = Steering(layer, AddVector(np.asarray(vec, np.float32), float(alpha), "generated"))
    return lambda rows: st


def _skey(s) -> str:
    return "raw" if s == "raw" else f"s{s:g}"


def select_const(rows: List[dict], off_tokens: float, ratio_max: float) -> Tuple[dict, bool]:
    """Best val accuracy among configs within the token budget (tie: fewer tokens, then lower layer); if none is
    within budget, the best overall with token_constraint_met=False."""
    ok = [r for r in rows if r["mean_gen_tokens"] <= ratio_max * off_tokens]
    pool = ok or rows
    best = sorted(pool, key=lambda r: (-r["acc"], r["mean_gen_tokens"], r["layer"]))[0]
    return best, bool(ok)


def test_off_batch(ctx: Ctx, test_arm: str, val_arm: Optional[str]) -> int:
    """Thinking-off batch for one stage-4 test run, from the SAME setting's val generations (reviewer, user-approved
    2026-12-02): the KV cache is sized by the longest row in a batch, so the val max and cap-hit / loop counts decide,
    not the mean. Short (no cap hits, no loops, max <= frac x cap) -> --off-test-batch-short (never below the persisted
    batch); otherwise, or with no val run, the persisted batch. A memory-abort retry passes no short batch (queue)."""
    a = ctx.a
    base = int(getattr(a, "off_completion_batch_size", 0) or a.completion_batch_size)
    big = int(getattr(a, "off_test_batch_short", 0) or 0)
    cap = max(ctx.cfg["caps_off"])
    frac = float(getattr(a, "off_test_short_frac", 0.25))
    info = dict(test_arm=test_arm, val_arm=val_arm, persisted=base, short_batch=big, cap=cap, frac=frac)
    path = ctx.p("gens", f"val_{val_arm}.jsonl") if val_arm else None
    if not big:
        choice, why = base, "short batch off"
    elif not path or not os.path.exists(path):
        choice, why = base, "no val run for this setting"
    else:
        recs = []
        with open(path) as f:                     # read-only (no RecordStore: it may rewrite a torn file)
            for line in f:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "header" not in o and "n_gen" in o:
                    recs.append(o)
        n = len(recs)
        mx = max((int(r["n_gen"]) for r in recs), default=0)
        hits = sum(bool(r.get("cap_hit")) for r in recs)
        loops = sum(bool(r.get("loop")) for r in recs)
        info.update(val_n=n, val_max_gen=mx, val_cap_hits=hits, val_loops=loops)
        if n and not hits and not loops and mx <= frac * cap:
            choice, why = max(big, base), f"val short: max {mx} <= {frac:g} x {cap}, no cap hits or loops"
        else:
            choice, why = base, (f"val not short: n {n}, max {mx}, cap hits {hits}, loops {loops} "
                                 f"(need max <= {frac * cap:.0f}, none)")
    info.update(batch=choice, basis=why, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(ctx.p("gens", "test_batch_choice.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(info) + "\n")
    print(f"STEP4_TEST_BATCH {test_arm} batch {choice} ({why})", flush=True)
    return choice


def stage4(ctx: Ctx) -> dict:
    require_gate(ctx)
    s3p = ctx.p("step3.json")
    if not os.path.exists(s3p):
        raise SystemExit("THINK_FAIL stage 3 has not run")
    s3 = json.load(open(s3p))
    if s3["stop"] and not ctx.a.ignore_stop:
        print("THINK_STOP stage 4 skipped (oracle kill criterion); --ignore-stop overrides", flush=True)
        return {}
    cfg = ctx.cfg
    sp = ctx.splits
    fit = load_deltas(ctx, "fit")
    require_deltas(fit, "fit")
    _, arm_layers, _ = layer_sets(ctx)
    check_stage_config(ctx, 4, s3)
    cm = ctx.cap_m
    val_off, val_on = baseline(ctx, "val", sp["val"], False), baseline(ctx, "val", sp["val"], True)
    off_tok = C.summarize(val_off.records, sp["val"], cfg["n_samples"], cm)["mean_gen_tokens"]
    res = dict(stage=4, config=ctx.gen_hash, stage_config=stage_config(cfg, 4, s3), matched_cap=cm, select=[], test={})
    for l in arm_layers:
        v = fit["d"][l].mean(0)
        hn = float(np.mean(fit["hoff"][l]))
        for s in cfg["strengths"]:
            try:
                alpha = C.relative_alpha(s, v, hn)
            except ValueError as e:
                raise SystemExit(f"THINK_FAIL L{l}: {e}")
            arm = f"const_L{l}_{_skey(s)}"
            st = run_arm(ctx, arm, "val", sp["val"], False,
                         dict(type="const", layer=l, strength=s, alpha=alpha, vec_norm=float(np.linalg.norm(v))),
                         const_steering(v, l, alpha), cfg["caps_off"])
            sm = C.summarize(st.records, sp["val"], cfg["n_samples"], cm)
            res["select"].append(dict(arm=arm, layer=l, strength=s, alpha=alpha, vec_norm=float(np.linalg.norm(v)),
                                      mean_h_norm=hn, displacement=float(alpha * np.linalg.norm(v)), **sm))
    pick, met = select_const(res["select"], off_tok, cfg["token_ratio_max"])
    res["pick"] = dict(pick, token_constraint_met=met, val_off_tokens=off_tok)
    print(f"STEP4_SELECT {pick['arm']} val acc {pick['acc']:.3f} tokens {pick['mean_gen_tokens']:.0f} "
          f"(off {off_tok:.0f}) within_budget={met}", flush=True)
    # ---- test
    tids = sp["test"]
    l, alpha = pick["layer"], pick["alpha"]
    v = fit["d"][l].mean(0)
    run_arm(ctx, pick["arm"], "test", tids, False, dict(type="const", layer=l, strength=pick["strength"], alpha=alpha,
                                                       vec_norm=float(np.linalg.norm(v))),
            const_steering(v, l, alpha), cfg["caps_off"], off_batch=test_off_batch(ctx, pick["arm"], pick["arm"]))
    # format control: the fit-mean d_fmt (flag + empty thinking block, no trace) at the pick's layer and strength
    vf = fit["dfmt"][l].mean(0)
    if np.allclose(vf, 0):
        res["test"]["const_fmt_arm"] = None
        res["test"]["const_fmt_skipped"] = ("fmt prompt token-identical to thinking-off (d_fmt = 0)"
                                            if bool(np.all(fit["fmt_identical"])) else "mean d_fmt = 0")
        print(f"STEP4 const_fmt skipped: {res['test']['const_fmt_skipped']}", flush=True)
    else:
        af = C.relative_alpha(pick["strength"], vf, pick["mean_h_norm"])
        fa = f"const_fmt_L{l}_{_skey(pick['strength'])}"
        run_arm(ctx, fa, "test", tids, False, dict(type="const_fmt", layer=l, strength=pick["strength"], alpha=af,
                                                  vec_norm=float(np.linalg.norm(vf))),
                const_steering(vf, l, af), cfg["caps_off"], off_batch=test_off_batch(ctx, fa, None))
        res["test"]["const_fmt_arm"] = fa
    rnd = C.random_directions(len(v), float(np.linalg.norm(v)), cfg["n_random"], cfg["random_seed"])
    for k, u in enumerate(rnd):
        run_arm(ctx, f"random{k}_L{l}", "test", tids, False,
                dict(type="random", k=k, seed=cfg["random_seed"] + k, layer=l, alpha=alpha,
                     vec_norm=float(np.linalg.norm(u))), const_steering(u, l, alpha), cfg["caps_off"],
                off_batch=test_off_batch(ctx, f"random{k}_L{l}", None))
    if s3.get("best"):
        ob = s3["arms"][s3["best"]]
        dt = load_deltas(ctx, "test")
        run_arm(ctx, s3["best"], "test", tids, False, dict(type="oracle", layer=ob["layer"],
                                                           positions=ob["positions"], alpha=1.0),
                oracle_steering(dt, ob["layer"], ob["positions"]), cfg["caps_off"],
                off_batch=test_off_batch(ctx, s3["best"], s3["best"]))
        res["test"]["oracle_arm"] = s3["best"]
        res["test"]["oracle_n_with_delta"] = len(dt["ids"])
    res["test"]["const_arm"] = pick["arm"]
    res["test"]["random_arms"] = [f"random{k}_L{l}" for k in range(cfg["n_random"])]
    C.atomic_write_json(ctx.p("step4.json"), res)
    print("STEP4_DONE", flush=True)
    return res


def _open(ctx: Ctx, split: str, arm: str) -> C.RecordStore:
    path = ctx.p("gens", f"{split}_{arm}.jsonl")
    with open(path) as f:
        spec = json.loads(f.readline())["header"]
    return C.RecordStore(path, spec)


def stage5(ctx: Ctx) -> dict:
    cfg = ctx.cfg
    rep = dict(stage=5, config=ctx.gen_hash, model=cfg["model"], task=cfg["task"])
    s0 = json.load(open(ctx.p("step0.json")))
    rep["gate"] = s0["gate"]
    s3p, s4p = ctx.p("step3.json"), ctx.p("step4.json")
    s3 = json.load(open(s3p)) if os.path.exists(s3p) else None
    s4 = json.load(open(s4p)) if os.path.exists(s4p) else None
    if not s0["gate"]["passed"] and not ctx.a.ignore_gate:
        rep["status"] = "gate_closed"
    elif s3 is None:
        rep["status"] = "incomplete"
    elif s3["stop"] and not ctx.a.ignore_stop:
        rep.update(status="stopped_by_oracle", oracle_val=dict(best=s3["best"], best_R=s3["best_R"]))
    elif not s4:
        rep["status"] = "incomplete"
    else:
        tids = ctx.splits["test"]
        off, on = _open(ctx, "test", "off"), _open(ctx, "test", "on")
        cm = ctx.cap_m
        co, cn = cm, cm                                   # matched cap (plan); unmatched reported below
        arms = {"const": s4["test"]["const_arm"], **{f"random{k}": a for k, a in enumerate(s4["test"]["random_arms"])}}
        if s4["test"].get("oracle_arm"):
            arms["oracle"] = s4["test"]["oracle_arm"]
        if s4["test"].get("const_fmt_arm"):
            arms["const_fmt"] = s4["test"]["const_fmt_arm"]
        stores = {k: _open(ctx, "test", a) for k, a in arms.items()}
        rep["summaries"] = {"off": C.summarize(off.records, tids, cfg["n_samples"], co),
                            "on": C.summarize(on.records, tids, cfg["n_samples"], cn),
                            "on_maxcap": C.summarize(on.records, tids, cfg["n_samples"], max(cfg["caps_on"])),
                            **{k: C.summarize(s.records, tids, cfg["n_samples"], cm) for k, s in stores.items()}}
        rep["matched_cap"] = cm
        rep["recovery"] = {k: recovery(ctx, s, off, on, tids, co, cn) for k, s in stores.items()}
        rep["recovery_vs_on_maxcap"] = {k: recovery(ctx, s, off, on, tids, co, max(cfg["caps_on"]))
                                        for k, s in stores.items()}
        acc_c = _acc(stores["const"], ctx, tids, cm)
        rand = [_acc(stores[f"random{k}"], ctx, tids, cm) for k in range(cfg["n_random"])]
        br = C.beats_random(acc_c, rand, cfg["n_boot"])     # CI-based (every random direction and their mean)
        vs_rmean, beats = br["vs_mean"], br["beats"]
        rep["vs_random_each"] = br["vs_each"]
        if "const_fmt" in stores:                         # does the trace part add anything over the format part?
            rep["const_vs_const_fmt"] = C.bootstrap_diff(acc_c, _acc(stores["const_fmt"], ctx, tids, cm), cfg["n_boot"])
        else:
            rep["const_fmt_skipped"] = s4["test"].get("const_fmt_skipped")
        R = rep["recovery"]["const"]
        tr = R["token_ratio_vs_off"]
        rep["vs_random_mean"] = vs_rmean
        rep["beats_random"] = beats
        rep["success_criteria"] = dict(R_ge=bool(R["R"] is not None and R["R"] >= cfg["success_R"]),
                                       ci_excludes_0=bool(R["lo"] is not None and R["lo"] > 0),
                                       tokens_le=bool(tr <= cfg["token_ratio_max"]), beats_random=beats,
                                       val_pick_within_budget=bool(s4["pick"]["token_constraint_met"]))
        crit = rep["success_criteria"]
        rep["success"] = bool(crit["R_ge"] and crit["ci_excludes_0"] and crit["tokens_le"] and crit["beats_random"])
        rep["status"] = "complete"
        rep["pick"] = s4["pick"]
    C.atomic_write_json(ctx.p("report.json"), rep)
    fb = rep.get("recovery", {}).get("const", {}).get("frac_bad_gap")
    Rm = rep.get("recovery", {}).get("const", {}).get("R")
    Ru = rep.get("recovery_vs_on_maxcap", {}).get("const", {}).get("R")
    rt = rep["gate"].get("rates", {})
    rates = (f"cap_hit on/off {rt['on']['cap_hit_rate']:.3f}/{rt['off']['cap_hit_rate']:.3f} loop on/off "
             f"{rt['on']['loop_rate']:.3f}/{rt['off']['loop_rate']:.3f}") if rt else ""
    print(f"REPORT {cfg['model']} {cfg['task']} status={rep['status']} success={rep.get('success')} "
          f"R_matched={Rm} R_vs_on_maxcap={Ru} frac_bad_gap={fb} {rates} "
          f"(R CI is conditional on bootstrap gap > 0)", flush=True)
    return rep


def main(argv=None, backend=None) -> int:
    """`backend`: an already-loaded backend object (tests pass a fake); default: loaded lazily on first use."""
    a = build_parser().parse_args(argv)
    stages = sorted({int(s) for s in a.stages.split(",") if s.strip()})
    if any(s not in STAGES for s in stages):
        raise SystemExit(f"THINK_FAIL unknown stage in {a.stages}")
    e = model_entry(a.model)
    if any(s >= 1 for s in stages) and e.get("cross"):
        raise SystemExit(f"THINK_FAIL {a.model}: thinking-on and thinking-off are two different checkpoints; step 0 "
                         "only (not steerable within one model)")
    if any(s >= 1 for s in stages) and not e["steer"] and not a.allow_gemma_steering:
        raise SystemExit(f"THINK_FAIL {a.model}: steering stages 1-5 are not run on this model (step 0 only; user "
                         "decision 2026-11-28); --allow-gemma-steering overrides")
    ctx = setup(a)
    if backend is not None:                 # tests: a fake, or (on, off) fakes for a cross-checkpoint model
        if is_cross(a.model):
            attach_cross(ctx, backend[0], True)
            attach_cross(ctx, backend[1], False)
        else:
            attach(ctx, backend)
    stopped = False
    for s in stages:
        if s == 0:
            stage0(ctx)
        elif s == 1:
            stage1(ctx)
        elif s == 2:
            stage2(ctx)
        elif s == 3:
            stopped = bool(stage3(ctx).get("stop")) and not a.ignore_stop
        elif s == 4 and not stopped:
            stage4(ctx)
        elif s == 5:
            stage5(ctx)
    print("THINK_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
