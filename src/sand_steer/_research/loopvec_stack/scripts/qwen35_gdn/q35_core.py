"""qwen35_gdn core (stage qwen35_gdn): model-free pieces of the Qwen3.5-2B GSM8K head-to-head between the GDN-state
nudge and the d2s nudge-decoding framework (thinking-OFF steered toward thinking-ON). No MLX, no model: numpy, the
pair's scorer (scripts/think/tasks.py) and branch_compare's model-free core (scripts/branch_compare/bc_core.py).

Arms (all vs thinking-off; thinking-on = reference rows):
    0  base     thinking-off (stream b0) and thinking-on (stream on) on fit / val / test; fit labels -> hard set
    1  resid    v_hard[L] = mean over hard fit items of h_L(on_seq) - h_L(off_seq) at the answer start (the last prompt
                token, "\\n\\n" after the empty think block), added ONCE at the output of layer L (single pass)
    2  gdn      dS_hard[l] = mean over hard fit items of S_l(on_seq[:-1]) - S_l(off_prompt[:-1]) per GDN layer
                (state_steer.fit_state_delta), added ONCE to S_l after prefill(prompt[:-1]) (single pass)
    3  d(resid) d2s / d2 / d1 with nudge branch = arm-1 pick
    4  d(gdn)   d2s / d2 / d1 with nudge branch = arm-2 pick
    5  d(plain) d2s / d2 / d1 with the second branch an UNSTEERED thinking-off sample (v = 0, stream "nudge": the same
                keys as the nudge branches, so arms 3 / 4 / 5 differ ONLY by the nudge)
Every row decodes fully (d_full mode); arms 3-5 are derived on CPU from the stored rows (bc_core.derive_d).
No random baselines of any kind.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LIVE = os.environ.get("Q35_REPO", ROOT)          # tests run from the patch tree: the live repo holds the rest
for _r in (ROOT, LIVE):
    for _p in ("scripts/branch_compare", "scripts/think", "scripts/think_followups", "scripts/syco", "src"):
        _d = os.path.join(_r, _p)
        if os.path.isdir(_d) and _d not in sys.path:
            sys.path.append(_d)
import bc_core as B          # noqa: E402
import think_core as C       # noqa: E402

MODEL = "qwen3.5-2b"
REPO = "mlx-community/Qwen3.5-2B-bf16"
TASK = "gsm8k"
STAGE = "qwen35_gdn"
VERSION = 1

# ---- per-model facts, each checked against the LOCAL snapshot by `preflight` (README "Model facts", file:line quotes)
EXPECT = dict(
    n_layers=24, full_attention_interval=4, eos_config=248044,            # config.json text_config
    im_end=248046, endoftext=248044, think=248068, end_think=248069,      # tokenizer.json added_tokens
    stop_ids=[248044, 248046],                                            # backend eos (<|im_end|>) + extra [248044]
    off_suffix="<think>\n\n</think>\n\n", on_suffix="<think>\n",          # chat_template.jinja l.149-153
    linear_heads=16, linear_dk=128, linear_dv=128, conv_k=4, kv_heads=2, head_dim=256, hidden=2048,
)
# card sampling (think_steer.MODEL_SAMPLING["qwen3.5-2b"], quoted from https://huggingface.co/Qwen/Qwen3.5-2B "Best
# Practices" in the research notes; NOT in any local file: the mlx snapshot has no
# generation_config.json and its README only shows --temperature 0.0)
SAMPLING = dict(off=dict(temperature=1.0, top_p=1.0, top_k=20), on=dict(temperature=1.0, top_p=0.95, top_k=20))
CARD_PRESENCE = dict(off=2.0, on=1.5)          # card values; applied only with --penalties card_openai (q35_sched)

# ---- the Qwen3-1.7B think_steer pair (READ ONLY): same GSM8K ids, data files, prompt suffix, loop rule, seed
PAIR_DIR = "outputs/think_steer/qwen3-1.7b/gsm8k"
CAP_OFF = 8192
CAP_ON = 16384                     # val / test thinking-on generation cap (16384 rows: reported, ineligible)
CAP_ON_SEL = 8192                  # the selectable thinking-on cap (user decision, carried over)
CAP_ON_FIT = 8192                  # fit thinking-on generated at the selectable cap (labels + S_on); decision Q3
GATE = dict(at=800, n=20, min_repeats=3)       # loop_gate.flag's rule; VAL thinking-off-mode rows only

# ---- grids (stated, small; README "Grids")
RESID_LAYERS = (5, 8, 12, 16, 19)              # ~0.2 / 0.35 / 0.5 / 0.65 / 0.8 depth of 24 layers (any layer type)
RESID_STRENGTHS = ("raw", 0.2, 0.4)            # qset_nudge's grid: raw = alpha 1; s = displacement / mean||h_off||_L
GDN_LAYERS_GRID = (5, 8, 12, 16, 18)           # nearest GDN layer to the same depths (19 is full attention -> 18)
GDN_ALPHAS = (0.5, 1.0, 2.0)                   # single GDN layer, x the mean thinking effect dS_hard
GDN_ALL_ALPHAS = (0.25, 0.5, 1.0)              # every GDN layer at once
D_VARIANTS = ("d2s", "d2", "d1")
D_CMP = B.DEFAULT_CMP                          # d2's checkpoint rule (contain-eq-100)
RATIO_MAX = B.RATIO_MAX                        # 1.15x: single-pass edit arms only


N_LAYERS = 24                                  # Qwen3.5-2B text_config num_hidden_layers (preflight checks)
SPLIT_N = dict(fit=500, val=150, test=300)
CLASSES = ("E", "H", "X", "W")


# ---- rev 13: models. The module constants above are Qwen3.5-2B's (rev 5-12; its decode keys are unchanged); main()
# switches them with use_model(--model). Default model (CLI): qwen3.5-4b-8bit (user decision 2026-12-06, MOVE_NOTE).
MOVE_NOTE = ("Moved from Qwen3.5-2B to Qwen3.5-4B-8bit (user decision, 2026-12-06): no thinking gap on Qwen3.5-2B at "
             "cap 8192 (onprobe, 50 val items, penalty off: off 0.800, on 0.460, on - off -0.340 [-0.48, -0.20], "
             "thinking-on cap-hit 0.54, think-closed 0.48).")
MODELS = {
    "qwen3.5-2b": dict(
        repo="mlx-community/Qwen3.5-2B-bf16", n_layers=24, expect=dict(EXPECT), sampling=dict(SAMPLING),
        card_presence=dict(CARD_PRESENCE), sampling_entry="qwen3.5-2b", resid_layers=(5, 8, 12, 16, 19),
        gdn_grid=(5, 8, 12, 16, 18), weights_gb=4.3, kv_budget=177000, kv_fail=230000, quant=None,
        gen_config_absent=True, gap_gate=False, state_tok=1590, max_rows=64, admit_rows=64,
        caps=dict(off=8192, on=16384, on_sel=8192, on_fit=8192), default_penalties="none",
        schedule="full",
        # chat_template.jinja l.149 of the 2B snapshot: thinking OFF unless enable_thinking is true
        tpl_switch="enable_thinking is defined and enable_thinking is true"),
    # mlx-community/Qwen3.5-4B-MLX-8bit = sand_models rev 12's choice (scripts/sand_models/sm_core.py:123-140):
    # COMMUNITY-quantized (no official Qwen MLX 8-bit; Qwen/Qwen3.5-4B-MLX-8bit -> 401), 8-bit group 64 affine,
    # upstream Qwen/Qwen3.5-4B, text weights 4,469,513,728 B (vision 667,028,480 B dropped at load), stop ids
    # {248044, 248046}. Architecture = the local mlx-community/Qwen3.5-4B-bf16 config.json text_config (same
    # upstream; preflight re-checks every value on the 8-bit snapshot): num_hidden_layers 32, full_attention_interval 4,
    # hidden_size 2560, num_key_value_heads 4, head_dim 256, linear_num_value_heads 32, linear_num_key_heads 16,
    # linear_key_head_dim 128, linear_value_head_dim 128, linear_conv_kernel_dim 4, mamba_ssm_dtype float32,
    # tie_word_embeddings true, eos 248044, vocab 248320; layer_types: linear_attention at 0-2, 4-6, ..., 28-30
    # (24 GDN), full_attention at 3, 7, ..., 31 (8). Sampling = the card (think_steer MODEL_SAMPLING["qwen3.5-4b"],
    # verified): off T 1.0 / top-p 1.0 / top-k 40, on T 1.0 / top-p 0.95 / top-k 20; no presence value (penalty OFF,
    # user decision).
    "qwen3.5-4b-8bit": dict(
        repo="mlx-community/Qwen3.5-4B-MLX-8bit", n_layers=32,
        expect=dict(EXPECT, n_layers=32, linear_heads=32, linear_key_heads=16, kv_heads=4, hidden=2560),
        sampling=dict(off=dict(temperature=1.0, top_p=1.0, top_k=40), on=dict(temperature=1.0, top_p=0.95, top_k=20)),
        # rev 20 (user decision: a fresh model runs at its MODEL CARD's settings): Qwen/Qwen3.5-4B README "Best
        # Practices" (l.1131-1150 of the card fetched 2026-12-06 by the rev 13 audit, vq13/hf/up_readme.md):
        #   thinking (general): temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5,
        #     repetition_penalty=1.0;
        #   instruct (non-thinking) reasoning: temperature=1.0, top_p=1.0, top_k=40, min_p=0.0, presence_penalty=2.0,
        #     repetition_penalty=1.0  (the Quickstart tip, l.838, says 1.0 / 0.95 / 20 / 1.5 for it: Best Practices
        #     used, as think_steer's verified entry);
        #   "We recommend using an output length of 32,768 tokens for most queries";
        #   math: "Please reason step by step, and put your final answer within \boxed{}." (= the pair's suffix).
        card_presence=dict(off=2.0, on=1.5), sampling_entry="qwen3.5-4b", default_penalties="card_openai",
        # thinking-on at the card's 32,768 (fit / val / test, selectable); thinking-off stays 8,192 (GSM8K answers
        # average ~1k tokens; it bounds the pinned val sub-groups: 7 rows of 10,276 token-rows)
        caps=dict(off=8192, on=32768, on_sel=32768, on_fit=32768),
        resid_layers=(6, 11, 16, 21, 26),           # ~0.2 / 0.35 / 0.5 / 0.65 / 0.8 of 32 (2B's rule)
        gdn_grid=(6, 10, 16, 21, 26),               # nearest GDN layer (11 is attention -> 10, the lower, as 19 -> 18)
        # rev 14 (audit rev 13 M3): measured-safe start = the rev 13 retry point (the 75k / 98k formula values would
        # reach ~12.7 GB footprint by the 2B onprobe's measured overshoot); raise only after the gate measures more
        # rev 22: the MEASURED-SAFE profile 8 rows / 24k / 31k (the rev-21 onprobe retry PASSED at memguard 7.20 GiB,
        # 52 tok/s; the 16-row / 72k / 80k run (rev 20) and rev 18's 16-row runs aborted at 12.0-12.5 GiB with growth
        # invisible to MLX / ri_phys_footprint). 16 rows / 72k / 80k only as an opt-in:
        # QG_ARGS="--max-rows 16 --admit-rows 16 --kv-budget 72000 --kv-fail-token-rows 80000". A 32k thinking-on
        # row (34,852 token-rows) runs alone above the 31k line (a single row is always kept).
        weights_gb=4.47, kv_budget=24000, kv_fail=31000,
        quant=dict(group_size=64, bits=8, mode="affine"), gen_config_absent=True, gap_gate=True, state_tok=1572,
        # rev 16 (audit rev 15 M5): sand_models' measured regime on this model (16 rows: 7.60-7.83 GiB); batch shape
        # only, in no key
        max_rows=8, admit_rows=8,
        # rev 22 (user request): the CASCADE schedule (sand_models rev 3) and per-pass profiles: thinking-on passes at
        # the measured-safe 8 / 24k / 31k; thinking-off-mode passes (off baselines, val grid, test picks) wide at
        # 32 rows / 72k / 80k (gpu_check measured 112.9 tok/s at 32 short rows; short rows, no long-decode growth)
        schedule="cascade",
        profiles=dict(on=dict(max_rows=8, admit_rows=8, kv_budget=24000, kv_fail_token_rows=31000),
                      off=dict(max_rows=32, admit_rows=32, kv_budget=72000, kv_fail_token_rows=80000)),
        # chat_template.jinja l.149 of the 8-bit snapshot (5319bbbe): thinking ON unless enable_thinking is false
        tpl_switch="enable_thinking is defined and enable_thinking is false"),
}
DEFAULT_MODEL = "qwen3.5-4b-8bit"


MAX_PROMPT = 256       # bound on an off prompt's tokens (GSM8K val / test max 163 / 177); split_groups re-checks


def min_subgroup_budget(model: str) -> int:
    """rev 15 (audit rev 14 M4): the smallest --kv-budget that holds ONE pinned sub-group (2 rows: never batch 1) at
    the thinking-off cap: 2 x (cap_round(MAX_PROMPT + CAP_OFF + 256) + the model's state tokens). 2B 20,588; 4B-8bit
    20,552 token-rows."""
    import q35_sched as QS        # rev 17: the SAME sizing function St6.run_pass uses (q35_sched.sizing_row_cost)
    return QS.min_subgroup_need(MAX_PROMPT, CAP_OFF, int(MODELS[model]["state_tok"]))


def ts_name(model: str = None) -> str:
    """rev 14 (audit rev 13 M2): think_steer's MODEL_SAMPLING key for a stage model (the 8-bit repo quantises
    Qwen3.5-4B, whose card entry is 'qwen3.5-4b'). Every think_steer lookup by model name goes through this."""
    return MODELS[model or MODEL]["sampling_entry"]
WEIGHTS_GB = 4.3          # decimal GB of the loaded text weights (memory model); per model via use_model
GAP_GATE = False


def use_model(name: str) -> None:
    """Switch every per-model constant (rev 13). A no-op for the current model (tests monkeypatch the 2B constants)."""
    global MODEL, REPO, N_LAYERS, EXPECT, SAMPLING, CARD_PRESENCE, RESID_LAYERS, GDN_LAYERS_GRID, WEIGHTS_GB, GAP_GATE
    global CAP_OFF, CAP_ON, CAP_ON_SEL, CAP_ON_FIT
    if name not in MODELS:
        fail(f"unknown model {name}; known: {sorted(MODELS)}")
    if name == MODEL:
        return
    m = MODELS[name]
    MODEL, REPO, N_LAYERS = name, m["repo"], m["n_layers"]
    EXPECT, SAMPLING, CARD_PRESENCE = dict(m["expect"]), dict(m["sampling"]), dict(m["card_presence"])
    RESID_LAYERS, GDN_LAYERS_GRID = tuple(m["resid_layers"]), tuple(m["gdn_grid"])
    WEIGHTS_GB, GAP_GATE = m["weights_gb"], m["gap_gate"]
    c = m["caps"]                                                        # rev 20: per-model caps
    CAP_OFF, CAP_ON, CAP_ON_SEL, CAP_ON_FIT = c["off"], c["on"], c["on_sel"], c["on_fit"]


class Q35Fail(SystemExit):
    pass


def fail(msg: str):
    raise Q35Fail(f"QG_FAIL {msg}")


def gdn_layers(n_layers: Optional[int] = None, interval: int = 4) -> List[int]:
    """mlx_vlm qwen3_5/language.py: is_linear = (layer_idx + 1) % full_attention_interval != 0."""
    n_layers = N_LAYERS if n_layers is None else n_layers
    return [i for i in range(n_layers) if (i + 1) % interval != 0]


def fmt_s(s) -> str:
    return "raw" if s == "raw" else f"s{float(s):g}"


def grid() -> List[dict]:
    """The val grid in a fixed order (arm 1 then arm 2). name is the config's identity in every store."""
    G = []
    for L in RESID_LAYERS:
        for s in RESID_STRENGTHS:
            G.append(dict(arm="resid", name=f"r|L{L}|{fmt_s(s)}", layer=int(L), strength=s))
    gl = set(gdn_layers())
    for l in GDN_LAYERS_GRID:
        if l not in gl:
            fail(f"grid layer {l} is not a GDN layer")
        for a in GDN_ALPHAS:
            G.append(dict(arm="gdn", name=f"g|L{l}|a{a:g}", layers=[int(l)], alpha=float(a)))
    for a in GDN_ALL_ALPHAS:
        G.append(dict(arm="gdn", name=f"g|all|a{a:g}", layers=gdn_layers(), alpha=float(a)))
    return G


def resid_alpha(strength, v_norm: float, mean_h_norm: float) -> float:
    """raw -> 1 (the mean delta itself); s -> alpha with ||alpha v|| = s * mean ||h_off||_L (qset_nudge convention)."""
    if strength == "raw":
        return 1.0
    if v_norm <= 0:
        fail("zero v_hard norm")
    return float(strength) * float(mean_h_norm) / float(v_norm)


def classes(off_ok: Dict[str, bool], on_ok: Dict[str, bool], ids: Sequence[str]) -> Dict[str, str]:
    """E both right, H off wrong & on right (hard), X off right & on wrong, W both wrong (qset_core)."""
    out = {}
    for i in ids:
        a, b = bool(off_ok[i]), bool(on_ok[i])
        out[i] = "E" if a and b else ("H" if b else ("X" if a else "W"))
    return out


def vec_sha(v) -> str:
    return hashlib.sha1(np.ascontiguousarray(np.asarray(v, np.float32)).tobytes()).hexdigest()[:16]


def state_sha(dS: Dict[int, np.ndarray]) -> str:
    h = hashlib.sha1()
    for l in sorted(dS):
        h.update(str(int(l)).encode())
        h.update(np.ascontiguousarray(np.asarray(dS[l], np.float32)).tobytes())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------------------------- per-item results
def single_res(rec: dict) -> dict:
    """A single-pass row (arm 0 / 1 / 2 / thinking-on) as option_row's per-item result."""
    return dict(correct=bool(rec["correct"]), tokens=int(rec["n_gen"]), fired=False, loop=bool(rec.get("loop")),
                cap_hit=bool(rec.get("cap_hit")))


def oracle_res(off: dict, arm: dict) -> dict:
    """Perfect-gate existence: right iff off or the arm is right (tokens = both rows; reported, never selected)."""
    return dict(correct=bool(off["correct"]) or bool(arm["correct"]), tokens=int(off["n_gen"]) + int(arm["n_gen"]),
                fired=bool(arm["correct"]) and not bool(off["correct"]), loop=False, cap_hit=False)


def on_at(rec: dict, cap: int, loop_cfg: dict) -> dict:
    """A thinking-on record seen at `cap` (bc_core.cap_rec: think_steer's derived-cap rule)."""
    return B.cap_rec(rec, cap, loop_cfg)


def d_res(off: dict, nudge: dict, on: dict, piece, variant: str, cmp_name: str = D_CMP) -> dict:
    """d2s / d2 / d1 (bc_core.derive_d) from three FULL records (off, second branch, thinking-on at the row's cap)."""
    cmp = B.parse_cmp(cmp_name)
    rule = "end" if variant in ("d2s", "d1") else cmp.view_rule
    vo, vn, von = (B.rec_view(r, piece, rule) for r in (off, nudge, on))
    has = B.on_numbers(on["token_ids"], piece) if variant == "d3" else (lambda v, t: False)
    return B.derive_d(vo, vn, von, has, variant, cmp)


def table_row(name: str, ids: Sequence[str], res: Dict[str, dict], off_ok: Dict[str, float], n_boot: int = 10000,
              **extra) -> dict:
    """bc_core.option_row: acc, diff vs off with the paired item bootstrap CI (10k, seed 0), gains / losses, trigger,
    loop / cap rates, token stats."""
    return B.option_row(name, ids, res, off_ok, n_boot=n_boot, **extra)


# ------------------------------------------------------------------------------------------------- rule 0
def rule0_single(row: dict, base: dict) -> List[str]:
    """Single-pass edit arms (1, 2): strictly above off, loop <= off, cap <= off, mean tokens <= 1.15x off."""
    return B.rule0_reasons(row, base, token_cut=True)


def rule0_d(row: dict, base: dict) -> List[str]:
    """Routing options (d2s / d2 / d1): the cap clause is WAIVED (user-approved: thinking-on's own cap hits are
    already scored wrong); no token cut. Loop <= off and strictly above off remain."""
    return [r for r in B.rule0_reasons(row, base, token_cut=False) if r != "cap"]


def select(rows: Sequence[dict], base: dict) -> Optional[dict]:
    """Rule 0 for one single-pass arm: max val acc among rows passing rule0_single; ties -> fewer mean tokens, then
    grid order. None = no pick."""
    ok = [r for r in rows if not rule0_single(r, base)]
    if not ok:
        return None
    order = {id(r): i for i, r in enumerate(rows)}
    return sorted(ok, key=lambda r: (-r["acc"], r["tokens"]["mean"], order[id(r)]))[0]


def fallback(rows: Sequence[dict], base: dict) -> Optional[dict]:
    """Decision Q2 (default): an arm WITHOUT a rule-0 pick still needs a nudge branch for arms 3 / 4. Its branch is
    the val-best row among rows with loop <= off (cap / token / not-above-off not required); labelled 'fallback, no
    rule-0 pick' everywhere. None if every row loops more than off."""
    ok = [r for r in rows if r["loop_rate"] <= base["loop_rate"] + 1e-12]
    if not ok:
        return None
    order = {id(r): i for i, r in enumerate(rows)}
    return sorted(ok, key=lambda r: (-r["acc"], r["tokens"]["mean"], order[id(r)]))[0]


# ------------------------------------------------------------------------------------------------- probe (report only)
def probe_auc(Xfit: np.ndarray, yfit: np.ndarray, Xval: np.ndarray, yval: np.ndarray, seed: int = 0) -> dict:
    """Hardness probe (REPORT ONLY, never selects): standardise on fit, L2 logistic with C chosen by 5-fold CV AUC on
    fit (sklearn LogisticRegressionCV), AUC on val. Skipped (reason given) if a split has one class or sklearn is
    missing."""
    yfit, yval = np.asarray(yfit, int), np.asarray(yval, int)
    if len(set(yfit.tolist())) < 2 or len(set(yval.tolist())) < 2:
        return dict(skipped="one class in fit or val", n_pos_fit=int(yfit.sum()), n_pos_val=int(yval.sum()))
    if int(yfit.sum()) < 5 or int((1 - yfit).sum()) < 5:
        return dict(skipped="fewer than 5 items of a class on fit (5-fold CV)", n_pos_fit=int(yfit.sum()))
    try:
        from sklearn.linear_model import LogisticRegressionCV
        from sklearn.metrics import roc_auc_score
    except Exception as e:                     # noqa: BLE001
        return dict(skipped=f"sklearn unavailable: {type(e).__name__}")
    mu, sd = Xfit.mean(0), Xfit.std(0) + 1e-6
    A, V = (Xfit - mu) / sd, (Xval - mu) / sd
    m = LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 1e-1, 1.0], cv=5, scoring="roc_auc", max_iter=2000,
                             random_state=seed)
    m.fit(A, yfit)
    p = m.predict_proba(V)[:, 1]
    return dict(auc_val=float(roc_auc_score(yval, p)), C=float(m.C_[0]), cv_auc_fit=float(np.max(m.scores_[1].mean(0))),
                n_fit=int(len(yfit)), n_pos_fit=int(yfit.sum()), n_val=int(len(yval)), n_pos_val=int(yval.sum()),
                n_features=int(Xfit.shape[1]))


def gdn_probe_features(S: Dict[int, np.ndarray]) -> np.ndarray:
    """Label-free summary of the answer-start GDN state for the probe: per GDN layer and head, the mean of S over the
    key axis (S @ 1 / Dk, the read-out of a uniform key), (n_gdn * Hv * Dv,) float32."""
    return np.concatenate([np.asarray(S[l], np.float32).mean(axis=-1).ravel() for l in sorted(S)])


# ------------------------------------------------------------------------------------------------- report helpers
def f3(x, nd=3):
    return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def row_md(r: dict, note: str = "") -> str:
    ci = "" if r.get("lo") is None else f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    trig = r.get("trigger_show", f3(r.get("trigger_rate")))
    orc = f3(r.get("oracle_acc"))
    return (f"| {r['name']} | {r['n']} | {r['acc']:.3f} | {ci} | {r.get('gains', '')} / {r.get('losses', '')} | "
            f"{r['tokens']['mean']:.0f} | {r['loop_rate']:.3f} / {r['cap_rate']:.3f} | {trig} | {orc} | {note} |")


HDR = ("| row | n | acc | diff vs off [95% CI] | gains / losses | mean tok | loop / cap | trigger | oracle | note |\n"
       "|---|---|---|---|---|---|---|---|---|---|")


def canon(obj) -> str:
    return B.canon(obj)


def chash(obj, n: int = 12) -> str:
    return B.chash(obj, n)


def write_json(path: str, obj) -> None:
    B.write_json(path, obj)
