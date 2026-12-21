"""think_edit: thinking-gap edits (stage think_edit, experiments E1-E4; design notes
research-notes/notes/EXP_lastlayer_dim_lp_rdo.md, EXP_lp_layer_strength_search.md, EXP_jlens_layer_selection.md,
EXP_jlens_lp.md). Qwen3-1.7B thinking OFF, edited toward its thinking-ON behaviour, on the think_steer pair
(outputs/think_steer/<model>/<task>/, read only): same fit / val / test splits, same generation settings, same scorer.

Steps (one model load each; each writes <te_out>/<step>.json and is resumable):
  cache   teacher forcing of the thinking-ON visible answer (the ids after </think>, think_tf's alignment) under the
          thinking-OFF prompt, for fit / val / test: per answer position the off top-1 / top-2 / log-probs (labels:
          change = off top-1 != forced token, leave-alone = equal; control tokens excluded), sampled positions with
          layer-output states and down_proj inputs at the LP layers (last layer + think_steer's arm layers), DIM sums
          at every layer (on - off at change positions, all positions, the answer start), and on fit a J-lens subset
          (states at every layer in both contexts). The thinking-ON context = on prompt + trace + </think> + answer
          prefix, run once on fit only.
  e1      last decoder layer fixed: (a) DIM at change positions x strength, (b) LP over the last layer's MLP columns x
          strength, (c) RDO-style learned direction (CE at change + KL retain at leave-alone; cached states, backprop
          through final norm + unembedding only) x scale. Screened on val by exact cached teacher-forced metrics,
          finalists generated on val, pick per arm, test + >= 3 norm-matched random controls.
  e4      LP inside think_steer's layer x strength search (same arm layers, same strengths), exact per-layer LP,
          screened by teacher-forced forwards on val, finalists generated, pick, test + randoms; compared with
          think_steer's DIM pick (step4.json / report.json).
  e2      J-lens layer ranking (Neuronpedia's pre-fitted Qwen3-1.7B lens, workspace band) on fit change positions,
          then think_steer's standard DIM at the top layer x think_steer's strengths (val), pick, test; compared with
          the cross-validated search (layer, test accuracy, selection compute).
  e3      J-lens-linearised LP at the top-ranked band layers, verified by a forward pass and re-solved (secant
          correction) if the realised margin change disagrees; screened on val, finalists, pick, test + randoms.
  report  summary.json / summary.md over the four experiments (no model).
Positions everywhere = think_steer's "generated" policy: the last prompt token + every generated token; teacher
forcing edits exactly the forced-answer positions from the last prompt token on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "think"))
import tasks as T              # noqa: E402
import think_core as C         # noqa: E402
import think_steer as TS       # noqa: E402
import think_tf as TF          # noqa: E402
import te_core as K            # noqa: E402
import te_mlx as M             # noqa: E402
import te_lp_pool as LPP       # noqa: E402  (rev 7: LP solves in CPU worker processes, overlapped with GPU work)
import loop_gate as LG         # noqa: E402  (scripts/think/loop_gate.py: the shared 800-token val loop gate)
import te_shared_random as SR  # noqa: E402  (stage shared_random: --random-baseline shared)
import te_lp_mlx as LM         # noqa: E402  (stage mlx_lp: --lp-backend; imports MLX only when an mlx solve runs)

TE_VERSION = 1
STEPS = ("cache", "e1", "e4", "e2", "e3", "report")
SPLITS = ("fit", "val", "test")


def fail(msg: str):
    raise SystemExit(f"THINK_EDIT_FAIL {msg}")


def _floats(s: str) -> List[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _ints(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    ap = TS.build_parser()                         # the think_steer pair's arguments (config.json must match)
    ap.description = __doc__
    g = ap.add_argument_group("think_edit")
    g.add_argument("--step", required=True, choices=STEPS)
    g.add_argument("--te-out-root", default="outputs/think_edit")
    g.add_argument("--te-tag", default="")
    g.add_argument("--max-answer", type=int, default=512, help="forced answer tokens per row (cache)")
    g.add_argument("--max-div-per-item", type=int, default=16)
    g.add_argument("--max-agree-per-item", type=int, default=16)
    g.add_argument("--min-agree-per-item", type=int, default=8)
    g.add_argument("--pos-seed", type=int, default=0)
    g.add_argument("--e2-subset", type=int, default=2000, help="fit change positions kept at every layer (J-lens)")
    g.add_argument("--tok-budget", type=int, default=8192, help="rows x max length per teacher-forced batch")
    g.add_argument("--max-rows", type=int, default=16)
    g.add_argument("--chunk-tokens", type=int, default=512, help="rows x positions per captured chunk")
    g.add_argument("--screen-items", type=int, default=64, help="val items for forward-pass screening (e4 / e3)")
    g.add_argument("--test-tf-items", type=int, default=0, help="test items for forward tf metrics (0 = all)")
    g.add_argument("--finalists", type=int, default=2, help="val generations per arm (e1 per arm, e3)")
    g.add_argument("--e4-finalists", type=int, default=4)
    g.add_argument("--e1-strengths", default="raw,0.025,0.05,0.1,0.2,0.4")
    g.add_argument("--lp-strengths", default="0.025,0.05,0.1,0.2", help="displacement on change tokens / mean ||h||")
    g.add_argument("--lp-delta-frac", type=float, default=0.1, help="LP delta = this x mean ||h|| at the layer")
    g.add_argument("--lp-eps-fracs", default="0.1,0.3,1.0",
                   help="LP eps = this x delta (E1 last-layer LP and E4); 1.0 = Barry's winning 'broad' setting "
                        "(eps ~ delta; research/barry_code_review.md), rev 4")
    g.add_argument("--lp-ks", default="64,256", help="columns kept after the first solve")
    g.add_argument("--lp-C", type=float, default=10.0, help="slack penalty")
    g.add_argument("--lp-prefilter", type=int, default=768)
    g.add_argument("--lp-max-div", type=int, default=1500)
    g.add_argument("--lp-max-agree", type=int, default=1500)
    g.add_argument("--lp-time-limit", type=float, default=600.0)
    g.add_argument("--lp-variants", default="ours,barry",
                   help="LP column-selection ABLATION (rev 5), wherever the LP is used (E1(b), E4, E3): 'ours' = "
                        "prefilter --lp-prefilter columns, rank |v|, L1 1, top-k (--lp-ks / --e3-k), re-solve (HiGHS); "
                        "'barry' = Barry's recipe: all columns, rank |v| * std(h) over the fit tokens, top --barry-k, "
                        "re-solve with L1 1e-3 (PDHG port, te_core.lp_fit_barry). Each variant gets its own finalists, "
                        "pick and test")
    g.add_argument("--lp-workers", type=int, default=2,
                   help="rev 7: CPU worker processes for LP solves (numpy / scipy only, never MLX), overlapped with "
                        "GPU work (E1 during RDO, E4 across layers, E3 first solves across layers / chains); results "
                        "are byte-identical to 0 = sequential in the model process. Runtime only (not in the settings "
                        "hash)")
    g.add_argument("--barry-k", type=int, default=8, help="Barry's k per layer (WRITEUP.md:134-135)")
    LM.add_arg(g)                                  # stage mlx_lp: --lp-backend {numpy,mlx} (default numpy)
    g.add_argument("--pdhg-iters", type=int, default=20000, help="e2_sparsity_sweep / lp.pdhg default")
    g.add_argument("--pdhg-omega", type=float, default=100.0, help="e2_sparsity_sweep.py:41,47")
    g.add_argument("--pdhg-tol", type=float, default=1e-5)
    g.add_argument("--rdo-steps", type=int, default=300)
    g.add_argument("--rdo-lr", type=float, default=1e-2)
    g.add_argument("--rdo-batch", type=int, default=128)
    g.add_argument("--rdo-lams", default="1,10")
    g.add_argument("--rdo-scales", default="0.5,1,2,4", help="apply-time multiples of the training norm")
    g.add_argument("--rdo-eval-every", type=int, default=25)
    g.add_argument("--rdo-init", choices=("random", "dim"), default="random")
    g.add_argument("--rdo-seed", type=int, default=0)
    g.add_argument("--e4-direction", choices=("answer_start", "divergent"), default="answer_start")
    g.add_argument("--jlens", default="", help="converted J-lens npz (logs/queue_think_edit.sh converts it)")
    g.add_argument("--jlens-band", default="", help="comma layers; default: te_core.jlens_band")
    g.add_argument("--jlens-min-agree", type=float, default=0.2,
                   help="orientation check: lens top-1 == model top-1 share needed at the last band layers")
    g.add_argument("--jlens-offset-margin", type=float, default=0.02,
                   help="a neighbouring lens J[l+-1] wins layer l only if its top-1 agreement exceeds J[l]'s by this")
    g.add_argument("--e3-layers", type=int, default=3)
    g.add_argument("--e3-deltas", default="1,2,4", help="margin gain on change tokens (nats)")
    g.add_argument("--e3-eps-fracs", default="0.25,1.0",
                   help="E3 LP eps = this x delta_margin; 1.0 = Barry's winning eps ~ delta (rev 4)")
    g.add_argument("--e3-k", type=int, default=128)
    g.add_argument("--e3-scales", default="0.5,1,2")
    g.add_argument("--e3-resolve", type=int, default=2)
    g.add_argument("--e3-verify-items", type=int, default=64)
    g.add_argument("--n-random-test", type=int, default=3)
    g.add_argument("--e1-entropy-arm", action="store_true",
                   help="OPTIONAL extra E1 arm: the DIM vector applied only where the thinking-off next-token entropy "
                        "exceeds tau (Akgul et al. 2605.06241; Venhoff et al. 2510.07364; unverified, see README)")
    g.add_argument("--entropy-quantile", type=float, default=0.5,
                   help="tau = this quantile of the unedited entropy at fit sampled positions")
    g.add_argument("--loop-gate-at", type=int, default=800,
                   help="VAL generations only: a row still running at this generated token whose last 20-gram "
                        "repeats is removed and scored as a cap-length loop (scripts/think/loop_gate.py); 0 = off. "
                        "Test / final runs are never gated")
    g.add_argument("--loop-gate-n", type=int, default=20)
    g.add_argument("--loop-gate-min-repeats", type=int, default=3)
    g.add_argument("--loop-gate-confirm-max", type=int, default=2,
                   help="false-alarm confirm: an arm with 1..this many flagged rows regenerates just those rows "
                        "UNGATED to the full cap (same steering, batch 1) and uses the real outcome")
    g.add_argument("--ts-steps-log", default="", help="think_steer stages log (CV selection compute); default "
                   "logs/think_steps_<model>_<task>.log")
    SR.add_args(ap)                                # shared_random: --random-baseline / --shared-random-gens
    return ap


# ------------------------------------------------------------------------------------------------------------ io
def to_bits(x) -> np.ndarray:
    import mlx.core as mx
    return np.array(x.astype(mx.bfloat16).view(mx.uint16))


def bits_f32(u: np.ndarray) -> np.ndarray:
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)


def bits_mx(u: np.ndarray):
    import mlx.core as mx
    return mx.array(np.ascontiguousarray(np.asarray(u, np.uint16))).view(mx.bfloat16)


def vsha(*arrs) -> str:
    h = hashlib.sha1()
    for x in arrs:
        h.update(np.ascontiguousarray(np.asarray(x, np.float32)).tobytes())
    return h.hexdigest()[:12]


class ROStore:
    """Strictly read-only view of a think_steer RecordStore file (audit should-fix 3): the lines are parsed, a torn
    last line is dropped IN MEMORY, and the file is never opened for writing (C.RecordStore would rewrite it)."""

    def __init__(self, path: str):
        self.path, self.spec, self.records = path, None, {}
        with open(path, "r", encoding="utf-8") as f:
            lines = f.read().split("\n")
        for n, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                if n >= len(lines) - 2:
                    break                          # torn final line: ignored, file untouched
                raise
            if "header" in obj:
                self.spec = obj["header"]
            else:
                self.records[(obj["id"], int(obj["sample"]))] = obj

    def missing(self, keys):
        return [k for k in keys if k not in self.records]


def ro_open(src, split: str, arm: str) -> ROStore:
    return ROStore(src.p("gens", f"{split}_{arm}.jsonl"))


def load_src(a) -> TS.Ctx:
    """The think_steer pair, read only: config.json must equal these arguments; step 0 and stage 1 must be done."""
    if TS.is_cross(a.model):
        fail(f"{a.model}: cross-checkpoint pair (no single model to edit)")
    data_sha = {"fit": T.file_sha1(a.fit_data), "test": T.file_sha1(a.test_data)}
    if a.exclude_data:
        data_sha["exclude"] = T.file_sha1(a.exclude_data)
    cfg = TS.make_config(a, data_sha)
    out = TS.out_dir(a)
    cp = os.path.join(out, "config.json")
    if not os.path.exists(cp):
        fail(f"no think_steer run at {out}")
    C.check_or_init_config(cp, TS.gen_config(cfg), write=False)
    need = ["step0.json", "splits.json"] + [os.path.join("gens", f"{s}.jsonl") for s in
                                            ("fit_on", "val_on", "val_off", "test_on", "test_off")]
    miss = [f for f in need if not os.path.exists(os.path.join(out, f))]
    if miss:
        fail(f"think_steer pair incomplete at {out}: missing {miss} (stage 1 must have finished)")
    s0 = json.load(open(os.path.join(out, "step0.json")))
    if not (s0.get("gate") or {}).get("passed") and not a.ignore_gate:
        fail(f"think_steer step-0 gate closed at {out} (gate.passed is false)")
    splits = json.load(open(os.path.join(out, "splits.json")))
    items = {it["id"]: it for it in T.load_items(a.task, a.fit_data, "fitval")}
    test_pool = T.load_items(a.task, a.test_data, "test")
    if a.exclude_data:
        test_pool, _ = T.exclude_overlap(test_pool, T.load_items("math500", a.exclude_data, "exclude"))
    items.update({it["id"]: it for it in test_pool})
    src = TS.Ctx(a, cfg, out, items, splits)
    for sp in SPLITS:
        for mode in (("on", "off") if sp != "fit" else ("on",)):
            st = ro_open(src, sp, mode)
            m = [i for i in splits[sp] if (i, 0) not in st.records]
            if m:
                fail(f"think_steer gens/{sp}_{mode}.jsonl lacks {len(m)} items")
    if SR.is_shared(a):          # shared_random preflight (review S2): validate the shared runs before any model
        SR.load(a, src, src.cfg["n_samples"], src.cap_m)
    return src


def off_headers(src) -> Dict[str, dict]:
    """Headers of every stored think_steer thinking-OFF generation arm (val_off, test_off, the const / oracle /
    random arms), read only."""
    out = {}
    gd = src.p("gens")
    for f in sorted(os.listdir(gd)):
        if not f.endswith(".jsonl") or f in ("batch_log.jsonl", "test_batch_choice.jsonl"):
            continue
        with open(os.path.join(gd, f)) as fh:
            line = fh.readline()
        if not line.endswith("\n"):        # a file a live think_steer writer has just created: not yet a header
            print(f"TE_SAMPLING_WARN gens/{f}: no complete header line yet (being written?); skipped", flush=True)
            continue
        arm_name = f.split("_", 1)[0] in SPLITS          # think_steer arm stores are <split>_<arm>.jsonl
        try:
            h = json.loads(line)
        except json.JSONDecodeError:
            h = None
        if isinstance(h, dict) and "header" in h:
            if not isinstance(h["header"], dict) or not {"sampling", "mode", "config"} <= set(h["header"]):
                fail(f"sampling preflight: malformed arm header in {os.path.join(gd, f)}")
        elif arm_name and f not in ("test_batch_choice.jsonl",):
            fail(f"sampling preflight: {os.path.join(gd, f)} looks like an arm store but has no readable header")
        else:
            # not a generation-arm store (a log / bookkeeping .jsonl): ignored (audit rev 3 nit 2)
            print(f"TE_SAMPLING_SKIP gens/{f}: not a generation-arm file (no arm header); ignored", flush=True)
            continue
        h = h["header"]
        if h.get("mode") == "off":
            out[f] = h
    return out


def check_sampling(a, src) -> dict:
    """Preflight (user requirement: Phase 1 experiments use IDENTICAL sampling). think_edit's thinking-off generations
    (think_steer.run_arm with the pair's cfg) must use exactly think_steer's sampling: the pair's config.json on disk,
    think_steer.sampling_for(a, "off") recomputed from these arguments, and the header of EVERY stored think_steer
    thinking-off arm (sampling incl. presence / repetition penalties, gen config hash = seeds policy, template /
    prefill, cap, derived caps, chunk rows) must agree. Any difference -> THINK_EDIT_FAIL sampling-mismatch."""
    disk = json.load(open(os.path.join(src.out, "config.json")))
    mine = dict(src.cfg["sampling"]["off"])
    probs = []
    if disk.get("sampling", {}).get("off") != mine:
        probs.append(f"config.json sampling.off {disk.get('sampling', {}).get('off')} != {mine}")
    recomputed = TS.sampling_for(a, "off")
    if recomputed != mine:
        probs.append(f"think_steer.sampling_for(off) {recomputed} != {mine}")
    for k in ("gen_seed", "penalties", "prompt_suffix", "caps_off", "chunk_rows", "gemma_anchor", "repos",
              "extra_stop_ids", "positions"):
        if disk.get(k) != json.loads(C.canon(src.cfg)).get(k):
            probs.append(f"config.json {k} {disk.get(k)!r} != {src.cfg.get(k)!r}")
    want = dict(mode="off", sampling=json.loads(C.canon(mine)), config=src.gen_hash,
                cap=int(max(src.cfg["caps_off"])), derived_caps=sorted(src.cfg["caps_off"]),
                chunk_rows=src.cfg["chunk_rows"])
    hdrs = off_headers(src)
    if "val_off.jsonl" not in hdrs or "test_off.jsonl" not in hdrs:
        probs.append("no thinking-off header for val_off / test_off")
    prefills = set()
    for f, h in hdrs.items():
        bad = [k for k, v in want.items() if k in ("mode", "sampling", "config") and h.get(k) != v]
        if f in ("val_off.jsonl", "test_off.jsonl"):
            bad += [k for k in ("cap", "derived_caps", "chunk_rows") if h.get(k) != want[k]]
        if bad:
            probs.append(f"gens/{f}: {', '.join(f'{k}={h.get(k)!r} (think_edit: {want[k]!r})' for k in bad)}")
        prefills.add(tuple(h.get("prefill") or ()))
    if len(prefills) > 1:
        probs.append(f"think_steer thinking-off arms disagree on the prefill: {sorted(prefills)}")
    if probs:
        fail("sampling-mismatch (think_edit vs think_steer thinking-off): " + " | ".join(probs))
    info = dict(sampling_off=mine, gen_hash=src.gen_hash, n_headers=len(hdrs),
                prefill=list(next(iter(prefills))) if prefills else [])
    print(f"TE_SAMPLING_OK off={C.canon(mine)} gen_hash={src.gen_hash} checked {len(hdrs)} think_steer off-arm "
          f"headers prefill={info['prefill']}", flush=True)
    return info


def te_dir(a, src) -> str:
    return os.path.join(a.te_out_root, a.model, os.path.basename(src.out) + (f"_{a.te_tag}" if a.te_tag else ""))


def get_backend(dst: TS.Ctx, backend=None):
    if backend is None:
        backend = TS._load(dst, dst.cfg["repos"]["off"])
    TS.attach(dst, backend)                  # writes stop_tokens.json into the think_edit dir, never the pair dir
    want = getattr(dst, "sampling_preflight", {}).get("prefill")
    if want is not None and list(dst.off_prefill) != list(want):
        fail(f"sampling-mismatch: thinking-off prefill {list(dst.off_prefill)} != think_steer's {want}")
    return backend


# ---------------------------------------------------------------------------------------------------- cache
CACHE_FILES = ("meta.json", "labels.npz", "sel.npz")


def cache_cfg(a, dst) -> dict:
    return dict(te_version=TE_VERSION, gen=dst.gen_hash, max_answer=a.max_answer, max_div=a.max_div_per_item,
                max_agree=a.max_agree_per_item, min_agree=a.min_agree_per_item, pos_seed=a.pos_seed,
                e2_subset=a.e2_subset)


def lp_layers(dst, nl: int) -> List[int]:
    arm = _ints(dst.cfg["arm_layers"]) or C.default_layer_grid(nl)
    return sorted(set(arm) | {nl - 1})


def build_items(dst: TS.Ctx, src: TS.Ctx, b, split: str, max_answer: int):
    """-> (items, on_seqs, excluded counts). One item per split id whose thinking-on trace closed at the matched cap;
    off row = off prompt (rendered as think_steer / think_tf do, length checked against the step-0 record) + the
    aligned on answer; on row = on prompt + the on generation up to the end of the same answer tokens."""
    on = ro_open(src, split, "on")
    offp = src.p("gens", f"{split}_off.jsonl")
    off = ro_open(src, split, "off") if split != "fit" and os.path.exists(offp) else None
    tok, style = b.tokenizer, dst.style
    ws: Dict[int, bool] = {}

    def is_ws(x):
        if x not in ws:
            ws[x] = tok.decode([x], skip_special_tokens=False).strip() == ""
        return ws[x]

    items, on_seqs, excl, suffix = [], {}, {}, None
    for i in src.splits[split]:
        cv = TS.convs(dst, [i], thinking_on=False)[0]
        with TS.prompt_mode(b, False, dst.off_prefill):
            op = list(b.chat_tokens(cv))
        if off is not None and int(off.records[(i, 0)]["n_prompt"]) != len(op):
            fail(f"{split} {i}: off prompt renders to {len(op)} tokens, step 0 had {off.records[(i, 0)]['n_prompt']}")
        with TS.prompt_mode(b, True):
            onp = list(b.chat_tokens(TS.convs(dst, [i], thinking_on=True)[0]))
        rec = on.records[(i, 0)]
        if int(rec["n_prompt"]) != len(onp):
            fail(f"{split} {i}: on prompt renders to {len(onp)} tokens, the record had {rec['n_prompt']}")
        if suffix is None:
            suffix = TF.off_suffix(op, style)
        if not TF.view_at(rec, dst.cap_m).get("think_closed"):
            k_ = "not_closed_at_matched_cap" if rec.get("think_closed") else "no_closed_trace"
            excl[k_] = excl.get(k_, 0) + 1
            continue
        tids, k = list(rec["token_ids"]), int(rec["think_end"])
        if k >= len(tids) or tids[k] != style.end_id:
            fail(f"{split} {i}: token_ids[think_end] is not the end-of-thinking id")
        rest = tids[k + 1:]
        full, al = TF.align_answer(rest, suffix, is_ws)
        if not full:
            excl["empty_answer"] = excl.get("empty_answer", 0) + 1
            continue
        n = min(len(full), max_answer)
        lead = len(rest) - len(full)
        ans = full[:n]
        on_seq = onp + tids[:k + 1 + lead + n]
        on_start = len(onp) + k + lead
        if on_seq[on_start + 1:on_start + 1 + n] != ans:
            fail(f"{split} {i}: on/off answer alignment broken")
        items.append(dict(id=i, n=n, truncated=bool(n < len(full)), align=al, off_seq=op + ans,
                          off_start=len(op) - 1, on_start=on_start, on_len=len(on_seq)))
        on_seqs[i] = on_seq
    return items, on_seqs, excl


def _acc_sum(mx, X, sums: dict, key: str, l: int):
    if X is None:
        return
    Xf = X.astype(mx.float32)
    s = mx.sum(Xf, axis=0)
    nrm = mx.sum(mx.sqrt(mx.sum(Xf * Xf, axis=-1)))
    k = (key, l)
    if k in sums:
        sums[k] = (sums[k][0] + s, sums[k][1] + nrm, sums[k][2] + int(X.shape[0]))
    else:
        sums[k] = (s, nrm, int(X.shape[0]))


def step_cache(a, src, dst, b, led: K.Ledger) -> dict:
    import mlx.core as mx
    nl, D = b.num_layers, b.hidden_size
    last = nl - 1
    HL = lp_layers(dst, nl)
    ctl = K.control_ids(b.tokenizer, dst.style, dst.cfg["extra_stop_ids"]["off"])
    fw = dict(tok_budget=a.tok_budget, max_rows=a.max_rows, chunk_tokens=a.chunk_tokens,
              pad=getattr(b.tokenizer, "pad_token_id", None) or 0)
    res = dict(layers_lp=HL, control_ids=sorted(ctl), splits={})
    for split in SPLITS:
        d = dst.p("cache", split)
        if all(os.path.exists(os.path.join(d, f)) for f in CACHE_FILES) and \
                json.load(open(os.path.join(d, "meta.json"))).get("complete"):
            if json.load(open(os.path.join(d, "meta.json"))).get("cfg") != json.loads(json.dumps(cache_cfg(a, dst))):
                fail(f"cache/{split} was built with other cache settings; use --te-tag or delete {d}")
            res["splits"][split] = json.load(open(os.path.join(d, "meta.json")))["stats"]
            print(f"TE_CACHE_RESUME {split}", flush=True)
            continue
        with led.stage(f"cache.{split}.rows", "cpu"):
            items, on_seqs, excl = build_items(dst, src, b, split, a.max_answer)
        rows = [M.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in items]
        # ---- pass A: labels at every forced position
        lab = {r: {} for r in range(len(items))}
        want_all = {r: np.arange(items[r]["n"]) for r in range(len(items))}

        def ch_a(idx, s, e, H, A):
            hits = M.chunk_hits(rows, idx, s, e, want_all)
            if not hits:
                return
            X = M.gather(H[last], hits)
            tg = [rows[i].seq[rows[i].start + j + 1] for (_, i, j, _) in hits]
            st = M.head_stats(b.lm, X, tg, want_rank=True)
            for q, (_, i, j, _) in enumerate(hits):
                for kk, vv in st.items():
                    lab[i].setdefault(kk, np.zeros(items[i]["n"], vv.dtype))[j] = vv[q]

        with led.stage(f"cache.{split}.labels", "gpu"):
            M.tf_forward(b, rows, ch_a, **fw)
        # ---- labels, masks, sampled positions
        off_ = [0]
        L_ = {k: [] for k in ("target", "top1", "top2", "lp_t", "lp1", "lp2", "rank", "div", "agree", "excl")}
        sel = {k: [] for k in ("item", "j", "div", "target", "top1", "top2", "lp_t", "lp1", "lp2")}
        div_js, all_js = {}, {}
        for r, it in enumerate(items):
            tg = np.asarray(rows[r].seq[rows[r].start + 1:rows[r].start + 1 + it["n"]], np.int64)
            dv, ag, ex = K.label_masks(tg, lab[r]["top1"], ctl)
            for kk, vv in (("target", tg), ("div", dv), ("agree", ag), ("excl", ex)):
                L_[kk].append(vv)
            for kk in ("top1", "top2", "lp_t", "lp1", "lp2", "rank"):
                L_[kk].append(lab[r][kk])
            off_.append(off_[-1] + it["n"])
            div_js[r], all_js[r] = np.flatnonzero(dv), np.flatnonzero(dv | ag)
            jd, ja = K.sample_positions(dv, ag, K.item_rng(a.pos_seed, it["id"]), a.max_div_per_item,
                                        a.max_agree_per_item, a.min_agree_per_item)
            js = np.sort(np.concatenate([jd, ja]))
            for j in js:
                sel["item"].append(r)
                sel["j"].append(int(j))
                sel["div"].append(bool(dv[j]))
                sel["target"].append(int(tg[j]))
                for kk in ("top1", "top2", "lp_t", "lp1", "lp2"):
                    sel[kk].append(lab[r][kk][j])
        sel = {k: np.asarray(v) for k, v in sel.items()}
        P = len(sel["item"])
        sel_js = {}
        for p_, (r, j) in enumerate(zip(sel["item"], sel["j"])):
            sel_js.setdefault(int(r), []).append(int(j))
        sel_js = {r: np.asarray(v) for r, v in sel_js.items()}
        sidx = {(int(r), int(j)): p_ for p_, (r, j) in enumerate(zip(sel["item"], sel["j"]))}
        fit = split == "fit"
        Hb = {l: np.zeros((P, D), np.uint16) for l in HL}
        Ab: Dict[int, np.ndarray] = {}
        sums: dict = {}
        e2 = None
        if fit:
            dpos = np.flatnonzero(sel["div"])
            rng = np.random.default_rng(a.pos_seed + 17)
            e2p = np.sort(rng.choice(dpos, min(a.e2_subset, len(dpos)), replace=False)) if len(dpos) else dpos
            e2 = dict(p=e2p, off=np.zeros((len(e2p), nl, D), np.uint16), on=np.zeros((len(e2p), nl, D), np.uint16),
                      m_on=np.zeros(len(e2p), np.float32))
            e2_js = {}
            e2_ix = {}
            for q, p_ in enumerate(e2p):
                r, j = int(sel["item"][p_]), int(sel["j"][p_])
                e2_js.setdefault(r, []).append(j)
                e2_ix[(r, j)] = q
            e2_js = {r: np.asarray(v) for r, v in e2_js.items()}
        j0 = {r: np.array([0]) for r in range(len(items))}

        def ch_b(idx, s, e, H, A, side="off", rws=rows):
            hs = M.chunk_hits(rws, idx, s, e, sel_js)
            if side == "off" and hs:
                ps = np.array([sidx[(i, j)] for (_, i, j, _) in hs])
                for l in HL:
                    Hb[l][ps] = to_bits(M.gather(H[l], hs))
                    x = to_bits(M.gather(A[l], hs))
                    if l not in Ab:
                        Ab[l] = np.zeros((P, x.shape[1]), np.uint16)
                    Ab[l][ps] = x
            if not fit:
                return
            hd = M.chunk_hits(rws, idx, s, e, div_js)
            ha = M.chunk_hits(rws, idx, s, e, all_js)
            h0 = M.chunk_hits(rws, idx, s, e, j0)
            he = M.chunk_hits(rws, idx, s, e, e2_js)
            qs = np.array([e2_ix[(i, j)] for (_, i, j, _) in he]) if he else None
            for l in range(nl):
                _acc_sum(mx, M.gather(H[l], hd), sums, f"{side}_div", l)
                _acc_sum(mx, M.gather(H[l], ha), sums, f"{side}_all", l)
                _acc_sum(mx, M.gather(H[l], h0), sums, f"{side}_j0", l)
                if he:
                    e2[side][qs, l] = to_bits(M.gather(H[l], he))
            if side == "on" and he:
                pp = e2["p"][qs]
                st = M.head_stats(b.lm, M.gather(H[last], he), sel["target"][pp], ids_b=sel["top1"][pp])
                e2["m_on"][qs] = st["lp_t"] - st["lp_b"]
            mx.eval([v[0] for v in sums.values()] + [v[1] for v in sums.values()])

        with led.stage(f"cache.{split}.capture_off", "gpu"):
            M.tf_forward(b, rows, ch_b, cap_layers=(range(nl) if fit else HL), tap_layers=HL, **fw)
        if fit:
            on_rows = [M.TFRow(on_seqs[it["id"]], it["on_start"], it["n"]) for it in items]
            with led.stage(f"cache.{split}.capture_on", "gpu"):
                M.tf_forward(b, on_rows, lambda *z: ch_b(*z, side="on", rws=on_rows), cap_layers=range(nl), **fw)
        # ---- save
        os.makedirs(d, exist_ok=True)
        for l in HL:
            np.save(os.path.join(d, f"h_L{l}.npy"), Hb[l])
            np.save(os.path.join(d, f"a_L{l}.npy"), Ab.get(l, np.zeros((P, 0), np.uint16)))
        np.savez(os.path.join(d, "labels.npz"), offsets=np.asarray(off_),
                 **{k: np.concatenate(v) if v else np.zeros(0) for k, v in L_.items()})
        np.savez(os.path.join(d, "sel.npz"), **sel)
        if fit:
            arr = {}
            for (key, l), (sv, nv, cnt) in sums.items():
                arr[f"{key}_sum_L{l}"] = np.array(sv)
                arr[f"{key}_norm_L{l}"] = np.array(float(nv.item()))
                arr[f"{key}_n_L{l}"] = np.array(cnt)
            np.savez(os.path.join(d, "sums.npz"), num_layers=np.array(nl), **arr)
            np.savez(os.path.join(d, "e2.npz"), p=e2["p"], off=e2["off"], on=e2["on"], m_on=e2["m_on"])
        lab_all = {k: np.concatenate(v) if v else np.zeros(0) for k, v in L_.items()}
        stats = dict(n_items=len(items), excluded=excl, n_positions=int(off_[-1]), n_div=int(lab_all["div"].sum()),
                     n_agree=int(lab_all["agree"].sum()), n_excluded_control=int(lab_all["excl"].sum()),
                     n_sel=P, n_sel_div=int(sel["div"].sum()) if P else 0,
                     truncated=int(sum(it["truncated"] for it in items)),
                     align={al: sum(it["align"] == al for it in items) for al in {it["align"] for it in items}},
                     n_e2=int(len(e2["p"])) if e2 else 0)
        K.write_json(os.path.join(d, "meta.json"), dict(items=items, stats=stats, layers_lp=HL, complete=True,
                                                         cfg=cache_cfg(a, dst)))
        res["splits"][split] = stats
        print(f"TE_CACHE {split} items={stats['n_items']} pos={stats['n_positions']} div={stats['n_div']} "
              f"agree={stats['n_agree']} excl_control={stats['n_excluded_control']} sel={P}", flush=True)
        del Hb, Ab, e2, lab
        mx.clear_cache()
    return res


# --------------------------------------------------------------------------------------------- loaders / helpers
class Split:
    def __init__(self, dst: TS.Ctx, split: str):
        d = dst.p("cache", split)
        m = json.load(open(os.path.join(d, "meta.json")))
        if not m.get("complete"):
            fail(f"cache {split} incomplete")
        self.d, self.items, self.stats = d, m["items"], m["stats"]
        z = np.load(os.path.join(d, "sel.npz"))
        self.sel = {k: z[k] for k in z.files}
        self.rows = [M.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in self.items]

    def H(self, l: int) -> np.ndarray:
        return np.load(os.path.join(self.d, f"h_L{l}.npy"), mmap_mode="r")

    def A(self, l: int) -> np.ndarray:
        return np.load(os.path.join(self.d, f"a_L{l}.npy"), mmap_mode="r")

    def subset(self, n_items: int) -> Tuple[List[int], np.ndarray]:
        """First n_items rows (by item id) -> (row indices, sel positions of those rows in sel order)."""
        order = sorted(range(len(self.items)), key=lambda r: self.items[r]["id"])
        keep = sorted(order[:n_items] if n_items and n_items > 0 else order)
        ps = np.flatnonzero(np.isin(self.sel["item"], keep))
        return keep, ps


def load_sums(dst: TS.Ctx) -> dict:
    z = np.load(dst.p("cache", "fit", "sums.npz"))
    return {k: z[k] for k in z.files}


def dim_vec(sums: dict, l: int, kind: str = "div") -> Tuple[np.ndarray, int]:
    n = int(sums[f"on_{kind}_n_L{l}"])
    if n == 0 or int(sums[f"off_{kind}_n_L{l}"]) != n:
        fail(f"DIM {kind} at L{l}: {n} on vs {int(sums[f'off_{kind}_n_L{l}'])} off positions")
    return ((sums[f"on_{kind}_sum_L{l}"] - sums[f"off_{kind}_sum_L{l}"]) / n).astype(np.float32), n


def h_norm(sums: dict, l: int, kind: str = "all") -> float:
    return float(sums[f"off_{kind}_norm_L{l}"]) / max(1, int(sums[f"off_{kind}_n_L{l}"]))


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n == 0:
        fail("zero direction")
    return (np.asarray(v, np.float64) / n).astype(np.float32)


def provider(row: dict, lm=None):
    if row["kind"] == "const" and row.get("gate_tau") is not None:
        return M.EntropyGated(M.ConstDelta(row["vec"], row["alpha"]), lm, row["gate_tau"])
    if row["kind"] == "const":
        return M.ConstDelta(row["vec"], row["alpha"])
    return M.LPDelta(row["u"], row["v"], row["scale"])


def displacement(row: dict, A: Optional[np.ndarray] = None) -> float:
    """Mean displacement norm (const: alpha ||vec||; LP: mean |scale a.v| over the given positions)."""
    if row["kind"] == "const":
        return float(abs(row["alpha"]) * np.linalg.norm(row["vec"]))
    if A is None or len(A) == 0:
        return float("nan")
    return float(np.mean(np.abs(bits_f32(A) @ row["v"])) * abs(row["scale"]) * np.linalg.norm(row["u"]))


def eval_cached(b, Hbase, Abits: Optional[np.ndarray], sel: dict, ps: np.ndarray, row: dict) -> dict:
    """Exact teacher-forced metrics of a LAST-layer edit from cached states: the edit adds to the last layer's
    output, so logits = head(h + delta) with h the cached output (no forward needed)."""
    import mlx.core as mx
    Hb = Hbase if not isinstance(Hbase, np.ndarray) else bits_mx(Hbase[ps])
    if row["kind"] == "const":
        Hn = Hb + provider(row, b.lm).delta(Hb)
    else:
        Af = mx.array(bits_f32(Abits[ps]))
        s = Af @ mx.array(np.asarray(row["v"], np.float32))
        Hn = Hb + (s[:, None] * mx.array(np.asarray(row["u"], np.float32) * float(row["scale"]))).astype(Hb.dtype)
    st = M.head_stats(b.lm, Hn, sel["target"][ps], H_base=Hb)
    return K.tf_metrics(st["top1"], sel["target"][ps], sel["div"][ps], st["kl"], st["dlogp"])


def forward_last(b, S: Split, keep: List[int], ps: np.ndarray, a, edit=None) -> "object":
    """Teacher-forced forward of rows `keep` (optionally with edit = (layer, provider) at positions >= start) ->
    last-layer states at sel positions ps, in ps order (mx bf16 (len(ps), D))."""
    import mlx.core as mx
    last = b.num_layers - 1
    rows = [S.rows[r] for r in keep]
    loc = {r: q for q, r in enumerate(keep)}
    want: Dict[int, List[int]] = {}
    pos_of = {}
    for p_ in ps:
        r, j = int(S.sel["item"][p_]), int(S.sel["j"][p_])
        want.setdefault(loc[r], []).append(j)
        pos_of[(loc[r], j)] = p_
    want = {k: np.asarray(sorted(v)) for k, v in want.items()}
    order = {int(p_): q for q, p_ in enumerate(ps)}
    out = [None] * len(ps)

    def ch(idx, s, e, H, A):
        hs = M.chunk_hits(rows, idx, s, e, want)
        if not hs:
            return
        X = M.gather(H[last], hs)
        mx.eval(X)
        for q, (_, i, j, _) in enumerate(hs):
            out[order[int(pos_of[(i, j)])]] = X[q]

    M.tf_forward(b, rows, ch, edit=edit, tok_budget=a.tok_budget, max_rows=a.max_rows, chunk_tokens=a.chunk_tokens,
                 pad=getattr(b.tokenizer, "pad_token_id", None) or 0)
    if any(x is None for x in out):
        fail("forward_last: a sel position was not reached")
    return mx.stack(out) if out else None


def eval_forward(b, S: Split, keep, ps, a, base, layer: int, row: dict) -> dict:
    He = forward_last(b, S, keep, ps, a, edit=(layer, provider(row, b.lm)))
    st = M.head_stats(b.lm, He, S.sel["target"][ps], H_base=base)
    return K.tf_metrics(st["top1"], S.sel["target"][ps], S.sel["div"][ps], st["kl"], st["dlogp"])


def row_public(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in ("vec", "u", "v")}


# ---------------------------------------------------------------------------------------------------- generation
def loop_gate_cfg(a) -> Optional[dict]:
    """The val loop gate's settings (None = off)."""
    return LG.gate_spec(a.loop_gate_at, a.loop_gate_n, a.loop_gate_min_repeats, a.loop_gate_confirm_max)


def gen_arm(dst: TS.Ctx, b, led: K.Ledger, exp: str, split: str, row: dict, gate: Optional[dict] = None):
    """Free generation (thinking off, think_steer.run_arm: same sampling, caps, seeds, scorer) with one edit at
    row["layer"], positions "generated". Constant edits use the repo's AddVector; LP edits a GenEdit whose down_proj
    tap is installed for the call and removed after.
    `gate` (VAL only; val_select / e2 pass loop_gate_cfg): the 800-token loop gate (scripts/think/loop_gate.py), part
    of the arm's stored spec; flagged rows are scored as cap-length loops, and 1..confirm_max flagged rows are
    regenerated ungated (batch 1, same steering, full cap) in a separate store whose outcome replaces them. Returns
    the RecordStore (ungated) or a LG.GatedView (gated)."""
    from steering.interventions import AddVector, Steering
    if gate is not None and split != "val":
        fail(f"loop gate requested on split {split!r}: only val (selection) generations are gated")
    name = f"{exp}_{row['name']}"
    spec = dict(type="think_edit", exp=exp, kind=row["kind"], layer=int(row["layer"]), name=row["name"],
                vec_sha=vsha(row["vec"]) if row["kind"] == "const" else vsha(row["u"], row["v"]),
                alpha=row.get("alpha"), scale=row.get("scale"))
    if gate is not None:
        spec["loop_gate"] = LG.arm_spec(gate)
    ids = dst.splits[split]
    gated = None
    if row.get("gate_tau") is not None:
        spec["gate_tau"] = float(row["gate_tau"])
    if row["kind"] == "const" and row.get("gate_tau") is not None:
        gated = M.EntropyGated(M.ConstDelta(row["vec"], row["alpha"]), b.lm, row["gate_tau"], count=True)
        iv = M.GenEdit(provider=gated, positions="generated")
        prov = None
    elif row["kind"] == "const":
        iv = AddVector(np.asarray(row["vec"], np.float32), float(row["alpha"]), "generated")
        prov = None
    else:
        prov = M.LPDelta(row["u"], row["v"], row["scale"])
        iv = M.GenEdit(provider=prov, positions="generated")
    st = Steering(int(row["layer"]), iv)
    t0 = time.time()
    if prov is not None:
        M.add_tap(b, int(row["layer"]), prov.tap)
    ginfo = None
    try:
        if gated is not None and gate is not None:
            gated.confirm_from = None             # gated_run snapshots the counts before any confirm rerun
        if gate is None:
            store = TS.run_arm(dst, name, split, ids, False, spec, lambda rows: st, dst.cfg["caps_off"])
        else:
            store, ginfo = gated_run(dst, b, name, split, ids, spec, st, gate)
    finally:
        M.clear_taps(b)
    # thinking-off batch: think_steer.run_arm's own per-mode mechanism (--off-completion-batch-size, runtime only;
    # the queue passes 8 and 4 after a memory abort); also logged per chunk in <te>/gens/batch_log.jsonl
    extra = {}
    if gated is not None:          # realised entropy-gate firing rate over the edited positions of this run
        snap = getattr(gated, "confirm_from", None)
        fired, total = (snap if snap is not None else (gated.fired, gated.total))
        rate = (fired / total) if total else None
        extra = dict(gate_fired=fired, gate_total=total, gate_rate=rate)
        print(f"TE_GATE {exp} {split} {row['name']} fired {fired}/{total} rate={rate} "
              "(positions generated in this run, excluding any loop-gate confirm rerun; a resumed arm counts only "
              "its new rows)", flush=True)
    if ginfo is not None:
        extra.update(loop_gate_flagged=ginfo["flagged"], loop_gate_confirmed=ginfo["confirmed"])
        print(f"TE_LOOP_GATE {exp} {split} {row['name']} rows_flagged={ginfo['flagged']}/{ginfo['n_rows']} "
              f"tokens_saved<={ginfo['tokens_saved_max']} (= flagged x {dst_cap(dst) - gate['at']}) "
              f"confirm={'ungated rerun of ' + str(ginfo['flagged']) + ' rows' if ginfo['confirmed'] else 'no'}"
              + (f" confirmed_real_loops={ginfo['confirm_loops']}" if ginfo["confirmed"] else ""), flush=True)
    led.add(f"{exp}.gen.{split}.{row['name']}", time.time() - t0, "gpu", n_items=len(ids),
            off_completion_batch=int(getattr(dst.a, "off_completion_batch_size", 0) or dst.a.completion_batch_size),
            **extra)
    return store


def dst_cap(dst) -> int:
    """The generation cap of a thinking-off arm (think_steer.run_arm: max caps_off)."""
    return int(max(dst.cfg["caps_off"]))


def gated_run(dst, b, name: str, split: str, ids, spec: dict, st, gate: dict):
    """One gated val arm (+ the false-alarm confirm). -> (LG.GatedView, info)."""
    events: List[dict] = []
    with LG.loop_gate(b, TS, gate["at"], gate["n"], gate["min_repeats"], events):
        store = TS.run_arm(dst, name, split, ids, False, spec, lambda rows: st, dst.cfg["caps_off"])
    keys = [(i, s) for i in ids for s in range(dst.cfg["n_samples"])]
    fl = LG.flagged_keys(store.records, keys)
    records = store.records
    confirmed = LG.confirm_rule(fl, gate)
    cloops = None
    prov = getattr(getattr(st, "intervention", None), "provider", None)
    if confirmed and prov is not None and hasattr(prov, "fired"):
        prov.confirm_from = (prov.fired, prov.total)      # TE_GATE reports the gated run only (reviewer nit 8)
    if confirmed:
        # ungated, the same steering object, the full cap, batch 1; its own store (spec names the rows it confirms)
        cspec = dict(spec, loop_gate=None, confirm_of=name, confirm_rows=sorted([list(k) for k in fl]))
        fids = sorted({k[0] for k in fl})
        cstore = TS.run_arm(dst, f"{name}__lgconfirm", split, fids, False, cspec, lambda rows: st,
                            dst.cfg["caps_off"], off_batch=1)
        records = LG.merge_confirmed(store.records, cstore.records, fl)
        cloops = int(sum(bool(cstore.records[k]["loop"]) or bool(cstore.records[k]["cap_hit"]) for k in fl))
    info = dict(n_rows=len(keys), flagged=len(fl), flagged_rows=[list(k) for k in fl], confirmed=bool(confirmed),
                confirm_loops=cloops, emulated=False, events_this_run=len(events),
                tokens_saved_max=len(fl) * max(0, dst_cap(dst) - gate["at"]), settings=dict(gate))
    return LG.GatedView(records=records, gate=info, path=store.path), info


def gen_summary(dst: TS.Ctx, store, split: str) -> dict:
    s = C.summarize(store.records, dst.splits[split], dst.cfg["n_samples"], dst.cap_m)
    if getattr(store, "gate", None) is not None:
        s["loop_gate"] = store.gate
    return s


def val_base(src, gate: Optional[dict]) -> dict:
    """The thinking-off val base row (think_steer's val_off, read only), scored with the SAME gate rule as the gated
    arms (loop_gate.rescore_records: emulated on the stored tokens, with the false-alarm confirm rule)."""
    off = ro_open(src, "val", "off")
    ids = src.splits["val"]
    recs, info = off.records, None
    if gate is not None:
        keys = [(i, s) for i in ids for s in range(src.cfg["n_samples"])]
        recs, info = LG.rescore_records(off.records, keys, gate, dst_cap(src))
        if not getattr(src, "_base_gate_logged", False):
            src._base_gate_logged = True
            print(f"TE_LOOP_GATE base val off rows_flagged={info['flagged']}/{info['n_rows']} (emulated on stored tokens; "
                  f"confirm={'real outcome kept' if info['confirmed'] else 'no'})", flush=True)
    so = C.summarize(recs, ids, src.cfg["n_samples"], src.cap_m)
    if info is not None:
        so["loop_gate"] = info
    return so


def reused_view(src, stv, gate: Optional[dict], name: str):
    """A think_steer val arm reused by E2 (ungated on disk), scored with the same gate rule as the generated arms
    (emulated on its stored tokens, same confirm rule as the base row). Gate off -> the store itself."""
    if gate is None:
        return stv
    vkeys = [(i, k) for i in src.splits["val"] for k in range(src.cfg["n_samples"])]
    rrec, ginfo = LG.rescore_records(stv.records, vkeys, gate, dst_cap(src))
    print(f"TE_LOOP_GATE e2 val {name} (reused think_steer arm) rows_flagged={ginfo['flagged']}/{ginfo['n_rows']} "
          f"(emulated; confirm={'real outcome kept' if ginfo['confirmed'] else 'no'})", flush=True)
    return LG.GatedView(records=rrec, gate=ginfo, path=getattr(stv, "path", ""))


def val_select(dst, src, b, led, exp: str, finalists: List[dict]) -> Tuple[Optional[dict], dict, List[dict]]:
    gate = loop_gate_cfg(dst.a)
    so = val_base(src, gate)
    out = []
    for r in finalists:
        s = gen_summary(dst, gen_arm(dst, b, led, exp, "val", r, gate=gate), "val")
        r["val"] = s
        out.append(dict(name=r["name"], acc=s["acc"], mean_gen_tokens=s["mean_gen_tokens"], row=r))
    pick, info = K.select_val(out, so["acc"], so["mean_gen_tokens"], dst.cfg["token_ratio_max"])
    info["val_off"] = so
    return (pick["row"] if pick else None), info, [dict(row_public(o["row"])) for o in out]


def random_rows(row: dict, n: int, seed: int, D: int) -> List[dict]:
    """Norm-matched random controls: const -> random direction with ||alpha vec|| (alpha 1); LP -> the same v and
    scale with a random unit u (the same token-dependent push magnitudes in a random direction)."""
    out = []
    if row["kind"] == "const":
        nrm = float(abs(row["alpha"]) * np.linalg.norm(row["vec"]))
        for k, u in enumerate(C.random_directions(D, nrm, n, seed)):
            out.append(dict(name=f"{row['name']}_rand{k}", kind="const", layer=row["layer"], vec=u, alpha=1.0,
                            seed=seed + k, gate_tau=row.get("gate_tau")))
    else:
        for k, u in enumerate(C.random_directions(D, 1.0, n, seed)):
            out.append(dict(name=f"{row['name']}_rand{k}", kind="lp", layer=row["layer"], u=u, v=row["v"],
                            scale=row["scale"], seed=seed + k))
    return out


def test_block(dst, src, b, led, exp: str, pick: Optional[dict], seed: int, tf_fn) -> dict:
    """Test generations of the pick + n random controls; accuracy at the matched cap, cap-hit / loop rates,
    R with CI vs thinking-off / thinking-on (step 0), paired diff vs off, beats-random (CI-based), tf metrics."""
    tids = dst.splits["test"]
    off, on = ro_open(src, "test", "off"), ro_open(src, "test", "on")
    cm, n = dst.cap_m, dst.cfg["n_samples"]
    res = dict(off=C.summarize(off.records, tids, n, cm), on=C.summarize(on.records, tids, n, cm))
    if pick is None:
        res["pick"] = None
        res["note"] = "no val pick beat thinking-off: the selected configuration is no edit (test = thinking-off)"
        return res
    st = gen_arm(dst, b, led, exp, "test", pick)
    nr = SR.n_random(dst.a, dst.a.n_random_test)          # shared_random: 0 in shared mode (no per-pick controls)
    rnd = random_rows(pick, nr, seed, b.hidden_size) if nr > 0 else []
    rst = [gen_arm(dst, b, led, exp, "test", r) for r in rnd]
    acc = C.per_item(st.records, tids, n, "correct", cm)
    racc = [C.per_item(s.records, tids, n, "correct", cm) for s in rst]
    res.update(pick=row_public(pick), summary=gen_summary(dst, st, "test"),
               recovery=TS.recovery(dst, st, off, on, tids),
               random=[dict(row_public(r), summary=gen_summary(dst, s, "test")) for r, s in zip(rnd, rst)],
               vs_random=SR.vs_random(acc, racc, dst.cfg["n_boot"]),
               tf=tf_fn(pick), tf_random=[tf_fn(r) for r in rnd])
    if SR.is_shared(dst.a):                               # pick vs the shared random baseline (same beats_random)
        sb = SR.block(dst.a, src, acc, tids, n, cm, dst.cfg["n_boot"])
        res.update(random=sb["random"], vs_random=sb["vs_random"], random_baseline="shared",
                   shared_random=sb["shared_random"])
    return res


def step_json(dst, exp: str) -> str:
    return dst.p(f"{exp}.json")


# ------------------------------------------------------------------------------------------------------------ E1
def lp_variants(a) -> List[str]:
    vs = [x.strip() for x in a.lp_variants.split(",") if x.strip()]
    bad = [x for x in vs if x not in LP_VARIANTS]
    if bad or not vs:
        fail(f"--lp-variants {a.lp_variants!r}: choose from {LP_VARIANTS}")
    return vs


LP_VARIANTS = ("ours", "barry")


def barry_key(a) -> dict:
    """Cache-key fields of the Barry variant (ours keeps its pre-rev-5 key unchanged)."""
    return dict(variant="barry", k=a.barry_k, iters=a.pdhg_iters, omega=a.pdhg_omega, tol=a.pdhg_tol,
                v_max_x_delta=BARRY_VMAX_X_DELTA, re_cost=1e-3, solver="pdhg",
                **LM.key_extra(a, getattr(a, "_lp_announce", True)))


BARRY_VMAX_X_DELTA = 10.0       # rev 6 (audit must-fix): his absolute v_max = 10 at delta ~ 1 -> 10 x our delta


def col_std(X) -> np.ndarray:
    """Per-column std of the raw down_proj inputs, chunked (uint16 bf16 bits or float arrays). Callers pass the
    LABELLED fit tokens only (Barry, e2_sparsity_sweep.py:28,42: std over fit P u R = labelled tokens): see
    labelled_rows."""
    n = len(X)
    s1 = s2 = 0.0
    for i in range(0, n, 2048):
        x = X[i:i + 2048]
        x = bits_f32(x) if x.dtype == np.uint16 else np.asarray(x, np.float32)
        x = x.astype(np.float64)
        s1 = s1 + x.sum(0)
        s2 = s2 + (x * x).sum(0)
    m = s1 / max(n, 1)
    return np.sqrt(np.maximum(s2 / max(n, 1) - m * m, 0.0))


def labelled_rows(S) -> np.ndarray:
    """Fit sel positions that carry a label (change or leave-alone). By construction every sel position is drawn
    from the change or leave-alone mask (te_core.sample_positions; control tokens are excluded from both), so this is
    all of them; checked rather than assumed."""
    lab = np.asarray(S.sel.get("labelled", np.ones(len(S.sel["div"]), bool)), bool)
    if not lab.all():
        return np.flatnonzero(lab)
    return np.arange(len(S.sel["div"]))


def lp_solve_s(info: dict) -> float:
    return float(sum((info.get(st) or {}).get("solve_s", 0.0) for st in ("stage1", "stage2")))


def lp_cached(dst, exp: str, layer: int, key: dict, A_div, A_agree, delta, eps, C_, prefilter, k, tl, led,
              scale=None):
    path = lp_path(dst, exp, layer, key)
    pool = getattr(dst, "lp_pool", None)
    if pool is not None and pool.pending(path):           # pre-solved by a worker: block only for what is left
        waited, res = pool.wait(path)
        if not pool.meta[path].get("logged"):
            pool.meta[path]["logged"] = True
            led.add(f"{exp}.lp_solve.L{layer}", res["wall_s"], "cpu_overlapped", key=key, worker=True)
            led.add(f"{exp}.lp_wait.L{layer}", waited, "cpu", exposed_of=res["wall_s"])
            v, info = LPP.load_npz(path)
            print_lp(exp, layer, key, info, worker=True)
            return v, info
    if os.path.exists(path):
        return LPP.load_npz(path)
    dev = LM.ledger_device(dst.a) if key.get("variant") == "barry" else "cpu"
    with led.stage(f"{exp}.lp_solve.L{layer}", dev, key=key):
        v, info = LPP.solve_lp_job(key, A_div, A_agree, delta, eps, C_, prefilter, k, tl, scale, pdhg_args(dst.a))
    LPP.save_npz(path, v, info)
    print_lp(exp, layer, key, info)
    return v, info


def lp_path(dst, exp: str, layer: int, key: dict) -> str:
    return dst.p(exp, "lp", f"L{layer}_{K.cfg_hash(key)}.npz")


def pdhg_args(a) -> dict:
    """PDHG solver arguments; mlx_lp: backend="mlx" only when --lp-backend mlx (numpy: unchanged dict, unchanged keys)."""
    out = dict(iters=a.pdhg_iters, omega=a.pdhg_omega, tol=a.pdhg_tol)
    b = LM.backend_of(a, getattr(a, "_lp_announce", True))
    if b != "numpy":
        out["backend"] = b
    return out


def lp_prefetch(dst, exp: str, layer: int, key: dict, data: dict, delta, eps, C_, prefilter, k, tl,
                scale_path: Optional[str] = None, cc: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> None:
    """Queue one solve on the worker pool (no-op without a pool or when the cache file exists). `data` = content-
    addressed .npy paths of the float32 LP rows; `cc` = E3's per-row c(t) weights (the worker forms the same
    float64 product as the model process)."""
    pool = getattr(dst, "lp_pool", None)
    path = lp_path(dst, exp, layer, key)
    if pool is None or os.path.exists(path) or pool.pending(path):
        return
    job = dict(key=key, A_div=data["div"], A_agree=data["agree"], delta=delta, eps=eps, C=C_, prefilter=prefilter,
               k=k, tl=tl, scale=scale_path, pdhg=pdhg_args(dst.a))
    if cc is not None:
        h = vsha(cc[0], cc[1])
        job["cc_div"] = LPP.save_array(dst.p(exp, "lp", "data", f"cc_{h}_d.npy"), cc[0])
        job["cc_agree"] = LPP.save_array(dst.p(exp, "lp", "data", f"cc_{h}_a.npy"), cc[1])
    pool.submit(path, job)


def lp_data_files(dst, exp: str, Ad: np.ndarray, Ag: np.ndarray) -> dict:
    h = vsha(Ad, Ag)
    return dict(div=LPP.save_array(dst.p(exp, "lp", "data", f"{h}_d.npy"), Ad),
                agree=LPP.save_array(dst.p(exp, "lp", "data", f"{h}_a.npy"), Ag))


def print_lp(exp, layer, key, info, worker: bool = False):
    print(f"LP {exp} L{layer} {key} status={info.get('stage2', info.get('stage1'))['status']} "
          f"nnz={info.get('stage2', {}).get('nnz_v')} solve_s={lp_solve_s(info):.1f}"
          + (f" at_vmax={info['stage1'].get('n_at_vmax')}/{info.get('stage2', {}).get('n_at_vmax')} "
             f"(v_max={info['stage1'].get('v_max')})" if key.get("variant") == "barry" else "")
          + (" (worker)" if worker else ""), flush=True)


def lp_data(S: Split, layer: int, a, seed: int):
    """Fit LP matrices: down_proj inputs at sampled change / leave-alone positions (subsampled to the size caps)."""
    Aall = S.A(layer)
    d = np.flatnonzero(S.sel["div"])
    g = np.flatnonzero(~S.sel["div"])
    rng = np.random.default_rng(seed)
    if len(d) > a.lp_max_div:
        d = np.sort(rng.choice(d, a.lp_max_div, replace=False))
    if len(g) > a.lp_max_agree:
        g = np.sort(rng.choice(g, a.lp_max_agree, replace=False))
    return bits_f32(Aall[d]), bits_f32(Aall[g])


def lp_spec(dst, exp, layer, u, hn, S: Split, a) -> dict:
    """The LP solves of one layer (E1 / E4): data, delta, scale and the (variant, eps, k, key) list, in the order
    lp_rows consumes them. With a worker pool, every uncached solve is queued at once (lp_prefetch)."""
    Ad, Ag = lp_data(S, layer, a, a.pos_seed + layer)
    delta = a.lp_delta_frac * hn
    variants = lp_variants(a)
    scale = col_std(S.A(layer)[labelled_rows(S)]) if "barry" in variants else None
    jobs = []
    for var in variants:
        for ef in _floats(a.lp_eps_fracs):
            for k in (_ints(a.lp_ks) if var == "ours" else [a.barry_k]):
                key = dict(layer=layer, u=vsha(u), delta=delta, eps_frac=ef, C=a.lp_C, prefilter=a.lp_prefilter, k=k,
                           n_div=len(Ad), n_agree=len(Ag), data=vsha(Ad, Ag))
                if var == "barry":
                    key.update(barry_key(a), prefilter=None, scale=vsha(scale))
                jobs.append((var, ef, k, key))
    spec = dict(exp=exp, layer=layer, u=u, Ad=Ad, Ag=Ag, delta=delta, scale=scale, jobs=jobs)
    if getattr(dst, "lp_pool", None) is not None:
        files = lp_data_files(dst, exp, Ad, Ag)
        sp = LPP.save_array(dst.p(exp, "lp", "data", f"scale_{vsha(scale)}.npy"), scale) if scale is not None else None
        for var, ef, k, key in jobs:
            lp_prefetch(dst, exp, layer, key, files, delta, ef * delta, a.lp_C, a.lp_prefilter, k, a.lp_time_limit,
                        scale_path=sp if var == "barry" else None)
    return spec


def lp_rows(dst, exp, layer, u, hn, S: Split, a, led, strengths, spec: Optional[dict] = None
            ) -> Tuple[List[dict], List[dict]]:
    spec = spec or lp_spec(dst, exp, layer, u, hn, S, a)
    Ad, Ag, delta, scale = spec["Ad"], spec["Ag"], spec["delta"], spec["scale"]
    rows, infos = [], []
    for var, ef, k, key in spec["jobs"]:
        v, info = lp_cached(dst, exp, layer, key, Ad, Ag, delta, ef * delta, a.lp_C, a.lp_prefilter, k,
                            a.lp_time_limit, led, scale=(scale if var == "barry" else None))
        infos.append(dict(key=key, variant=var, info=info, failed=v is None, solve_s=lp_solve_s(info)))
        if v is None:
            print(f"LP_FAILED {exp} L{layer} {key} (no config for this setting): {info}", flush=True)
            continue
        pre, arm = ("lp", "lp") if var == "ours" else ("lpb", "lp_barry")
        for s in strengths:
            rows.append(dict(name=f"{pre}_L{layer}_e{ef:g}_k{k}_s{s:g}", arm=arm, variant=var, kind="lp",
                             layer=layer, u=u, v=v, scale=float(s) / a.lp_delta_frac, strength=float(s),
                             eps_frac=ef, k=k, lp_nnz=int((np.abs(v) > 0).sum())))
    return rows, infos


def variant_solve_s(infos) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for x in infos:
        out[x["variant"]] = round(out.get(x["variant"], 0.0) + float(x.get("solve_s", 0.0)), 2)
    return out


def rdo_cached(dst, b, S: Split, layer: int, alpha: float, lam: float, a, led, eval_fn, init) -> dict:
    key = dict(layer=layer, alpha=alpha, lam=lam, steps=a.rdo_steps, lr=a.rdo_lr, batch=a.rdo_batch,
               init=a.rdo_init, seed=a.rdo_seed, eval_every=a.rdo_eval_every, n_sel=int(len(S.sel["div"])),
               data=vsha(S.sel["item"], S.sel["j"], S.sel["target"], bits_f32(S.H(layer)[:64])))
    path = dst.p("e1", "rdo", f"{K.cfg_hash(key)}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return dict(best_r=z["best_r"], history=json.loads(str(z["history"])), key=key, best_step=int(z["best_step"]))
    Hall = S.H(layer)
    d, g = np.flatnonzero(S.sel["div"]), np.flatnonzero(~S.sel["div"])
    with led.stage(f"e1.rdo_train.lam{lam:g}", "gpu", key=key):
        out = M.train_rdo(b.lm, bits_f32(Hall[d]), S.sel["target"][d], bits_f32(Hall[g]), alpha, lam, a.rdo_steps,
                          a.rdo_lr, a.rdo_batch, a.rdo_seed, eval_fn, a.rdo_eval_every, init=init)
    best = out["best"] or dict(step=a.rdo_steps, r=out["final"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, best_r=best["r"], best_step=np.array(best["step"]),
             history=np.array(json.dumps(out["history"], default=K._np_default)))
    return dict(best_r=best["r"], history=out["history"], key=key, best_step=int(best["step"]))


def finalists_by_arm(rows: List[dict], n: int) -> List[dict]:
    out = []
    for arm in sorted({r["arm"] for r in rows}):
        out += K.screen_order([r for r in rows if r["arm"] == arm])[:n]
    return out


def step_e1(a, src, dst, b, led) -> dict:
    import mlx.core as mx
    nl, D = b.num_layers, b.hidden_size
    L = nl - 1
    sums = load_sums(dst)
    mu, n_div = dim_vec(sums, L, "div")
    hn = h_norm(sums, L, "all")
    fit, val, test = Split(dst, "fit"), Split(dst, "val"), Split(dst, "test")
    pv = np.arange(len(val.sel["item"]))
    Hv, Av = bits_mx(val.H(L)[pv]), val.A(L)
    rows: List[dict] = []
    for s in C.parse_strengths(a.e1_strengths):
        alpha = C.relative_alpha(s, mu, hn)
        rows.append(dict(name=f"dim_{TS._skey(s)}", arm="dim", kind="const", layer=L, vec=mu, alpha=alpha,
                         strength=s))
    u = unit(mu)
    lspec = lp_spec(dst, "e1", L, u, hn, fit, a)       # rev 7: queued on the CPU workers, solved during RDO below
    n_before_lp = len(rows)
    alpha_rdo = float(np.linalg.norm(mu))              # rdo.py:196 alpha = DIM direction norm

    def ev_r(r_unit):
        return eval_cached(b, Hv, None, val.sel, pv, dict(kind="const", vec=r_unit, alpha=alpha_rdo))

    rdo_info = []
    for lam in _floats(a.rdo_lams):
        rr = rdo_cached(dst, b, fit, L, alpha_rdo, lam, a, led, ev_r, (u if a.rdo_init == "dim" else None))
        rdo_info.append(dict(lam=lam, best_step=rr["best_step"], history=rr["history"],
                             cos_dim=float(np.dot(unit(rr["best_r"]), u))))
        for sc in _floats(a.rdo_scales):
            rows.append(dict(name=f"rdo_lam{lam:g}_x{sc:g}", arm="rdo", kind="const", layer=L, vec=unit(rr["best_r"]),
                             alpha=alpha_rdo * sc, lam=lam, scale_mult=sc))
    ent = None
    if a.e1_entropy_arm:            # OPTIONAL arm: DIM only where the unedited next-token entropy is high
        with led.stage("e1.entropy_tau", "gpu"):
            pf = np.arange(len(fit.sel["item"]))
            hf = M.entropy_of(b.lm, bits_mx(fit.H(L)[pf]))
        tau = float(np.quantile(hf, a.entropy_quantile))
        ent = dict(tau=tau, quantile=a.entropy_quantile, mean_fit_entropy=float(np.mean(hf)),
                   gated_share_fit=float(np.mean(hf > tau)))
        for s in C.parse_strengths(a.e1_strengths):
            rows.append(dict(name=f"dimH_{TS._skey(s)}", arm="dim_entropy", kind="const", layer=L, vec=mu,
                             alpha=C.relative_alpha(s, mu, hn), strength=s, gate_tau=tau))
    lpr, lp_infos = lp_rows(dst, "e1", L, u, hn, fit, a, led, _floats(a.lp_strengths), spec=lspec)
    rows[n_before_lp:n_before_lp] = lpr                # same row order as the sequential (pre-rev-7) code
    mx.clear_cache()
    with led.stage("e1.screen_val", "gpu", n_configs=len(rows)):
        for r in rows:
            r["tf"] = eval_cached(b, Hv, Av, val.sel, pv, r)
            r["displacement"] = displacement(r, Av[np.sort(np.random.default_rng(0).choice(
                len(Av), min(256, len(Av)), replace=False))] if r["kind"] == "lp" else None)
    fin = finalists_by_arm(rows, a.finalists)
    picks, sel_info, val_rows = {}, {}, {}
    arms = (("dim", "lp", "rdo") + (("dim_entropy",) if a.e1_entropy_arm else ())
            + (("lp_barry",) if "barry" in lp_variants(a) else ()))      # appended: earlier arms keep their seeds
    if "ours" not in lp_variants(a):
        arms = tuple(x for x in arms if x != "lp")
    for arm in arms:
        fa = [r for r in fin if r["arm"] == arm]
        if not fa:
            picks[arm], sel_info[arm], val_rows[arm] = None, dict(reason="no finalists"), []
            continue
        picks[arm], sel_info[arm], val_rows[arm] = val_select(dst, src, b, led, "e1", fa)
    pt = np.arange(len(test.sel["item"]))
    Ht, At = bits_mx(test.H(L)[pt]), test.A(L)
    tf_test = lambda r: eval_cached(b, Ht, At, test.sel, pt, r)                     # noqa: E731
    test_res = {}
    for k, arm in enumerate(arms):
        test_res[arm] = test_block(dst, src, b, led, "e1", picks[arm], dst.cfg["random_seed"] + 100 * (k + 1), tf_test)
    return dict(layer=L, dim=dict(n_div_positions=n_div, norm=float(np.linalg.norm(mu)), mean_h_norm=hn),
                lp=lp_infos, lp_solve_s=variant_solve_s(lp_infos), rdo=dict(alpha=alpha_rdo, runs=rdo_info), entropy_arm=ent, screen=[row_public(r) for r in rows],
                finalists=[r["name"] for r in fin], val=val_rows, selection=sel_info,
                picks={k: (row_public(v) if v else None) for k, v in picks.items()}, test=test_res)


# ------------------------------------------------------------------------------------------------------------ E4
def answer_start_dir(src, sums, l: int) -> Tuple[np.ndarray, str]:
    """think_steer's own vector (fit-mean answer-start delta, deltas_fit.npz) when that layer was extracted, else the
    same quantity from the cache's j=0 sums."""
    p = src.p("deltas_fit.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        if f"d_{l}" in z.files:
            return z[f"d_{l}"].mean(0).astype(np.float32), "deltas_fit.npz"
    v, _ = dim_vec(sums, l, "j0")
    return v, "cache_j0"


def ts_comparison(src) -> dict:
    out = {}
    for f in ("step4.json", "report.json"):
        p = src.p(f)
        out[f.split(".")[0]] = json.load(open(p)) if os.path.exists(p) else None
    s4, rep = out["step4"], out["report"]
    return dict(pick=(s4 or {}).get("pick"), test_recovery=((rep or {}).get("recovery") or {}).get("const"),
                test_summary=((rep or {}).get("summaries") or {}).get("const"), status=(rep or {}).get("status"))


def step_e4(a, src, dst, b, led) -> dict:
    nl = b.num_layers
    sums = load_sums(dst)
    fit, val, test = Split(dst, "fit"), Split(dst, "val"), Split(dst, "test")
    layers = _ints(dst.cfg["arm_layers"]) or C.default_layer_grid(nl)
    strengths = [s for s in dst.cfg["strengths"] if s != "raw"]
    pre, specs = {}, {}
    for l in layers:                 # rev 7: every layer's LP solves are queued on the CPU workers up front
        u0, src_kind = (answer_start_dir(src, sums, l) if a.e4_direction == "answer_start" else
                        (dim_vec(sums, l, "div")[0], "cache_div"))
        u = unit(u0)
        # think_steer's strength convention: mean ||h_off|| at the answer start (deltas_fit hoff_norm)
        hn = (float(np.mean(TS.load_deltas(src, "fit")["hoff"][l])) if src_kind == "deltas_fit.npz"
              else h_norm(sums, l, "j0"))
        pre[l] = (u0, src_kind, u, hn)
        specs[l] = lp_spec(dst, "e4", l, u, hn, fit, a)
    keep, ps = val.subset(a.screen_items)
    with led.stage("e4.screen_base", "gpu"):
        base = forward_last(b, val, keep, ps, a)
    rows, lp_info, ref = [], {}, []
    for l in layers:
        u0, src_kind, u, hn = pre[l]
        lr, infos = lp_rows(dst, "e4", l, u, hn, fit, a, led, strengths, spec=specs[l])
        specs[l] = None
        lp_info[l] = dict(direction=src_kind, mean_h_norm=hn, solves=infos)
        with led.stage(f"e4.screen_val.L{l}", "gpu", n_configs=len(lr)):
            for r in lr:
                r["tf"] = eval_forward(b, val, keep, ps, a, base, l, r)
                r["cell"] = f"L{l}_s{r['strength']:g}"
            for s in strengths:          # reference only (not selected): the constant DIM push at the same cell
                cr = dict(name=f"const_L{l}_s{s:g}", arm="const_ref", kind="const", layer=l, vec=u0,
                          alpha=C.relative_alpha(s, u0, hn), strength=s)
                cr["tf"] = eval_forward(b, val, keep, ps, a, base, l, cr)
                ref.append(row_public(cr))
        rows += lr
    kt, pt = test.subset(a.test_tf_items)
    tbase = None

    def tf_test(r):
        nonlocal tbase
        if tbase is None:
            tbase = forward_last(b, test, kt, pt, a)
        return eval_forward(b, test, kt, pt, a, tbase, int(r["layer"]), r)

    # per LP variant (rev 5 ablation): best LP setting per (layer, strength) cell, top --e4-finalists, own pick + test
    variants, all_solves = {}, [x for l in lp_info for x in lp_info[l]["solves"]]
    for vi, var in enumerate(lp_variants(a)):
        best_cell = {}
        for r in K.screen_order([r for r in rows if r["variant"] == var]):
            best_cell.setdefault(r["cell"], r)
        fin = K.screen_order(list(best_cell.values()))[:a.e4_finalists]
        pick, sel, val_rows = val_select(dst, src, b, led, "e4", fin) if fin else (None, dict(reason="no finalists"), [])
        tres = test_block(dst, src, b, led, "e4", pick, dst.cfg["random_seed"] + 400 + 50 * vi, tf_test)
        variants[var] = dict(cells={k: v["name"] for k, v in best_cell.items()}, finalists=[r["name"] for r in fin],
                             val=val_rows, selection=sel, pick=row_public(pick) if pick else None, test=tres,
                             lp_solve_s=variant_solve_s([x for x in all_solves if x["variant"] == var]).get(var, 0.0))
    top = variants[lp_variants(a)[0]]          # top-level keys = the first variant ("ours" by default)
    return dict(layers=layers, strengths=strengths, lp=lp_info, screen=[row_public(r) for r in rows],
                const_reference=ref, cells=top["cells"], finalists=top["finalists"], val=top["val"],
                selection=top["selection"], pick=top["pick"], test=top["test"], variants=variants,
                lp_variants=lp_variants(a), think_steer=ts_comparison(src))


# ------------------------------------------------------------------------------------------------------------ E2
def load_jlens(a, nl: int, D: int):
    if not a.jlens or not os.path.exists(a.jlens):
        fail(f"--jlens {a.jlens!r} missing (logs/queue_think_edit.sh converts the pinned lens file)")
    z = np.load(a.jlens, allow_pickle=False)
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    J = {int(k[1:]): z[k] for k in z.files if re.fullmatch(r"L\d+", k)}
    if not J or any(v.shape != (D, D) for v in J.values()):
        fail(f"J-lens npz {a.jlens}: expected L<l> arrays of shape ({D},{D}); got {[(k, z[k].shape) for k in z.files]}")
    return J, meta


def band_of(a, nl: int, J: dict) -> List[int]:
    band = _ints(a.jlens_band) or K.jlens_band(nl)
    miss = [l for l in band if l not in J]
    if miss:
        fail(f"J-lens lacks band layers {miss}")
    return band


def jlens_orientation(b, J, E2off, tgt_top1, band, a) -> Tuple[str, dict]:
    """The file's convention (J @ h or h @ J) is not documented here: pick the one whose lens top-1 agrees more with
    the model's own top-1 at the last three band layers; refuse below --jlens-min-agree."""
    import mlx.core as mx
    agree = {}
    for orient in ("Jh", "hJ"):
        agree[orient] = {}
        for l in band[-3:]:
            X = bits_mx(E2off[:, l])
            t = M.lens_top1(b.lm, mx.array(J[l]), X, orient)
            agree[orient][l] = float(np.mean(t == tgt_top1))
    mean = {o: float(np.mean(list(v.values()))) for o, v in agree.items()}
    best = max(mean, key=mean.get)
    if mean[best] < a.jlens_min_agree:
        fail(f"J-lens orientation check: best top-1 agreement {mean[best]:.3f} < {a.jlens_min_agree} ({agree})")
    # layer-offset check (audit should-fix 1): on EVERY band layer l, read layer-l states with J[l-1], J[l], J[l+1];
    # a neighbour "wins" a layer only if it beats J[l] by >= --jlens-offset-margin. Fail unless J[l] is unbeaten on a
    # strict majority of band layers AND no single neighbour wins a majority.
    shift, wins = {}, {-1: 0, 0: 0, 1: 0}
    for l in band:
        X = bits_mx(E2off[:, l])
        sc = {}
        for o in (-1, 0, 1):
            if l + o in J:
                sc[o] = float(np.mean(M.lens_top1(b.lm, mx.array(J[l + o]), X, best) == tgt_top1))
        w = max((o for o in sc if o != 0), key=lambda o: sc[o], default=None)
        won = w if (w is not None and sc[w] >= sc[0] + a.jlens_offset_margin) else 0
        wins[won] += 1
        shift[l] = dict(scores=sc, winner=won)
    nb = len(band)
    if not (wins[0] * 2 > nb) or wins[-1] * 2 > nb or wins[1] * 2 > nb:
        fail(f"J-lens layer offset: J[l] is not the best reader of layer l on a majority of the band (wins {wins}, "
             f"margin {a.jlens_offset_margin}): {shift}")
    return best, dict(agree=agree, mean=mean, chosen=best, offset_check=dict(per_layer=shift, wins=wins))


def ts_cv_compute(a, src) -> dict:
    """Measured wall time of think_steer's val layer x strength search from its log (GEN val/const_* lines)."""
    p = a.ts_steps_log or f"logs/think_steps_{a.model}_{a.task + (f'_{a.tag}' if a.tag else '')}.log"
    if not os.path.exists(p):
        return dict(log=p, found=False)
    txt = open(p, errors="replace").read().replace("\r", "\n")
    last: Dict[str, float] = {}
    for m in re.finditer(r"^GEN val/(const_L\d+_\S+) (\d+)/(\d+) (\d+)s", txt, re.M):
        last[m.group(1)] = max(last.get(m.group(1), 0.0), float(m.group(4)))
    return dict(log=p, found=bool(last), n_arms=len(last), gen_h=round(sum(last.values()) / 3600.0, 4), arms=last)


def step_e2(a, src, dst, b, led) -> dict:
    import mlx.core as mx
    nl, D = b.num_layers, b.hidden_size
    with led.stage("e2.jlens_load", "cpu"):
        J, jmeta = load_jlens(a, nl, D)
    band = band_of(a, nl, J)
    fit = Split(dst, "fit")
    z = np.load(dst.p("cache", "fit", "e2.npz"))
    p, E2off, E2on, m_on = z["p"], z["off"], z["on"], z["m_on"]
    if len(p) < 30:
        fail(f"J-lens ranking: only {len(p)} fit change positions")
    tg, t1 = fit.sel["target"][p], fit.sel["top1"][p]
    m_off = fit.sel["lp_t"][p] - fit.sel["lp1"][p]
    with led.stage("e2.jlens_rank", "gpu", n_positions=int(len(p)), n_layers=len(band)):
        orient, oinfo = jlens_orientation(b, J, E2off, t1, band, a)
        scores, detail = {}, {}
        for l in band:
            Ho, Hn = mx.array(bits_f32(E2off[:, l])), mx.array(bits_f32(E2on[:, l]))
            pred = M.lens_margin_change(b.lm, mx.array(J[l]), Ho, Hn - Ho, tg, t1, orient)
            pred0 = M.lens_margin_change(b.lm, mx.array(J[l]), Ho, Hn - Ho, tg, t1, orient, radial=False)
            act = m_on - m_off
            scores[l] = K.spearman(pred, act)
            fid = float(np.mean(M.lens_top1(b.lm, mx.array(J[l]), bits_mx(E2off[:, l]), orient) == t1))
            detail[l] = dict(spearman=scores[l], pearson=K.pearson(pred, act), lens_top1_agree=fid,
                             spearman_no_radial=K.spearman(pred0, act),
                             mean_pred=float(np.mean(pred)), mean_actual=float(np.mean(act)))
    ranking = K.rank_layers(scores)
    lstar = ranking[0]
    print(f"E2_RANK top={lstar} " + " ".join(f"L{l}:{scores[l]:.3f}" for l in ranking[:6] if scores[l] is not None),
          flush=True)
    sums = load_sums(dst)
    v, vsrc = answer_start_dir(src, sums, lstar)
    if vsrc == "deltas_fit.npz":
        hn = float(np.mean(TS.load_deltas(src, "fit")["hoff"][lstar]))
    else:
        hn = h_norm(sums, lstar, "j0")
    rows = []
    for s in dst.cfg["strengths"]:
        alpha = C.relative_alpha(s, v, hn)
        rows.append(dict(name=f"const_L{lstar}_{TS._skey(s)}", arm="dim", kind="const", layer=lstar, vec=v,
                         alpha=alpha, strength=s, ts_spec=dict(type="const", layer=lstar, strength=s, alpha=alpha,
                                                               vec_norm=float(np.linalg.norm(v)))))
    # val: reuse think_steer's own val arm when its header carries exactly this vector + alpha
    reused, out = [], []
    gate = loop_gate_cfg(a)
    so = val_base(src, gate)
    for r in rows:
        pth = src.p("gens", f"val_{r['name']}.jsonl")
        s = None
        if vsrc == "deltas_fit.npz" and os.path.exists(pth):
            with open(pth) as f:
                hdr = json.loads(f.readline())["header"]
            if hdr.get("steering") == json.loads(C.canon(r["ts_spec"])):
                stv = ROStore(pth)
                if not stv.missing([(i, 0) for i in src.splits["val"]]):
                    s = gen_summary(src, reused_view(src, stv, gate, r["name"]), "val")
                    reused.append(r["name"])
        if s is None:
            s = gen_summary(dst, gen_arm(dst, b, led, "e2", "val", r, gate=gate), "val")
        r["val"] = s
        out.append(dict(name=r["name"], acc=s["acc"], mean_gen_tokens=s["mean_gen_tokens"], row=r))
    pk, sel = K.select_val(out, so["acc"], so["mean_gen_tokens"], dst.cfg["token_ratio_max"])
    sel["val_off"] = so
    pick = pk["row"] if pk else None
    tres = test_block(dst, src, b, led, "e2", pick, dst.cfg["random_seed"] + 200,
                      lambda r: None)                     # tf at a mid layer: see e4 / e3 (generation is the metric)
    gen_val_h = sum(r["wall_s"] for r in led.rows if r["stage"].startswith("e2.gen.val")) / 3600.0
    rank_h = sum(r["wall_s"] for r in led.rows if r["stage"] == "e2.jlens_rank") / 3600.0
    return dict(jlens=dict(meta=jmeta, orientation=oinfo, band=band), scores=detail, ranking=ranking, layer=lstar,
                vector_source=vsrc, mean_h_norm=hn, val=[dict(row_public(r)) for r in rows], reused_val_arms=reused,
                selection=sel, pick=row_public(pick) if pick else None, test=tres,
                cv=dict(think_steer=ts_comparison(src), compute=ts_cv_compute(a, src)),
                selection_compute=dict(jlens_rank_h=round(rank_h, 4), val_gen_h_this_run=round(gen_val_h, 4),
                                       n_val_arms=len(rows), n_val_arms_reused=len(reused)))


# ------------------------------------------------------------------------------------------------------------ E3
def step_e3(a, src, dst, b, led) -> dict:
    import mlx.core as mx
    nl, D = b.num_layers, b.hidden_size
    e2p = step_json(dst, "e2")
    if not os.path.exists(e2p):
        fail("e3 needs e2.json (J-lens ranking and orientation)")
    e2 = json.load(open(e2p))
    J, _ = load_jlens(a, nl, D)
    orient = e2["jlens"]["orientation"]["chosen"]
    layers = [int(l) for l in e2["ranking"][:a.e3_layers]]
    sums = load_sums(dst)
    fit, val, test = Split(dst, "fit"), Split(dst, "val"), Split(dst, "test")
    # ---- extraction of the band layers' states / down_proj inputs at fit sel positions (one off forward)
    P = len(fit.sel["item"])
    Hx = {l: np.zeros((P, D), np.uint16) for l in layers}
    Ax: Dict[int, np.ndarray] = {}
    sel_js: Dict[int, List[int]] = {}
    sidx = {}
    for p_, (r, j) in enumerate(zip(fit.sel["item"], fit.sel["j"])):
        sel_js.setdefault(int(r), []).append(int(j))
        sidx[(int(r), int(j))] = p_
    sel_js = {r: np.asarray(v) for r, v in sel_js.items()}

    def ch(idx, s, e, H, A):
        hs = M.chunk_hits(fit.rows, idx, s, e, sel_js)
        if not hs:
            return
        ps_ = np.array([sidx[(i, j)] for (_, i, j, _) in hs])
        for l in layers:
            Hx[l][ps_] = to_bits(M.gather(H[l], hs))
            x = to_bits(M.gather(A[l], hs))
            if l not in Ax:
                Ax[l] = np.zeros((P, x.shape[1]), np.uint16)
            Ax[l][ps_] = x

    with led.stage("e3.extract_fit", "gpu"):
        M.tf_forward(b, fit.rows, ch, cap_layers=layers, tap_layers=layers, tok_budget=a.tok_budget,
                     max_rows=a.max_rows, chunk_tokens=a.chunk_tokens, pad=getattr(b.tokenizer, "pad_token_id", None) or 0)
    dsel = fit.sel["div"]
    dpos_all = np.flatnonzero(dsel)
    bid = np.where(dsel, fit.sel["top1"], fit.sel["top2"])          # change: vs off top-1; leave-alone: vs runner-up
    kv, pv = fit.subset(a.e3_verify_items)
    vbase = None
    rng = np.random.default_rng(a.pos_seed + 31)
    dpos, gpos = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    if len(dpos) > a.lp_max_div:
        dpos = np.sort(rng.choice(dpos, a.lp_max_div, replace=False))
    if len(gpos) > a.lp_max_agree:
        gpos = np.sort(rng.choice(gpos, a.lp_max_agree, replace=False))
    rows, solves = [], {}
    chains = [(v_, dm_, ef_) for v_ in lp_variants(a) for dm_ in _floats(a.e3_deltas) for ef_ in _floats(a.e3_eps_fracs)]

    def e3_key(l, u, var, dm, ef, kk, it, cc, scale_l):
        key = dict(layer=l, u=vsha(u), dm=dm, eps=ef * dm, k=kk, it=it, c=vsha(cc), orient=orient)
        if var == "barry":
            key.update(barry_key(a), scale=vsha(scale_l))
        return key

    # rev 7, phase A: per layer the lens coefficients (GPU), then every chain's FIRST solve queued on the CPU workers,
    # so layer B's solves run while layer A's verification forwards use the GPU (each chain's solve -> verify ->
    # re-solve stays sequential below; re-solves run in this process)
    l_pre = {}
    for l in layers:
        u = unit(dim_vec(sums, l, "div")[0])
        Hl = mx.array(bits_f32(Hx[l]))
        with led.stage(f"e3.coeffs.L{l}", "gpu"):
            c = M.lens_margin_change(b.lm, mx.array(J[l]), Hl, mx.broadcast_to(mx.array(u), Hl.shape),
                                     fit.sel["target"], bid, orient)       # d margin / d push along u, per position
        del Hl
        mx.clear_cache()
        Af = bits_f32(Ax[l])
        scale_l = (col_std(Af[labelled_rows(fit)]) if "barry" in lp_variants(a)     # RAW down_proj inputs,
                   else None)                                                    # labelled fit tokens
        l_pre[l] = (u, c, scale_l)
        if getattr(dst, "lp_pool", None) is not None:
            files = lp_data_files(dst, "e3", Af[dpos], Af[gpos])
            sp = (LPP.save_array(dst.p("e3", "lp", "data", f"scale_{vsha(scale_l)}.npy"), scale_l)
                  if scale_l is not None else None)
            c0 = c.astype(np.float64)
            for var, dm, ef in chains:
                kk = a.e3_k if var == "ours" else a.barry_k
                lp_prefetch(dst, "e3", l, e3_key(l, u, var, dm, ef, kk, 0, c0, scale_l), files, dm, ef * dm, a.lp_C,
                            a.lp_prefilter, kk, a.lp_time_limit, scale_path=sp if var == "barry" else None,
                            cc=(c0[dpos], c0[gpos]))
        del Af
    for l in layers:
        u, c, scale_l = l_pre[l]
        Af = bits_f32(Ax[l])
        solves[l] = []
        for var, dm, ef in chains:
            kk = a.e3_k if var == "ours" else a.barry_k
            cc = c.astype(np.float64).copy()
            hist = []
            v = None
            for it in range(a.e3_resolve + 1):
                key = e3_key(l, u, var, dm, ef, kk, it, cc, scale_l)
                v, info = lp_cached(dst, "e3", l, key, cc[dpos, None] * Af[dpos], cc[gpos, None] * Af[gpos], dm,
                                    ef * dm, a.lp_C, a.lp_prefilter, kk, a.lp_time_limit, led, scale=scale_l)
                if v is None:
                    hist.append(dict(it=it, info=info, failed=True))
                    break
                # ---- verify: realised margin change at the verification items' sel positions (one forward)
                with led.stage(f"e3.verify.L{l}", "gpu"):
                    if vbase is None:      # unedited margins with the SAME batch plan (bf16 batch-shape noise)
                        Hvb = forward_last(b, fit, kv, pv, a)
                        sb = M.head_stats(b.lm, Hvb, fit.sel["target"][pv], ids_b=bid[pv])
                        vbase = sb["lp_t"] - sb["lp_b"]
                        del Hvb
                    He = forward_last(b, fit, kv, pv, a, edit=(l, M.LPDelta(u, v, 1.0)))
                    st = M.head_stats(b.lm, He, fit.sel["target"][pv], ids_b=bid[pv])
                act = (st["lp_t"] - st["lp_b"]) - vbase
                pred = cc[pv] * (Af[pv] @ v)
                # change positions only, with a predicted gain >= 0.25 dm: leave-alone positions are held near 0 by
                # the LP and their realised change comes mostly from earlier edited positions through attention
                vm = dsel[pv] & (np.abs(pred) >= 0.25 * dm)
                if vm.sum() < 10:
                    hist.append(dict(it=it, info=info, verify=dict(n_valid=int(vm.sum()), skipped=True)))
                    break
                cc_new, sinfo = K.secant_update(cc[pv][vm], pred[vm], act[vm], min_pred=0.25 * dm)
                hist.append(dict(it=it, info=info, verify=sinfo))
                ok = sinfo["corr"] is not None and sinfo["corr"] >= 0.5 and abs(sinfo["median_ratio"] - 1) < 0.25
                print(f"E3_VERIFY {var} L{l} dm={dm:g} eps={ef:g}xdm it={it} median_ratio={sinfo['median_ratio']:.3f} "
                      f"corr={sinfo['corr']} ok={ok}", flush=True)
                if ok or it == a.e3_resolve:
                    break
                vp = pv[vm]
                cc[vp] = cc_new                       # verified change positions: own ratio
                rest = np.setdiff1d(dpos_all, vp)     # other change positions: the median ratio
                cc[rest] = cc[rest] * float(np.clip(sinfo["median_ratio"], 0.1, 3.0))
                # leave-alone coefficients unchanged (their constraint is |change| <= eps)
            solves[l].append(dict(variant=var, delta_margin=dm, eps_frac=ef, history=hist,
                                  solve_s=round(sum(lp_solve_s(h_.get("info") or {}) for h_ in hist), 2)))
            if v is None:
                continue
            for sc in _floats(a.e3_scales):
                pre = "jlp" if var == "ours" else "jlpb"
                rows.append(dict(name=f"{pre}_L{l}_d{dm:g}_e{ef:g}_x{sc:g}", arm=("jlp" if var == "ours" else
                                                                               "jlp_barry"), variant=var, kind="lp",
                                 layer=l, u=u, v=v, scale=sc, delta_margin=dm, eps_frac=ef))
        del Af
    keep, ps = val.subset(a.screen_items)
    with led.stage("e3.screen_val", "gpu", n_configs=len(rows)):
        base = forward_last(b, val, keep, ps, a)
        for r in rows:
            r["tf"] = eval_forward(b, val, keep, ps, a, base, int(r["layer"]), r)
    kt, pt = test.subset(a.test_tf_items)
    tbase = None

    def tf_test(r):
        nonlocal tbase
        if tbase is None:
            tbase = forward_last(b, test, kt, pt, a)
        return eval_forward(b, test, kt, pt, a, tbase, int(r["layer"]), r)

    variants = {}                              # rev 5 ablation: own finalists, pick and test per LP variant
    for vi, var in enumerate(lp_variants(a)):
        fin = K.screen_order([r for r in rows if r["variant"] == var])[:a.finalists]
        pick, sel, val_rows = val_select(dst, src, b, led, "e3", fin) if fin else (None, dict(reason="no finalists"), [])
        tres = test_block(dst, src, b, led, "e3", pick, dst.cfg["random_seed"] + 300 + 50 * vi, tf_test)
        variants[var] = dict(finalists=[r["name"] for r in fin], val=val_rows, selection=sel,
                             pick=row_public(pick) if pick else None, test=tres,
                             lp_solve_s=round(sum(x["solve_s"] for l_ in solves for x in solves[l_]
                                                  if x["variant"] == var), 2))
    top = variants[lp_variants(a)[0]]
    return dict(layers=layers, orientation=orient, solves=solves, screen=[row_public(r) for r in rows],
                finalists=top["finalists"], val=top["val"], selection=top["selection"], pick=top["pick"],
                test=top["test"], variants=variants, lp_variants=lp_variants(a))


# ---------------------------------------------------------------------------------------------------------- report
def _fmt(x, nd=3):
    return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def loop_gate_rows(exps: dict) -> List[dict]:
    """Per val arm (and each experiment's thinking-off base row) the loop gate's record, for summary.md."""
    out = []
    for e in ("e1", "e4", "e2", "e3"):
        j = exps.get(e)
        if not j:
            continue
        sels = j["selection"].values() if e == "e1" else [j["selection"]]
        for sel in sels:
            g = ((sel or {}).get("val_off") or {}).get("loop_gate")
            if g is not None:
                out.append(dict(g, exp=e.upper(), arm="base (thinking off)"))
                break
        if e == "e1":
            vals = [r for rows in j["val"].values() for r in rows]
        elif j.get("variants"):
            vals = [r for vr in j["variants"].values() for r in vr["val"]]
        else:
            vals = j["val"]
        for r in vals:
            g = (r.get("val") or {}).get("loop_gate")
            if g is not None:
                out.append(dict(g, exp=e.upper(), arm=r.get("name")))
    return out


def step_report(a, src, dst) -> dict:
    exps = {e: (json.load(open(step_json(dst, e))) if os.path.exists(step_json(dst, e)) else None)
            for e in ("cache", "e1", "e4", "e2", "e3")}
    lines = [f"# think_edit {a.model} {os.path.basename(dst.out)}", "",
             "| exp | arm | pick | val acc | test acc | R [95% CI] | beats random | tokens/off | cap-hit | loop | "
             "flip_div | keep_agree | KL agree |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    table = []

    def add(exp, arm, t, sel):
        if t is None:
            return
        pk = t.get("pick")
        rec = t.get("recovery") or {}
        sm = t.get("summary") or t.get("off") or {}
        tf = t.get("tf") or {}
        row = dict(exp=exp, arm=arm, pick=(pk or {}).get("name", "no edit"), val_acc=(sel or {}).get("best_acc"),
                   test_acc=sm.get("acc"), R=rec.get("R"), R_lo=rec.get("lo"), R_hi=rec.get("hi"),
                   beats_random=(t.get("vs_random") or {}).get("beats"), token_ratio=rec.get("token_ratio_vs_off"),
                   cap_hit=sm.get("cap_hit_rate"), loop=sm.get("loop_rate"), flip_div=tf.get("flip_div"),
                   keep_agree=tf.get("keep_agree"), kl_agree=tf.get("kl_agree"),
                   random_baseline=t.get("random_baseline"))
        table.append(row)
        lines.append(f"| {exp} | {arm} | {row['pick']} | {_fmt(row['val_acc'])} | {_fmt(row['test_acc'])} | "
                     f"{_fmt(row['R'])} [{_fmt(row['R_lo'])}, {_fmt(row['R_hi'])}] | {row['beats_random']}"
                     f"{SR.tag(row)} | {_fmt(row['token_ratio'], 2)} | {_fmt(row['cap_hit'])} | {_fmt(row['loop'])} | "
                     f"{_fmt(row['flip_div'])} | {_fmt(row['keep_agree'])} | {_fmt(row['kl_agree'], 4)} |")

    if exps["e1"]:
        for arm in exps["e1"]["test"]:
            add("E1", arm, exps["e1"]["test"].get(arm), exps["e1"]["selection"].get(arm))
    for e in ("e4", "e2", "e3"):
        if exps[e]:
            vs = exps[e].get("variants") or {}
            if vs:                     # LP column-selection ablation (rev 5): one row per variant, side by side
                for var, vr in vs.items():
                    add(f"{e.upper()} [{var}]", (vr.get("pick") or {}).get("arm", "-"), vr["test"], vr["selection"])
            else:
                add(e.upper(), exps[e].get("pick", {}) and exps[e]["pick"].get("arm", "-") if exps[e].get("pick")
                    else "-", exps[e]["test"], exps[e]["selection"])
    lines += SR.md_note(table)                    # shared_random: label + caveats under the table
    lps = []
    if exps["e1"] and exps["e1"].get("lp_solve_s"):
        lps += [("E1", k, v) for k, v in exps["e1"]["lp_solve_s"].items()]
    for e in ("e4", "e3"):
        for var, vr in ((exps[e] or {}).get("variants") or {}).items():
            lps.append((e.upper(), var, vr.get("lp_solve_s")))
    if lps:
        lines += ["", "LP solve time (s, CPU while the model is held) per variant: "
                  + "; ".join(f"{e} {v}: {_fmt(t, 1)}" for e, v, t in lps)]
    ts = ts_comparison(src)
    lines += ["", f"think_steer CV pick: {(ts.get('pick') or {}).get('arm')} test "
              f"{_fmt((ts.get('test_summary') or {}).get('acc'))} R {_fmt((ts.get('test_recovery') or {}).get('R'))}"]
    lines += ["", "## Compute (GPU-h = wall hours of MLX work in the model process; held = incl. CPU LP solves)", "",
              "| step | GPU-h | held GPU-h | by group |", "|---|---|---|---|"]
    comp = {}
    for e, j in exps.items():
        if j and j.get("compute"):
            t = j["compute"]["totals"]
            comp[e] = t
            lines.append(f"| {e} | {t['gpu_h']:.3f} | {t['held_gpu_h']:.3f} | "
                         + ", ".join(f"{k} {v:.3f}" for k, v in t["by_group_h"].items()) + " |")
    if exps["e2"]:
        cv = exps["e2"]["cv"]["compute"]
        lines += ["", f"E2 selection compute: J-lens ranking {exps['e2']['selection_compute']['jlens_rank_h']} h + "
                  f"{exps['e2']['selection_compute']['n_val_arms']} val arms (reused "
                  f"{exps['e2']['selection_compute']['n_val_arms_reused']}); think_steer CV search: "
                  f"{cv.get('n_arms')} val arms, {cv.get('gen_h')} h (measured from {cv.get('log')})"]
    gl = loop_gate_rows(exps)
    if gl:
        lines += ["", "## 800-token val loop gate (scripts/think/loop_gate.py; val only, test never gated)", "",
                  "| exp | val arm | flagged / rows | confirm | real loops in confirm | emulated | "
                  "flagged rows |", "|---|---|---|---|---|---|---|"]
        for g in gl:
            cf = ("kept recorded outcome (emulated)" if g["emulated"] else "ungated rerun") if g["confirmed"] else "no"
            lines.append(f"| {g['exp']} | {g['arm']} | {g['flagged']}/{g['n_rows']} | {cf} | "
                         f"{g.get('confirm_loops')} | {g['emulated']} | "
                         f"{', '.join(str(r[0]) for r in g['flagged_rows']) or '-'} |")
    out = dict(table=table, compute=comp, think_steer=ts, loop_gate=gl)
    K.write_json(dst.p("summary.json"), out)
    with open(dst.p("summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------ main
STEP_FN = dict(cache=step_cache, e1=step_e1, e4=step_e4, e2=step_e2, e3=step_e3)
STEP_NEEDS = dict(e1=("cache",), e4=("cache",), e2=("cache",), e3=("cache", "e2"))


def step_settings(a, step: str) -> dict:
    keys = [k for k in vars(a) if k not in ("step", "completion_batch_size", "prefill_batch_size", "ts_steps_log",
                                           "off_completion_batch_size", "tok_budget", "chunk_tokens", "max_rows",
                                           "lp_workers", "lp_backend") and not k.startswith("length_")
            and k not in SR.ARG_KEYS]              # length_batching / shared_random: runtime only
    # mlx_lp: the backend enters the hash only when mlx (numpy runs keep their hashes; an mlx run never resumes a
    # numpy step or vice versa)
    return dict(te_version=TE_VERSION, step=step, **{k: getattr(a, k) for k in sorted(keys)}, **LM.key_extra(a))


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    src = load_src(a)
    samp = check_sampling(a, src)              # preflight: identical sampling to think_steer (fails loudly)
    loop_gate_cfg(a)                           # validates the gate flags before any model load
    d = te_dir(a, src)
    dst = TS.Ctx(a, src.cfg, d, src.items, src.splits)
    dst.sampling_preflight = samp
    os.makedirs(d, exist_ok=True)
    C.check_or_init_config(os.path.join(d, "pair_config.json"), TS.gen_config(src.cfg))
    if a.step == "report":
        step_report(a, src, dst)
        print("THINK_EDIT_DONE report", flush=True)
        return 0
    for need in STEP_NEEDS.get(a.step, ()):
        p = step_json(dst, need)
        if not os.path.exists(p) or not json.load(open(p)).get("complete"):
            fail(f"{a.step} needs {need}.json (complete)")
    settings = step_settings(a, a.step)
    h = K.cfg_hash(settings)
    out_p = step_json(dst, a.step)
    if os.path.exists(out_p):
        old = json.load(open(out_p))
        if old.get("complete") and old.get("settings_hash") == h:
            print(f"TE_RESUME {a.step} complete (settings {h}); no model loaded", flush=True)
            print(f"THINK_EDIT_DONE {a.step}", flush=True)
            return 0
    led = K.Ledger(dst.p(a.step, "ledger.jsonl"), tag=h)
    with led.stage(f"{a.step}.model_load", "gpu"):
        b = get_backend(dst, backend)
    t0 = time.time()
    pool = None
    if a.step in ("e1", "e4", "e3") and a.lp_workers > 0 and LM.backend_of(a) == "numpy":
        pool = dst.lp_pool = LPP.LPPool(a.lp_workers, dst.p(a.step, "lp", "jobs"))
    elif a.step in ("e1", "e4", "e3") and a.lp_workers > 0:
        print(f"TE_LP_POOL_OFF {a.step}: --lp-backend {LM.backend_of(a)} solves in the model process (no CPU workers)",
              flush=True)
    try:
        res = STEP_FN[a.step](a, src, dst, b, led)
    except BaseException:
        if pool is not None:
            pool.ex.shutdown(wait=False, cancel_futures=True)
        raise
    if pool is not None:
        ps = pool.close()                  # every queued job finished (a failed unneeded one still fails loudly)
        dst.lp_pool = None
        import shutil
        shutil.rmtree(dst.p(a.step, "lp", "data"), ignore_errors=True)        # worker inputs only
        res["lp_pool"] = dict(ps, workers=a.lp_workers)
        print(f"TE_LP_OVERLAP {a.step} workers={a.lp_workers} jobs={ps['jobs']} worker_s={ps['worker_s']} "
              f"exposed_s={ps['exposed_s']} overlapped_s={ps['overlapped_s']}", flush=True)
    res.update(step=a.step, complete=True, settings_hash=h, settings=settings, compute=led.to_json(),
               wall_s=round(time.time() - t0, 1), peak_mb=(b.peak_memory_mb() if hasattr(b, "peak_memory_mb")
                                                          else None))
    K.write_json(out_p, res)
    t = res["compute"]["totals"]
    print(f"TE_COMPUTE {a.model} {os.path.basename(d)} {a.step} gpu_h={t['gpu_h']:.3f} held_gpu_h={t['held_gpu_h']:.3f} "
          f"peak_mb={res['peak_mb']}", flush=True)
    print(f"THINK_EDIT_DONE {a.step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
