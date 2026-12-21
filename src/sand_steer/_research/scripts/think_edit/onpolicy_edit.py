"""onpolicy_edit: closed-form edits of Qwen3-1.7B thinking OFF toward its thinking-ON behaviour fitted on ON-POLICY
fork data (stage onpolicy_edit; README research-notes/patches/onpolicy_edit/README.md). Built on the
think_steer pair, think_edit's cache and J-lens checks, ridge_edit's solver / edit / generation / selection / test code
(all READ ONLY). Same fit / val / test splits, sampling, seeds policy, scorer, 800-token val loop gate, selection rule
(rows = [base] + finalists, base unless strictly better) and test protocol (pick + 3 norm-matched random controls) as
think_edit E1 / ridge_edit. No gradient training: ridge (closed form) and LP solves only.

Steps (one model load each; each writes <out>/<result>.json, resumable by its settings + input hash):
  gpu_check     parity / alignment / throughput / memory probe (numbers only) -> gpu_check.json; the queue's gate.
  data          ON-POLICY DATA of one round (--op-round r, --op-arm A; r = 0 is unedited and shared, --op-arm base):
                (1) thinking-OFF answers to the fit questions (and val; r = 0 reuses think_steer's val_off / test_off),
                generated WITH arm A's round r-1 edit, think_steer sampling, hard cap --op-fit-cap, looping / capped rows
                dropped and counted; (2) a teacher-forced OFF pass over each answer (top-k next-token log-probs + the
                chosen token at every position); (3) a teacher-forced ON pass over on prompt + the question's cached
                thinking-ON trace + </think> + the OFF answer (top-k at every position); (4) labels on CPU (FORK = ON
                confidently prefers another token, AGREE = ON's top-1 is OFF's token) and positions up to the K-th fork;
                (5) a teacher-forced OFF capture of the edit-site keys (down_proj inputs a_l, layer outputs h_l) at the
                kept positions. Round r = --op-rounds + 1 is val-only (labels, no keys): the round-choice metric of the
                last refit edit.
  ridge         op_ridge for one (arm, round): ridge_edit's closed-form ridge (MEMIT Eq. 14 form, mu --ridge-mu, depth
                spread) with ridge_b's MARGIN target (push ON's preferred token above OFF's token, linearised through
                the final norm + unembedding) at the fork positions, agree positions protected; arm 'last' = the last
                decoder layer, arm 'chain' = ridge_edit's 4-layer chain (7/11/15/19) refreshed on the on-policy data;
                fitted on rounds 0..r (--op-aggregate) or round r only; screened on round r's on-policy val data; the
                top screened config is the round's CURRENT edit (it generates round r+1's data).
  ridge_select  op_ridge's round choice for one arm (own-generation val fork rate, teacher-forced, never test), then
                that round's finalists -> gated val generations -> pick -> test + 3 random controls (ridge_edit's).
  jlp           the JOINT J-lens LP over the band layers (one LP over every band layer's down_proj columns weighted by
                c_l(t), te_core's PDHG (Barry port) by default), forward verification + secant re-solve as E3, J-lens
                accuracy (realised vs predicted margin change per layer and overall, before re-solve); --op-arm op =
                on-policy data (op_jlp), tf = think_edit's teacher-forced cache (tf_jlp, the data-source ablation).
  report        summary.json / summary.md (no model).
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ridge_edit as RE          # noqa: E402  (also imports think_edit, te_ridge, te_ridge_mlx)
import te_onpolicy as OP         # noqa: E402
import te_onpolicy_mlx as OM     # noqa: E402
import te_lp_pool as LPP         # noqa: E402
import te_onpolicy_lp as OL      # noqa: E402  (onpolicy_edit_speed: jlp LP solves in worker processes)
import te_lp_mlx as LM           # noqa: E402  (stage mlx_lp: --lp-backend; MLX imported only by an mlx solve)

TE, TS, C, K, M, LG = RE.TE, RE.TS, RE.C, RE.K, RE.M, RE.LG
RG, RM, TF = RE.RG, RE.RM, RE.TE.TF
OP_VERSION = 1
OSTEPS = ("gpu_check", "data", "ridge", "ridge_select", "tf_ridge", "jlp", "report")
RIDGE_ARMS = ("last", "chain")
JLP_SRCS = ("op", "tf")
ARM_NAME = dict(last="op_ridge_last", chain="op_ridge_chain", op="op_jlp", tf="tf_jlp", tf_ridge="tf_ridge_last")
ARM_SEED = dict(last=0, chain=1, op=2, tf=3, tf_ridge=4)


def fail(msg: str):
    raise SystemExit(f"ONPOLICY_EDIT_FAIL {msg}")


def build_parser():
    ap = RE.build_parser()          # think_steer pair + think_edit + ridge_edit arguments
    ap.description = __doc__
    for act in ap._actions:
        if act.dest == "step":
            act.choices = OSTEPS
            act.help = "onpolicy_edit step"
    # ridge_edit's audited choices (audits/ridge_edit.md "mu recommendation": "default mu = 0.1"; rev 3 depth spread)
    ap.set_defaults(ridge_mu=0.1, ridge_keys="down")
    g = ap.add_argument_group("onpolicy_edit")
    g.add_argument("--op-out-root", default="outputs/onpolicy_edit")
    g.add_argument("--op-tag", default="")
    g.add_argument("--op-round", type=int, default=0)
    g.add_argument("--op-arm", default="", help="data: base (round 0) | last | chain; ridge / ridge_select: last | "
                                                "chain; jlp: op | tf")
    g.add_argument("--op-rounds", type=int, default=2, help="refit rounds 0..this; round this+1 is val-only (metric)")
    g.add_argument("--op-fit-cap", type=int, default=1024,
                   help="HARD cap of on-policy data generations (fit / val data only; selection val runs use the "
                        "pair's caps behind the 800-token gate); capped or looping rows are dropped and counted")
    g.add_argument("--op-gen-batch", type=int, default=16,
                   help="thinking-off batch of the data generations (16 x (prompt + cap) tokens of KV ~ 2 GiB at cap "
                        "1024: the short-regime batch is memory-safe under the hard cap). Runtime only")
    g.add_argument("--op-tau", type=float, default=0.5, help="FORK: p_on(ON top-1) >= tau and ON top-1 != OFF token")
    g.add_argument("--op-K", type=int, default=2, help="keep positions up to and including the first K forks")
    g.add_argument("--op-topk", type=int, default=20, help="top-k log-probs stored per position (OFF and ON)")
    g.add_argument("--op-max-agree-per-item", type=int, default=16)
    g.add_argument("--op-aggregate", type=int, choices=(0, 1), default=1,
                   help="1: round r fits on the data of rounds 0..r (every round's answers were generated by that "
                        "arm's previous edit); 0: round r's data only")
    g.add_argument("--op-gain", type=float, default=1.0, help="margin target gain (nats) at strength 1 (ridge_b's)")
    g.add_argument("--op-last-ks", default="1,8,64,full")
    g.add_argument("--op-last-strengths", default="1,2,4")
    g.add_argument("--op-chain-layers", default="7,11,15,19")
    g.add_argument("--op-chain-ks", default="64,full")
    g.add_argument("--op-chain-strengths", default="0.5,1,2")
    g.add_argument("--op-screen-items", type=int, default=0, help="on-policy val items screened (0 = all)")
    g.add_argument("--op-jlp-variants", default="barry", help="barry (PDHG over all joint columns) and/or ours "
                                                               "(prefilter + HiGHS)")
    g.add_argument("--op-jlp-k", type=int, default=128,
                   help="joint support size of the 'ours' variant (E3's --e3-k); the 'barry' variant keeps --barry-k "
                        "x the number of kept band layers (rev 3, audit S6: one layer == E3's Barry k)")
    g.add_argument("--op-jlp-max-div", type=int, default=1000)
    g.add_argument("--op-jlp-max-agree", type=int, default=1000)
    g.add_argument("--op-jlp-deltas", default="1,2,4", help="margin gain on fork / change rows (nats), E3's grid")
    g.add_argument("--op-jlp-eps-fracs", default="1.0", help="eps = this x delta (1.0 = Barry's broad setting)")
    g.add_argument("--op-jlp-scales", default="0.5,1,2")
    g.add_argument("--op-jlp-resolve", type=int, default=2)
    g.add_argument("--op-jlp-verify-items", type=int, default=64)
    g.add_argument("--op-jlp-round", type=int, default=0, help="on-policy round whose data op_jlp uses")
    g.add_argument("--op-jlp-pool", type=int, choices=(0, 1), default=1,
                   help="onpolicy_edit_speed: 1 = jlp's LP solves (first solves and secant re-solves) run in CPU "
                        "worker processes (te_onpolicy_lp, think_edit's LPPool), independent chains in parallel and "
                        "overlapped with the verification forwards; results and cache files byte-identical to 0 = "
                        "serial in the model process. Workers = min(--lp-workers, chains, cpu_count // 4, memory cap). "
                        "Runtime only (not in the settings hash)")
    g.add_argument("--op-jlp-pool-max-gb", type=float, default=11.0,
                   help="memory cap of the jlp worker pool: workers = floor((this - the model process's peak phys "
                        "footprint so far) / per-worker estimate); 0 workers -> serial. Below memguard's 12.5 GB "
                        "(it sums the process tree). Runtime only")
    g.add_argument("--gc-rows", type=int, default=4, help="gpu_check: val rows for teacher-forcing parity")
    g.add_argument("--gc-gen-rows", type=int, default=4)
    g.add_argument("--gc-gen-tokens", type=int, default=32)
    g.add_argument("--gc-items", type=int, default=16, help="gpu_check: items for the data-pass timing")
    g.add_argument("--gc-max-gb", type=float, default=10.5, help="gpu_check: process peak above this -> not ok")
    return ap


RUNTIME_KEYS = RE.RUNTIME_KEYS | {"op_gen_batch", "gc_rows", "gc_gen_rows", "gc_gen_tokens", "gc_items", "gc_max_gb",
                                  "op_jlp_pool", "op_jlp_pool_max_gb"}     # onpolicy_edit_speed: runtime only
TE_ONLY = RE.TE_ONLY


DATA_IRRELEVANT = ("ridge_lams", "ridge_mu", "ridge_ks", "ridge_b_", "ridge_a_", "ridge_a27", "ridge_spread",
                   "ridge_clamp", "ridge_alphaedit", "ridge_keys", "op_last_", "op_chain_ks", "op_chain_strengths",
                   "op_jlp_", "op_gain", "op_aggregate", "op_screen_items", "finalists", "e4_finalists")


def step_settings(a, step: str) -> dict:
    keys = [k for k in vars(a) if k not in RUNTIME_KEYS and not k.startswith("length_") and not k.startswith(TE_ONLY)]
    if step == "data":           # review nit 9: a grid change does not rerun the data steps (their edit is an input)
        keys = [k for k in keys if not k.startswith(DATA_IRRELEVANT)]
    out = dict(op_version=OP_VERSION, step=step, **{k: getattr(a, k) for k in sorted(keys)})
    if step != "data":
        for k in ("lp_C", "lp_prefilter", "lp_time_limit", "barry_k", "pdhg_iters", "pdhg_omega", "pdhg_tol", "jlens",
                  "jlens_band", "jlens_min_agree", "jlens_offset_margin", "lp_variants"):
            out[k] = getattr(a, k, None)            # the LP / J-lens flags this stage uses
        out.update(LM.key_extra(a))                 # mlx_lp: lp_backend only when mlx (numpy hashes unchanged)
    return out


def _floats(s):
    return [float(x) for x in str(s).split(",") if x.strip()]


def _ks(s):
    return RE._ks(s)


def odir(a, src) -> str:
    return os.path.join(a.op_out_root, a.model, os.path.basename(src.out) + (f"_{a.op_tag}" if a.op_tag else ""))


def result_name(a) -> str:
    if a.step == "data":
        return f"data_{a.op_arm or 'base'}_r{a.op_round}"
    if a.step == "ridge":
        return f"ridge_{a.op_arm}_r{a.op_round}"
    if a.step == "ridge_select":
        return f"select_{a.op_arm}"
    if a.step == "tf_ridge":
        return "tf_ridge_last"
    if a.step == "jlp":
        return f"jlp_{a.op_arm}"
    return a.step


def check_args(a):
    if a.step == "data":
        if a.op_round == 0 and a.op_arm not in ("", "base"):
            fail("data round 0 is unedited and shared: --op-arm base")
        if a.op_round > 0 and a.op_arm not in RIDGE_ARMS:
            fail(f"data round {a.op_round} needs --op-arm in {RIDGE_ARMS}")
        if not 0 <= a.op_round <= a.op_rounds + 1:
            fail(f"--op-round {a.op_round} outside 0..{a.op_rounds + 1}")
    if a.step in ("ridge", "ridge_select") and a.op_arm not in RIDGE_ARMS:
        fail(f"{a.step} needs --op-arm in {RIDGE_ARMS}")
    if a.step == "ridge" and not 0 <= a.op_round <= a.op_rounds:
        fail(f"ridge --op-round {a.op_round} outside 0..{a.op_rounds}")
    if a.step == "jlp" and a.op_arm not in JLP_SRCS:
        fail(f"jlp needs --op-arm in {JLP_SRCS}")
    if a.op_jlp_round != 0:
        fail("--op-jlp-round: only round 0 is supported (review should-fix 6: inputs / queue deps cover round 0)")
    if not 0 < a.op_tau <= 1 and a.op_tau != 0:
        fail(f"--op-tau {a.op_tau}")
    for v in [x.strip() for x in a.op_jlp_variants.split(",") if x.strip()]:
        if v not in TE.LP_VARIANTS:
            fail(f"--op-jlp-variants: {v} not in {TE.LP_VARIANTS}")


# ------------------------------------------------------------------------------------------------- data helpers
def data_layers(a, nl: int) -> List[int]:
    """Edit-site layers captured at the kept positions: the chain layers (keys of its first layer; the others are
    refreshed) and the last layer (keys of op_ridge 'last', targets of both arms)."""
    return sorted({nl - 1} | {l for l in TE._ints(a.op_chain_layers) if 0 <= l < nl})


def data_settings(a, dst, split: str) -> dict:
    """Everything a round's labels depend on except the generating edit and the round (OP.data_key adds those)."""
    return dict(gen=dst.gen_hash, cap=a.op_fit_cap, max_answer=a.max_answer, topk=a.op_topk,
                ids=OP.cfg_hash(list(dst.splits[split])), cap_m=dst.cap_m)


def keep_settings(a, nl: int) -> dict:
    return dict(tau=a.op_tau, K=a.op_K, max_agree=a.op_max_agree_per_item, pos_seed=a.pos_seed,
                layers=data_layers(a, nl))


def data_splits(a, r: int) -> Tuple[str, ...]:
    if r == 0:
        return ("fit", "val", "test")
    if r <= a.op_rounds:
        return ("fit", "val")
    return ("val",)


def edit_hash(row: Optional[dict]) -> Optional[str]:
    if row is None:
        return None
    return OP.cfg_hash(dict(e=RE.edits_sha(row["edits"]), s=float(row["strength"]), key=row["key"]))


def save_current(path: str, row: dict) -> None:
    arrs = {}
    for l, e in row["edits"].items():
        if e["kind"] == "dense":
            arrs[f"W_{l}"] = e["W"]
        else:
            arrs[f"U_{l}"], arrs[f"V_{l}"] = e["U"], e["V"]
    meta = dict(name=row["name"], key=row["key"], strength=float(row["strength"]), layers=sorted(int(l) for l in
                                                                                                 row["edits"]),
                hash=edit_hash(row), arm=row.get("arm"))
    RG.save_npz_atomic(path, meta=np.array(json.dumps(meta)), **arrs)


def load_current(path: str) -> dict:
    if not os.path.exists(path):
        fail(f"no current edit at {path} (run the previous round's ridge step)")
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    edits = {}
    for l in meta["layers"]:
        edits[int(l)] = (dict(kind="dense", W=z[f"W_{l}"]) if f"W_{l}" in z.files else
                         dict(kind="factors", U=z[f"U_{l}"], V=z[f"V_{l}"]))
    row = dict(name=meta["name"], key=meta["key"], strength=meta["strength"], arm=meta.get("arm"), edits=edits)
    if edit_hash(row) != meta["hash"]:
        fail(f"current edit {path}: content hash mismatch")
    return row


def current_path(dst, arm: str, r: int) -> str:
    """The round's current edit (smoke runs keep their own file: it never feeds the main run's data rounds)."""
    return dst.p("ridge", arm, f"r{r}", f"current{getattr(dst, 'sfx', '')}.npz")


def digit_ids(tok) -> set:
    out = set()
    for d in "0123456789":
        try:
            ids = tok.encode(d, add_special_tokens=False)
        except TypeError:
            ids = tok.encode(d)
        if len(ids) == 1:
            out.add(int(ids[0]))
    return out


class OPSplit(TE.Split):
    """One kept on-policy data split (think_edit Split API: items, sel, rows, H(l), A(l), subset)."""

    def __init__(self, d: str):
        m = json.load(open(os.path.join(d, "meta.json")))
        if not m.get("complete"):
            fail(f"on-policy data {d} incomplete")
        self.d, self.items, self.stats = d, m["items"], m["stats"]
        z = np.load(os.path.join(d, "sel.npz"))
        self.sel = {k: z[k] for k in z.files}
        self.rows = [M.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in self.items]


class Combined(TE.Split):
    """Several OPSplits as one (item indices offset; keys concatenated in memory)."""

    def __init__(self, parts: Sequence[TE.Split]):
        self.parts = list(parts)
        self.d = None
        self.items, self.rows, sel = [], [], {}
        off = 0
        for p in self.parts:
            self.items += [dict(it, id=f"{it['id']}") for it in p.items]
            self.rows += list(p.rows)
            for k, v in p.sel.items():
                sel.setdefault(k, []).append(v + off if k == "item" else v)
            off += len(p.items)
        self.sel = {k: np.concatenate(v) for k, v in sel.items()}
        self._c: Dict[Tuple[str, int], np.ndarray] = {}
        self.stats = dict(parts=len(self.parts))

    def subset(self, n_items: int):
        keep = list(range(len(self.items))) if not n_items or n_items <= 0 else list(range(min(n_items, len(self.items))))
        return keep, np.flatnonzero(np.isin(self.sel["item"], keep))

    def _cat(self, kind: str, l: int):
        if (kind, l) not in self._c:
            self._c[(kind, l)] = np.concatenate([(p.H(l) if kind == "h" else p.A(l))[:] for p in self.parts])
        return self._c[(kind, l)]

    def H(self, l: int):
        return self._cat("h", l)

    def A(self, l: int):
        return self._cat("a", l)


def data_json_path(dst, arm: str, r: int, sfx: str = "") -> str:
    return dst.p(f"data_base_r0{sfx}.json" if r == 0 else f"data_{arm}_r{r}{sfx}.json")


def load_data_json(dst, arm: str, r: int) -> dict:
    p = data_json_path(dst, arm, r, getattr(dst, "sfx", ""))
    if not os.path.exists(p) or not json.load(open(p)).get("complete"):
        fail(f"needs {os.path.basename(p)} (complete)")
    return json.load(open(p))


def op_split(dst, arm: str, r: int, split: str) -> OPSplit:
    dj = load_data_json(dst, arm, r)
    sp = dj["splits"].get(split)
    if not sp or not sp.get("keep_dir"):
        fail(f"round {r} ({arm}) has no kept {split} data")
    return OPSplit(sp["keep_dir"])


# ------------------------------------------------------------------------------------------------------ data step
def source_records(a, src, dst, b, led, split: str, r: int, row: Optional[dict]):
    """thinking-OFF answers of one split for round r: think_steer's stored val_off / test_off at r = 0 (unedited),
    else generated here (thinking off, the pair's sampling and seeds policy, hard cap --op-fit-cap, the previous
    round's edit at its layers, positions 'generated')."""
    ids = dst.splits[split]
    if r == 0 and split in ("val", "test"):
        return TE.ro_open(src, split, "off").records, dict(source=f"think_steer gens/{split}_off.jsonl")
    eh = edit_hash(row)
    name = f"op_{eh or 'none'}"
    spec = dict(type="onpolicy_edit_data", edit=eh or "none",          # CONTENT only: the same edit = the same data
                strength=(row or {}).get("strength"), key=(row or {}).get("key"),
                layers=sorted(int(l) for l in (row or {}).get("edits", {})))
    provs, sts = (RE.steering_for(row) if row is not None else ({}, None))
    t0 = time.time()
    RM.install_taps(b, provs)
    try:
        store = TS.run_arm(dst, name, f"op{split}", ids, False, spec, (lambda rows: sts) if sts else None, (),
                           cap=a.op_fit_cap, off_batch=a.op_gen_batch)
    finally:
        M.clear_taps(b)
    led.add(f"data.gen.{split}", time.time() - t0, "gpu", n_items=len(ids), off_batch=a.op_gen_batch)
    return store.records, dict(source=f"gens/op{split}_{name}.jsonl", generated_by=eh or "none")


def build_rows(a, src, dst, b, split: str, recs: dict):
    """Per split id: OFF row = off prompt + the OFF answer (<= --max-answer tokens); ON row = on prompt + the question's
    cached thinking-ON trace (think_steer gens/<split>_on.jsonl, read only) + its </think> and lead tokens + the SAME
    OFF answer (think_edit.build_items' alignment). Dropped rows are counted by reason; cap / loop / empty count as
    'bad' for the round metric."""
    on = TE.ro_open(src, split, "on")
    tok, style = b.tokenizer, dst.style
    ws: Dict[int, bool] = {}

    def is_ws(x):
        if x not in ws:
            ws[x] = tok.decode([x], skip_special_tokens=False).strip() == ""
        return ws[x]

    items, on_seqs, dropped, suffix = [], {}, {}, None

    def drop(k):
        dropped[k] = dropped.get(k, 0) + 1
    for i in dst.splits[split]:
        rec = recs.get((i, 0))
        if rec is None:
            drop("missing")
            continue
        cv = TS.convs(dst, [i], thinking_on=False)[0]
        with TS.prompt_mode(b, False, dst.off_prefill):
            op = list(b.chat_tokens(cv))
        if int(rec["n_prompt"]) != len(op):
            fail(f"{split} {i}: off prompt renders to {len(op)} tokens, the record had {rec['n_prompt']}")
        orec = on.records.get((i, 0))          # questions without a closed ON trace are excluded in EVERY round,
        if orec is None or not TF.view_at(orec, dst.cap_m).get("think_closed"):   # before any OFF-row drop (review 3)
            drop("no_on_trace")
            continue
        gen = list(rec["token_ids"])
        if rec.get("cap_hit") or len(gen) > a.op_fit_cap:
            drop("cap_hit")
            continue
        if rec.get("loop"):
            drop("loop")
            continue
        ans = gen[:a.max_answer]
        if not ans:
            drop("empty")
            continue
        with TS.prompt_mode(b, True):
            onp = list(b.chat_tokens(TS.convs(dst, [i], thinking_on=True)[0]))
        if int(orec["n_prompt"]) != len(onp):
            fail(f"{split} {i}: on prompt renders to {len(onp)} tokens, the record had {orec['n_prompt']}")
        if suffix is None:
            suffix = TF.off_suffix(op, style)
        tids, k = list(orec["token_ids"]), int(orec["think_end"])
        if k >= len(tids) or tids[k] != style.end_id:
            fail(f"{split} {i}: thinking-ON token_ids[think_end] is not the end-of-thinking id")
        rest = tids[k + 1:]
        full, al = TF.align_answer(rest, suffix, is_ws)
        # rev 3 (audit S2): the glue between </think> and OFF's answer is OFF's own template suffix (the tokens OFF's
        # answer follows in its prompt); for align == "suffix" this equals ON's lead. Styles without a suffix keep
        # ON's own lead (think_edit's alignment)
        glue = list(suffix) if suffix else list(rest[:len(rest) - len(full)])
        on_seq = onp + tids[:k + 1] + glue + ans
        items.append(dict(id=i, n=len(ans), truncated=bool(len(gen) > len(ans)), align=al, off_seq=op + ans,
                          off_start=len(op) - 1, on_start=len(onp) + k + len(glue)))
        on_seqs[i] = on_seq
    bad = sum(dropped.get(k, 0) for k in ("cap_hit", "loop", "empty"))
    return items, on_seqs, dropped, bad


def label_pass(b, rows: Sequence[M.TFRow], k: int, fw: dict) -> Dict[str, np.ndarray]:
    """Teacher-forced pass: per row and answer position j, the top-k next-token log-probs, top-1 and the log-prob of the
    forced token seq[start + j + 1] (the OFF answer's own token in both contexts)."""
    last = b.num_layers - 1
    out = {r: {} for r in range(len(rows))}
    want_all = {r: np.arange(rows[r].n) for r in range(len(rows))}

    def ch(idx, s, e, H, A):
        hits = M.chunk_hits(rows, idx, s, e, want_all)
        if not hits:
            return
        X = M.gather(H[last], hits)
        tg = [rows[i].seq[rows[i].start + j + 1] for (_, i, j, _) in hits]
        st = OM.head_topk(b.lm, X, tg, k)
        for q, (_, i, j, _) in enumerate(hits):
            for kk, vv in st.items():
                if kk not in out[i]:
                    out[i][kk] = np.zeros((rows[i].n,) + vv.shape[1:], vv.dtype)
                out[i][kk][j] = vv[q]

    M.tf_forward(b, rows, ch, **fw)
    keys = ("ids", "lp", "top1", "lp1", "lp_chosen")
    return {kk: (np.concatenate([out[r][kk] for r in range(len(rows))]) if rows else np.zeros(0)) for kk in keys}


def labels_cached(a, src, dst, b, led, split: str, r: int, row, nl: int, fw: dict) -> dict:
    """Generation + both teacher-forced label passes of one split (content-keyed: round, generating edit, settings)."""
    eh = edit_hash(row)
    key = OP.data_key(r, eh, data_settings(a, dst, split), split)
    d = dst.p("data", key)
    mp = os.path.join(d, "labels_meta.json")
    if os.path.exists(mp) and json.load(open(mp)).get("complete"):
        print(f"OP_LABELS_RESUME {split} r{r} {key}", flush=True)
        return json.load(open(mp))
    recs, sinfo = source_records(a, src, dst, b, led, split, r, row)
    with led.stage(f"data.rows.{split}", "cpu"):
        items, on_seqs, dropped, bad = build_rows(a, src, dst, b, split, recs)
    if not items:
        fail(f"round {r} {split}: no usable rows ({dropped})")
    off_rows = [M.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in items]
    on_rows = [M.TFRow(on_seqs[it["id"]], it["on_start"], it["n"]) for it in items]
    with led.stage(f"data.off_pass.{split}", "gpu", n_items=len(items)):
        lo = label_pass(b, off_rows, a.op_topk, fw)
    with led.stage(f"data.on_pass.{split}", "gpu", n_items=len(items)):
        ln = label_pass(b, on_rows, a.op_topk, fw)
    off_tok = np.concatenate([np.asarray(r_.seq[r_.start + 1:r_.start + 1 + r_.n], np.int64) for r_ in off_rows])
    if not np.array_equal(off_tok, np.concatenate([np.asarray(r_.seq[r_.start + 1:r_.start + 1 + r_.n], np.int64)
                                                   for r_ in on_rows])):
        fail(f"round {r} {split}: OFF and ON rows force different answer tokens (alignment broken)")
    offsets = np.concatenate([[0], np.cumsum([it["n"] for it in items])])
    os.makedirs(d, exist_ok=True)
    RG.save_npz_atomic(os.path.join(d, "labels.npz"), offsets=offsets, off_tok=off_tok,
                       **{f"off_{k}": v for k, v in lo.items()}, **{f"on_{k}": v for k, v in ln.items()})
    meta = dict(key=key, round=r, split=split, edit=eh or "none", items=items, dropped=dropped, n_bad=int(bad),
                source=sinfo, gen=gen_summary_capped(recs, dst.splits[split], a.op_fit_cap),
                align={al: sum(it["align"] == al for it in items) for al in sorted({it["align"] for it in items})},
                complete=True)
    K.write_json(mp, meta)
    print(f"OP_LABELS {split} r{r} items={len(items)} positions={int(offsets[-1])} dropped={json.dumps(dropped)}",
          flush=True)
    return meta


def gen_summary_capped(recs: dict, ids, cap: int) -> dict:
    """Accuracy and mean length of the OFF answers of one split AT the data cap (a row longer than the cap, capped or
    looping is wrong), so round 0's think_steer val_off (cap 8,192) and the edited rounds (cap 1,024) are scored alike
    (audit S3)."""
    ok, ln = [], []
    for i in ids:
        r_ = recs.get((i, 0))
        if r_ is None:
            continue
        n = len(r_["token_ids"])
        ok.append(bool(r_["correct"]) and n <= cap and not r_.get("cap_hit") and not r_.get("loop"))
        ln.append(min(n, cap))
    n = len(ok)
    acc = float(np.mean(ok)) if n else None
    return dict(n=n, acc=acc, se=float(np.sqrt(acc * (1 - acc) / n)) if n else None,
                mean_tokens=float(np.mean(ln)) if n else None, cap=cap)


def label_items(a, meta: dict, z, ctl: set, digits: set):
    """CPU labelling of one split: per item fork / agree / excluded masks (all positions) and the kept positions."""
    off = z["offsets"]
    per_all, kept = [], []
    for r_, it in enumerate(meta["items"]):
        s, e = int(off[r_]), int(off[r_ + 1])
        off_tok = z["off_tok"][s:e]
        on_top = z["on_top1"][s:e]
        p_top = np.exp(z["on_lp1"][s:e].astype(np.float64))
        fork, agree, excl = OP.fork_agree(off_tok, on_top, p_top, ctl, a.op_tau)
        per_all.append(OP.item_stats(fork, agree, excl, off_tok, digits, on_top))
        jf, ja, npre = OP.keep_positions(fork, agree, a.op_K, K.item_rng(a.pos_seed, it["id"]),
                                         a.op_max_agree_per_item)
        kept.append((r_, s, jf, ja, npre))
    return per_all, kept


def keep_cached(a, dst, b, led, meta: dict, nl: int, fw: dict, ctl: set, digits: set) -> Tuple[str, dict]:
    """Labels (CPU) + the OFF key capture at the kept positions (content-keyed by the labels key + keep settings)."""
    kkey = OP.cfg_hash(dict(labels=meta["key"], **keep_settings(a, nl)))
    d = dst.p("data", meta["key"], f"keep_{kkey}")
    if os.path.exists(os.path.join(d, "meta.json")) and json.load(open(os.path.join(d, "meta.json"))).get("complete"):
        print(f"OP_KEEP_RESUME {meta['split']} r{meta['round']} {kkey}", flush=True)
        return d, json.load(open(os.path.join(d, "meta.json")))["stats"]
    z = np.load(os.path.join(dst.p("data", meta["key"]), "labels.npz"))
    per_all, kept = label_items(a, meta, z, ctl, digits)
    sel = {k: [] for k in ("item", "j", "div", "target", "top1", "top2", "off_tok", "on_top", "p_on", "m_on",
                           "lp_off_chosen")}
    kitems, per_kept, flat = [], [], []
    for (r_, s, jf, ja, npre) in kept:
        it = meta["items"][r_]
        js = np.sort(np.concatenate([jf, ja]))
        if not len(js):
            continue
        q = len(kitems)
        fset = set(int(x) for x in jf)
        ru = OP.runner_up(z["off_ids"][s:s + npre], z["off_tok"][s:s + npre])
        for j in js:
            j = int(j)
            ot, nt = int(z["off_tok"][s + j]), int(z["on_top1"][s + j])
            fk = j in fset
            sel["item"].append(q)
            sel["j"].append(j)
            sel["div"].append(fk)
            sel["target"].append(nt if fk else ot)
            sel["top1"].append(ot)
            sel["top2"].append(int(ru[j]))
            sel["off_tok"].append(ot)
            sel["on_top"].append(nt)
            sel["p_on"].append(float(np.exp(z["on_lp1"][s + j])))
            sel["m_on"].append(float(z["on_lp1"][s + j] - z["on_lp_chosen"][s + j]))
            sel["lp_off_chosen"].append(float(z["off_lp_chosen"][s + j]))
            flat.append(s + j)
        kitems.append(dict(id=it["id"], n=int(npre), off_seq=list(it["off_seq"][:it["off_start"] + npre + 1]),
                           off_start=it["off_start"], n_answer=it["n"], n_fork_kept=int(len(jf)),
                           n_agree_kept=int(len(ja))))
        per_kept.append(dict(n_fork=int(len(jf)), n_agree=int(len(ja)), n_prefix=int(npre)))
    sel = {k: np.asarray(v) for k, v in sel.items()}
    P = len(sel["item"])
    stats = dict(all_positions=OP.summarize_items(per_all, meta["dropped"]),
                 kept=dict(n_items=len(kitems), n_positions=P, n_fork=int(sel["div"].sum()) if P else 0,
                           n_agree=int((~sel["div"]).sum()) if P else 0,
                           items_without_agree=int(sum(x["n_agree"] == 0 for x in per_kept)),
                           mean_prefix=float(np.mean([x["n_prefix"] for x in per_kept])) if per_kept else None),
                 metric=OP.fork_rate_metric(per_all, meta["n_bad"]),
                 topk_kl_fork_mean=None)
    # the approximate KL(ON || OFF) at the kept fork / agree positions (report only)
    if P:
        flat = np.asarray(flat, np.int64)
        kl = OP.topk_kl(z["on_ids"][flat], z["on_lp"][flat], z["off_ids"][flat], z["off_lp"][flat])
        stats["topk_kl_fork_mean"] = float(kl[sel["div"]].mean()) if sel["div"].any() else None
        stats["topk_kl_agree_mean"] = float(kl[~sel["div"]].mean()) if (~sel["div"]).any() else None
    if not P:
        fail(f"round {meta['round']} {meta['split']}: no kept positions")
    os.makedirs(d, exist_ok=True)
    rows = [M.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in kitems]
    layers = data_layers(a, nl)
    want, slot = RM.sel_want(sel["item"], sel["j"], np.arange(P))
    with led.stage(f"data.keys.{meta['split']}", "gpu", n_positions=P):
        bits = OM.capture_positions(b, rows, want, slot, P, layers, fw)
        last = nl - 1
        bid = np.where(sel["div"], sel["top1"], sel["top2"])
        st = M.head_stats(b.lm, TE.bits_mx(bits[f"h{last}"]), sel["target"], ids_b=bid)
    sel["m_off"] = (st["lp_t"] - st["lp_b"]).astype(np.float32)
    sel["base_top1"] = st["top1"]
    for l in layers:
        RG.save_npy_atomic(os.path.join(d, f"h_L{l}.npy"), bits[f"h{l}"])
        RG.save_npy_atomic(os.path.join(d, f"a_L{l}.npy"), bits[f"a{l}"])
    RG.save_npz_atomic(os.path.join(d, "sel.npz"), **sel)
    dv = sel["div"]
    stats["kept"].update(base_flip_fork=float(np.mean(st["top1"][dv] == sel["target"][dv])) if dv.any() else None,
                         base_keep_agree=float(np.mean(st["top1"][~dv] == sel["target"][~dv])) if (~dv).any() else None,
                         m_off_fork_median=float(np.median(sel["m_off"][dv])) if dv.any() else None,
                         m_on_fork_median=float(np.median(sel["m_on"][dv])) if dv.any() else None)
    K.write_json(os.path.join(d, "meta.json"), dict(items=kitems, stats=stats, layers=layers, keep_key=kkey,
                                                    labels_key=meta["key"], complete=True))
    del bits
    return d, stats


def step_data(a, src, cctx, dst, b, led) -> dict:
    nl = b.num_layers
    r = a.op_round
    arm = a.op_arm if r > 0 else "base"
    row = load_current(current_path(dst, arm, r - 1)) if r > 0 else None
    fw = RE.fw_of(a, b)
    ctl = K.control_ids(b.tokenizer, dst.style, dst.cfg["extra_stop_ids"]["off"])
    digits = digit_ids(b.tokenizer)
    out = dict(round=r, arm=arm, edit=edit_hash(row) or "none", edit_name=(row or {}).get("name"), splits={},
               digits=sorted(digits))
    for split in data_splits(a, r):
        meta = labels_cached(a, src, dst, b, led, split, r, row, nl, fw)
        rec = dict(labels_key=meta["key"], dropped=meta["dropped"], n_bad=meta["n_bad"], source=meta["source"],
                   n_items=len(meta["items"]), gen=meta.get("gen"), align=meta.get("align"))
        z = np.load(os.path.join(dst.p("data", meta["key"]), "labels.npz"))
        per_all, _ = label_items(a, meta, z, ctl, digits)
        rec["all_positions"] = OP.summarize_items(per_all, meta["dropped"])
        rec["per_item"] = [dict(id=it["id"], **s_) for it, s_ in zip(meta["items"], per_all)]
        rec["metric"] = OP.fork_rate_metric(per_all, meta["n_bad"])
        if r <= a.op_rounds:
            kd, st = keep_cached(a, dst, b, led, meta, nl, fw, ctl, digits)
            rec.update(keep_dir=kd, kept=st["kept"], topk_kl_fork_mean=st.get("topk_kl_fork_mean"),
                       topk_kl_agree_mean=st.get("topk_kl_agree_mean"))
        out["splits"][split] = rec
        al = rec["all_positions"]
        print(f"OP_DATA r{r} {arm} {split} items={al.get('n_items')} forks={al.get('n_fork')} "
              f"fork_rate={al.get('fork_rate')} digit_share={al.get('digit_share_of_forks')} "
              f"first_fork_j0={(al.get('first_fork_j') or {}).get('share_j0')} metric={rec['metric']['fork_rate']} "
              f"kept={json.dumps(rec.get('kept'), default=K._np_default)}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------- ridge (op_ridge)
def fit_data(a, dst, arm: str, r: int) -> TE.Split:
    """The fit data of (arm, round r): rounds 0..r (--op-aggregate 1) or r; every round q >= 1 must have been
    generated by this arm's round q-1 current edit (checked by content hash)."""
    qs = list(range(0, r + 1)) if a.op_aggregate else [r]
    parts = []
    for q in qs:
        dj = load_data_json(dst, arm, q)
        if q > 0:
            want = edit_hash(load_current(current_path(dst, arm, q - 1)))
            if dj["edit"] != want:
                fail(f"round {q} data of {arm} was generated by edit {dj['edit']}, the round {q - 1} current edit is "
                     f"{want} (rerun data r{q})")
        parts.append(OPSplit(dj["splits"]["fit"]["keep_dir"]))
    return parts[0] if len(parts) == 1 else Combined(parts)


def margin_targets(a, b, led, S, L: int, ic: np.ndarray):
    """ridge_b's target at the fork positions: the minimum-norm last-layer displacement raising the linearised margin
    (ON's preferred token vs OFF's token, through the final norm + unembedding, radial term included) by --op-gain
    nats, clamped at --ridge-clamp ||h|| (MEMIT clamp)."""
    Hc = RG.bits_f32(S.H(L)[ic])
    with led.stage("ridge.targets", "gpu"):
        Wd, eps = RE.head_grad_rows(b, S.sel["target"][ic], S.sel["top1"][ic])
    g = RG.margin_grad(Hc, Wd, eps)
    R0 = RG.min_norm_targets(g, a.op_gain)
    R, cinfo = RG.clamp_rows(R0, Hc, a.ridge_clamp)
    info = dict(gain=a.op_gain, clamp=cinfo, mean_lin_gain=float(np.mean(np.sum(g * R, axis=1))),
                mean_target_rel=float(np.mean(np.linalg.norm(R, axis=1) / np.linalg.norm(Hc, axis=1))),
                n_fork=int(len(ic)))
    return Hc, R, info


def last_rows(a, b, dst, led, fit, r: int, prefix: str = "last", arm: Optional[str] = None
              ) -> Tuple[List[dict], dict]:
    """op_ridge 'last': ridge_b's solve on the on-policy forks (agree positions protected), per lambda x rank x
    strength. Content-keyed fits (ridge_edit.basis_cached)."""
    nl = b.num_layers
    L = nl - 1
    dsel = np.asarray(fit.sel["div"], bool)
    ic, ia = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    if not len(ic):
        fail(f"round {r}: no fork positions in the fit data")
    Hc, R, tinfo = margin_targets(a, b, led, fit, L, ic)
    hn = float(np.mean(np.linalg.norm(Hc[:4096], axis=1)))
    print(f"OP_RIDGE_TARGETS last r{r} {json.dumps(tinfo, default=K._np_default)} n_agree={len(ia)}", flush=True)
    base_key = dict(v=OP_VERSION, arm="last", layer=L, sel=RE.sel_sha(fit), b=RG.arr_sha(fit.sel["top1"]),
                    R=RG.arr_sha(R.astype(np.float32)), mu=a.ridge_mu)
    rows, fits = [], []
    for kind in RE.keys_of(a):
        X = RE.key_rows(fit, L, kind)
        xsha = RG.arr_sha(np.asarray(X))
        with led.stage(f"ridge.moments.{kind}", "cpu"):
            Cc, Ca = RG.second_moment(X, ic), RG.second_moment(X, ia)
            B = RG.cross_moment(R, X, ic)
        Xc, Xa = X[ic[:2048]], X[ia[:2048]]
        for lam in _floats(a.ridge_lams):
            key = dict(base_key, kind=kind, x=xsha, lam=lam, solver="ridge")

            def fn(lam=lam):
                dW, info = RG.ridge_solve(Cc, Ca, B, lam, a.ridge_mu)
                U, ev = RG.rank_basis(dW, B)
                info.update(RG.fit_stats(dW, Xc, Xa, R[:2048], hn),
                            energy_top=[float(ev[:k].sum() / ev.sum()) for k in (1, 8, 64)])
                return dW, U, info
            with led.stage(f"ridge.solve.{kind}.lam{lam:g}", "cpu"):
                dW, U, info, hit = RE.basis_cached(dst.p("ridge", "last", "fits", f"{RG.cfg_hash(key)}.npz"), fn)
            fits.append(dict(info, kind=kind, lam=lam, cached=hit))
            print(f"OP_RIDGE_FIT last r{r} {kind} lam={lam:g} {json.dumps(info, default=K._np_default)}", flush=True)
            for k in _ks(a.op_last_ks):
                e = RG.truncate(dW, U, k)
                for s in _floats(a.op_last_strengths):
                    rows.append(dict(name=f"{prefix}_r{r}_{kind[0]}_l{lam:g}_k{k}_s{s:g}", arm=arm or ARM_NAME["last"],
                                     key=kind,
                                     target="margin", variant="op_ridge", round=r, lam=lam, k=k, strength=s,
                                     layers=[L], edits={L: e}))
        del Cc, Ca, B
    return rows, dict(targets=tinfo, fits=fits)


def op_chain(a, b, dst, led, fit, kind: str, layers: List[int], T: int, zc: np.ndarray, lam: float, k, base_key: dict,
             counter: dict) -> Tuple[Dict[int, dict], List[dict]]:
    """ridge_edit.chain (MEMIT Algorithm 1 / Eq. 20, ascending layers, refresh after each layer) with the residual
    measured at the TOP layer T (the margin target lives at the last decoder layer; the edited layers stop at 19, the
    last edited layer takes the remainder): each refresh is a teacher-forced forward of the on-policy fit rows with the
    earlier (already truncated) edits installed, capturing layer l's keys and h_T."""
    shares = RG.spread_shares(layers, a.ridge_spread)
    dsel = np.asarray(fit.sel["div"], bool)
    ic, ia = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    P = len(dsel)
    edits: Dict[int, dict] = {}
    infos = []
    X, Hc = RE.key_rows(fit, layers[0], kind), RG.bits_f32(fit.H(T)[ic])
    hn = float(np.mean(np.linalg.norm(Hc[:4096], axis=1)))
    fresh = True
    for i, l in enumerate(layers):
        ckey = RG.cfg_hash(dict(base_key, kind=kind, layers=layers, T=T, lam=lam, k=str(k), i=i, layer=l,
                                share=shares[i], prev={str(q): RG.edit_sha(e) for q, e in edits.items()}))
        path = dst.p("ridge", "chain", "fits", f"{ckey}.npz")
        if not os.path.exists(path) and not fresh:
            want, slot = RM.sel_want(fit.sel["item"], fit.sel["j"], np.arange(P))
            hl = sorted({T} | ({l} if kind == "resid" else set()))
            with led.stage(f"ridge.refresh.{kind}.L{l}", "gpu"):
                bits = RM.capture_bits(b, fit.rows, want, slot, P, h_layers=hl, a_layers=[l] if kind == "down" else [],
                                       edits=[(q, RM.RidgeDelta(e, 1.0, kind)) for q, e in edits.items()],
                                       stop_at=T, fw=RE.fw_of(a, b))
            counter["n"] += 1
            X = bits[f"a{l}"] if kind == "down" else bits[f"h{l}"]
            Hc = RG.bits_f32(bits[f"h{T}"][ic])
            fresh = True

        def fn():
            Rr = (zc - Hc) * shares[i]
            Cc, Ca = RG.second_moment(X, ic), RG.second_moment(X, ia)
            B = RG.cross_moment(Rr, X, ic)
            dW, info = RG.ridge_solve(Cc, Ca, B, lam, a.ridge_mu)
            U, ev = RG.rank_basis(dW, B)
            e = RG.truncate(dW, U, k)
            info.update(RG.fit_stats(RG.dense_of(e), X[ic[:2048]], X[ia[:2048]], Rr[:2048], hn),
                        residual_rel=float(np.mean(np.linalg.norm(zc - Hc, axis=1)) / hn), share=shares[i],
                        keys_sha=RG.arr_sha(np.asarray(X)), top_sha=RG.arr_sha(np.asarray(Hc, np.float32)),
                        kind=kind, lam=lam, k=str(k), i=i, layer=l, layers=list(layers), T=T, edit_sha=RG.edit_sha(e))
            return e, info
        with led.stage(f"ridge.solve.{kind}.L{l}", "cpu"):
            e, info, hit = RE.solve_cached(path, fn)
        info.update(layer=l, cached=hit)
        print(f"OP_RIDGE_FIT chain {kind} lam={lam:g} k={k} L{l} {json.dumps(info, default=K._np_default)}", flush=True)
        infos.append(info)
        edits[l] = e
        fresh = False
    return edits, infos


def chain_rows(a, b, dst, led, fit, r: int) -> Tuple[List[dict], dict]:
    nl = b.num_layers
    T = nl - 1
    layers = sorted(set(TE._ints(a.op_chain_layers)))
    if not layers or layers[-1] >= T:
        fail(f"--op-chain-layers {a.op_chain_layers!r}: must lie below the top layer {T}")
    dsel = np.asarray(fit.sel["div"], bool)
    ic = np.flatnonzero(dsel)
    if not len(ic):
        fail(f"round {r}: no fork positions in the fit data")
    h0, R, tinfo = margin_targets(a, b, led, fit, T, ic)
    zc = h0.astype(np.float64) + R
    print(f"OP_RIDGE_TARGETS chain r{r} {json.dumps(tinfo, default=K._np_default)}", flush=True)
    base_key = dict(v=OP_VERSION, arm="chain", sel=RE.sel_sha(fit), b=RG.arr_sha(fit.sel["top1"]),
                    z=RG.arr_sha(zc.astype(np.float32)), mu=a.ridge_mu, spread=a.ridge_spread, clamp=a.ridge_clamp)
    rows, fits, rc = [], [], dict(n=0)
    for kind in RE.keys_of(a):
        bk = dict(base_key, x0=RG.arr_sha(np.asarray(RE.key_rows(fit, layers[0], kind))))
        for lam in _floats(a.ridge_lams):
            for k in _ks(a.op_chain_ks):
                edits, infos = op_chain(a, b, dst, led, fit, kind, layers, T, zc, lam, k, bk, rc)
                fits.append(dict(kind=kind, lam=lam, k=str(k), layers=infos))
                for s in _floats(a.op_chain_strengths):
                    rows.append(dict(name=f"chain_r{r}_{kind[0]}_l{lam:g}_k{k}_s{s:g}", arm=ARM_NAME["chain"],
                                     key=kind, target="margin", variant="op_ridge", round=r, lam=lam, k=k,
                                     strength=s, layers=layers, memit=("MEMIT" if s == 1 else "scaled MEMIT"),
                                     edits=edits))
    return rows, dict(targets=tinfo, fits=fits, refresh_forwards=rc["n"])


def screen_rows(a, b, dst, led, rows: List[dict], S, tag: str, exact_last: bool, n_items: int) -> dict:
    """Teacher-forced screening metrics (te_core.tf_metrics via ridge_edit.screen_metrics) of every row on split S:
    exact from cached last-layer states for last-layer edits, else forwards with every layer's edit installed.
    Content-keyed cache (edit arrays, strength, key, positions, batch settings)."""
    import mlx.core as mx
    L = b.num_layers - 1
    sc = RE.ScreenCache(dst.p("screen", f"{tag}.jsonl"))
    if exact_last:
        pv = np.arange(len(S.sel["item"]))
        Hv = TE.bits_mx(S.H(L)[pv])
        Kv = mx.array(RG.bits_f32(S.A(L)[pv])) if any(r["key"] == "down" for r in rows) else None
        skey = dict(val=RE.sel_sha(S), b=RG.arr_sha(S.sel["top1"]), mode="cached")
        for r in rows:
            ck = RG.cfg_hash(dict(skey, e=RE.edits_sha(r["edits"]), s=r["strength"], key=r["key"]))
            tf = sc.get(ck)
            if tf is None:
                prov = RM.RidgeDelta(r["edits"][L], r["strength"], r["key"])
                tf = RE.screen_metrics(b, RM.cached_push_states(Hv, Kv, prov), Hv, S.sel, pv)
                sc.put(ck, tf)
            r["tf"] = tf
        return dict(n_positions=int(len(pv)), mode="cached")
    keep, ps = S.subset(n_items)
    vrows = [S.rows[q] for q in keep]
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], ps, keep)
    fw = RE.fw_of(a, b)
    skey = dict(val=RE.sel_sha(S), keep=RG.cfg_hash(list(keep)), fw=fw, mode="forward")
    base = None
    for r in rows:
        ck = RG.cfg_hash(dict(skey, e=RE.edits_sha(r["edits"]), s=r["strength"], key=r["key"]))
        tf = sc.get(ck)
        if tf is None:
            if base is None:
                base = RM.last_states(b, vrows, want, slot, len(ps), fw=fw)
            provs = RM.providers(r["edits"], r["strength"], r["key"])
            He = RM.last_states(b, vrows, want, slot, len(ps), edits=list(provs.items()), fw=fw)
            tf = RE.screen_metrics(b, He, base, S.sel, ps)
            sc.put(ck, tf)
        r["tf"] = tf
    return dict(n_positions=int(len(ps)), n_items=len(keep), mode="forward")


def round_rows(a, b, dst, led, arm: str, r: int) -> Tuple[List[dict], dict]:
    """Fit + screen one (arm, round) (fully content-cached on a rerun)."""
    fit = fit_data(a, dst, arm, r)
    val = op_split(dst, arm, r, "val")
    rows, info = (last_rows if arm == "last" else chain_rows)(a, b, dst, led, fit, r)     # inner stages account
    with led.stage(f"ridge.screen.{arm}.r{r}", "gpu", n_configs=len(rows)):
        info["screen_info"] = screen_rows(a, b, dst, led, rows, val, f"{arm}_r{r}", arm == "last",
                                          a.op_screen_items)
    info["n_fit_positions"] = int(len(fit.sel["item"]))
    info["n_fit_forks"] = int(np.sum(fit.sel["div"]))
    return rows, info


def step_ridge(a, src, cctx, dst, b, led) -> dict:
    arm, r = a.op_arm, a.op_round
    rows, info = round_rows(a, b, dst, led, arm, r)
    cur = K.screen_order(rows)[0]
    save_current(current_path(dst, arm, r), cur)
    cr = RE.row_public(cur)
    if r > 0:                       # the same edit on the COMMON round-0 val data (report only; selection uses its
        v0 = op_split(dst, "base", 0, "val")             # own round's data)
        tmp = [dict(cur)]
        screen_rows(a, b, dst, led, tmp, v0, f"{arm}_r{r}_on_r0", arm == "last", a.op_screen_items)
        cr["tf_r0val"] = tmp[0]["tf"]
    print(f"OP_RIDGE_CURRENT {arm} r{r} {cur['name']} hash={edit_hash(cur)} tf={json.dumps(cur['tf'])}", flush=True)
    return dict(arm=arm, round=r, current=dict(cr, hash=edit_hash(cur)), screen=[RE.row_public(x) for x in rows],
                **{k: v for k, v in info.items()})


def step_ridge_select(a, src, cctx, dst, b, led) -> dict:
    """op_ridge round choice (never test): the own-generation val fork rate of each round's current edit (round r's
    edit generated round r+1's val answers, teacher-forced under thinking-ON), lowest wins (ties -> earlier round);
    then that round's finalists -> gated val generations -> pick (rows = [base] + finalists) -> test + randoms."""
    arm = a.op_arm
    d0 = load_data_json(dst, "base", 0)["splits"]["val"]
    base_metric, base_gen = d0["metric"], d0.get("gen") or {}
    rounds, guard = {}, None
    if a.op_rounds == 0:            # rev 3 (audit S5): one round, nothing to choose (no val-only data round needed)
        cur = load_current(current_path(dst, arm, 0))
        rounds[0] = dict(current=cur["name"], hash=edit_hash(cur), metric=None, gen=None, eligible=True)
        rstar = 0
    else:
        for r in range(a.op_rounds + 1):
            cur = load_current(current_path(dst, arm, r))
            dj = load_data_json(dst, arm, r + 1)
            if dj["edit"] != edit_hash(cur):
                fail(f"data r{r + 1} of {arm} was not generated by the round-{r} current edit")
            g = dj["splits"]["val"].get("gen") or {}
            # rev 3 (audit S3): a round whose own val generations (at the data cap) are less accurate than the
            # unedited val_off at the same cap by more than 1 SE is ineligible
            elig = (g.get("acc") is None or base_gen.get("acc") is None or
                    g["acc"] >= base_gen["acc"] - (base_gen.get("se") or 0.0))
            rounds[r] = dict(current=cur["name"], hash=edit_hash(cur), metric=dj["splits"]["val"]["metric"],
                             all_positions=dj["splits"]["val"]["all_positions"], gen=g, eligible=bool(elig))
        pool = {r: v["metric"]["fork_rate"] for r, v in rounds.items() if v["eligible"]}
        guard = "ok" if pool else "no round eligible: lowest fork rate over all rounds (val selection still guards)"
        rstar = OP.choose_round(pool or {r: v["metric"]["fork_rate"] for r, v in rounds.items()})
        if rstar is None:
            fail("no round has a fork-rate metric")
        print(f"OP_ROUND_CHOICE {arm} r*={rstar} " + " ".join(
            f"r{r}:{v['metric']['fork_rate']:.4f}/acc{(v['gen'] or {}).get('acc')}{'' if v['eligible'] else '(inel)'}"
            for r, v in rounds.items()) + f" unedited:{base_metric['fork_rate']:.4f}/acc{base_gen.get('acc')} "
            f"guard={guard}", flush=True)
    rows, info = round_rows(a, b, dst, led, arm, rstar)
    if edit_hash(K.screen_order(rows)[0]) != rounds[rstar]["hash"]:
        fail(f"round {rstar} rebuilt rows do not reproduce its current edit (cache mismatch)")
    test = op_split(dst, "base", 0, "test")
    tf_fn = make_tf_fn(a, b, test, arm == "last")
    res = RE.arm_block(dst, src, b, led, rows, [ARM_NAME[arm]], dst.cfg["random_seed"] + 800 + 50 * ARM_SEED[arm],
                       tf_fn)
    return dict(arm=arm, rounds=rounds, unedited=base_metric, unedited_gen=base_gen, round_choice=rstar, guard=guard,
                rule="lowest own-generation val fork rate (thinking-ON teacher-forced on the edit's own val answers; "
                     "dropped cap / loop rows count as all-fork) among rounds whose own val accuracy at the data cap "
                     "is >= the unedited accuracy - 1 SE; ties -> earlier round; test never used",
                settings_match=ridge_settings(a),
                screen=[RE.row_public(x) for x in rows], fit_info={k: v for k, v in info.items() if k != "fits"},
                arms=res)


def ridge_settings(a) -> dict:
    """The op_ridge 'last' solver settings; tf_ridge_last must run with exactly these (audit M2)."""
    return dict(mu=a.ridge_mu, keys=a.ridge_keys, lams=a.ridge_lams, ks=a.op_last_ks, strengths=a.op_last_strengths,
                gain=a.op_gain, clamp=a.ridge_clamp, spread=a.ridge_spread, finalists=a.finalists)


def step_tf_ridge(a, src, cctx, dst, b, led) -> dict:
    """tf_ridge_last (rev 3, audit M2): the SAME solver, target and grid as op_ridge_last (last_rows: mu, keys, lambda,
    rank, strength, gain, clamp from the same arguments) on think_edit's teacher-forced cache: change positions = the
    forks (target = the forced thinking-ON token, b = the OFF top-1), leave-alone positions protected. Exact cached
    screening on think_edit's val cache, own finalists / gated val / pick / test + 3 random controls."""
    nl = b.num_layers
    RE.check_cache(a, src, cctx, [nl - 1])
    fit, val, test = TE.Split(cctx, "fit"), TE.Split(cctx, "val"), TE.Split(cctx, "test")
    rows, info = last_rows(a, b, dst, led, fit, 0, prefix="tfridge", arm=ARM_NAME["tf_ridge"])
    with led.stage("tf_ridge.screen", "gpu", n_configs=len(rows)):
        info["screen_info"] = screen_rows(a, b, dst, led, rows, val, "tf_ridge", True, 0)
    tf_fn = make_tf_fn(a, b, test, True)
    res = RE.arm_block(dst, src, b, led, rows, [ARM_NAME["tf_ridge"]],
                       dst.cfg["random_seed"] + 800 + 50 * ARM_SEED["tf_ridge"], tf_fn)
    return dict(arm=ARM_NAME["tf_ridge"], settings_match=ridge_settings(a),
                n_fit_positions=int(len(fit.sel["item"])), n_fit_forks=int(np.sum(fit.sel["div"])),
                cache_n_div=(fit.stats or {}).get("n_div"), screen=[RE.row_public(x) for x in rows],
                fits=info["fits"], targets=info["targets"], screen_info=info["screen_info"], arms=res)


def make_tf_fn(a, b, S, exact_last: bool):
    """Test teacher-forced metrics (report only) on split S."""
    import mlx.core as mx
    L = b.num_layers - 1
    if exact_last:
        pt = np.arange(len(S.sel["item"]))
        Ht = TE.bits_mx(S.H(L)[pt])
        cache = {}

        def fn(r):
            if r["key"] == "down" and "k" not in cache:
                cache["k"] = mx.array(RG.bits_f32(S.A(L)[pt]))
            prov = RM.RidgeDelta(r["edits"][L], r["strength"], r["key"])
            return RE.screen_metrics(b, RM.cached_push_states(Ht, cache.get("k"), prov), Ht, S.sel, pt)
        return fn
    kt, pt = S.subset(a.test_tf_items)
    trows = [S.rows[q] for q in kt]
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], pt, kt)
    fw = RE.fw_of(a, b)
    tb = {}

    def fn(r):
        if "b" not in tb:
            tb["b"] = RM.last_states(b, trows, want, slot, len(pt), fw=fw)
        provs = RM.providers(r["edits"], r["strength"], r["key"])
        He = RM.last_states(b, trows, want, slot, len(pt), edits=list(provs.items()), fw=fw)
        return RE.screen_metrics(b, He, tb["b"], S.sel, pt)
    return fn


# --------------------------------------------------------------------------------------------------------- jlp
def jlp_data(a, dst, cctx, src_kind: str):
    """(fit, val, test) Splits of a jlp arm: op = on-policy round --op-jlp-round (val / test: round 0's), tf =
    think_edit's teacher-forced cache (change = div, agree = leave-alone; E1 / E3's data)."""
    if src_kind == "tf":
        return TE.Split(cctx, "fit"), TE.Split(cctx, "val"), TE.Split(cctx, "test")
    fit = op_split(dst, "base", 0, "fit")                       # round 0 (check_args)
    return fit, op_split(dst, "base", 0, "val"), op_split(dst, "base", 0, "test")


def extract_band(a, b, S, ps: np.ndarray, layers: Sequence[int]) -> Dict[str, np.ndarray]:
    """One teacher-forced OFF forward over the rows holding positions ps (each row truncated after its last wanted
    position), capturing h_l and the down_proj input a_l at every layer in `layers` (bf16 bits, ps order)."""
    items = sorted(set(int(x) for x in S.sel["item"][ps]))
    jmax = {}
    for p_ in ps:
        r_ = int(S.sel["item"][p_])
        jmax[r_] = max(jmax.get(r_, 0), int(S.sel["j"][p_]))
    rows = [OM.truncated_row(S.rows[r_].seq, S.rows[r_].start, jmax[r_] + 1) for r_ in items]
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], ps, items)
    return OM.capture_positions(b, rows, want, slot, len(ps), layers, RE.fw_of(a, b))


def margins_at(a, b, S, ps: np.ndarray, bid: np.ndarray, edits=None) -> np.ndarray:
    """lp(target) - lp(b) at positions ps (b = OFF token at forks / changes, runner-up at agree), one forward."""
    items = sorted(set(int(x) for x in S.sel["item"][ps]))
    jmax = {}
    for p_ in ps:
        r_ = int(S.sel["item"][p_])
        jmax[r_] = max(jmax.get(r_, 0), int(S.sel["j"][p_]))
    rows = [OM.truncated_row(S.rows[r_].seq, S.rows[r_].start, jmax[r_] + 1) for r_ in items]
    want, slot = RM.sel_want(S.sel["item"], S.sel["j"], ps, items)
    H = RM.last_states(b, rows, want, slot, len(ps), edits=edits, fw=RE.fw_of(a, b))
    st = M.head_stats(b.lm, H, S.sel["target"][ps], ids_b=bid)
    return (st["lp_t"] - st["lp_b"]).astype(np.float64)


def jlens_setup(a, b, cctx, led):
    """The pinned J-lens (think_edit.load_jlens), its orientation and the band layers that pass the offset check
    (think_edit.jlens_orientation on think_edit's e2 subset; it fails loudly when the lens is mis-oriented overall)."""
    nl, D = b.num_layers, b.hidden_size
    J, jmeta = TE.load_jlens(a, nl, D)
    band = TE.band_of(a, nl, J)
    fit = TE.Split(cctx, "fit")
    z = np.load(cctx.p("cache", "fit", "e2.npz"))
    with led.stage("jlp.jlens_check", "gpu"):
        orient, oinfo = TE.jlens_orientation(b, J, z["off"], fit.sel["top1"][z["p"]], band, a)
    layers = OP.jlens_layers(oinfo, band)
    e2p = cctx.p("e2.json")
    e2_orient = json.load(open(e2p))["jlens"]["orientation"]["chosen"] if os.path.exists(e2p) else None
    if e2_orient is not None and e2_orient != orient:
        fail(f"J-lens orientation {orient} != think_edit e2.json's {e2_orient}")
    if not layers:
        fail("no band layer passes the J-lens offset check")
    print(f"OP_JLENS orient={orient} band={band} layers={layers} (e2.json orientation {e2_orient})", flush=True)
    return J, dict(meta=jmeta, orientation=orient, band=band, layers=layers, check=oinfo, e2_json_orientation=e2_orient,
                   file_sha256=K.file_sha256(a.jlens))


def proc_peak_gb(b) -> Tuple[float, str]:
    """The model process's peak memory so far (GB) and its source: macOS lifetime-max phys footprint (what memguard /
    jetsam count; proc_pid_rusage RUSAGE_INFO_V4), else max(ru_maxrss, MLX peak) as gpu_check c5."""
    if sys.platform == "darwin":
        try:
            import ctypes
            buf = (ctypes.c_uint64 * 64)()                      # rusage_info_v4: uuid (2 x u64) + u64 fields
            lib = ctypes.CDLL("/usr/lib/libproc.dylib")
            if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:
                cur, lmax = int(buf[2 + 7]), int(buf[2 + 28])  # ri_phys_footprint, ri_lifetime_max_phys_footprint
                if 0 < cur <= lmax:
                    return lmax / 2 ** 30, "phys_footprint_lifetime_max"
        except Exception:                                       # noqa: BLE001
            pass
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    mp = b.peak_memory_mb() if hasattr(b, "peak_memory_mb") else None
    return max(rss, (mp or 0.0) / 1024.0), "max(ru_maxrss, mlx_peak)"


POOL_MIN_LEVEL = 30          # audit S3: below this kern.memorystatus_level (% free) at pool start -> at most 1 worker


def sys_mem() -> dict:
    """System memory at pool start (macOS): kern.memorystatus_level (% memory available, memguard's floor input) and
    vm.swapusage used (GB). Missing values are None (then no system gate)."""
    out = dict(level=None, swap_used_gb=None)
    if sys.platform != "darwin":
        return out
    import subprocess
    try:
        out["level"] = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True,
                                          timeout=5).stdout.strip())
    except Exception:                                           # noqa: BLE001
        pass
    try:
        t = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, timeout=5).stdout.split()
        v = t[t.index("used") + 2]
        out["swap_used_gb"] = round(float(v[:-1]) * {"M": 1 / 1024, "G": 1.0, "K": 1 / 2 ** 20}.get(v[-1], 1.0), 2)
    except Exception:                                           # noqa: BLE001
        pass
    return out


def jlp_pool(a, dst, b, srck: str, specs, reqs, n_rows: int, n_cols: int):
    """onpolicy_edit_speed: the jlp worker pool, or None (serial). Workers = min(--lp-workers, chains with an uncached
    first solve (>= 1 when any re-solve may follow), cpu_count // 4, memory cap, system cap); the memory cap keeps the
    process tree (model process peak so far + workers' estimated peaks) under --op-jlp-pool-max-gb; the system cap is
    1 worker when kern.memorystatus_level < POOL_MIN_LEVEL at pool start (audit S3)."""
    info = dict(enabled=bool(a.op_jlp_pool), workers=0)
    if LM.backend_of(a) != "numpy":                 # mlx_lp: mlx solves run in the model process, never in workers
        info["reason"] = f"--lp-backend {LM.backend_of(a)}: serial in the model process"
        print(f"OP_JLP_POOL {srck} {json.dumps(info)}", flush=True)
        return None, info
    if not a.op_jlp_pool or a.lp_workers <= 0 or not specs:
        info["reason"] = "disabled (--op-jlp-pool 0 or --lp-workers 0)" if specs else "no chains"
        return None, info
    pw = max(OL.worker_gb(n_rows, n_cols, sp[0]) for sp in specs)
    model_gb, msrc = proc_peak_gb(b)
    cpu_cap = max(1, (os.cpu_count() or 4) // 4)
    mem_cap = int(max(0.0, a.op_jlp_pool_max_gb - model_gb) // pw)
    need = len(specs) if a.op_jlp_resolve > 0 else sum(1 for q in reqs if not os.path.exists(q["path"]))
    sm = sys_mem()                 # audit S3: memguard's system floors (level < 10 %, swap growth) on a 16 GB host
    sys_cap = 1 if sm["level"] is not None and sm["level"] < POOL_MIN_LEVEL else len(specs)
    n = min(a.lp_workers, len(specs), cpu_cap, mem_cap, sys_cap, max(need, 0))
    info.update(lp_workers=a.lp_workers, chains=len(specs), cpu_cap=cpu_cap, mem_cap=mem_cap, sys_cap=sys_cap,
                memorystatus_level=sm["level"], swap_used_gb=sm["swap_used_gb"], min_level=POOL_MIN_LEVEL,
                model_peak_gb=round(model_gb, 2), model_peak_source=msrc, worker_gb_est=round(pw, 2),
                max_gb=a.op_jlp_pool_max_gb, workers=int(max(n, 0)))
    print(f"OP_JLP_POOL {srck} {json.dumps(info)}", flush=True)
    if n < 1:
        info["reason"] = "serial (memory cap, nothing to solve, or no chains)"
        return None, info
    return OL.JointPool(n, dst.p("jlp", srck, "lp", "jobs")), info


def step_jlp(a, src, cctx, dst, b, led) -> dict:
    import mlx.core as mx
    srck = a.op_arm
    armname = ARM_NAME[srck]
    nl, D = b.num_layers, b.hidden_size
    J, jinfo = jlens_setup(a, b, cctx, led)
    layers, orient = jinfo["layers"], jinfo["orientation"]
    fit, val, test = jlp_data(a, dst, cctx, srck)
    sums = TE.load_sums(cctx)
    U = {l: TE.unit(TE.dim_vec(sums, l, "div")[0]) for l in layers}            # E3's u_l: DIM at change positions
    dsel = np.asarray(fit.sel["div"], bool)
    bid_all = np.where(dsel, fit.sel["top1"], fit.sel["top2"])               # change: vs OFF token; agree: runner-up
    rng = np.random.default_rng(a.pos_seed + 31)
    dpos, gpos = np.flatnonzero(dsel), np.flatnonzero(~dsel)
    if len(dpos) > a.op_jlp_max_div:
        dpos = np.sort(rng.choice(dpos, a.op_jlp_max_div, replace=False))
    if len(gpos) > a.op_jlp_max_agree:
        gpos = np.sort(rng.choice(gpos, a.op_jlp_max_agree, replace=False))
    kv, pv = fit.subset(a.op_jlp_verify_items)
    ext = np.unique(np.concatenate([dpos, gpos, pv]))
    ix = lambda ps: np.searchsorted(ext, ps)                                    # noqa: E731
    with led.stage("jlp.extract", "gpu", n_positions=int(len(ext)), n_layers=len(layers)):
        bits = extract_band(a, b, fit, ext, layers)
    F = int(bits[f"a{layers[0]}"].shape[1])
    A = [bits[f"a{l}"] for l in layers]                                         # bf16 bits (|ext|, F) per layer
    cc0 = []
    with led.stage("jlp.coeffs", "gpu"):
        for l in layers:
            Hl = mx.array(RG.bits_f32(bits[f"h{l}"]))
            c = M.lens_margin_change(b.lm, mx.array(J[l]), Hl, mx.broadcast_to(mx.array(U[l]), Hl.shape),
                                     fit.sel["target"][ext], bid_all[ext], orient)
            cc0.append(np.asarray(c, np.float64))
            del Hl
        mx.clear_cache()
    del bits
    Af = A                       # review must-fix 1: bf16 bits only; te_onpolicy converts the rows it needs per layer
    di, gi, vi = ix(dpos), ix(gpos), ix(pv)
    fork_ext = np.flatnonzero(dsel[ext])
    variants = [x.strip() for x in a.op_jlp_variants.split(",") if x.strip()]
    scale = OP.col_scale(Af, np.concatenate([di, gi]), cc0) if "barry" in variants else None     # rev 3: x rms(c_l)
    data_sha = OP.cfg_hash(dict(sel=RE.sel_sha(fit), b=RG.arr_sha(bid_all), d=RG.arr_sha(dpos), g=RG.arr_sha(gpos),
                                a=[RG.arr_sha(x) for x in A], layers=layers, jlens=jinfo["file_sha256"], orient=orient,
                                u={str(l): RG.arr_sha(U[l]) for l in layers},
                                scale=RG.arr_sha(scale) if scale is not None else None))
    vdiv = dsel[pv]
    rr = np.concatenate([di, gi])                                              # LP rows: div, then agree

    def chain(var, dm, ef, kk):
        """One (variant, delta, eps) chain: solve -> verify -> secant re-solve, exactly rev 3's serial loop body. Each
        solve is a request yielded to the driver, which sends back (v, info): from the cache file, from an in-process
        solve (serial) or from a worker (pool). Returns (chain record, rows, accuracy records)."""
        cc = [c.copy() for c in cc0]
        hist, vl, it0, rows_c, acc_c = [], None, None, [], []
        for it in range(a.op_jlp_resolve + 1):
            key = dict(v=OP_VERSION, src=srck, data=data_sha, dm=dm, eps=ef * dm, k=kk, it=it,
                       c=RG.arr_sha(np.stack([c[np.concatenate([di, gi])] for c in cc])), variant=var,
                       C=a.lp_C, prefilter=a.lp_prefilter, tl=a.lp_time_limit)
            if var == "barry":
                key.update(TE.barry_key(a), k=kk, pdhg=TE.pdhg_args(a))
            path = dst.p("jlp", srck, "lp", f"{OP.cfg_hash(key)}.npz")
            v, info = yield dict(var=var, dm=dm, ef=ef, kk=kk, it=it, key=key, path=path, cc=cc)
            if v is None:
                hist.append(dict(it=it, info=info, failed=True))
                vl = None                       # E3: a failed (re-)solve gives no rows for this chain
                break
            vl = OP.split_v(v, layers, F)
            edits = [(l, RM.RidgeDelta(OM.lp_edit(U[l], vl[l]), 1.0, "down")) for l in sorted(vl)]
            with led.stage("jlp.verify", "gpu"):
                act = margins_at(a, b, fit, pv, bid_all[pv], edits=edits) - vbase
            pred = OP.joint_pred(cc, Af, vl, layers, vi)
            vm = vdiv & (np.abs(pred) >= 0.25 * dm)
            rec = dict(it=it, info=info, nnz_per_layer={str(l): int(np.count_nonzero(vl[l])) for l in vl})
            if it == 0:              # J-lens accuracy BEFORE any re-solve (README C)
                per = {}
                for l in sorted(vl):
                    with led.stage("jlp.verify_layer", "gpu"):
                        act_l = margins_at(a, b, fit, pv, bid_all[pv],
                                           edits=[(l, RM.RidgeDelta(OM.lp_edit(U[l], vl[l]), 1.0, "down"))]) \
                            - vbase
                    pred_l = OP.joint_pred(cc, Af, vl, layers, vi, only=l)
                    per[str(l)] = dict(fork=OP.accuracy(pred_l[vdiv], act_l[vdiv]),
                                       agree=OP.accuracy(pred_l[~vdiv], act_l[~vdiv]))
                it0 = dict(overall_fork=OP.accuracy(pred[vdiv], act[vdiv]),
                           overall_fork_thresholded=OP.accuracy(pred[vm], act[vm]),
                           overall_agree=OP.accuracy(pred[~vdiv], act[~vdiv]), per_layer=per)
                acc_c.append(dict(variant=var, dm=dm, eps_frac=ef, **it0))
                print(f"OP_JLENS_ACC {srck} {var} dm={dm:g} overall={json.dumps(it0['overall_fork'])} "
                      f"per_layer={json.dumps({l_: p_['fork'].get('median_ratio') for l_, p_ in per.items()})}",
                      flush=True)
            if vm.sum() < 10:
                rec["verify"] = dict(n_valid=int(vm.sum()), skipped=True)
                hist.append(rec)
                break
            ones = np.ones(int(vm.sum()))
            rho, sinfo = K.secant_update(ones, pred[vm], act[vm], min_pred=0.25 * dm)
            rec["verify"] = sinfo
            hist.append(rec)
            ok = sinfo["corr"] is not None and sinfo["corr"] >= 0.5 and abs(sinfo["median_ratio"] - 1) < 0.25
            print(f"OP_JLP_VERIFY {srck} {var} dm={dm:g} eps={ef:g}xdm it={it} "
                  f"median_ratio={sinfo['median_ratio']:.3f} corr={sinfo['corr']} ok={ok}", flush=True)
            if ok or it == a.op_jlp_resolve:
                break
            vp = vi[vm]
            rest = np.setdiff1d(fork_ext, vp)
            for c in cc:                         # E3's secant: verified positions their own ratio, other
                c[vp] = c[vp] * rho              # change positions the median ratio, agree rows unchanged
                c[rest] = c[rest] * float(np.clip(sinfo["median_ratio"], 0.1, 3.0))
        crec = dict(variant=var, delta_margin=dm, eps_frac=ef, history=hist,
                    solve_s=round(sum(TE.lp_solve_s(h_.get("info") or {}) for h_ in hist), 2))
        if vl is not None and vl:
            for sc in _floats(a.op_jlp_scales):
                rows_c.append(dict(name=f"{srck}jlp{'' if var == 'barry' else 'o'}_d{dm:g}_e{ef:g}_x{sc:g}",
                                   arm=armname, key="down", variant=f"jlp_{var}", lam=None, k=kk, strength=sc,
                                   delta_margin=dm, eps_frac=ef, layers=sorted(vl),
                                   edits={l: OM.lp_edit(U[l], vl[l]) for l in sorted(vl)}))
        return crec, rows_c, acc_c

    def solve_here(q):
        """rev 3's serial path, unchanged: the cache file, else build the joint rows and solve in this process."""
        var, path = q["var"], q["path"]
        if os.path.exists(path):
            return LPP.load_npz(path)
        dt = np.float32 if var == "barry" else np.float64     # barry: pdhg casts to float32
        Ad = OP.joint_rows(q["cc"], Af, di, dt)
        Ag = OP.joint_rows(q["cc"], Af, gi, dt)
        with led.stage(f"jlp.lp_solve.{var}", LM.ledger_device(a) if var == "barry" else "cpu",
                       n_cols=int(Ad.shape[1]), n_div=len(di), n_agree=len(gi)):
            v, info = LPP.solve_lp_job(q["key"], Ad, Ag, q["dm"], q["ef"] * q["dm"], a.lp_C, a.lp_prefilter,
                                       q["kk"], a.lp_time_limit, scale, TE.pdhg_args(a))
        del Ad, Ag
        LPP.save_npz(path, v, info)
        return v, info

    specs = [(var, dm, ef, a.op_jlp_k if var == "ours" else a.barry_k * len(layers))      # rev 3 (audit S6)
             for var in variants for dm in _floats(a.op_jlp_deltas) for ef in _floats(a.op_jlp_eps_fracs)]
    gens = [chain(*sp) for sp in specs]
    reqs = [next(g) for g in gens]                 # each chain's first request (no GPU work before the first yield)
    pool, pool_info = jlp_pool(a, dst, b, srck, specs, reqs, len(rr), len(layers) * F)
    if pool is not None:
        lpdata = dst.p("jlp", srck, "lp", "data")
        bits_p = [LPP.save_array(os.path.join(lpdata, f"bits_{data_sha}_L{l}.npy"), np.asarray(A[i])[rr])
                  for i, l in enumerate(layers)]
        scale_p = LPP.save_array(os.path.join(lpdata, f"scale_{data_sha}.npy"), scale) if scale is not None else None

        def submit(q):
            """Queue q's solve on a worker unless its cache file exists (resume) or it is already queued."""
            if os.path.exists(q["path"]) or pool.pending(q["path"]):
                return
            ccp = LPP.save_array(os.path.join(lpdata, f"cc_{os.path.basename(q['path'])[:-4]}.npy"),
                                 np.stack([c[rr] for c in q["cc"]]))
            pool.submit(q["path"], dict(key=q["key"], bits=bits_p, cc=ccp, n_div=len(di),
                                        dtype="float32" if q["var"] == "barry" else "float64", delta=q["dm"],
                                        eps=q["ef"] * q["dm"], C=a.lp_C, prefilter=a.lp_prefilter, k=q["kk"],
                                        tl=a.lp_time_limit, scale=scale_p, pdhg=TE.pdhg_args(a)),
                        meta=dict(var=q["var"]))

        def solve_pool(q):
            """Block only for what is left of q's worker solve (exposed), then read the cache file it wrote."""
            path = q["path"]
            if pool.pending(path):
                waited, res_ = pool.wait(path)
                if not pool.meta[path].get("logged"):
                    pool.meta[path]["logged"] = True
                    led.add(f"jlp.lp_solve.{q['var']}", res_["wall_s"], "cpu_overlapped", n_cols=len(layers) * F,
                            n_div=len(di), n_agree=len(gi), worker=True)
                    led.add(f"jlp.lp_wait.{q['var']}", waited, "cpu", exposed_of=res_["wall_s"])
            return LPP.load_npz(path)
    out = [None] * len(gens)
    try:
        if pool is not None:                       # inside try: a failed submit still shuts the pool down
            for q in reqs:
                submit(q)
        with led.stage("jlp.verify_base", "gpu"):     # overlapped with the first solves when pooled
            vbase = margins_at(a, b, fit, pv, bid_all[pv])
        if pool is None:                           # serial: chain after chain, exactly rev 3
            for i, g in enumerate(gens):
                q = reqs[i]
                while True:
                    try:
                        q = g.send(solve_here(q))
                    except StopIteration as e:
                        out[i] = e.value
                        break
        else:                                      # pooled: waves over the chains in spec order (deterministic); a
            active = list(range(len(gens)))        # chain's re-solve is queued the moment its verify asks for it and
            while active:                          # runs while the other chains verify / solve
                nxt = []
                for i in active:
                    try:
                        reqs[i] = gens[i].send(solve_pool(reqs[i]))
                    except StopIteration as e:
                        out[i] = e.value
                        continue
                    submit(reqs[i])
                    nxt.append(i)
                active = nxt
    finally:
        if pool is not None:
            import shutil
            try:
                if any(o is None for o in out):    # failing (audit S1): stop queued jobs, terminate running workers
                    n_t = pool.terminate_all()     # (finished cache files stay valid; atomic writes)
                    print(f"OP_JLP_POOL_ABORT {srck} terminated={n_t}", flush=True)
                else:
                    try:
                        ps = pool.close()
                    except BaseException:
                        pool.terminate_all()
                        raise
                    pool_info.update(ps)
                    print(f"OP_JLP_OVERLAP {srck} workers={pool_info['workers']} jobs={ps['jobs']} "
                          f"worker_s={ps['worker_s']} exposed_s={ps['exposed_s']} overlapped_s={ps['overlapped_s']}",
                          flush=True)
            finally:                               # audit S5: worker inputs removed even when close() fails
                shutil.rmtree(dst.p("jlp", srck, "lp", "data"), ignore_errors=True)
    chains = [o[0] for o in out]                   # spec order = rev 3's order of chains, rows and accuracy records
    rows = [r_ for o in out for r_ in o[1]]
    acc_tab = [x for o in out for x in o[2]]
    del Af, A
    with led.stage("jlp.screen_val", "gpu", n_configs=len(rows)):
        sinfo_ = screen_rows(a, b, dst, led, rows, val, f"jlp_{srck}", False,
                             a.op_screen_items if srck == "op" else a.screen_items)
    tf_fn = make_tf_fn(a, b, test, False)
    res = RE.arm_block(dst, src, b, led, rows, [armname], dst.cfg["random_seed"] + 800 + 50 * ARM_SEED[srck], tf_fn) \
        if rows else {armname: dict(finalists=[], selection=dict(reason="no LP solution"), val=[], pick=None, test=None)}
    return dict(arm=armname, source=srck, jlens=jinfo, layers=layers, n_lp_div=int(len(dpos)), n_lp_agree=int(len(gpos)),
                n_verify=int(len(pv)), chains=chains, jlens_accuracy=acc_tab, screen=[RE.row_public(x) for x in rows],
                screen_info=sinfo_, arms=res, lp_pool=pool_info)


# ------------------------------------------------------------------------------------------------------ gpu_check
def step_gpu_check(a, src, cctx, dst, b, led) -> dict:
    """Numbers only (no prompt / answer text). Required: c1 / c2 parity. Reported: c3 data-pass alignment and timing,
    c4 data-generation throughput, c5 memory probe (the largest joint-LP solve size, in process, model loaded)."""
    import mlx.core as mx
    import resource
    from steering.backends.base import SamplingConfig
    from steering.interventions import Steering
    nl, D = b.num_layers, b.hidden_size
    L = nl - 1
    rng = np.random.default_rng(0)
    res, ok = {}, True
    fw = RE.fw_of(a, b)
    recs = TE.ro_open(src, "val", "off").records
    ids = list(dst.splits["val"])[:max(a.gc_items, a.gc_rows)]
    sub = TS.Ctx(a, src.cfg, dst.out, src.items, dict(src.splits, val=ids))
    sub.style, sub.off_prefill = dst.style, dst.off_prefill
    t0 = time.time()
    items, on_seqs, dropped, _ = build_rows(a, src, sub, b, "val", recs)
    if not items:
        fail("gpu_check: no usable val rows")
    off_rows = [M.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in items]
    on_rows = [M.TFRow(on_seqs[it["id"]], it["on_start"], it["n"]) for it in items]
    t1 = time.time()
    lo = label_pass(b, off_rows, a.op_topk, fw)
    t2 = time.time()
    ln = label_pass(b, on_rows, a.op_topk, fw)
    t3 = time.time()
    off_tok = np.concatenate([np.asarray(r_.seq[r_.start + 1:r_.start + 1 + r_.n]) for r_ in off_rows])
    ctl = K.control_ids(b.tokenizer, dst.style, dst.cfg["extra_stop_ids"]["off"])
    fork, agree, excl = OP.fork_agree(off_tok, ln["top1"], np.exp(ln["lp1"].astype(np.float64)), ctl, a.op_tau)
    n_items_full = len(src.splits["fit"])
    res["c3"] = dict(items=len(items), dropped=dropped, positions=int(len(off_tok)),
                     off_chosen_is_top1=float(np.mean(lo["top1"] == off_tok)),
                     off_mean_lp_chosen=float(np.mean(lo["lp_chosen"])), on_mean_p_top=float(np.mean(np.exp(ln["lp1"]))),
                     fork_rate=float(np.mean(fork)), agree_rate=float(np.mean(agree)),
                     off_pass_s=round(t2 - t1, 1), on_pass_s=round(t3 - t2, 1),
                     est_fit_label_passes_s=round((t3 - t1) * n_items_full / len(items), 1))
    # rev 3 (audit S1): the ON pass must be aligned too: ON's top-1 agrees with OFF's token at offset 0 far more often
    # than at offsets -1 / +1 (a shifted ON row would agree with a neighbour), and at least half the time
    sh = {}
    for o in (-1, 0, 1):
        hit, n_ = 0, 0
        for q, r_ in enumerate(off_rows):
            s0 = int(sum(x.n for x in off_rows[:q]))
            ot = off_tok[s0:s0 + r_.n]
            nt = ln["top1"][s0:s0 + r_.n]
            js = np.arange(max(0, -o), r_.n - max(0, o))
            hit += int(np.sum(nt[js] == ot[js + o]))
            n_ += len(js)
        sh[o] = hit / max(1, n_)
    res["c3"]["on_agree_by_offset"] = {str(o): round(v, 4) for o, v in sh.items()}
    on_ok = sh[0] >= 0.5 and sh[0] >= max(sh[-1], sh[1]) + 0.2
    res["c3"]["on_alignment_ok"] = bool(on_ok)
    ok_align = res["c3"]["off_chosen_is_top1"] >= 0.5 and res["c3"]["off_mean_lp_chosen"] > -2.0 and on_ok
    res["c3"]["alignment_ok"] = bool(ok_align)
    ok &= ok_align
    print(f"OP_GPU c3 {json.dumps(res['c3'])}", flush=True)
    # ---- c1: zero edits bit-exact; joint LP rows as rank-1 RidgeDelta == te_mlx.LPDelta (two band layers)
    rows = off_rows[:a.gc_rows]
    want = {q: np.arange(rows[q].n) for q in range(len(rows))}
    slot, n = {}, 0
    for q in range(len(rows)):
        for j in range(rows[q].n):
            slot[(q, j)] = n
            n += 1

    def st(edits):
        return np.array(RM.last_states(b, rows, want, slot, n, edits=edits, fw=fw).astype(mx.float32))
    F = int(b.layers[L].mlp.down_proj.weight.shape[1])
    band = K.jlens_band(nl)
    l1, l2 = band[0], band[-1]
    base = st(None)
    z = [(l1, RM.RidgeDelta(OM.lp_edit(np.zeros(D, np.float32), rng.normal(size=F).astype(np.float32)), 1.0, "down")),
         (l2, RM.RidgeDelta(dict(kind="dense", W=np.zeros((D, F), np.float32)), 1.0, "down"))]
    zero_ok = bool(np.array_equal(base, st(z)))
    u1, u2 = rng.normal(size=D).astype(np.float32), rng.normal(size=D).astype(np.float32)
    v1, v2 = (rng.normal(size=F) * 1e-3).astype(np.float32), (rng.normal(size=F) * 1e-3).astype(np.float32)
    lp = st([(l1, M.LPDelta(u1, v1, 0.5)), (l2, M.LPDelta(u2, v2, 0.5))])
    rd = st([(l1, RM.RidgeDelta(OM.lp_edit(u1, v1), 0.5, "down")), (l2, RM.RidgeDelta(OM.lp_edit(u2, v2), 0.5, "down"))])
    j_ok = bool(np.array_equal(lp, rd))
    moved = bool(not np.array_equal(lp, base))
    res["c1"] = dict(zero_bit_exact=zero_ok, joint_rank1_vs_lpdelta_bit_exact=j_ok, moves_states=moved, n_pos=n)
    ok &= zero_ok and j_ok and moved
    print(f"OP_GPU c1 {json.dumps(res['c1'])}", flush=True)
    # ---- c2: greedy generation
    gids = list(dst.splits["val"][:a.gc_gen_rows])
    cv = TS.convs(dst, gids, thinking_on=False)
    smp = SamplingConfig(max_new_tokens=a.gc_gen_tokens, seed=0, temperature=0.0, top_p=1.0, top_k=0)

    def gen(provs):
        sts = [Steering(l, M.GenEdit(provider=p, positions="generated")) for l, p in provs] or None
        for l, p in provs:
            if p.needs_tap:
                M.add_tap(b, l, p.tap)
        try:
            with TS.prompt_mode(b, False, dst.off_prefill):
                return [list(o.token_ids) for o in b.generate(cv, smp, steering=sts, row_keys=gids, show_progress=False)]
        finally:
            M.clear_taps(b)
    g0 = gen([])
    gz = gen([(l1, RM.RidgeDelta(OM.lp_edit(np.zeros(D, np.float32), np.ones(F, np.float32)), 1.0, "down"))])
    vb1, vb2 = (rng.normal(size=F) * 0.05).astype(np.float32), (rng.normal(size=F) * 0.05).astype(np.float32)
    glp = gen([(l1, M.LPDelta(u1, vb1, 1.0)), (l2, M.LPDelta(u2, vb2, 1.0))])
    grd = gen([(l1, RM.RidgeDelta(OM.lp_edit(u1, vb1), 1.0, "down")), (l2, RM.RidgeDelta(OM.lp_edit(u2, vb2), 1.0, "down"))])
    res["c2"] = dict(zero_identical=g0 == gz, joint_vs_lpdelta_identical=glp == grd, differs=glp != g0, rows=len(gids))
    ok &= (g0 == gz) and (glp == grd)
    print(f"OP_GPU c2 {json.dumps(res['c2'])}", flush=True)
    # ---- c4: data-generation throughput at the hard cap and batch (unedited), fit items; a nonce-named store so every
    # check really generates (a few KB per run under gens/opgc_*)
    fids = list(dst.splits["fit"][:a.gc_items])
    t0 = time.time()
    store = TS.run_arm(dst, f"gpucheck_{int(time.time())}", "opgc", fids, False,
                       dict(type="onpolicy_gpu_check"), None, (), cap=a.op_fit_cap, off_batch=a.op_gen_batch)
    dt = time.time() - t0
    gl = [len(store.records[(i, 0)]["token_ids"]) for i in fids]
    n_fv = len(src.splits["fit"]) + len(src.splits["val"])
    res["c4"] = dict(items=len(fids), wall_s=round(dt, 1), mean_tokens=float(np.mean(gl)),
                     cap_hit=int(sum(store.records[(i, 0)]["cap_hit"] for i in fids)),
                     est_round_gen_s=round(dt * n_fv / max(1, len(fids)), 1))
    print(f"OP_GPU c4 {json.dumps(res['c4'])}", flush=True)
    # ---- c5: memory / time probe replaying step_jlp's largest allocation (review must-fix 1) at tf_jlp's real size:
    # bf16 bits of every extracted position at every band layer (LP rows + 64 verification items x 32 sel positions),
    # the joint rows built block-wise in float32, PDHG's stacked matrix; model loaded
    nb = len(K.jlens_band(nl))
    n_ext = a.op_jlp_max_div + a.op_jlp_max_agree + 32 * a.op_jlp_verify_items
    Ab = [(rng.standard_normal((n_ext, F)) * 0.05).astype(np.float32).view(np.uint32) >> 16 for _ in range(nb)]
    Ab = [x.astype(np.uint16) for x in Ab]
    ccp = [rng.standard_normal(n_ext) for _ in range(nb)]
    di_ = np.arange(a.op_jlp_max_div)
    gi_ = np.arange(a.op_jlp_max_div, a.op_jlp_max_div + a.op_jlp_max_agree)
    Ad = OP.joint_rows(ccp, Ab, di_, np.float32)
    Ag = OP.joint_rows(ccp, Ab, gi_, np.float32)
    t0 = time.time()
    _, pinfo = K.pdhg(Ad, Ag, 1.0, 1.0, a.lp_C, iters=201, tol=0.0, backend=LM.backend_of(a))   # mlx_lp
    dt = time.time() - t0
    del Ad, Ag, Ab
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)
    mlx_peak = (b.peak_memory_mb() / 1024.0) if hasattr(b, "peak_memory_mb") and b.peak_memory_mb() else None
    res["c5"] = dict(rows=a.op_jlp_max_div + a.op_jlp_max_agree, n_extracted=n_ext, cols=nb * F, iters=201,
                     wall_s=round(dt, 1), est_full_solve_s=round(dt / 201 * a.pdhg_iters, 1), rss_peak_gb=round(rss, 2),
                     mlx_peak_gb=None if mlx_peak is None else round(mlx_peak, 2),
                     note="host RSS + MLX peak are reported separately; the queue also gates on memguard's peak")
    peak = max(x for x in (rss, mlx_peak or 0.0))
    mem_ok = peak <= a.gc_max_gb
    res["c5"]["mem_ok"] = bool(mem_ok)
    ok &= mem_ok
    print(f"OP_GPU c5 {json.dumps(res['c5'])}", flush=True)
    res["ok"] = bool(ok)
    print(f"OP_GPU_DONE ok={ok}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------- report
def _f(x, nd=3):
    return "NA" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def arm_row(arm: str, r: dict, data: str, solver: str) -> dict:
    sel = r.get("selection") or {}
    vo = sel.get("val_off") or {}
    pk = r.get("pick")
    vname = (pk or {}).get("name") or sel.get("best") or sel.get("best_over_budget")
    vp = next((v.get("val") for v in r.get("val", []) if v["name"] == vname), None) or {}
    t = r.get("test") or {}
    ts_, to, rec = t.get("summary") or {}, t.get("off") or {}, t.get("recovery") or {}
    return dict(arm=arm, data=data, solver=solver,
                pick=(pk or {}).get("name") or f"no edit (best val finalist: {vname})", val_acc=vp.get("acc"),
                val_off=vo.get("acc"), val_loop=vp.get("loop_rate"), val_cap=vp.get("cap_hit_rate"),
                val_tok=vp.get("mean_gen_tokens"), test_acc=ts_.get("acc") if pk else to.get("acc"),
                test_off=to.get("acc"), test_loop=ts_.get("loop_rate"), test_cap=ts_.get("cap_hit_rate"),
                test_tok=ts_.get("mean_gen_tokens"), R=rec.get("R"), R_lo=rec.get("lo"), R_hi=rec.get("hi"),
                beats_random=(t.get("vs_random") or {}).get("beats"),
                random_acc=[x["summary"]["acc"] for x in t.get("random", [])],
                random_baseline=t.get("random_baseline"))


def step_report(a, src, cctx, dst) -> dict:
    lines = [f"# onpolicy_edit {a.model} {os.path.basename(dst.out)}", "",
             "Each arm ran test ONCE for its own val pick (rows = [base] + finalists; base unless strictly better on "
             "val). Any 'best arm' must be chosen on VAL; test is never used to choose.", "",
             "| arm | data | solver | pick | val acc (off) | val loop / cap / mean tok | test acc (off) | "
             "test loop / cap / mean tok | R [95% CI] | beats random | random acc |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    table = []
    srcs = [("select_last", "op_ridge_last", "on-policy", "ridge (last layer)"),
            ("select_chain", "op_ridge_chain", "on-policy", "ridge (chain 7/11/15/19)"),
            ("tf_ridge_last", "tf_ridge_last", "teacher-forced", "ridge (last layer, matched settings)"),
            ("jlp_op", "op_jlp", "on-policy rows (u_l: TF DIM)", "joint J-lens LP"),
            ("jlp_tf", "tf_jlp", "teacher-forced", "joint J-lens LP")]
    js = {}
    for f, arm, data, solver in srcs:
        p = dst.p(f"{f}.json")
        if not os.path.exists(p):
            continue
        j = json.load(open(p))
        js[f] = j
        r = (j.get("arms") or {}).get(arm)
        if not r:
            continue
        row = arm_row(arm, r, data, solver)
        table.append(row)
        lines.append(f"| {arm} | {data} | {solver} | {row['pick']} | {_f(row['val_acc'])} ({_f(row['val_off'])}) | "
                     f"{_f(row['val_loop'])} / {_f(row['val_cap'])} / {_f(row['val_tok'], 0)} | "
                     f"{_f(row['test_acc'])} ({_f(row['test_off'])}) | {_f(row['test_loop'])} / {_f(row['test_cap'])} "
                     f"/ {_f(row['test_tok'], 0)} | {_f(row['R'])} [{_f(row['R_lo'])}, {_f(row['R_hi'])}] | "
                     f"{row['beats_random']}{TE.SR.tag(row)} | {', '.join(_f(x) for x in row['random_acc']) or '-'} |")
    lines += TE.SR.md_note(table)                 # shared_random: label + caveats under the table
    best = sorted([r for r in table if not str(r["pick"]).startswith("no edit") and r["val_acc"] is not None],
                  key=lambda r: (-r["val_acc"], r["arm"]))
    lines += ["", "Best arm chosen on VAL (test not consulted): " +
              (f"{best[0]['arm']} ({best[0]['pick']}, val {_f(best[0]['val_acc'])})" if best else "none (no arm "
                                                                                                   "picked an edit)")]
    # ---- rounds
    lines += ["", "## op_ridge rounds (round choice = own-generation val fork rate, lower is better; never test)", "",
              "| arm | round | current edit | screen tf_score (own round val) | tf_score on round-0 val | "
              "own-gen val fork rate | chosen |", "|---|---|---|---|---|---|---|"]
    rounds_tab = []
    for arm in RIDGE_ARMS:
        sj = js.get(f"select_{arm}")
        for r in range(a.op_rounds + 1):
            p = dst.p(f"ridge_{arm}_r{r}.json")
            if not os.path.exists(p):
                continue
            rj = json.load(open(p))
            cur = rj["current"]
            met = ((((sj or {}).get("rounds") or {}).get(str(r)) or {}).get("metric") or {}).get("fork_rate")
            rr = dict(arm=arm, round=r, current=cur["name"], tf_score=(cur.get("tf") or {}).get("tf_score"),
                      tf_score_r0val=(cur.get("tf_r0val") or cur.get("tf") or {}).get("tf_score"), fork_rate=met,
                      chosen=(sj or {}).get("round_choice") == r)
            rounds_tab.append(rr)
            lines.append(f"| {arm} | {r} | {rr['current']} | {_f(rr['tf_score'])} | {_f(rr['tf_score_r0val'])} | "
                         f"{_f(rr['fork_rate'], 4)} | {'yes' if rr['chosen'] else ''} |")
        if sj:
            lines.append(f"| {arm} | unedited | - | - | - | {_f(sj['unedited'].get('fork_rate'), 4)} | |")
    # ---- data stats
    lines += ["", "## On-policy data (all positions of the kept answers; forks: p_on(top) >= tau, top != OFF token)", "",
              "| data | split | items | dropped | positions | forks | fork rate | digit share of forks | "
              "first fork j=0 share | kept forks / agree |", "|---|---|---|---|---|---|---|---|---|---|"]
    dstats = []
    for f in sorted(os.listdir(dst.out)):
        if not (f.startswith("data_") and f.endswith(".json")) or f.endswith(".smoke.json"):
            continue
        dj = json.load(open(dst.p(f)))
        for sp, rec in dj.get("splits", {}).items():
            al = rec.get("all_positions") or {}
            kp = rec.get("kept") or {}
            dstats.append(dict(data=f[:-5], split=sp, **{k: al.get(k) for k in ("n_items", "n_positions", "n_fork",
                                                                                "fork_rate", "digit_share_of_forks")}))
            lines.append(f"| {f[:-5]} | {sp} | {al.get('n_items')} | {json.dumps(rec.get('dropped'))} | "
                         f"{al.get('n_positions')} | {al.get('n_fork')} | {_f(al.get('fork_rate'), 4)} | "
                         f"{_f(al.get('digit_share_of_forks'))} | {_f((al.get('first_fork_j') or {}).get('share_j0'))} "
                         f"| {kp.get('n_fork')} / {kp.get('n_agree')} |")
    # ---- J-lens accuracy (README C)
    lines += ["", "## J-lens accuracy (forward verification BEFORE re-solve; realised vs predicted margin change at fork "
              "/ change positions of the verification items)", "",
              "| arm | variant | delta | overall pearson | overall median ratio | overall slope | per layer median "
              "ratio (pearson) |", "|---|---|---|---|---|---|---|"]
    acc = []
    for f in ("jlp_op", "jlp_tf"):
        j = js.get(f)
        for x in (j or {}).get("jlens_accuracy", []):
            o = x["overall_fork"]
            per = ", ".join(f"L{l}: {_f(p['fork'].get('median_ratio'), 2)} ({_f(p['fork'].get('pearson'), 2)})"
                            for l, p in sorted(x["per_layer"].items(), key=lambda kv: int(kv[0])))
            acc.append(dict(arm=j["arm"], variant=x["variant"], dm=x["dm"], overall=o,
                            per_layer={l: p["fork"] for l, p in x["per_layer"].items()}))
            lines.append(f"| {j['arm']} | {x['variant']} | {x['dm']:g} | {_f(o.get('pearson'))} | "
                         f"{_f(o.get('median_ratio'))} | {_f(o.get('slope'))} | {per or '-'} |")
    # ---- data source x solver, with references (read only)
    # ---- matched comparison (a): op_ridge_last vs tf_ridge_last must share the solver settings (audit M2)
    sm_op = (js.get("select_last") or {}).get("settings_match")
    sm_tf = (js.get("tf_ridge_last") or {}).get("settings_match")
    match = None if sm_op is None or sm_tf is None else (sm_op == sm_tf)
    op_d0 = None
    p0 = dst.p("data_base_r0.json")
    if os.path.exists(p0):
        k0 = (json.load(open(p0))["splits"].get("fit") or {}).get("kept") or {}
        op_d0 = (k0.get("n_fork"), k0.get("n_positions"))
    tfj = js.get("tf_ridge_last") or {}
    lines += ["", f"op_ridge_last vs tf_ridge_last solver settings: "
              f"{'MATCHED' if match else ('MISMATCHED' if match is False else 'not both run')}"
              + ("" if match is not False else f" (op {sm_op} vs tf {sm_tf})"),
              f"Fit fork / change counts (data-size confound, audit S7): on-policy round 0 kept forks / positions "
              f"{op_d0}; teacher-forced cache fit sel changes / positions {(tfj.get('n_fit_forks'), tfj.get('n_fit_positions'))}"
              f" (all cache change positions: {tfj.get('cache_n_div')}). op_jlp / tf_jlp LP rows are capped at "
              f"{a.op_jlp_max_div} / {a.op_jlp_max_agree} each.",
              "op_jlp: the LP ROWS are on-policy; u_l is think_edit's teacher-forced DIM for both jlp arms (audit N4)."]
    lines += ["", "## Data source x solver (test acc of each arm's VAL pick; 'off' = no edit picked)", "",
              "| data \\ solver | ridge | joint J-lens LP | per-layer J-lens LP (E3, reference) |", "|---|---|---|---|"]

    def cell(arm):
        r = next((x for x in table if x["arm"] == arm), None)
        if r is None:
            return "not run"
        return f"{_f(r['test_acc'])} ({'off' if str(r['pick']).startswith('no edit') else r['pick']})"
    refs = {}
    e3p = cctx.p("e3.json")
    if os.path.exists(e3p):
        e3 = json.load(open(e3p))
        refs["e3"] = {v: dict(pick=(vr.get("pick") or {}).get("name"), test_acc=((vr.get("test") or {}).get("summary")
                                                                                or (vr.get("test") or {}).get("off")
                                                                                or {}).get("acc"))
                      for v, vr in (e3.get("variants") or {}).items()}
    rdir_ = RE.rdir(a, src)
    for st_ in ("ridge_b", "ridge_a"):
        p = os.path.join(rdir_, f"{st_}.json")
        if os.path.exists(p):
            j = json.load(open(p))
            for arm, r in (j.get("arms") or {}).items():
                t = r.get("test") or {}
                refs.setdefault("ridge_edit", {})[arm] = dict(pick=(r.get("pick") or {}).get("name"),
                                                              test_acc=((t.get("summary") or t.get("off") or {})
                                                                        .get("acc")))
    e3c = "; ".join(f"{v}: {_f(x['test_acc'])} ({x['pick'] or 'off'})" for v, x in (refs.get("e3") or {}).items()) \
        or "not available"
    rec_ = "; ".join(f"{k}: {_f(x['test_acc'])} ({x['pick'] or 'off'})" for k, x in (refs.get("ridge_edit") or
                                                                                    {}).items()) or "not available"
    lines.append(f"| on-policy | last: {cell('op_ridge_last')}; chain: {cell('op_ridge_chain')} | {cell('op_jlp')} | "
                 "not run |")
    lines.append(f"| teacher-forced | tf_ridge_last (matched): {cell('tf_ridge_last')}; ridge_edit (reference, its own "
                 f"settings): {rec_} | {cell('tf_jlp')} | {e3c} |")
    comp = {}
    lines += ["", "| result | GPU-h | held GPU-h |", "|---|---|---|"]
    for f in sorted(os.listdir(dst.out)):
        if f.endswith(".json") and not f.endswith(".smoke.json") and f not in ("summary.json", "pair_config.json"):
            j = json.load(open(dst.p(f)))
            t = (j.get("compute") or {}).get("totals")
            if t:
                comp[f[:-5]] = t
                lines.append(f"| {f[:-5]} | {t['gpu_h']:.3f} | {t['held_gpu_h']:.3f} |")
    out = dict(table=table, rounds=rounds_tab, settings_matched=match, fork_counts=dict(op_r0=op_d0,
               tf=(tfj.get("n_fit_forks"), tfj.get("n_fit_positions"))), data=dstats, jlens_accuracy=acc, references=refs, compute=comp,
               best_arm_on_val=(best[0]["arm"] if best else None))
    K.write_json(dst.p("summary.json"), out)
    with open(dst.p("summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return out


# --------------------------------------------------------------------------------------------------------- main
STEP_FN = dict(gpu_check=step_gpu_check, data=step_data, ridge=step_ridge, ridge_select=step_ridge_select,
               tf_ridge=step_tf_ridge,
               jlp=step_jlp)


def input_fingerprint(a, dst, cctx) -> dict:
    """What a step reads besides its arguments (content hashes): a rerun with the same settings but different inputs
    (e.g. a refit current edit) is NOT treated as finished."""
    sfx = getattr(dst, "sfx", "")

    def jhash(p):
        if not os.path.exists(p):
            return None
        j = json.load(open(p))
        return j.get("settings_hash"), j.get("input_hash")
    if a.step == "data":
        if a.op_round == 0:
            return dict(edit="none")
        p = current_path(dst, a.op_arm, a.op_round - 1)
        return dict(edit=edit_hash(load_current(p)) if os.path.exists(p) else "missing")
    if a.step == "ridge":
        qs = range(0, a.op_round + 1)
        return dict(data=[jhash(data_json_path(dst, a.op_arm if q else "base", q, sfx)) for q in qs])
    if a.step == "ridge_select":
        return dict(data=[jhash(data_json_path(dst, a.op_arm if q else "base", q, sfx)) for q in range(a.op_rounds + 2)],
                    ridge=[jhash(dst.p(f"ridge_{a.op_arm}_r{q}{sfx}.json")) for q in range(a.op_rounds + 1)])
    if a.step == "tf_ridge":
        return dict(cache=K.cfg_hash(json.load(open(cctx.p("cache.json")))) if os.path.exists(cctx.p("cache.json"))
                    else None)
    if a.step == "jlp":
        fsha = lambda p: K.file_sha256(p) if p and os.path.exists(p) else None          # noqa: E731
        out = dict(jlens=fsha(a.jlens), sums=fsha(cctx.p("cache", "fit", "sums.npz")),
                   e2=fsha(cctx.p("cache", "fit", "e2.npz")), e2_json=fsha(cctx.p("e2.json")))
        if a.op_arm == "op":
            out["data"] = jhash(data_json_path(dst, "base", 0, sfx))
        else:
            out["cache"] = K.cfg_hash(json.load(open(cctx.p("cache.json")))) if os.path.exists(cctx.p("cache.json")) \
                else None
        return out
    return {}


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    check_args(a)
    RE.keys_of(a)
    src = TE.load_src(a)
    samp = TE.check_sampling(a, src)
    TE.loop_gate_cfg(a)
    cctx = TS.Ctx(a, src.cfg, TE.te_dir(a, src), src.items, src.splits)       # think_edit dir: read only
    d = odir(a, src)
    if os.path.abspath(d) in (os.path.abspath(cctx.out), os.path.abspath(RE.rdir(a, src))):
        fail("--op-out-root must differ from think_edit's and ridge_edit's dirs (read only)")
    dst = TS.Ctx(a, src.cfg, d, src.items, src.splits)
    dst.sampling_preflight = samp
    dst.sfx = ".smoke" if a.ridge_screen_only else ""
    os.makedirs(d, exist_ok=True)
    C.check_or_init_config(os.path.join(d, "pair_config.json"), TS.gen_config(src.cfg))
    if a.step == "report":
        step_report(a, src, cctx, dst)
        print("ONPOLICY_EDIT_DONE report", flush=True)
        return 0
    if a.step == "jlp":
        RE.check_cache(a, src, cctx, [])                # think_edit's cache: DIM sums, e2 subset, tf data
    sfx = dst.sfx if a.step != "gpu_check" else ""
    name = result_name(a)
    settings = step_settings(a, a.step)
    inp = input_fingerprint(a, dst, cctx)
    h = K.cfg_hash(settings)
    ih = K.cfg_hash(inp)
    out_p = dst.p(f"{name}{sfx}.json")
    if os.path.exists(out_p):
        old = json.load(open(out_p))
        if old.get("complete") and old.get("settings_hash") == h and old.get("input_hash") == ih and \
                a.step != "gpu_check":                  # the GPU check always measures (the queue gates on its peak)
            print(f"OP_RESUME {name} complete (settings {h}, inputs {ih}); no model loaded", flush=True)
            print(f"ONPOLICY_EDIT_DONE {name}", flush=True)
            return 0
    led = K.Ledger(dst.p("ledgers", f"{name}{sfx}.jsonl"), tag=h + ih)
    with led.stage(f"{name}.model_load", "gpu"):
        b = TE.get_backend(dst, backend)
    t0 = time.time()
    res = STEP_FN[a.step](a, src, cctx, dst, b, led)
    res.update(step=a.step, name=name, complete=True, settings_hash=h, input_hash=ih, inputs=inp, settings=settings,
               compute=led.to_json(), wall_s=round(time.time() - t0, 1),
               peak_mb=(b.peak_memory_mb() if hasattr(b, "peak_memory_mb") else None))
    K.write_json(out_p, res)
    t = res["compute"]["totals"]
    print(f"OP_COMPUTE {a.model} {os.path.basename(d)} {name} gpu_h={t['gpu_h']:.3f} held_gpu_h={t['held_gpu_h']:.3f} "
          f"peak_mb={res['peak_mb']}", flush=True)
    if a.step == "gpu_check" and not res.get("ok"):
        print("ONPOLICY_EDIT_FAIL gpu_check not ok (see OP_GPU lines)", flush=True)
        return 1
    print(f"ONPOLICY_EDIT_DONE {name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
