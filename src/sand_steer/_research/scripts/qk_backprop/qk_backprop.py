"""qk_backprop: follow-ups item 5b, learned low-rank attention weight deltas (frozen backbone, gradients; user
approval 2026-12-02 for this item, own code, no PEFT framework). Spec: research-notes/research/vqk_vet.md
B3 ("item 5b") + the coordinator's brief; README in research-notes/patches/qk_backprop/.

Runs AFTER think_followups (it reads, never writes, the follow-ups out dir: item3.json / item3d.json for the layer
sets, positions policy and push init, item5.json for the comparison rows and the training settings, and the extra
fit deltas of item 3d). Own out-root: outputs/qk_backprop/<model>/gsm8k/.

Everything is item 5's (think_followups.item_5) except the parameters:
  loss       teacher-forced CE toward the thinking-ON token at divergent positions + lam KL(steered || in-batch
             unsteered) at agreeing positions; up to 16 + 16 positions per item, control tokens excluded (same
             te_core label / sampling code and seed, so the same positions as item 5)
  data       the FIT split, item 5's labels (one unsteered teacher-forced pass)
  layers     item 5's two sets: top3 = 3(c)'s layers, equi = 3(d)'s layers (optional --qk-extra-layers set "custom"
             for the delta-only arms; the memo's lens layers 22,23,24 are NOT the default, see README)
  positions  item 5's policy (item 3's): deltas and pushes share the per-position weights
  optimiser  AMSGrad (0.9, 0.98), global-norm clip 10, item 5's lr 1e-2 for pushes, --qk-lr (default 1e-3) for the
             delta factors (README: per-element factors at 1e-2 overshoot), 200 steps, lam in {1, 10}
  selection  checkpoints every 25 steps scored by the val teacher-forced score; per lam the best checkpoint is a
             finalist; selection gate over the finalists' val generations per (set, arm) + the general no-steering fallback;
             the pick runs once on test (300). Test never feeds a choice.
Arms (memo B3):  qk        rank-r dW_q, dW_k (B = 0 init: step 0 == nosteer)
                 qkvo      + dW_v, dW_o
                 qkvo_push qkvo + item 5's pushes trained jointly from item 5's init (step 0 == item 5's start),
                           isolating the value added by the weight deltas over item 5
Random controls (PROPOSAL, off by default; item 5 has none): --qk-random-test N matched-norm random low-rank deltas
per pick on test (same layers / projections / positions; pushes kept), CI-based beats-random.

    python scripts/qk_backprop/qk_backprop.py --item 5b --model qwen3-1.7b --task gsm8k \\
        --fit-data data/think/gsm8k/train.jsonl --test-data data/think/gsm8k/test.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
for _p in ("think", "think_edit", "think_followups"):
    sys.path.insert(0, os.path.join(SCRIPTS, _p))
sys.path.insert(0, HERE)
import think_core as C          # noqa: E402
import think_steer as TS        # noqa: E402
import think_edit as TE         # noqa: E402
import te_core as K             # noqa: E402
import fu_core as F             # noqa: E402
import think_followups as FU    # noqa: E402

QK_VERSION = 1
QK_ITEMS = ("5b", "report")
ARMS = ("qk", "qkvo", "qkvo_push")
ARM_PROJS = {"qk": ("q", "k"), "qkvo": ("q", "k", "v", "o"), "qkvo_push": ("q", "k", "v", "o")}
FU_NEEDS = ("3", "3d", "5")
# item 5's training protocol: must equal item5.json's settings (else QK_FAIL; --qk-allow-settings-diff overrides)
SAME_AS_ITEM5 = ("train_steps", "train_lr", "train_lams", "train_eval_every", "train_max_div", "train_max_agree",
                 "train_min_agree", "train_seed", "tf_max_answer", "policy", "model", "task", "smoke_items",
                 "extra_val_items", "loop_gate_at", "loop_gate_n", "loop_gate_min_repeats", "gate_confirm_max")
QK_RUNTIME = ("qk_mem_limit_gb",)
# settings that never change a trained checkpoint (review rev 1, S3): excluded from the checkpoint key
NOT_TRAINING = ("item", "qk_random_test", "qk_arms", "qk_sets", "qk_extra_layers", "qk_tag", "qk_out_root",
                "qk_allow_settings_diff", "n_random_test", "fu_tag", "fu_out_root")
# runtime keys that DO change training batches or the checkpoint score (review rev 1, S4): in the checkpoint key
TRAIN_RUNTIME = ("train_tok_budget", "train_max_rows", "tok_budget", "max_rows")


def train_key_settings(a, settings: dict) -> dict:
    out = {k: v for k, v in settings.items() if k not in NOT_TRAINING}
    out.update({k: getattr(a, k, None) for k in TRAIN_RUNTIME})
    return out


def fail(msg: str):
    raise SystemExit(f"QK_FAIL {msg}")


def build_parser() -> argparse.ArgumentParser:
    ap = FU.build_parser()                    # think_steer's pair arguments + think_followups' (item 5's) arguments
    ap.description = __doc__
    for act in ap._actions:
        if act.dest == "item":
            act.required, act.choices, act.default = False, QK_ITEMS, "5b"
    g = ap.add_argument_group("qk_backprop (item 5b)")
    g.add_argument("--qk-out-root", default="outputs/qk_backprop")
    g.add_argument("--qk-tag", default="")
    g.add_argument("--qk-arms", default="qk,qkvo,qkvo_push")
    g.add_argument("--qk-sets", default="top3,equi", help="item 5's layer sets (top3 = 3(c), equi = 3(d))")
    g.add_argument("--qk-extra-layers", default="",
                   help="optional extra set 'custom' (comma layers, e.g. the memo's 22,23,24) for the delta-only arms")
    g.add_argument("--qk-rank", type=int, default=8)
    g.add_argument("--qk-lr", type=float, default=1e-3, help="AMSGrad lr of the delta factors (pushes: --train-lr)")
    g.add_argument("--qk-init-std", type=float, default=0.0, help="std of A (0 = 1/sqrt(in_features)); B = 0")
    g.add_argument("--qk-init-seed", type=int, default=0)
    g.add_argument("--qk-mem-limit-gb", type=float, default=10.5, help="stop loudly above this training peak (0 = off)")
    g.add_argument("--qk-random-test", type=int, default=0,
                   help="PROPOSAL (off): matched-norm random low-rank delta controls per pick on test")
    g.add_argument("--qk-allow-settings-diff", action="store_true",
                   help="run although item 5's training settings differ (README: comparison no longer clean)")
    return ap


def qk_settings(a, deps: Dict[str, str]) -> dict:
    skip = set(FU.RUNTIME_KEYS) | set(QK_RUNTIME)
    keys = sorted(k for k in vars(a) if k not in skip and not k.startswith("length_"))
    return dict(qk_version=QK_VERSION, item=a.item, deps=deps, **{k: getattr(a, k) for k in keys})


# --------------------------------------------------------------------------------------------------------- runner
class QKRun(FU.Run):
    """think_followups' Run with: items read from the follow-ups dir (read only), attention-delta configs (conf
    "attn" + one carrier entry per edited layer: alpha 0, so no push, vec = the layer's factors for the content
    hash), generation with the deltas installed, teacher-forced scores with the deltas."""

    def __init__(self, a, src, dst, fu_dir: str, backend=None):
        super().__init__(a, src, dst, backend)
        self.fu_dir = fu_dir
        self.attn: Dict[str, dict] = {}            # state sha -> numpy state (A / B factors, optional U / r)
        self._tf_loaded = False
        self.train_hash: Optional[str] = None

    # ---------------------------------------------------------------- follow-ups outputs (read only)
    def fu_p(self, *parts) -> str:
        return os.path.join(self.fu_dir, *parts)

    def load_item(self, k: str) -> dict:
        p = self.fu_p(f"item{k}.json")
        if not os.path.exists(p):
            fail(f"think_followups item {k} has not run ({p})")
        r = json.load(open(p))
        if not r.get("complete"):
            fail(f"think_followups item {k} incomplete ({p})")
        return r

    def deltas(self, l: int) -> dict:
        z = np.load(self.src.p("deltas_fit.npz"), allow_pickle=False)
        if f"d_{l}" in z.files:
            return dict(d=z[f"d_{l}"], hn=z[f"hoff_norm_{l}"])
        p = self.fu_p("deltas_extra_fit.npz")              # item 3d's extraction (follow-ups dir, read only)
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            if f"d_{l}" in z.files:
                return dict(d=z[f"d_{l}"], hn=z[f"hoff_norm_{l}"])
        fail(f"no fit delta at layer {l} (pair: odd layers; think_followups item 3d: the equidistant ones)")

    # ---------------------------------------------------------------- configs
    def attn_conf(self, policy, decay, family, arm: str, state: dict, push_entries=()) -> dict:
        """conf = item 5's push entries (alpha 1, learned vectors) + one carrier entry per delta layer (alpha 0, vec
        = that layer's factors) + conf["attn"] (the state's content hash; factors in self.attn)."""
        import qk_mlx as QM
        sha = QM.state_sha(state)
        self.attn[sha] = state
        ent = [dict(layer=int(l), vec=v, strength=s, alpha=float(al)) for l, v, s, al in push_entries
               if float(al) != 0.0]
        for lk in sorted(state["A"], key=lambda s: int(s[1:])):
            flat = np.concatenate([np.asarray(state[part][lk][p], np.float32).ravel()
                                   for part in ("A", "B") for p in sorted(state["A"][lk])])
            vid = f"attn:{F.vec_sha(flat)}"
            self.vecs[vid] = flat
            ent.append(dict(layer=int(lk[1:]), vec=vid, strength=arm, alpha=0.0))
        out = dict(policy=policy, entries=sorted(ent, key=lambda e: (e["layer"], e["vec"])))
        if policy == "fading":
            out.update(decay=decay, family=family)
        if policy == "pw":
            out.update(buckets=decay)
        out["attn"] = dict(sha=sha, arm=arm, rank=int(self.a.qk_rank),
                           layers=sorted(int(lk[1:]) for lk in state["A"]),
                           projs=sorted({p for d in state["A"].values() for p in d}))
        return out

    @staticmethod
    def label(conf: dict) -> str:
        """Run.label + the delta arm and state hash (lam finalists share layers and policy)."""
        base = FU.Run.label(conf)
        at = conf.get("attn")
        return base if not at else f"{base}|{at['arm']}#{at['sha'][:6]}"

    def _sites(self, conf: dict, mode: str):
        import qk_mlx as QM
        at = conf.get("attn")
        if not at:
            return {}
        st = self.attn.get(at["sha"])
        if st is None:
            fail(f"attention state {at['sha']} not in memory (configs are built from checkpoints in this process)")
        wfn = QM.weight_fn(conf["policy"], conf.get("decay") if conf["policy"] != "pw" else None,
                           conf.get("family", "linear"), conf.get("buckets"))
        return QM.sites_from_state(st, wfn=wfn, mode=mode)

    # ---------------------------------------------------------------- generation: deltas installed while generating
    def steering(self, conf: dict):
        import qk_mlx as QM
        inner = super().steering(conf)
        if not conf.get("attn"):
            return inner

        def f(rows):
            b = getattr(self.dst, "b", None) or self.b()
            if getattr(self, "_gen_sites", None) is None:
                self._gen_sites = (b, self._sites(conf, "gen"))
                QM.install(b, self._gen_sites[1])
            return inner(rows)
        return f

    def gen(self, split: str, conf: dict, order: int = 0, batch: Optional[int] = None, why: str = "") -> dict:
        import qk_mlx as QM
        self._gen_sites = None
        try:
            return super().gen(split, conf, order=order, batch=batch, why=why)
        finally:
            if getattr(self, "_gen_sites", None) is not None:
                b, sites = self._gen_sites
                QM.uninstall(b, list(sites))
            self._gen_sites = None

    # ---------------------------------------------------------------- teacher forcing with deltas
    def tf_score(self, split: str, conf: dict) -> np.ndarray:
        """Run.tf_score's key and cache; misses computed by qk_mlx.tf_scores_attn (deltas + pushes). The follow-ups
        tf_scores.jsonl is READ (same key = same content) but never written."""
        import fu_mlx as FM
        import qk_mlx as QM
        items, rows, _ = self.tf_rows(split)
        key = F.chash(dict(split=split, conf=self.ident(conf), ids=[it["id"] for it in items],
                           max_answer=self.a.tf_max_answer, tok_budget=self.a.tok_budget, max_rows=self.a.max_rows))
        if not self._tf_loaded:
            self._tf_loaded = True
            for p in (self.fu_p("tf_scores.jsonl"), self.dst.p("tf_scores.jsonl")):
                if os.path.exists(p):
                    for line in open(p):
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        self._tf_cache[r["key"]] = np.asarray(r["scores"], float)
        if key in self._tf_cache:
            return self._tf_cache[key]
        b = self.b()
        t0 = time.time()
        sched = self.sched(conf) if conf["entries"] else F.schedule("answer_start")
        ent = [(e["layer"], self.vecs[e["vec"]], e["alpha"]) for e in conf["entries"]]
        pad = getattr(b.tokenizer, "pad_token_id", None) or 0
        sites = self._sites(conf, "tf")
        if sites:
            sc = QM.tf_scores_attn(b, rows, ent, sites, sched, self.a.tok_budget, self.a.max_rows, pad)
        else:
            sc = FM.tf_scores(b, rows, ent, sched, self.a.tok_budget, self.a.max_rows, pad)
        if self.led is not None:
            self.led.add(f"tf.{split}", time.time() - t0, "gpu", n_rows=len(rows), label=self.label(conf))
        self._tf_cache[key] = sc
        with open(self.dst.p("tf_scores.jsonl"), "a") as f:
            f.write(json.dumps(dict(key=key, split=split, label=self.label(conf), scores=[float(x) for x in sc])) + "\n")
        return sc

    # ---------------------------------------------------------------- random controls (PROPOSAL)
    def random_block_attn(self, conf: dict, acc_pick: np.ndarray, push_entries) -> dict:
        import qk_mlx as QM
        if FU.SR.is_shared(self.a):        # shared_random: no per-pick controls; the shared random baseline
            sb = FU.SR.block(self.a, self.src, acc_pick, self.ids("test"), self.ns, self.cm, self.src.cfg["n_boot"])
            return dict(rows=[], vs_random=sb["vs_random"], random_baseline="shared",
                        shared_random=sb["shared_random"], shared=sb["random"])
        st = self.attn[conf["attn"]["sha"]]
        rows, accs = [], []
        for k in range(self.a.qk_random_test):
            rs = QM.random_like(st, self.a.random_seed + 7919 * (k + 1))
            rc = self.attn_conf(conf["policy"], conf.get("decay") if conf["policy"] != "pw" else conf.get("buckets"),
                                conf.get("family", "linear"), conf["attn"]["arm"] + f"_rand{k}", rs, push_entries)
            g = self.gen("test", rc, batch=self.persisted(),
                         why="random low-rank control: persisted batch (no val run of its own)")
            rows.append(dict(g["row"], rel_norm_matched=True))
            accs.append(g["acc"])
        return dict(rows=rows, vs_random=FU.SR.vs_random(acc_pick, accs, self.src.cfg["n_boot"]),
                    note="PROPOSAL: matched-norm (||B A||_F per layer and projection) random low-rank deltas")


# ------------------------------------------------------------------------------------------------------- item 5b
def check_item5_settings(run: QKRun, i5: dict) -> dict:
    s5 = i5.get("settings", {})
    a = run.a
    diff = {k: dict(item5=s5.get(k), ours=getattr(a, k, None)) for k in SAME_AS_ITEM5
            if json.loads(json.dumps(s5.get(k), default=str)) != json.loads(json.dumps(getattr(a, k, None), default=str))}
    if diff and not a.qk_allow_settings_diff:
        fail(f"item 5's training settings differ from ours: {diff} (same protocol as item 5 is the design; "
             "--qk-allow-settings-diff to run anyway)")
    if diff:
        print(f"QK_WARN item 5 settings differ (allowed): {diff}", flush=True)
    return diff


def item_5b(run: QKRun) -> dict:
    import fu_mlx as FM
    import qk_mlx as QM
    a = run.a
    i3, i3d, i5 = run.load_item("3"), run.load_item("3d"), run.load_item("5")
    diff = check_item5_settings(run, i5)
    p = i3["policy"]
    policy, decay, family = p["policy"], p["decay"], p["family"]
    if i5.get("policy") != p:
        fail(f"item 5's policy {i5.get('policy')} != item 3's {p}")
    if TS.model_family(a.model) != "qwen3" and not a.allow_item5_model:
        fail(f"item 5b edits qwen3 attention projections; verified for the qwen3 family only (got {a.model})")
    arms = [x for x in a.qk_arms.split(",") if x]
    bad = sorted(set(arms) - set(ARMS))
    if bad:
        fail(f"unknown arms {bad} (known {ARMS})")
    b = run.b()
    pad = getattr(b.tokenizer, "pad_token_id", None) or 0
    sched = run.sched(policy, decay, family)
    # ---- training data: item 5's code, line for line (same labels, positions, seed)
    items, rows, excl = run.tf_rows("fit")
    ctl = K.control_ids(b.tokenizer, run.dst.style, run.src.cfg["extra_stop_ids"]["off"])
    top1, _ = FM.base_labels(b, rows, a.tok_budget, a.max_rows, pad)
    sel = {}
    for i, (it, rw) in enumerate(zip(items, rows)):
        tg = np.asarray(rw.seq[rw.start + 1:rw.start + 1 + rw.n], np.int64)
        dv, ag, _ = K.label_masks(tg, top1[i], ctl)
        sel[i] = K.sample_positions(dv, ag, K.item_rng(a.train_seed, it["id"]), a.train_max_div, a.train_max_agree,
                                    a.train_min_agree)
    data = [FM.TrainRow(rw, sel[i][0], sel[i][1]) for i, rw in enumerate(rows)]
    n_div = int(sum(len(d.div_j) for d in data))
    n_agr = int(sum(len(d.agr_j) for d in data))
    if (n_div, n_agr) != (i5.get("n_div"), i5.get("n_agree")):
        print(f"QK_WARN training positions differ from item 5's: div {n_div} vs {i5.get('n_div')}, agree {n_agr} vs "
              f"{i5.get('n_agree')} (bf16 label noise across batch shapes?)", flush=True)
    base = run.base_row("val")
    res = dict(policy=p, fit_rows=len(rows), fit_excluded=excl, n_div=n_div, n_agree=n_agr,
               item5_positions=dict(n_div=i5.get("n_div"), n_agree=i5.get("n_agree")), item5_settings_diff=diff,
               arms=arms, rank=a.qk_rank, qk_lr=a.qk_lr, train_lr=a.train_lr, sets={})
    all_sets = {"top3": (i3["c"]["layers"], i3["c"]["grid"], i3["c"]["pick_state"]),
                "equi": (i3d["d"]["layers"], i3d["d"]["grid"], i3d["d"]["pick_state"])}
    names = [x for x in a.qk_sets.split(",") if x]
    bad = sorted(set(names) - set(all_sets))
    if bad:
        fail(f"unknown layer sets {bad} (known {sorted(all_sets)})")
    sets = {k: all_sets[k] for k in names}
    if a.qk_extra_layers:
        sets["custom"] = (FU._ints(a.qk_extra_layers), None, None)
    for name, (layers, grid, state) in sets.items():
        layers = [int(l) for l in layers]
        sres = dict(layers=layers, arms={}, item5_reference=(i5.get("sets", {}).get(name) or {}).get("pick"))
        push = None
        if grid is not None:
            for l in layers:
                run.mean_vec(l)
            hn = [run.hn[l] for l in layers]
            U0 = np.stack([run.vecs[run.mean_vec(l)] for l in layers])
            r0 = np.asarray([run.rel(l, grid[q][state[q]]) if grid[q][state[q]] != 0 else 0.0
                             for q, l in enumerate(layers)], np.float32)
            push = (U0, r0, hn)
            sres["r0"] = [float(x) for x in r0]

        def push_entries(st, layers=layers, push=push):
            if "U" not in st:
                return []
            ent = []
            for q, l in enumerate(layers):
                vec = (float(st["r"][q]) * push[2][q] * (st["U"][q] / np.linalg.norm(st["U"][q]))).astype(np.float32)
                if float(st["r"][q]) == 0.0:
                    continue
                vid = f"learned:{F.vec_sha(vec)}"
                run.vecs[vid] = vec
                ent.append((l, vid, "learned", 1.0))
            return ent

        def to_conf(st, arm):
            return run.attn_conf(policy, decay if policy != "pw" else p.get("buckets"), family, arm, st,
                                 push_entries(st))

        for arm in arms:
            if arm == "qkvo_push" and push is None:
                print(f"QK_SKIP set {name} arm {arm}: no item-5 pushes for a custom layer set", flush=True)
                continue
            fin_rows, runs = [], {}
            for lam in FU._floats(a.train_lams):
                tag = f"{name}_{arm}_lam{lam:g}"
                key = F.chash(dict(settings=run.train_hash, set=name, arm=arm, lam=lam, layers=layers,
                                   r0=None if push is None else [float(x) for x in push[1]],
                                   U0=None if push is None else F.vec_sha(push[0])))
                ck = run.dst.p("learned", f"{tag}_{key}.npz")
                if os.path.exists(ck):
                    z = np.load(ck, allow_pickle=False)
                    tr = dict(best=dict(state=QM.unflat_state({k: z[k] for k in z.files}), step=int(z["step"]),
                                        tf_score=float(z["tf_score"])),
                              history=json.loads(str(z["history"])), peak_gb=float(z["peak_gb"]))
                    print(f"QK_RESUME checkpoint {os.path.relpath(ck, run.dst.out)}", flush=True)
                else:
                    def eval_fn(st, arm=arm):
                        return dict(tf_score=float(run.tf_score("val", to_conf(st, arm)).mean()))
                    t0 = time.time()
                    try:
                        tr = QM.train_attn(b, data, layers, ARM_PROJS[arm], a.qk_rank, sched, lam, a.train_steps,
                                           a.train_lr, a.qk_lr, a.train_tok_budget, a.train_max_rows, a.train_seed,
                                           eval_fn, a.train_eval_every, pad,
                                           push=push if arm == "qkvo_push" else None, init_seed=a.qk_init_seed,
                                           init_std=a.qk_init_std, mem_limit_gb=a.qk_mem_limit_gb)
                    except QM.MemLimit as e:
                        fail(str(e))
                    if run.led is not None:
                        run.led.add(f"train.{tag}", time.time() - t0, "gpu", steps=a.train_steps)
                    if tr["best"] is None:
                        fail(f"train {tag}: no checkpoint scored")
                    os.makedirs(os.path.dirname(ck), exist_ok=True)
                    np.savez(ck + ".tmp.npz", step=tr["best"]["step"], tf_score=tr["best"]["tf_score"],
                             history=json.dumps(tr["history"], default=str), peak_gb=tr["peak_gb"],
                             **QM.flat_state(tr["best"]["state"]))
                    os.replace(ck + ".tmp.npz", ck)
                c = to_conf(tr["best"]["state"], arm)
                g = run.gen("val", c, order=len(fin_rows))
                last = tr["history"][-1] if tr["history"] else {}
                best_h = next((h for h in tr["history"] if h["step"] == tr["best"]["step"]), {})
                fin_rows.append(dict(g["row"], lam=lam, step=tr["best"]["step"], tf_score=tr["best"]["tf_score"],
                                     rel_norm=best_h.get("rel_norm"), r=best_h.get("r")))
                runs[tag] = dict(history=tr["history"], best_step=tr["best"]["step"], peak_gb=tr["peak_gb"],
                                 train_tok_budget=a.train_tok_budget, train_max_rows=a.train_max_rows,
                                 final_step=last.get("step"), checkpoint=os.path.relpath(ck, run.dst.out))
            pick, info = F.select_gate(fin_rows, base, run.ratio)
            rep = run.settle(f"item5b_{name}_{arm}", fin_rows, pick, base, reason=info["reason"])
            if pick is not None:
                chosen = pick
            else:                    # settle's general no-steering fallback: its best within-cutoff row (same rule)
                ok = sorted([r for r in fin_rows if F.gate_ok(r, base, run.ratio)], key=F.rank_key)
                chosen = ok[0] if ok else None
            if (a.qk_random_test or FU.SR.is_shared(a)) and chosen is not None and rep.get("test") \
                    and not rep.get("base"):     # shared_random: pick vs the shared random baseline (no generation)
                conf = chosen["conf"]
                st = run.attn[conf["attn"]["sha"]]
                tacc = run.gen("test", conf)["acc"]
                rep["random"] = run.random_block_attn(conf, tacc, push_entries(st))
            sres["arms"][arm] = dict(projs=list(ARM_PROJS[arm]), runs=runs, rows=fin_rows, gate=info, pick=rep)
        res["sets"][name] = sres
    return res


# ------------------------------------------------------------------------------------------------------- report
def report(run: QKRun) -> dict:
    p = run.dst.p("item5b.json")
    if not os.path.exists(p):
        fail(f"item 5b has not run ({p})")
    r = json.load(open(p))
    rows = []
    for name, s in r.get("sets", {}).items():
        ref = s.get("item5_reference")
        cands = ([(f"5 {name} (item 5, pushes only; reference)", ref)] if ref else []) + \
            [(f"5b {name} {arm}", x["pick"]) for arm, x in s.get("arms", {}).items()]
        for nm, pk in cands:
            if not pk:
                continue
            v, t = pk.get("val") or {}, pk.get("test") or {}
            nsf = pk.get("no_steer_fallback") or {}
            tag = (" [NO-STEER fallback]" if nsf.get("fired") and nsf.get("setting") else
                   " [NO-STEER: nothing within cutoffs]" if nsf.get("fired") else "")
            rnd = (pk.get("random") or {}).get("vs_random")
            rows.append(dict(row=nm + tag, label=pk.get("label", pk.get("name")), val_acc=v.get("acc"),
                             test_acc=t.get("acc"), val_R=(pk.get("val_recovery") or {}).get("R"),
                             test_R=(pk.get("test_recovery") or {}).get("R"),
                             test_R_lo=(pk.get("test_recovery") or {}).get("lo"),
                             test_R_hi=(pk.get("test_recovery") or {}).get("hi"),
                             val_len=v.get("length"), test_len=t.get("length"), val_gate=v.get("gate"),
                             beats_random=None if rnd is None else rnd.get("beats"),
                             random_baseline=(pk.get("random") or {}).get("random_baseline")))
    md = ["| row | config | val acc | test acc | val R | test R [95% CI] | val tok mean/med/p95/max | "
          "test tok mean/med/p95/max | val cap/loop | test cap/loop | beats random (proposal) |", "|" + "---|" * 11]
    for x in rows:
        def ln(y):
            return "-" if not y else f"{y['mean']:.0f}/{y['median']:.0f}/{y['p95']:.0f}/{y['max']}"

        def cl(y):
            return "-" if not y else f"{y['cap_hit_rate']:.3f}/{y['loop_rate']:.3f}"
        md.append(f"| {x['row']} | {x['label']} | {FU._cell(x['val_acc'])} | {FU._cell(x['test_acc'])} | "
                  f"{FU._cell(x['val_R'], 2)} | {FU._cell(x['test_R'], 2)} [{FU._cell(x['test_R_lo'], 2)}, "
                  f"{FU._cell(x['test_R_hi'], 2)}] | {ln(x['val_len'])} | {ln(x['test_len'])} | {cl(x['val_len'])} | "
                  f"{cl(x['test_len'])} | {'-' if x['beats_random'] is None else x['beats_random']}{FU.SR.tag(x)} |")
    md += FU.SR.md_note(rows)                     # shared_random: label + caveats under the table
    base = dict(val=run.base_row("val"), test=run.base_row("test"))
    F.write_json(run.dst.p("summary.json"), dict(rows=rows, off=base))
    with open(run.dst.p("summary.md"), "w") as f:
        f.write(f"# qk_backprop (follow-ups item 5b) {run.a.model} {run.a.task}\n\nthinking-off val acc "
                f"{base['val']['acc']:.3f}, test {base['test']['acc']:.3f}. R = (arm - off) / (on - off) at the "
                "matched cap; selection gate everywhere; picks chosen on val, tested once.\n\n")
        f.write("\n".join(md) + "\n")
    print(f"QK_REPORT {len(rows)} rows -> {run.dst.p('summary.md')}", flush=True)
    return dict(rows=len(rows))


# --------------------------------------------------------------------------------------------------------- main
def qk_dir(a, src) -> str:
    return os.path.join(a.qk_out_root, a.model, os.path.basename(src.out) + (f"_{a.qk_tag}" if a.qk_tag else ""))


def _inside(x: str, y: str) -> bool:
    x, y = os.path.abspath(x), os.path.abspath(y)
    return x == y or x.startswith(y + os.sep)


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    if a.task != "gsm8k":
        fail("qk_backprop is GSM8K only (follow-ups item 5b)")
    src = TE.load_src(a)                                   # the think_steer pair, read only
    fd = FU.fu_dir(a, src)                                 # the follow-ups dir, read only
    d = qk_dir(a, src)
    for other, what in ((src.out, "the think_steer pair dir"), (fd, "the think_followups dir")):
        if _inside(d, other) or _inside(other, d):
            fail(f"the qk_backprop out dir {d} must not overlap {what} {other}")
    if not os.path.isdir(fd):
        fail(f"think_followups dir {fd} missing (item 5b runs after think_followups)")
    os.makedirs(d, exist_ok=True)
    dst = TS.Ctx(a, src.cfg, d, src.items, src.splits)
    C.check_or_init_config(os.path.join(d, "pair_config.json"), TS.gen_config(src.cfg))
    fpc = os.path.join(fd, "pair_config.json")
    if os.path.exists(fpc) and json.load(open(fpc)) != json.load(open(os.path.join(d, "pair_config.json"))):
        fail(f"{fpc} differs from this pair's generation config")
    FU.check_stage4_settings(src)
    run = QKRun(a, src, dst, fd, backend)
    if a.item == "report":
        report(run)
        print("QK_DONE report", flush=True)
        return 0
    deps = {k: run.load_item(k)["settings_hash"] for k in FU_NEEDS}
    settings = qk_settings(a, deps)
    h = F.chash(settings)
    run.settings_hash = h
    run.train_hash = F.chash(train_key_settings(a, settings))
    out_p = dst.p("item5b.json")
    if os.path.exists(out_p):
        old = json.load(open(out_p))
        if old.get("complete") and old.get("settings_hash") == h:
            print(f"QK_RESUME item 5b complete (settings {h}); no model loaded", flush=True)
            print("QK_DONE 5b", flush=True)
            return 0
    run.led = K.Ledger(dst.p("item5b", "ledger.jsonl"), tag=h)
    t0 = time.time()
    res = item_5b(run)
    pk = run._b.peak_memory_mb() if (run._b is not None and hasattr(run._b, "peak_memory_mb")) else None
    res.update(item="5b", complete=True, settings_hash=h, settings=settings, compute=run.led.to_json(),
               wall_s=round(time.time() - t0, 1), peak_mb=pk, model_loaded=run._b is not None)
    F.write_json(out_p, res)
    t = res["compute"]["totals"]
    print(f"QK_COMPUTE {a.model} item 5b gpu_h={t['gpu_h']:.3f} wall_h={res['wall_s'] / 3600:.3f} peak_mb={pk}",
          flush=True)
    print("QK_DONE 5b", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
