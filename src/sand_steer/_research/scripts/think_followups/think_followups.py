"""think_followups: thinking-steer follow-ups (stage think_followups; spec research-notes/notes/
PARKED_think_multilayer.md). GSM8K only. Qwen3-1.7B thinking OFF steered toward thinking ON, built on the think_steer
pair (outputs/think_steer/<model>/gsm8k/, READ ONLY: same fit / val / test splits, sampling, caps, seeds, scorer).
Own out-root: outputs/think_followups/<model>/gsm8k/.

Selection gate (every item): max val accuracy s.t. mean tokens <= 1.15x thinking-off AND loop rate <= off's AND cap-hit rate
<= off's; the pick must strictly beat thinking-off, else the pick is "base" (no steering). Every table reports (val,
test) side by side with generation-length stats (mean / median / p95 / max tokens, cap-hit, loop). Test is reporting
only, never used to choose.

Items (one python process each, one model load, resumable; each writes <out>/item<k>.json):
  0b  re-select think_steer's stage-4 constant-vector arms with the selection gate from the SAVED val generations (CPU); only if
      the pick changes, the new pick runs on test (300 items).
  1   answer-start-only constant vector (fit-mean delta at the answer-start position only) at layers 7/11/15 x
      think_steer's strengths; selection gate; test: pick, >= 3 norm-matched random directions (same positions policy).
  2   fading strength: full at the answer start, linear decay to 0 over D generated tokens (D in 20/50), at item 1's
      top-2 layers x {their best strength, the next lower one}; selection gate; test the fading pick. "fading wins" iff
      selection gate over item-1 rows + fading rows picks a fading row -> items 3-5 use fading, else answer-start.
  3   multi-layer, strengths only: (a) best single layer (= item 1 / 2's pick), (b) top-3 layers each at their best
      single-layer alpha / 3, (c) top-3 coordinate ascent from the best single layer (pass 1: layers 2, 3; pass 2:
      all three), (d) 9/18/27 coordinate ascent from zero (two passes); d_18 / d_27 extracted first (prefill only,
      from the cached thinking-on traces; fit / val / test). Generation-scored (plain CA on val accuracy).
  4   anti-noise selection ablation on 3(c), cumulative: V1 teacher-forced score search + generation shortlist;
      V2 + paired-bootstrap acceptance; V3 + coarse pre-fixed grid, one pass; V4 + flat-optimum line choice.
      (rev 7: V5's bigger val is now the val of EVERY item.) Each variant's pick runs once on test; the reference row
      is 3(c).
VAL (rev 7) = think_steer's 150 + 250 new GSM8K-train items (prepare_val), 400 in all, for every item but 0b.
  5   learned multi-layer pushes (gradients; user-approved; frozen weights): unit direction x relative strength per
      layer, init = mean-delta direction and the strengths-only result; CE at divergent + lam KL at agreeing
      teacher-forced positions; layer sets top-3 (3(c)) and 9/18/27 (3(d)); checkpoints by val teacher-forced score,
      finalists by the selection gate on val generations; test once.
  report  summary.json / summary.md (no model).

    python scripts/think_followups/think_followups.py --item 1 --model qwen3-1.7b --task gsm8k \\
        --fit-data data/think/gsm8k/train.jsonl --test-data data/think/gsm8k/test.jsonl
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "think_edit"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "think"))
import tasks as T              # noqa: E402
import think_core as C         # noqa: E402
import think_steer as TS       # noqa: E402
import think_edit as TE        # noqa: E402
import te_shared_random as SR  # noqa: E402  (stage shared_random)
import te_core as K            # noqa: E402
import fu_core as F            # noqa: E402
import loop_gate as LG         # noqa: E402  (scripts/think/loop_gate.py, the shared gate: patches/think_edit_gate)

FU_VERSION = 1
ITEMS = ("0b", "1", "2", "2b", "3", "4", "3d", "5", "report")
NEEDS = {"2": ("1",), "2b": ("1",), "3": ("1", "2"), "4": ("3",), "3d": ("3", "4"), "5": ("3", "3d")}
VARIANTS = ("V1", "V2", "V3", "V4")    # rev 7: every item uses the 400-item val, so V5 (= V4 on 400) folded in


def fail(msg: str):
    raise SystemExit(f"FU_FAIL {msg}")


def _ints(s: str) -> List[int]:
    return [int(x) for x in str(s).split(",") if x.strip()]


def _floats(s: str) -> List[float]:
    return [float(x) for x in str(s).split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    ap = TS.build_parser()                       # the think_steer pair's own arguments (config.json must match)
    ap.description = __doc__
    g = ap.add_argument_group("think_followups")
    g.add_argument("--item", required=True, choices=ITEMS)
    g.add_argument("--fu-out-root", default="outputs/think_followups")
    g.add_argument("--fu-tag", default="")
    g.add_argument("--item1-layers", default="7,11,15")
    g.add_argument("--item1-strengths", default="raw,0.025,0.05,0.1,0.2,0.4",
                   help="default (user rev 3): think_steer's stage-4 strengths + 0.4")
    g.add_argument("--fade-decays", default="20,50", help="linear decay lengths (generated tokens)")
    g.add_argument("--fade-family", choices=F.FADE_FAMILIES, default="linear")
    g.add_argument("--fade-layers", type=int, default=2, help="item 2: top-n layers of item 1")
    g.add_argument("--policy", choices=("auto",) + F.POLICIES, default="auto",
                   help="items 3-5 positions policy; auto = item 2's winner")
    g.add_argument("--top-k", type=int, default=3)
    g.add_argument("--equi-layers", default="9,18,27")
    g.add_argument("--ca-strengths", default="", help="coordinate-ascent grid (default: item 1's strengths; no 0)")
    g.add_argument("--coarse-strengths", default="0.05,0.2,0.4,raw", help="V3+ pre-fixed coarse grid (no 0)")
    g.add_argument("--shortlist", type=int, default=3)
    g.add_argument("--k-frac", type=float, default=0.02, help="acceptance margin k = ceil(frac x n val items)")
    g.add_argument("--n-boot-accept", type=int, default=10000)
    g.add_argument("--variants", default="V1,V2,V3,V4")
    g.add_argument("--extra-val-items", type=int, default=0,
                   help="OFF by default (rev 8, TODO follow-up): val = think_steer's 150 + this many new GSM8K-train "
                        "items (next ids of the same permutation; e.g. 250 for a 400 val). 0 = the 150 only")
    g.add_argument("--extra-val-dir", default="extra_val",
                   help="the reusable thinking-off / thinking-on asset of the extra val items, a NEW subdir of the "
                        "think_steer pair dir (its existing files are never touched)")
    g.add_argument("--tf-max-answer", type=int, default=256, help="forced thinking-on answer tokens per row")
    g.add_argument("--tok-budget", type=int, default=8192, help="rows x length per teacher-forced batch")
    g.add_argument("--max-rows", type=int, default=16)
    g.add_argument("--test-big-batch", type=int, default=0,
                   help="thinking-off TEST batch when the arm's val run is short and clean (fu_core.test_batch)")
    g.add_argument("--big-batch-frac", type=float, default=0.25)
    g.add_argument("--n-random-test", type=int, default=3)
    g.add_argument("--train-steps", type=int, default=200)
    g.add_argument("--train-lr", type=float, default=1e-2)
    g.add_argument("--train-lams", default="1,10")
    g.add_argument("--train-eval-every", type=int, default=25)
    g.add_argument("--train-tok-budget", type=int, default=1024)
    g.add_argument("--train-max-rows", type=int, default=4)
    g.add_argument("--train-max-div", type=int, default=16)
    g.add_argument("--train-max-agree", type=int, default=16)
    g.add_argument("--train-min-agree", type=int, default=8)
    g.add_argument("--train-seed", type=int, default=0)
    g.add_argument("--mem-limit-gb", type=float, default=10.5, help="item 5: stop loudly above this peak (0 = off)")
    g.add_argument("--allow-item5-model", action="store_true", help="item 5 on a non-qwen3 family (tests)")
    g.add_argument("--smoke-items", type=int, default=0, help="GPU smoke: first N ids of every split (own out-root)")
    g.add_argument("--loop-gate-at", type=int, default=800,
                   help="VAL steered arms only: drop a still-running row at this generated token if its last 20-gram "
                        "occurs >= --loop-gate-min-repeats times in the last N tokens (shared scripts/think/loop_gate.py); 0 = off")
    g.add_argument("--loop-gate-n", type=int, default=20)
    g.add_argument("--loop-gate-min-repeats", type=int, default=3)
    g.add_argument("--gate-confirm-max", type=int, default=2,
                   help="arms with 1..this many flagged rows re-generate them ungated (real outcome)")
    g.add_argument("--pw-tf-dir", default="tf_fit",
                   help="item 2b: think_tf output dir of the FIT split inside the think_steer pair dir (main.jsonl)")
    g.add_argument("--pw-horizon", type=int, default=512)
    g.add_argument("--pw-min-obs", type=int, default=200)
    g.add_argument("--pw-clip", type=float, default=1.0)
    SR.add_args(ap)                                # shared_random: --random-baseline / --shared-random-gens
    return ap


RUNTIME_KEYS = ("item", "completion_batch_size", "prefill_batch_size", "off_completion_batch_size", "tok_budget",
                "max_rows", "test_big_batch", "train_tok_budget", "train_max_rows", "mem_limit_gb", "backend",
                "off_test_batch_short", "off_test_short_frac") + SR.ARG_KEYS   # shared_random: runtime only


def item_settings(a, item: str, deps: Dict[str, str]) -> dict:
    keys = sorted(k for k in vars(a) if k not in RUNTIME_KEYS and not k.startswith("length_"))   # length_batching: runtime
    return dict(fu_version=FU_VERSION, item=item, deps=deps, **{k: getattr(a, k) for k in keys})


# --------------------------------------------------------------------------------------------------------- runner
class Run:
    def __init__(self, a, src: TS.Ctx, dst: TS.Ctx, backend=None):
        self.a, self.src, self.dst = a, src, dst
        self._b0, self._b = backend, None
        self.cm, self.ns = src.cap_m, int(src.cfg["n_samples"])
        if self.ns != 1:
            fail("n_samples must be 1 (fading counters and arm reuse are keyed by item id)")
        sp = {k: list(v) for k, v in src.splits.items() if k in ("fit", "val", "test")}
        if a.smoke_items:
            sp = {k: v[:a.smoke_items] for k, v in sp.items()}
        self.splits = sp
        self.src_sub = TS.Ctx(a, src.cfg, src.out, src.items, dict(src.splits, **sp))
        self.ratio = float(src.cfg["token_ratio_max"])
        self.vecs: Dict[str, np.ndarray] = {}
        self.hn: Dict[int, float] = {}
        self._deltas: Dict[str, dict] = {}
        self.led: Optional[K.Ledger] = None
        self._tf_cache: Dict[str, np.ndarray] = {}
        self._tf_rows: Dict[str, tuple] = {}
        self.extra_ids: Optional[List[str]] = None
        self.extra_dir = os.path.join(src.out, a.extra_val_dir)
        self.settings_hash: Optional[str] = None
        self.base_gate_info: Dict[str, dict] = {}

    # ---------------------------------------------------------------- model
    def b(self):
        if self._b is None:
            self._b = TE.get_backend(self.dst, self._b0)
            sp, dp = self.src.p("stop_tokens.json"), self.dst.p("stop_tokens.json")
            if os.path.exists(sp) and os.path.exists(dp) and json.load(open(sp)) != json.load(open(dp)):
                fail(f"stop tokens {json.load(open(dp))} differ from the pair's {json.load(open(sp))}")
        return self._b

    # ---------------------------------------------------------------- stores
    def ro(self, split: str, arm: str):
        """Read-only stores. "val150" = think_steer's val files; "val" off / on = think_steer's 150 + the extra-val
        asset (rev 7); anything else = think_steer's file."""
        if split == "val150":
            return TE.ro_open(self.src, "val", arm)
        if split == "val" and arm in ("off", "on"):
            self.prepare_val()
            recs = dict(TE.ro_open(self.src, "val", arm).records)
            if self.extra_ids:
                recs.update(TE.ROStore(os.path.join(self.extra_dir, "gens", f"val250_{arm}.jsonl")).records)
            return LG.GatedView(recs, {})
        return TE.ro_open(self.src, split, arm)

    def ids(self, split: str) -> List[str]:
        if split == "val150":
            return list(self.splits["val"])
        if split == "val":
            self.prepare_val()
            return list(self.splits["val"]) + list(self.extra_ids)
        return self.splits[split]

    def prepare_val(self) -> None:
        """rev 7: the val set of every item (except 0b, which re-reads think_steer's saved 150) = think_steer's 150 +
        --extra-val-items new GSM8K-train items: the NEXT ids of think_steer's own fit/val permutation
        (tasks.make_splits with n_val + extra, its first n_val checked equal to the val split), disjoint from fit /
        val / test and from the FULL GSM8K test set (ids and question text) by explicit id lists. Their thinking-off
        and thinking-on generations are made ONCE at think_steer's settings into <pair>/<extra-val-dir>/ (a new
        subdir; think_steer's own files are never touched) and reused by every item and later stages."""
        if self.extra_ids is not None:
            return
        a, src = self.a, self.src
        if not a.extra_val_items:
            self.extra_ids = []
            return
        d = self.extra_dir
        os.makedirs(d, exist_ok=True)
        C.check_or_init_config(os.path.join(d, "config.json"), TS.gen_config(src.cfg))
        p = os.path.join(d, "ids.json")
        if os.path.exists(p):
            j = json.load(open(p))
            ids = j["val250"]
            if len(ids) != a.extra_val_items:
                fail(f"{p} holds {len(ids)} extra val ids, --extra-val-items is {a.extra_val_items}")
        else:
            fit_pool = T.load_items(a.task, a.fit_data, "fitval")
            test_pool = T.load_items(a.task, a.test_data, "test")
            ext = T.make_splits(fit_pool, test_pool, a.n_fit, a.n_val + a.extra_val_items, a.n_test, a.seed)
            ids = F.extra_val_ids(ext["val"], a.n_val, a.extra_val_items, src.splits["fit"], src.splits["val"],
                                  src.splits["test"])
            F.write_json(p, dict(val250=ids, source="tasks.make_splits(n_val + extra)[val][n_val:]",
                                 disjoint_from=["fit", "val", "test", "full GSM8K test (ids + question text)"]))
        full_test = T.load_items(a.task, a.test_data, "test")
        tq = {T._qkey(it["question"]) for it in full_test}
        tid = {it["id"] for it in full_test}
        leak = [i for i in ids if i in tid or T._qkey(src.items[i]["question"]) in tq or
                i in set(src.splits["fit"]) | set(src.splits["val"]) | set(src.splits["test"])]
        if leak:
            fail(f"extra val ids overlap fit/val/test or the full GSM8K test set: {len(leak)} items")
        if a.smoke_items:
            ids = ids[:a.smoke_items]
        ctx = TS.Ctx(a, src.cfg, d, src.items, {"val250": list(ids)})
        for on in (False, True):
            arm = "on" if on else "off"
            gp = os.path.join(d, "gens", f"val250_{arm}.jsonl")
            have = TE.ROStore(gp).records if os.path.exists(gp) else {}
            if [i for i in ids if (i, 0) not in have]:
                self.b()
                for k in ("b", "style", "b_off", "style_off", "off_prefill"):
                    setattr(ctx, k, getattr(self.dst, k))
                t0 = time.time()
                TS.baseline(ctx, "val250", ids, on)
                if self.led is not None:
                    self.led.add(f"extra_val.{arm}", time.time() - t0, "gpu", n_rows=len(ids))
        self.extra_ids = list(ids)
        print(f"FU_VAL400 val = {len(self.splits['val'])} think_steer + {len(ids)} extra ({d}); disjoint from fit / "
              f"val / test and the full test set ({len(full_test)} items)", flush=True)

    def base_store(self, split: str, gated: bool = True):
        """Thinking-off on a split; on gated VAL splits scored with the gate rule in code (same scorer as the arms:
        loop_gate.rescore_records). 0b compares think_steer's ungated arms, so it uses gated=False."""
        st = self.ro(split, "off")
        g = self.gate_spec(split) if gated else None
        if not g:
            return st
        ids = self.ids(split)
        recs, li = LG.rescore_records(st.records, [(i, 0) for i in ids], g, g["count_as_tokens"])
        info = dict(flagged=li["flagged"], n=len(ids), **F.gate_risk(len(ids)),
                    verdict=("none" if not li["flagged"] else "real outcome (<= confirm_max flagged)" if li["confirmed"]
                             else "gate verdict (> confirm_max flagged)"))
        self.base_gate_info[split] = info
        return LG.GatedView(recs, info)

    def base_row(self, split: str, gated: bool = True) -> dict:
        st = self.base_store(split, gated)
        row = F.arm_row("off", st.records, self.ids(split), self.ns, self.cm)
        if split in self.base_gate_info and gated:
            row["gate"] = self.base_gate_info[split]
        return row

    def _missing(self, split: str, arm: str, ids) -> list:
        p = self.dst.p("gens", f"{split}_{arm}.jsonl")
        if not os.path.exists(p):
            return list(ids)
        st = TE.ROStore(p)
        return [i for i in ids if (i, 0) not in st.records]

    # ---------------------------------------------------------------- vectors
    def deltas(self, l: int) -> dict:
        """Fit deltas at layer l: think_steer's (odd layers) or ours (deltas_extra_fit.npz)."""
        z = np.load(self.src.p("deltas_fit.npz"), allow_pickle=False)
        if f"d_{l}" in z.files:
            return dict(d=z[f"d_{l}"], hn=z[f"hoff_norm_{l}"])
        p = self.dst.p("deltas_extra_fit.npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            if f"d_{l}" in z.files:
                return dict(d=z[f"d_{l}"], hn=z[f"hoff_norm_{l}"])
        fail(f"no fit delta at layer {l} (think_steer extracts odd layers; item 3 extracts the equidistant ones)")

    def mean_vec(self, l: int) -> str:
        vid = f"mean:L{l}"
        if vid not in self.vecs:
            dz = self.deltas(l)
            self.vecs[vid] = dz["d"].mean(0).astype(np.float32)
            self.hn[l] = float(np.mean(dz["hn"]))
        return vid

    def alpha(self, l: int, s) -> float:
        v = self.vecs[self.mean_vec(l)]
        try:
            return C.relative_alpha(s, v, self.hn[l])
        except ValueError as e:
            fail(f"L{l}: {e}")

    def grid(self, l: int, strengths) -> list:
        v = self.vecs[self.mean_vec(l)]
        return F.sort_grid(strengths, float(np.linalg.norm(v)), self.hn[l])

    def rel(self, l: int, s) -> float:
        if s == 0:
            return 0.0
        v = self.vecs[self.mean_vec(l)]
        return F.rel_of(s, float(np.linalg.norm(v)), self.hn[l])

    # ---------------------------------------------------------------- configs
    @staticmethod
    def conf(policy: str, entries, decay=None, family="linear") -> dict:
        """entries [(layer, vec_id, strength, alpha)]; zero-alpha entries dropped (multi-layer with one nonzero
        layer == that single-layer config, the same arm)."""
        ent = [dict(layer=int(l), vec=v, strength=s, alpha=float(a)) for l, v, s, a in entries if float(a) != 0.0]
        out = dict(policy=policy, entries=sorted(ent, key=lambda e: e["layer"]))
        if policy == "fading":
            out.update(decay=decay, family=family)
        if policy == "pw":
            out.update(buckets=decay)          # item 2b: `decay` carries the bucket list [[start, end, w], ...]
        return out

    def ident(self, conf: dict) -> dict:
        return dict(conf, entries=[dict(e, vec_sha=F.vec_sha(self.vecs[e["vec"]])) for e in conf["entries"]])

    def arm(self, conf: dict) -> str:
        return "fu_" + F.chash(self.ident(conf))

    @staticmethod
    def label(conf: dict) -> str:
        if not conf["entries"]:
            return "off"
        p = ("as" if conf["policy"] == "answer_start" else "pw" if conf["policy"] == "pw" else
             f"fd{conf.get('decay'):g}{conf.get('family', '')[:3]}")
        def sk(x):
            if x == "learned":
                return "lrn"
            return x if isinstance(x, str) and x != "raw" else F.skey(x)
        return p + "|" + "+".join(f"L{e['layer']}:{sk(e['strength'])}"
                                  f"{'' if e['vec'].startswith('mean') else '/' + e['vec'].split(':')[0]}"
                                  for e in conf["entries"])

    def steering(self, conf: dict):
        import fu_mlx as FM
        sts = FM.build_steering([(e["layer"], self.vecs[e["vec"]], e["alpha"]) for e in conf["entries"]],
                                conf["policy"], conf.get("decay"), conf.get("family", "linear"), conf.get("buckets"))
        return lambda rows: sts

    def sched(self, conf_or_policy, decay=None, family="linear") -> np.ndarray:
        if isinstance(conf_or_policy, dict) and conf_or_policy["policy"] == "pw":
            return F.schedule("pw", n=self.a.tf_max_answer + 2, buckets=conf_or_policy["buckets"])
        if isinstance(conf_or_policy, dict):
            conf_or_policy, decay, family = (conf_or_policy["policy"], conf_or_policy.get("decay"),
                                             conf_or_policy.get("family", "linear"))
        return F.schedule(conf_or_policy, decay, family, self.a.tf_max_answer + 2)

    # ---------------------------------------------------------------- generation
    def gen(self, split: str, conf: dict, order: int = 0, batch: Optional[int] = None, why: str = "") -> dict:
        """Generate (resumably, content-keyed arm) one config on a split; -> selection-gate row + per-item accuracy. A config
        with no nonzero entry is thinking-off itself (no generation)."""
        ids = self.ids(split)
        if not conf["entries"]:
            st = self.base_store(split)
            row = F.arm_row("off", st.records, ids, self.ns, self.cm, label="off", conf=conf, order=order)
            return dict(row=row, acc=F.item_acc(st.records, ids, self.ns, self.cm), store=st, arm="off")
        arm = self.arm(conf)
        spec = dict(type="think_followups", conf=self.ident(conf))
        gate = self.gate_spec(split)
        if gate:
            spec["loop_gate"] = LG.arm_spec(gate)
        idx = self.dst.p("arms_index.jsonl")
        known = set()
        if os.path.exists(idx):
            known = {json.loads(l)["arm"] for l in open(idx) if l.strip()}
        if arm not in known:
            with open(idx, "a") as f:
                f.write(json.dumps(dict(arm=arm, label=self.label(conf), conf=self.ident(conf)), default=str) + "\n")
        miss = self._missing(split, arm, ids)
        if miss:
            self.b()
        a = self.a
        old = a.off_completion_batch_size
        if batch is not None:
            a.off_completion_batch_size = int(batch)
        try:
            t0 = time.time()
            events: List[dict] = []
            gm = (LG.loop_gate(self.dst.b, TS, gate["at"], gate["n"], gate["min_repeats"], events) if (gate and miss)
                  else contextlib.nullcontext())
            with gm:
                store = TS.run_arm(self.dst, arm, split, ids, False, spec, self.steering(conf),
                                   self.src.cfg["caps_off"])
            if gate:
                nfl = sum(bool(store.records[(i, 0)].get("loop_gate")) for i in ids)
                cap = max(self.src.cfg["caps_off"])
                print(f"FU_LOOP_GATE {split} {arm} {self.label(conf)} rows_flagged={nfl}/{len(ids)} (this run "
                      f"{len(events)}) tokens_saved<={nfl * (cap - gate['at'])} false_alarm_risk: expected "
                      f"{F.gate_risk(len(ids))['expected_false_alarms']:.3f} P(any)="
                      f"{F.gate_risk(len(ids))['p_any_false_alarm']:.3f}"
                      f"{' -> confirm ungated' if 0 < nfl <= gate['confirm_max'] else ''}", flush=True)
            if miss and self.led is not None:
                self.led.add(f"gen.{split}.{arm}", time.time() - t0, "gpu", n_rows=len(miss),
                             off_batch=int(a.off_completion_batch_size or a.completion_batch_size), label=self.label(conf))
        finally:
            a.off_completion_batch_size = old
        if miss and batch is not None:
            with open(self.dst.p("batch_choice.jsonl"), "a") as f:
                f.write(json.dumps(dict(split=split, arm=arm, label=self.label(conf), batch=int(batch), why=why,
                                        time=time.strftime("%F %T"))) + "\n")
        ginfo = None
        if gate:
            store, ginfo = self.confirm_gate(split, arm, conf, spec, store, ids)
        row = F.arm_row(arm, store.records, ids, self.ns, self.cm, label=self.label(conf), conf=conf, order=order)
        if ginfo is not None:
            row["gate"] = ginfo
        print(f"FU_GEN {split} {row['label']} acc {row['acc']:.3f} tok {row['mean_gen_tokens']:.0f} "
              f"loop {row['loop_rate']:.3f} cap {row['cap_hit_rate']:.3f}", flush=True)
        return dict(row=row, acc=F.item_acc(store.records, ids, self.ns, self.cm), store=store, arm=arm)

    def confirm_gate(self, split: str, arm: str, conf: dict, spec: dict, store, ids) -> tuple:
        """rev 6: a single gate false alarm would push an arm's loop rate above thinking-off's (0) and exclude it
        under the selection gate, so an arm with 1..CONFIRM_MAX flagged rows re-generates exactly those rows UNGATED to the full
        cap (same steering, batch 1; own content-keyed file <arm>_gc) and uses their real outcome; >= 3 flagged rows
        keep the gate verdict."""
        gate = self.gate_spec(split)
        fk = LG.flagged_keys(store.records, [(i, 0) for i in ids])
        fl = [k[0] for k in fk]
        info = dict(flagged=len(fl), n=len(ids), **F.gate_risk(len(ids)))
        if not fl:
            return store, dict(info, verdict="none")
        if not LG.confirm_rule(fk, gate):
            return store, dict(info, verdict="gate verdict (> confirm_max flagged)")
        carm = arm + "_gc"
        cspec = dict(type="think_followups_gate_confirm", conf=spec["conf"], of=arm, gate=spec.get("loop_gate"))
        miss = self._missing(split, carm, fl)
        if miss:
            self.b()
        a = self.a
        old = a.off_completion_batch_size
        a.off_completion_batch_size = 1
        t0 = time.time()
        try:
            cst = TS.run_arm(self.dst, carm, split, fl, False, cspec, self.steering(conf), self.src.cfg["caps_off"])
        finally:
            a.off_completion_batch_size = old
        secs = time.time() - t0
        if miss and self.led is not None:
            self.led.add(f"gate_confirm.{split}.{arm}", secs, "gpu", n_rows=len(miss))
        recs = LG.merge_confirmed(store.records, cst.records, fk)
        m = sum(bool(recs[k]["loop"] or recs[k]["cap_hit"]) for k in fk)
        print(f"FU_GATE_CONFIRM {split} {arm} rows={len(fl)} confirmed_loops={m} secs={secs:.0f}"
              f"{'' if miss else ' (cached)'}", flush=True)
        info = dict(info, verdict="confirmed ungated (<= confirm_max flagged)", confirmed_loops=m,
                    false_alarms=len(fl) - m)
        return LG.GatedView(recs, info), info

    def gate_spec(self, split: str) -> Optional[dict]:
        """The loop gate (shared scripts/think/loop_gate.py) applies to VAL runs of steered arms only; test runs and
        0b's saved think_steer val150 arms are never gated."""
        if split != "val" or not self.a.loop_gate_at:
            return None
        g = LG.gate_spec(self.a.loop_gate_at, self.a.loop_gate_n, self.a.loop_gate_min_repeats, self.a.gate_confirm_max)
        return dict(g, count_as_tokens=int(max(self.src.cfg["caps_off"])))

    def persisted(self) -> int:
        return int(self.a.off_completion_batch_size or self.a.completion_batch_size)

    def test_batch_for(self, val_row: Optional[dict]) -> Tuple[int, str]:
        if val_row is None:
            return self.persisted(), "no val run of this config: persisted batch"
        return F.test_batch(val_row["length"], max(self.src.cfg["caps_off"]), self.persisted(), self.a.test_big_batch,
                            self.a.big_batch_frac)

    def recovery(self, split: str, store, gated: bool = True) -> dict:
        ids = self.ids(split)
        r = TS.recovery(self.dst, store, self.base_store(split, gated), self.ro(split, "on"), ids)
        return {k: r[k] for k in ("R", "lo", "hi", "frac_bad_gap", "vs_off", "acc", "token_ratio_vs_off")}

    def report_pick(self, name: str, conf: Optional[dict], val: Optional[dict], randoms: bool = False,
                    val_split: str = "val") -> dict:
        """(val, test) of one pick; None conf = base (thinking-off; no GPU)."""
        out = dict(name=name, label=self.label(conf) if conf else "off", conf=self.ident(conf) if conf else None)
        if conf is None or not conf["entries"]:
            out.update(base=True, val=self.base_row(val_split), test=self.base_row("test"),
                       note="the selection gate picked base (no config beat thinking-off within the cutoffs): test = thinking-off")
            return out
        out["val"] = val["row"]
        out["val_recovery"] = self.recovery(val_split, val["store"])
        bsz, why = self.test_batch_for(val["row"])
        t = self.gen("test", conf, batch=bsz, why=why)
        out.update(test=t["row"], test_recovery=self.recovery("test", t["store"]), test_batch=bsz, test_batch_why=why)
        if randoms:
            out["random"] = self.random_block(conf, t["acc"])
        return out

    def settle(self, item: str, rows: Sequence[dict], pick: Optional[dict], base: dict, val_split: str = "val",
               randoms: bool = False, reason: str = "") -> dict:
        """The gate pick, or -- user decision rev 4 -- the GENERAL no-steering fallback: when selection returns
        base, the best WITHIN-CUTOFF setting among `rows` (rank_key) is tested once instead (loud
        FU_NO_STEER_FALLBACK, flagged); with no setting within the cutoffs nothing is tested (logged, flagged)."""
        fb = dict(fired=False)
        if pick is None:
            ok = sorted([r for r in rows if r.get("conf") and r["conf"]["entries"] and F.gate_ok(r, base, self.ratio)],
                        key=F.rank_key)
            if ok:
                pick = ok[0]
                fb = dict(fired=True, setting=pick.get("label"), val_acc=pick["acc"], base_acc=base["acc"],
                          val_loop=pick["loop_rate"], reason=reason or "selection returned no steering")
                print(f"FU_NO_STEER_FALLBACK item={item} setting={pick.get('label')} val_acc={pick['acc']:.3f} "
                      f"off_acc={base['acc']:.3f} loop={pick['loop_rate']:.3f} -> tested once", flush=True)
            else:
                fb = dict(fired=True, setting=None, reason="no setting within the cutoffs: nothing tested")
                print(f"FU_NO_STEER_FALLBACK item={item} none within the cutoffs: nothing tested", flush=True)
        if pick is None:
            rep = self.report_pick(item, None, None, val_split=val_split)
        else:
            g = self.gen(val_split, pick["conf"])
            rep = self.report_pick(item, pick["conf"], g, randoms=randoms, val_split=val_split)
        rep["no_steer_fallback"] = fb
        return rep

    def random_block(self, conf: dict, acc_pick: np.ndarray) -> dict:
        """>= n norm-matched random directions for every entry of the pick (same layers, alphas, positions policy)."""
        a, D = self.a, None
        rows, accs = [], []
        if SR.is_shared(a):          # shared_random: no per-pick controls; pick vs the shared random baseline
            sb = SR.block(a, self.src, acc_pick, self.ids("test"), self.ns, self.cm, self.src.cfg["n_boot"])
            return dict(rows=[], vs_random=sb["vs_random"], random_baseline="shared", shared_random=sb["shared_random"],
                        shared=sb["random"])
        for k in range(a.n_random_test):
            ent = []
            for e in conf["entries"]:
                v = self.vecs[e["vec"]]
                D = len(v)
                u = C.random_directions(D, float(np.linalg.norm(v)), a.n_random_test, a.random_seed + 97 * e["layer"])[k]
                vid = f"rand{k}:L{e['layer']}:{F.vec_sha(u)}"
                self.vecs[vid] = u
                ent.append((e["layer"], vid, e["strength"], e["alpha"]))
            rc = self.conf(conf["policy"], ent, conf.get("decay"), conf.get("family", "linear"))
            g = self.gen("test", rc, batch=self.persisted(), why="random control: persisted batch (a random direction "
                         "may run long; no val run of its own)")
            rows.append(g["row"])
            accs.append(g["acc"])
        return dict(rows=rows, vs_random=SR.vs_random(acc_pick, accs, self.src.cfg["n_boot"]))

    # ---------------------------------------------------------------- teacher forcing
    def tf_rows(self, split: str):
        """Thinking-ON answers aligned under the thinking-OFF prompt (think_edit.build_items / think_tf alignment)."""
        if split not in self._tf_rows:
            import fu_mlx as FM
            b = self.b()
            items, _, excl = TE.build_items(self.dst, self.src_sub, b, split, self.a.tf_max_answer)
            if split == "val":
                self.prepare_val()
                if self.extra_ids:
                    xc = TS.Ctx(self.a, self.src.cfg, self.extra_dir, self.src.items, {"val250": self.extra_ids})
                    it2, _, ex2 = TE.build_items(self.dst, xc, b, "val250", self.a.tf_max_answer)
                    items = items + it2
                    excl = {k: excl.get(k, 0) + ex2.get(k, 0) for k in set(excl) | set(ex2)}
            rows = [FM.TFRow(it["off_seq"], it["off_start"], it["n"]) for it in items]
            self._tf_rows[split] = (items, rows, excl)
            print(f"FU_TF_ROWS {split} {len(rows)} (excluded {excl})", flush=True)
        return self._tf_rows[split]

    def tf_score(self, split: str, conf: dict) -> np.ndarray:
        """Per kept item: mean log-prob of the thinking-ON answer tokens under the config (cached on disk by content)."""
        items, rows, _ = self.tf_rows(split)
        # batch budget / shape are part of the key: a post-abort retry (smaller budget) never mixes bf16 scores
        # computed under different batch shapes
        key = F.chash(dict(split=split, conf=self.ident(conf), ids=[it["id"] for it in items],
                           max_answer=self.a.tf_max_answer, tok_budget=self.a.tok_budget, max_rows=self.a.max_rows))
        if key in self._tf_cache:
            return self._tf_cache[key]
        p = self.dst.p("tf_scores.jsonl")
        if os.path.exists(p) and not self._tf_cache:
            for line in open(p):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._tf_cache[r["key"]] = np.asarray(r["scores"], float)
            if key in self._tf_cache:
                return self._tf_cache[key]
        import fu_mlx as FM
        b = self.b()
        t0 = time.time()
        sc = FM.tf_scores(b, rows, [(e["layer"], self.vecs[e["vec"]], e["alpha"]) for e in conf["entries"]],
                          self.sched(conf) if conf["entries"] else F.schedule("answer_start"),
                          self.a.tok_budget, self.a.max_rows, getattr(b.tokenizer, "pad_token_id", None) or 0)
        if self.led is not None:
            self.led.add(f"tf.{split}", time.time() - t0, "gpu", n_rows=len(rows), label=self.label(conf))
        self._tf_cache[key] = sc
        with open(p, "a") as f:
            f.write(json.dumps(dict(key=key, split=split, label=self.label(conf), scores=[float(x) for x in sc])) + "\n")
        return sc

    # ---------------------------------------------------------------- shared item pieces
    def load_item(self, k: str) -> dict:
        p = self.dst.p(f"item{k}.json")
        if not os.path.exists(p):
            fail(f"item {k} has not run ({p})")
        r = json.load(open(p))
        if not r.get("complete"):
            fail(f"item {k} incomplete")
        return r

    def policy(self) -> Tuple[str, Optional[float], str]:
        a = self.a
        if a.policy == "answer_start":
            return "answer_start", None, "linear"
        i2 = self.load_item("2")
        if a.policy == "fading":
            fp = i2.get("fading_pick_conf")
            if not fp:
                fail("--policy fading but item 2 has no fading pick")
            return "fading", fp["decay"], fp["family"]
        w = i2["winner"]
        return (w["policy"], w.get("decay"), w.get("family", "linear"))

    def state_conf(self, layers, grid, state, policy, decay, family) -> dict:
        ent = []
        for q, l in enumerate(layers):
            s = grid[q][state[q]]
            if s != 0:
                ent.append((l, self.mean_vec(l), s, self.alpha(l, s)))
        return self.conf(policy, ent, decay, family)


# ------------------------------------------------------------------------------------------------------ item 0b
def item_0b(run: Run) -> dict:
    """Selection gate on think_steer's saved stage-4 val generations ("generated" positions, constant fit-mean delta)."""
    src, a = run.src, run.a
    p4 = src.p("step4.json")
    if not os.path.exists(p4):
        fail("think_steer stage 4 has not finished (no step4.json)")
    s4 = json.load(open(p4))
    vids = run.ids("val150")                    # 0b re-reads think_steer's SAVED 150 (no GPU); not the 400
    base = run.base_row("val150", gated=False)        # think_steer's arms are ungated: same scorer = ungated base
    rows = []
    for k, r in enumerate(s4["select"]):
        st = run.ro("val150", r["arm"])
        rows.append(F.arm_row(r["arm"], st.records, vids, run.ns, run.cm, layer=r["layer"], strength=r["strength"],
                              alpha=r["alpha"], order=k))
    pick, info = F.select_gate(rows, base, run.ratio)
    fb = dict(fired=False)
    if pick is None:                    # general no-steering fallback (user rev 4)
        ok = sorted([r for r in rows if F.gate_ok(r, base, run.ratio)], key=F.rank_key)
        if ok:
            pick = ok[0]
            fb = dict(fired=True, setting=pick["name"], val_acc=pick["acc"], base_acc=base["acc"],
                      val_loop=pick["loop_rate"], reason=info["reason"])
            print(f"FU_NO_STEER_FALLBACK item=0b setting={pick['name']} val_acc={pick['acc']:.3f} "
                  f"off_acc={base['acc']:.3f} loop={pick['loop_rate']:.3f} -> tested once", flush=True)
        else:
            fb = dict(fired=True, setting=None, reason="no setting within the cutoffs: nothing tested")
            print("FU_NO_STEER_FALLBACK item=0b none within the cutoffs: nothing tested", flush=True)
    orig = s4["pick"]["arm"]
    new = pick["name"] if pick else "base"
    res = dict(rows=rows, base_val=base, gate=info, think_steer_pick=orig, think_steer_pick_rule=
               "best val acc with tokens <= 1.15x off (no loop / cap cutoff, no fallback to base)",
               gate_pick=new, changed=bool(new != orig), no_steer_fallback=fb)
    tids = run.ids("test")
    tp = src.p("gens", f"test_{orig}.jsonl")
    orow = next(r for r in rows if r["name"] == orig)
    res["think_steer_pick_report"] = dict(name=orig, val=orow, val_recovery=run.recovery("val150", run.ro("val150", orig), gated=False))
    if os.path.exists(tp):
        st = TE.ROStore(tp)
        if not [i for i in tids if (i, 0) not in st.records]:
            res["think_steer_pick_report"].update(test=F.arm_row(orig, st.records, tids, run.ns, run.cm),
                                                  test_recovery=run.recovery("test", st))
    res["think_steer_pick_report"]["no_steer_fallback"] = fb
    if not res["changed"]:
        print(f"FU_0B unchanged pick {orig} (selection gate): no GPU", flush=True)
        return res
    if pick is None:
        res["gate_pick_report"] = dict(name="base", base=True, val=base, test=run.base_row("test"),
                                        note="no setting within the cutoffs: test = thinking-off (no GPU)",
                                        no_steer_fallback=fb)
        print(f"FU_0B pick changed {orig} -> base: test = thinking-off, no GPU", flush=True)
        return res
    l = int(pick["layer"])
    fit = np.load(src.p("deltas_fit.npz"), allow_pickle=False)
    v = fit[f"d_{l}"].mean(0)
    alpha = C.relative_alpha(pick["strength"], v, float(np.mean(fit[f"hoff_norm_{l}"])))
    if not np.isclose(alpha, pick["alpha"], rtol=1e-6):
        fail(f"0b: recomputed alpha {alpha} != think_steer's {pick['alpha']} for {pick['name']}")
    spec = dict(type="const", layer=l, strength=pick["strength"], alpha=alpha, vec_norm=float(np.linalg.norm(v)))
    bsz, why = run.test_batch_for(pick)
    if run._missing("test", pick["name"], tids):
        run.b()
    old = a.off_completion_batch_size
    a.off_completion_batch_size = bsz
    try:
        t0 = time.time()
        st = TS.run_arm(run.dst, pick["name"], "test", tids, False, spec, TS.const_steering(v, l, alpha),
                        src.cfg["caps_off"])
        if run.led is not None:
            run.led.add(f"gen.test.{pick['name']}", time.time() - t0, "gpu", off_batch=bsz)
    finally:
        a.off_completion_batch_size = old
    with open(run.dst.p("batch_choice.jsonl"), "a") as f:
        f.write(json.dumps(dict(split="test", arm=pick["name"], batch=bsz, why=why, time=time.strftime("%F %T"))) + "\n")
    res["gate_pick_report"] = dict(name=pick["name"], val=pick, val_recovery=run.recovery("val150", run.ro("val150", pick["name"]), gated=False),
                                    test=F.arm_row(pick["name"], st.records, tids,
                                                                                run.ns, run.cm),
                                    test_recovery=run.recovery("test", st), test_batch=bsz, test_batch_why=why,
                                    no_steer_fallback=fb)
    print(f"FU_0B pick changed {orig} -> {pick['name']}: test run", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------- item 1
def layer_rank(rows: Sequence[dict], base: dict, ratio: float) -> List[dict]:
    """Per layer its best row (selection-gate order among rows within the cutoffs; else best overall, flagged), layers
    ranked: within-cutoff layers first, then accuracy, tokens, layer."""
    out = []
    for l in sorted({r["layer"] for r in rows}):
        rl = [r for r in rows if r["layer"] == l]
        ok = [r for r in rl if F.gate_ok(r, base, ratio)]
        best = sorted(ok or rl, key=F.rank_key)[0]
        out.append(dict(layer=l, name=best["name"], strength=best["strength"], alpha=best["alpha"], acc=best["acc"],
                        mean_gen_tokens=best["mean_gen_tokens"], within_cutoffs=bool(ok)))
    return sorted(out, key=lambda e: (not e["within_cutoffs"], -e["acc"], e["mean_gen_tokens"], e["layer"]))


def item_1(run: Run) -> dict:
    a = run.a
    strengths = C.parse_strengths(a.item1_strengths) if a.item1_strengths else list(run.src.cfg["strengths"])
    base = run.base_row("val")
    rows, gens = [], {}
    o = 0
    for l in _ints(a.item1_layers):
        vid = run.mean_vec(l)
        for s in strengths:
            c = run.conf("answer_start", [(l, vid, s, run.alpha(l, s))])
            g = run.gen("val", c, order=o)
            o += 1
            gens[g["arm"]] = g
            rows.append(dict(g["row"], layer=l, strength=s, alpha=run.alpha(l, s), rel=run.rel(l, s)))
    pick, info = F.select_gate(rows, base, run.ratio)
    rank = layer_rank(rows, base, run.ratio)
    res = dict(rows=rows, base_val=base, gate=info, layer_rank=rank, strengths=strengths)
    res["pick"] = run.settle("item1", rows, pick, base, randoms=True, reason=info["reason"])
    res["pick_conf"] = pick["conf"] if pick else None
    return res


# ------------------------------------------------------------------------------------------------------- item 2
def item_2(run: Run) -> dict:
    a = run.a
    i1 = run.load_item("1")
    base = run.base_row("val")
    decays = _floats(a.fade_decays)
    rows, gens = [], {}
    o = 0
    plan = []
    for e in i1["layer_rank"][:a.fade_layers]:
        l = int(e["layer"])
        g = [s for s in run.grid(l, i1["strengths"]) if s != 0]
        best = e["strength"]
        k = g.index(best)
        sts = [best] + ([g[k - 1]] if k > 0 else [])
        plan.append(dict(layer=l, strengths=sts))
        for s in sts:
            for D in decays:
                c = run.conf("fading", [(l, run.mean_vec(l), s, run.alpha(l, s))], D, a.fade_family)
                gg = run.gen("val", c, order=o)
                o += 1
                gens[gg["arm"]] = gg
                rows.append(dict(gg["row"], layer=l, strength=s, alpha=run.alpha(l, s), decay=D, family=a.fade_family))
    pick, info = F.select_gate(rows, base, run.ratio)
    allrows = [dict(r, order=k) for k, r in enumerate(i1["rows"] + rows)]
    overall, info_all = F.select_gate(allrows, base, run.ratio)
    fading_wins = bool(overall is not None and overall.get("decay") is not None)
    winner = (dict(policy="fading", decay=overall["decay"], family=overall["family"]) if fading_wins else
              dict(policy="answer_start"))
    res = dict(rows=rows, plan=plan, base_val=base, gate=info, gate_with_item1=info_all, winner=winner,
               fading_wins=fading_wins,
               family_note="linear: full strength at the answer start, exactly 0 from offset D on (compact support: "
                           "after D tokens the computation is the unsteered one, so the every-token failure mode "
                           "(loops, cap hits) cannot persist; exp never reaches 0)")
    res["fading_pick_conf"] = (dict(decay=pick["decay"], family=pick["family"], layer=pick["layer"],
                                    strength=pick["strength"]) if pick else None)
    res["pick"] = run.settle("item2", rows, pick, base, reason=info["reason"])
    print(f"FU_ITEM2 winner {winner}", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------ item 2b
def load_pw_rows(run: Run) -> List[dict]:
    """think_tf "main" records of the FIT split (read only). Refused unless every scored id is a fit id (never the
    test-split tf data, never val)."""
    a = run.a
    p = os.path.join(run.src.out, a.pw_tf_dir, "main.jsonl")
    if not os.path.exists(p):
        fail(f"item 2b: {p} missing (the orchestrator's fit-split think_tf pass; --pw-tf-dir)")
    rows, hdr = [], None
    for line in open(p):
        if not line.strip():
            continue
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "header" in o:
            hdr = o["header"]
            continue
        if not o.get("excluded"):
            rows.append(o)
    if hdr is None or hdr.get("condition") != "main":
        fail(f"item 2b: {p} is not a think_tf 'main' condition file")
    import think_tf as TFm
    want = dict(config=run.src.gen_hash, tf_version=TFm.TF_VERSION, split="fit")
    got = {k: hdr.get(k) for k in want}
    if got != want:
        fail(f"item 2b: {p} header {got} does not match the pair ({want}): built from another config / think_tf "
             "version")
    fit = set(run.src.splits["fit"])
    bad = [o["id"] for o in rows if o["id"] not in fit]
    if bad:
        fail(f"item 2b: {len(bad)} records of {p} are not fit-split ids (e.g. {bad[0]}): refusing (test/val tf data "
             "must never weight the policy)")
    if len(rows) < 50:
        fail(f"item 2b: only {len(rows)} scored fit rows in {p}")
    return rows


def item_2b(run: Run) -> dict:
    """Position weighting from FIT-split teacher forcing: push = vector x strength x w(t), w from the fit top-1
    disagreement rate by generated offset (fu_core.pw_buckets); same layers / strengths / selection gate as item 2."""
    a = run.a
    i1 = run.load_item("1")
    base = run.base_row("val")
    pw = F.pw_buckets(load_pw_rows(run), a.pw_horizon, a.pw_min_obs, a.pw_clip)
    print(f"FU_PW buckets {pw['buckets']} rate0 {pw['rate0']:.3f} max_raw_w {pw['max_raw_w']:.3f} rows {pw['n_rows']}",
          flush=True)
    rows, plan, o = [], [], 0
    for e in i1["layer_rank"][:a.fade_layers]:
        l = int(e["layer"])
        g = run.grid(l, i1["strengths"])
        k = g.index(e["strength"])
        sts = [e["strength"]] + ([g[k - 1]] if k > 0 else [])
        plan.append(dict(layer=l, strengths=sts))
        for s_ in sts:
            c = run.conf("pw", [(l, run.mean_vec(l), s_, run.alpha(l, s_))], pw["buckets"])
            gg = run.gen("val", c, order=o)
            o += 1
            rows.append(dict(gg["row"], layer=l, strength=s_, alpha=run.alpha(l, s_)))
    pick, info = F.select_gate(rows, base, run.ratio)
    res = dict(rows=rows, plan=plan, base_val=base, gate=info, weights=pw,
               note="compared with item 2's fading pick in summary.md; never a policy for items 3-5")
    res["pick"] = run.settle("item2b", rows, pick, base, reason=info["reason"])
    return res


# ------------------------------------------------------------------------------------------------------- item 3
def extract_extra(run: Run, layers: Sequence[int]) -> dict:
    """d_L = h_L(on prompt + trace + </think> + template suffix) - h_L(off prompt) at the answer start, for layers
    think_steer did not extract (prefill only, from the cached thinking-on traces; fit / val / test). Same inputs and
    extraction code as think_steer stage 1 (build_delta_inputs + extract_last)."""
    out = {}
    if not layers:
        return out
    for split in ("fit", "val", "test"):
        path = run.dst.p(f"deltas_extra_{split}.npz")
        ids = run.splits[split]
        if os.path.exists(path):
            z = np.load(path, allow_pickle=False)
            if sorted(int(x) for x in z["layers"]) == sorted(layers) and str(z["config"]) == run.dst.gen_hash and \
                    [str(x) for x in z["ids_all"]] == list(ids):
                out[split] = int(len(z["ids"]))
                continue
            fail(f"{path} was built for other layers / config / ids; use a new --fu-tag or delete it")
        b = run.b()
        t0 = time.time()
        store = run.ro(split, "on")
        keep, on_s, off_s, _, _ = TS.build_delta_inputs(run.dst, store, ids)
        H_on = TS.extract_last(b, on_s, layers, run.src.cfg["extract_mode"])
        H_off = TS.extract_last(b, off_s, layers, run.src.cfg["extract_mode"])
        ref = np.load(run.src.p(f"deltas_{split}.npz"), allow_pickle=False)
        ref_ids = [str(x) for x in ref["ids"]]
        if [i for i in ref_ids if i in set(ids)] != keep:
            fail(f"extract {split}: kept ids differ from think_steer's deltas_{split}.npz")
        arrs = dict(ids=np.array(keep), ids_all=np.array(list(ids)), layers=np.array(sorted(layers)),
                    config=np.array(run.dst.gen_hash))
        for l in layers:
            arrs[f"d_{l}"] = (H_on[l] - H_off[l]).astype(np.float32)
            arrs[f"hoff_norm_{l}"] = np.linalg.norm(H_off[l], axis=1)
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arrs)
        os.replace(tmp, path)
        if run.led is not None:
            run.led.add(f"extract.{split}", time.time() - t0, "gpu", n_rows=len(keep))
        out[split] = len(keep)
        print(f"FU_EXTRACT {split} layers {list(layers)} kept {len(keep)}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    return out


def all_zero_event(item: str, variant: str, final, fb_label: str, fb_row: dict, scores: dict, why: str) -> dict:
    """User decision (rev 3): a coordinate ascent that ends with EVERY layer at 0 does not pick "no steering"; it falls
    back to the best single layer at its original strength (the search's start point). Loud line + record."""
    ev = dict(fired=True, item=item, variant=variant, final_state=list(final), fallback=fb_label, reason=why,
              fallback_val_acc=fb_row.get("acc"), fallback_val_loop=fb_row.get("loop_rate"), val_scores=scores)
    print(f"FU_ALL_ZERO item={item} variant={variant} final={list(final)} fallback={fb_label} "
          f"val_acc={fb_row.get('acc')} loop={fb_row.get('loop_rate')} val_scores={json.dumps(scores)}", flush=True)
    return ev


def ref_ca(run: Run, layers, grid, init, passes, policy, decay, family, split="val", item="3c") -> dict:
    """The reference: plain coordinate ascent on val ACCURACY (generation-scored), selection-gate cutoffs on every move."""
    base = run.base_row(split)
    cache: Dict[tuple, dict] = {}

    def evaluate(state):
        if state not in cache:
            c = run.state_conf(layers, grid, state, policy, decay, family)
            g = run.gen(split, c)
            cache[state] = dict(g, conf=c)
        return cache[state]["row"]

    def pick_line(cands, res, j, cur):
        ok = [c for c in cands if F.gate_ok(res[c], base, run.ratio)]
        if not ok:
            return cur
        return sorted(ok, key=lambda c: (F.rank_key(res[c])[:2], c[j]))[0]

    def accept(c, cur):
        okc, okr = F.gate_ok(c, base, run.ratio), F.gate_ok(cur, base, run.ratio)
        return bool(okc and (not okr or c["acc"] > cur["acc"])), dict(acc=c["acc"], cur_acc=cur["acc"])

    final, hist = F.coordinate_ascent(init, passes, [len(g) for g in grid], evaluate, pick_line, accept)
    fr = cache[final]
    pick, info = F.select_gate([fr["row"]] if fr["conf"]["entries"] else [], base, run.ratio)
    pick_state, fallback = final, dict(fired=False)
    nz = lambda st: [grid[q][st[q]] != 0 for q in range(len(st))]     # noqa: E731
    if not any(nz(final)):              # defensive guard only: grids hold no 0 since rev 4
        if any(nz(init)):
            fb, why = tuple(init), "the search's start point (best single layer at its original strength)"
        else:            # (d) starts from zero: the best single-layer state its first pass generated
            singles = [st for st in cache if sum(nz(st)) == 1]
            if not singles:
                fail(f"{item}: all-zero end and no single-layer state to fall back to")
            fb = sorted(singles, key=lambda st: (not F.gate_ok(cache[st]["row"], base, run.ratio),
                                                 F.rank_key(cache[st]["row"])[:2], st))[0]
            why = "start was zero: the best single-layer state of the search (selection-gate order)"
        evaluate(fb)
        pick_state, fr, pick = fb, cache[fb], cache[fb]["row"]
        fallback = all_zero_event(item, "ref", final, run.label(cache[fb]["conf"]), cache[fb]["row"],
                                  {run.label(v["conf"]): v["row"]["acc"] for v in cache.values()}, why)
    return dict(layers=list(layers), grid=[[x for x in g] for g in grid], init=list(init), passes=passes,
                final_state=list(final), pick_state=list(pick_state), all_zero_fallback=fallback,
                final_label=run.label(cache[final]["conf"]), final_row=cache[final]["row"], gate=info,
                history=hist, n_configs=len(cache), _final=fr, _pick=pick, _rows=[v["row"] for v in cache.values()],
                _base=base)


def item_3(run: Run) -> dict:
    a = run.a
    i1 = run.load_item("1")
    run.load_item("2")
    policy, decay, family = run.policy()
    base = run.base_row("val")
    top = [dict(e) for e in i1["layer_rank"][:a.top_k]]
    start_note = "best single = item 1's pick (answer-start ranking)"
    if policy == "fading":
        # the best single layer under the fading policy is item 2's fading pick: it leads the CA and sets its start
        fp = run.load_item("2").get("fading_pick_conf")
        if fp:
            hit = [e for e in top if int(e["layer"]) == int(fp["layer"])]
            if not hit:
                fail(f"item 2's fading pick layer {fp['layer']} is not among item 1's top-{a.top_k} layers")
            hit[0]["strength"] = fp["strength"]
            top = hit + [e for e in top if int(e["layer"]) != int(fp["layer"])]
            start_note = "best single = item 2's fading pick (its layer first, its strength); others by item 1's rank"
    layers = [int(e["layer"]) for e in top]
    k = len(layers)
    res = dict(policy=dict(policy=policy, decay=decay, family=family), top_layers=layers, base_val=base, top=top,
               ranking_note="top-k layers ranked by item 1's answer-start rows; " + start_note)
    # (a) best single layer: item 1's pick (answer-start) or item 2's fading pick
    src_item = run.load_item("2" if policy == "fading" else "1")
    res["a"] = dict(src=f"item{'2' if policy == 'fading' else '1'}", pick=src_item["pick"])
    # (b) top-k layers, each at its best single-layer alpha / k
    ent = [(int(e["layer"]), run.mean_vec(int(e["layer"])), f"{F.skey(e['strength'])}/{k}",
            run.alpha(int(e["layer"]), e["strength"]) / k) for e in top]
    cb = run.conf(policy, ent, decay, family)
    gb = run.gen("val", cb)
    pb, ib = F.select_gate([gb["row"]], base, run.ratio)
    res["b"] = dict(conf=run.ident(cb), alphas_over_k=[x[3] for x in ent], gate=ib,
                    pick=run.settle("item3b", [gb["row"]], pb, base, reason=ib["reason"]), val_row=gb["row"])
    # (c) coordinate ascent on the top-k, from the best single layer
    ca_s = C.parse_strengths(a.ca_strengths) if a.ca_strengths else list(i1["strengths"])
    grid = [run.grid(l, ca_s) for l in layers]
    if top[0]["strength"] not in grid[0]:
        fail(f"--ca-strengths {ca_s} lacks the best single strength {top[0]['strength']} (CA start)")
    # grids hold no 0 (user rev 4: a layer cannot be switched off): the best single layer at its strength, the other
    # layers at their WEAKEST grid value (index 0, the closest to "off")
    init = tuple([grid[0].index(top[0]["strength"])] + [0] * (k - 1))
    passes = [list(range(1, k)), list(range(k))]
    rc = ref_ca(run, layers, grid, init, passes, policy, decay, family, item="3c")
    fr, pk, rws, bs = rc.pop("_final"), rc.pop("_pick"), rc.pop("_rows"), rc.pop("_base")
    rc["pick"] = run.settle("item3c", rws, pk, bs, reason=rc["gate"]["reason"])
    rc["pick"]["all_zero_fallback"] = rc["all_zero_fallback"]
    res["c"] = rc
    return res


def item_3d(run: Run) -> dict:
    """3(d) equidistant layers ending at the last layer (rev 8: runs AFTER item 4). Search mode decided by item 4's
    comparison on 3(c): teacher-forced search + generated shortlist (V1's procedure) iff the V1 pick's val accuracy
    >= the generation-scored reference pick's val accuracy - k items (k = ceil(k_frac x n val)); else the
    generation-scored coordinate ascent. The decision is logged (FU_3D_MODE) and stored."""
    a = run.a
    i1, i3, i4 = run.load_item("1"), run.load_item("3"), run.load_item("4")
    p = i3["policy"]
    policy, decay, family = p["policy"], p["decay"], p["family"]
    top = [dict(e) for e in i3["top"]]
    res = dict(policy=p, mode=i4["tf_vs_gen"])
    mode = i4["tf_vs_gen"]["mode_3d"]
    print(f"FU_3D_MODE {mode} ({i4['tf_vs_gen']['rule']}: tf {i4['tf_vs_gen']['tf_val_acc']:.3f} vs gen "
          f"{i4['tf_vs_gen']['gen_val_acc']:.3f}, k {i4['tf_vs_gen']['k_items']}/{i4['tf_vs_gen']['n_val']})", flush=True)
    ca_s = C.parse_strengths(a.ca_strengths) if a.ca_strengths else list(i1["strengths"])
    # (d) equidistant layers ending at the last layer: extraction of the missing deltas, CA from a non-zero start
    eq = _ints(a.equi_layers)
    nl = int(json.load(open(run.src.p("deltas_meta.json")))["num_layers"])
    if max(eq) != nl - 1:
        fail(f"--equi-layers {eq} must end at the last layer {nl - 1}")
    have = set(int(x) for x in np.load(run.src.p("deltas_fit.npz"), allow_pickle=False)["layers"])
    res["d_extract"] = extract_extra(run, [l for l in eq if l not in have])
    gridd = [run.grid(l, ca_s) for l in eq]
    # non-zero start (user rev 4): every equidistant layer at the grid value whose RELATIVE strength is nearest the
    # best single layer's (3(a): item 1's top-ranked layer at its best strength, or item 2's fading pick)
    r_star = run.rel(int(top[0]["layer"]), top[0]["strength"])
    init_d = tuple(min(range(len(gridd[q])), key=lambda i, q=q: (abs(run.rel(l, gridd[q][i]) - r_star), i))
                   for q, l in enumerate(eq))
    res["d_start"] = dict(source_layer=int(top[0]["layer"]), source_strength=top[0]["strength"], rel=r_star,
                          start=[gridd[q][i] for q, i in enumerate(init_d)])
    passes = [list(range(len(eq))), list(range(len(eq)))]
    if mode == "generation":
        rd = ref_ca(run, eq, gridd, init_d, passes, policy, decay, family, item="3d")
        fr, pk, rws, bs = rd.pop("_final"), rd.pop("_pick"), rd.pop("_rows"), rd.pop("_base")
        rd["pick"] = run.settle("item3d", rws, pk, bs, reason=rd["gate"]["reason"])
        rd["pick"]["all_zero_fallback"] = rd["all_zero_fallback"]
        rd["pick_state"] = rd["pick_state"]
    else:
        rd = tf_search(run, "val", eq, gridd, init_d, passes, policy, decay, family, "V1")
        base = run.base_row("val")
        rows, gens = [], {}
        for o, st in enumerate(rd["shortlist"]):
            c = run.state_conf(eq, gridd, tuple(st), policy, decay, family)
            g = run.gen("val", c, order=o)
            gens[g["arm"]] = dict(g, conf=c, state=st)
            rows.append(dict(g["row"], state=st))
        pk, info = F.select_gate(rows, base, run.ratio)
        rd.update(layers=list(eq), grid=[[x for x in g] for g in gridd], init=list(init_d), passes=passes, rows=rows,
                  gate=info, all_zero_fallback=dict(fired=False))
        rd["pick"] = run.settle("item3d", rows, pk, base, reason=info["reason"])
        # item 5's strengths-only init: the picked shortlist state (else the search's end state)
        lab = rd["pick"].get("label")
        hit = [r["state"] for r in rows if r.get("label") == lab]
        rd["pick_state"] = list(hit[0]) if hit else list(rd["final_state"])
    res["d"] = rd
    return res


# ------------------------------------------------------------------------------------------------------- item 4
def tf_search(run: Run, split: str, layers, grid, init, passes, policy, decay, family, variant: str) -> dict:
    """V1-V5 search on the teacher-forced score (per-item arrays, no generation)."""
    scores: Dict[tuple, np.ndarray] = {}
    a = run.a

    def evaluate(state):
        if state not in scores:
            scores[state] = run.tf_score(split, run.state_conf(layers, grid, state, policy, decay, family))
        return dict(items=scores[state], mean=float(scores[state].mean()))

    def pick_line(cands, res, j, cur):
        line = sorted(cands, key=lambda c: c[j])
        sc = [res[c]["mean"] for c in line]
        if variant == "V4":
            sc = F.flat_scores(sc)
        best = max(range(len(line)), key=lambda q: (sc[q], -q))
        return line[best]

    def accept(c, cur):
        if variant == "V1":
            return bool(c["mean"] > cur["mean"]), dict(gain=c["mean"] - cur["mean"])
        return F.accept_paired(c["items"], cur["items"], a.n_boot_accept, seed=0)

    final, hist = F.coordinate_ascent(init, passes, [len(g) for g in grid], evaluate, pick_line, accept)
    means = {s: float(v.mean()) for s, v in scores.items()}
    if variant == "V4":           # shortlist by the flat score along each visited state's own line
        flat = {}
        for s in scores:
            vals = []
            for j in range(len(s)):
                line = [tuple(g if q == j else s[q] for q in range(len(s))) for g in range(len(grid[j]))]
                if all(x in means for x in line):
                    vals.append(F.flat_scores([means[x] for x in line])[s[j]])
            flat[s] = min(vals) if vals else means[s]
        rank = flat
    else:
        rank = means
    zero = None                          # grids hold no 0 since rev 4: every state is a steering config
    # the CA end point and its start (the best single layer, as for the reference) are always generated
    sl = F.shortlist(rank, a.shortlist, exclude=[], must=[final, tuple(init)])
    return dict(final_state=list(final), history=hist, n_scored=len(scores), shortlist=[list(s) for s in sl],
                scores={",".join(map(str, s)): means[s] for s in scores}, rank_scores={",".join(map(str, s)): rank[s]
                                                                                   for s in rank})


def item_4(run: Run) -> dict:
    a = run.a
    i3 = run.load_item("3")
    i1 = run.load_item("1")
    p = i3["policy"]
    policy, decay, family = p["policy"], p["decay"], p["family"]
    layers = [int(l) for l in i3["c"]["layers"]]
    ca_s = C.parse_strengths(a.ca_strengths) if a.ca_strengths else list(i1["strengths"])
    full = [run.grid(l, ca_s) for l in layers]
    coarse_s = C.parse_strengths(a.coarse_strengths)
    coarse = [run.grid(l, coarse_s) for l in layers]
    init_full = tuple(int(x) for x in i3["c"]["init"])
    best_s = full[0][init_full[0]]
    init_coarse = tuple([coarse[0].index(F.snap(best_s, coarse[0], float(np.linalg.norm(run.vecs[run.mean_vec(layers[0])])),
                                                run.hn[layers[0]]))] + [0] * (len(layers) - 1))
    k = len(layers)
    variants = [v for v in a.variants.split(",") if v]
    if any(v not in VARIANTS for v in variants):
        fail(f"unknown variants {variants} (V5 was folded into the 400-item val in rev 7)")
    res = dict(policy=p, layers=layers, reference=dict(src="item3.c", final_label=i3["c"]["final_label"],
                                                         pick=i3["c"]["pick"]), variants={})
    for v in variants:
        split = "val"
        if v in ("V1", "V2"):
            grid, init, passes = full, init_full, [list(range(1, k)), list(range(k))]
        else:
            grid, init, passes = coarse, init_coarse, [list(range(k))]
        s = tf_search(run, split, layers, grid, init, passes, policy, decay, family, v)
        base = run.base_row(split)
        base_acc = F.item_acc(run.base_store(split).records, run.ids(split), run.ns, run.cm)
        kk = F.k_items(len(run.ids(split)), a.k_frac)
        rows, gens = [], {}
        for o, st in enumerate(s["shortlist"]):
            c = run.state_conf(layers, grid, tuple(st), policy, decay, family)
            g = run.gen(split, c, order=o)
            gens[g["arm"]] = dict(g, conf=c)
            rows.append(dict(g["row"], state=st))
        accept = None
        if v != "V1":
            def accept(r, b_, gens=gens):
                return F.accept_paired(gens[r["name"]]["acc"], base_acc, a.n_boot_accept, seed=0, k=kk)[0]
        pick, info = F.select_gate(rows, base, run.ratio, accept)
        fallback = dict(fired=False)
        fs = s["final_state"]
        if not any(grid[q][fs[q]] != 0 for q in range(len(fs))):   # defensive guard (grids hold no 0 since rev 4)
            c = run.state_conf(layers, grid, tuple(init), policy, decay, family)
            pick = run.gen(split, c)["row"]
            fallback = all_zero_event("4", v, s["final_state"], run.label(c), pick, s["scores"],
                                      "the search's start point (best single layer at its original strength)")
        s.update(split=split, k_items=kk, rows=rows, base_val=base, gate=info, all_zero_fallback=fallback,
                 grid=[[x for x in gg] for gg in grid], init=list(init), passes=passes,
                 pick=run.settle(f"item4{v}", rows, pick, base, val_split=split, reason=info["reason"]))
        s["pick"]["all_zero_fallback"] = fallback
        res["variants"][v] = s
        print(f"FU_ITEM4 {v} pick {s['pick']['label']} val {s['pick']['val']['acc']:.3f} "
              f"test {s['pick']['test']['acc']:.3f}", flush=True)
    # rev 8: generation-scored (reference 3(c)) vs teacher-forced-scored (V1: TF search + generated shortlist) on
    # val -> the search mode of item 3(d), which runs after this item
    if "V1" not in res["variants"]:
        fail("item 4 needs V1 for the 3(d) search-mode decision")
    n = len(run.ids("val"))
    kk = F.k_items(n, a.k_frac)
    tf_pk, gen_pk = res["variants"]["V1"]["pick"], i3["c"]["pick"]
    tf_acc = float(tf_pk["val"]["acc"])
    gen_acc = float(gen_pk["val"]["acc"])

    def fb(pk):
        n_ = pk.get("no_steer_fallback") or {}
        return "nothing within cutoffs (off)" if pk.get("base") else ("no-steer fallback" if n_.get("fired") else "")
    ok = tf_acc >= gen_acc - kk / n - 1e-12
    res["tf_vs_gen"] = dict(rule="TF (V1) pick val acc >= generation (3c reference) pick val acc - k/n",
                            tf_val_acc=tf_acc, gen_val_acc=gen_acc, k_items=kk, n_val=n,
                            mode_3d="teacher_forced" if ok else "generation",
                            tf_pick_fallback=fb(tf_pk), gen_pick_fallback=fb(gen_pk))
    print(f"FU_3D_MODE_DECISION {res['tf_vs_gen']['mode_3d']} (tf {tf_acc:.3f} vs gen {gen_acc:.3f}, k {kk}/{n})",
          flush=True)
    return res


# ------------------------------------------------------------------------------------------------------- item 5
def item_5(run: Run) -> dict:
    import fu_mlx as FM
    a = run.a
    i3 = run.load_item("3")
    p = i3["policy"]
    policy, decay, family = p["policy"], p["decay"], p["family"]
    if TS.model_family(a.model) != "qwen3" and not a.allow_item5_model:
        fail(f"item 5 calls the decoder layers directly; verified for the qwen3 family only (got {a.model})")
    b = run.b()
    pad = getattr(b.tokenizer, "pad_token_id", None) or 0
    sched = run.sched(policy, decay, family)
    # ---- training data (fit): labels from one unsteered teacher-forced pass, sampled positions, base states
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
    vitems, vrows, _ = run.tf_rows("val")
    base = run.base_row("val")
    res = dict(policy=p, fit_rows=len(rows), fit_excluded=excl, n_div=n_div, n_agree=n_agr, sets={})
    # strengths-only init = item 3's PICK state (the all-zero fallback when the CA ended at all zeros; rev 3)
    i3d = run.load_item("3d")
    i3 = dict(i3, d=i3d["d"])
    sets = {"top3": (i3["c"]["layers"], i3["c"]["grid"], i3["c"]["pick_state"]),
            "equi": (i3["d"]["layers"], i3["d"]["grid"], i3["d"]["pick_state"])}
    for nm, key in (("top3", "c"), ("equi", "d")):
        if i3[key]["all_zero_fallback"].get("fired"):
            print(f"FU_ALL_ZERO item=5 set={nm} init=item3{key} fallback {i3[key]['all_zero_fallback']['fallback']} "
                  f"(item 3's CA ended at all zeros)", flush=True)
    for name, (layers, grid, state) in sets.items():
        layers = [int(l) for l in layers]
        for l in layers:
            run.mean_vec(l)
        hn = [run.hn[l] for l in layers]
        U0 = np.stack([run.vecs[run.mean_vec(l)] for l in layers])
        r0 = np.asarray([run.rel(l, grid[q][state[q]]) if grid[q][state[q]] != 0 else 0.0
                         for q, l in enumerate(layers)], np.float32)

        def to_conf(U, r, layers=layers, hn=hn):
            ent = []
            for q, l in enumerate(layers):
                vec = (float(r[q]) * hn[q] * (U[q] / np.linalg.norm(U[q]))).astype(np.float32)
                if float(r[q]) == 0.0:
                    continue
                vid = f"learned:{F.vec_sha(vec)}"
                run.vecs[vid] = vec
                ent.append((l, vid, "learned", 1.0))
            return run.conf(policy, ent, decay, family)

        def eval_fn(U, r):
            c = to_conf(U, r)
            return dict(tf_score=float(run.tf_score("val", c).mean()))

        fin_rows, gens, runs = [], {}, {}
        for lam in _floats(a.train_lams):
            tag = f"{name}_lam{lam:g}"
            key = F.chash(dict(settings=run.settings_hash, set=name, lam=lam, layers=layers, r0=r0.tolist(),
                               U0=F.vec_sha(U0)))
            ck = run.dst.p("learned", f"{tag}_{key}.npz")
            if os.path.exists(ck):
                z = np.load(ck, allow_pickle=False)
                tr = dict(best=dict(U=z["U"], r=z["r"], step=int(z["step"]), tf_score=float(z["tf_score"])),
                          history=json.loads(str(z["history"])), peak_gb=float(z["peak_gb"]))
            else:
                t0 = time.time()
                try:
                    tr = FM.train_pushes(b, data, layers, hn, U0, r0, sched, lam, a.train_steps, a.train_lr,
                                         a.train_tok_budget, a.train_max_rows, a.train_seed, eval_fn,
                                         a.train_eval_every, pad, mem_limit_gb=a.mem_limit_gb)
                except FM.MemLimit as e:
                    fail(str(e))
                if run.led is not None:
                    run.led.add(f"train.{tag}", time.time() - t0, "gpu", steps=a.train_steps)
                if tr["best"] is None:
                    fail(f"train {tag}: no checkpoint scored")
                os.makedirs(os.path.dirname(ck), exist_ok=True)
                np.savez(ck + ".tmp.npz", U=tr["best"]["U"], r=tr["best"]["r"], step=tr["best"]["step"],
                         tf_score=tr["best"]["tf_score"], history=json.dumps(tr["history"], default=str),
                         peak_gb=tr["peak_gb"])
                os.replace(ck + ".tmp.npz", ck)
            c = to_conf(tr["best"]["U"], tr["best"]["r"])
            g = run.gen("val", c, order=len(fin_rows))
            gens[g["arm"]] = dict(g, conf=c)
            fin_rows.append(dict(g["row"], lam=lam, step=tr["best"]["step"], tf_score=tr["best"]["tf_score"],
                                 r=[float(x) for x in tr["best"]["r"]]))
            runs[tag] = dict(history=tr["history"], best_step=tr["best"]["step"], peak_gb=tr["peak_gb"],
                             checkpoint=os.path.relpath(ck, run.dst.out))
        init_conf = to_conf(U0, r0)
        pick, info = F.select_gate(fin_rows, base, run.ratio)
        res["sets"][name] = dict(layers=layers, r0=[float(x) for x in r0], init_label=run.label(init_conf),
                                 init_tf_score=float(run.tf_score("val", init_conf).mean()) if init_conf["entries"]
                                 else None, runs=runs, rows=fin_rows, gate=info,
                                 pick=run.settle(f"item5_{name}", fin_rows, pick, base, reason=info["reason"]))
    return res


# ------------------------------------------------------------------------------------------------------- report
def _cell(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def picks_of(r: dict, item: str) -> List[Tuple[str, dict]]:
    if item == "0b":
        out = [("0b think_steer pick (generated)", r.get("think_steer_pick_report"))]
        gp = r.get("gate_pick_report") or r.get("guarded_pick_report") or r.get("rule0_pick_report")   # older item0b.json
        if gp:
            out.append(("0b gate pick (generated)", gp))
        return out
    if item in ("1", "2"):
        return [(f"{item} pick" + (" (fading)" if item == "2" else ""), r.get("pick"))]
    if item == "2b":
        return [("2b pick (position-weighted, fit tf)", r.get("pick"))]
    if item == "3":
        return [("3a best single", r["a"]["pick"]), ("3b top-k x 1/k", r["b"]["pick"]),
                ("3c CA top-k (reference)", r["c"]["pick"])]
    if item == "3d":
        return [(f"3d equidistant ({r['mode']['mode_3d']} search)", r["d"]["pick"])]
    if item == "4":
        return [(f"4 {v}", s["pick"]) for v, s in r["variants"].items()]
    if item == "5":
        return [(f"5 {k}", s["pick"]) for k, s in r["sets"].items()]
    return []


def report(run: Run) -> dict:
    rows = []
    for item in ITEMS[:-1]:
        p = run.dst.p(f"item{item}.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        for name, pk in picks_of(r, item):
            if not pk:
                continue
            v, t = pk.get("val") or {}, pk.get("test") or {}
            fbk = (pk.get("all_zero_fallback") or {}).get("fired")
            nsf = pk.get("no_steer_fallback") or {}
            tag = (" [ALL-ZERO fallback]" if fbk else "") + (
                " [NO-STEER fallback]" if nsf.get("fired") and nsf.get("setting") else
                " [NO-STEER: nothing within cutoffs]" if nsf.get("fired") else "")
            rows.append(dict(row=name + tag, label=pk.get("label", pk.get("name")),
                             all_zero_fallback=bool(fbk), no_steer_fallback=bool(nsf.get("fired")), val_loop=(pk.get("val") or {}).get("loop_rate"),
                             test_loop=(pk.get("test") or {}).get("loop_rate"),
                             val_acc=v.get("acc"), test_acc=t.get("acc"),
                             val_R=(pk.get("val_recovery") or {}).get("R"),
                             test_R=(pk.get("test_recovery") or {}).get("R"),
                             test_R_lo=(pk.get("test_recovery") or {}).get("lo"),
                             test_R_hi=(pk.get("test_recovery") or {}).get("hi"),
                             val_len=v.get("length"), test_len=t.get("length"), val_gate=v.get("gate")))
    md = ["| row | config | val acc | test acc | val R | test R [95% CI] | val tok mean/med/p95/max | "
          "test tok mean/med/p95/max | val cap/loop | test cap/loop | val gate flagged (verdict; P(any FA)) |",
          "|" + "---|" * 11]
    for r in rows:
        def ln(x):
            return "-" if not x else f"{x['mean']:.0f}/{x['median']:.0f}/{x['p95']:.0f}/{x['max']}"

        def cl(x):
            return "-" if not x else f"{x['cap_hit_rate']:.3f}/{x['loop_rate']:.3f}"

        def gt(g):
            return "-" if not g else (f"{g['flagged']}/{g['n']} ({g['verdict']}"
                                      f"{'; confirmed loops ' + str(g['confirmed_loops']) if 'confirmed_loops' in g else ''}"
                                      f"; {g['p_any_false_alarm']:.3f})")
        md.append(f"| {r['row']} | {r['label']} | {_cell(r['val_acc'])} | {_cell(r['test_acc'])} | {_cell(r['val_R'], 2)} | "
                  f"{_cell(r['test_R'], 2)} [{_cell(r['test_R_lo'], 2)}, {_cell(r['test_R_hi'], 2)}] | {ln(r['val_len'])} | "
                  f"{ln(r['test_len'])} | {cl(r['val_len'])} | {cl(r['test_len'])} | {gt(r.get('val_gate'))} |")
    base = dict(val=run.base_row("val"), test=run.base_row("test"))
    F.write_json(run.dst.p("summary.json"), dict(rows=rows, off=base))
    p4 = run.dst.p("item4.json")
    if os.path.exists(p4):
        tv = json.load(open(p4)).get("tf_vs_gen")
        if tv:
            flag = [f"TF (V1) pick: {tv['tf_pick_fallback']}" for _ in [0] if tv.get("tf_pick_fallback")] + \
                [f"generation (3c) pick: {tv['gen_pick_fallback']}" for _ in [0] if tv.get("gen_pick_fallback")]
            md.append("")
            md.append(f"3(d) search mode: **{tv['mode_3d']}** (TF val acc {tv['tf_val_acc']:.3f} vs generation "
                      f"{tv['gen_val_acc']:.3f}, k {tv['k_items']}/{tv['n_val']})" +
                      (f" -- **WARNING: the rule compared fallback picks ({'; '.join(flag)})**" if flag else ""))
    with open(run.dst.p("summary.md"), "w") as f:
        f.write(f"# think_followups {run.a.model} {run.a.task}\n\nthinking-off val acc {base['val']['acc']:.3f}, test "
                f"{base['test']['acc']:.3f}. R = (arm - off) / (on - off) at the matched cap; selection gate everywhere.\n\n")
        f.write("\n".join(md) + "\n")
    print(f"FU_REPORT {len(rows)} rows -> {run.dst.p('summary.md')}", flush=True)
    return dict(rows=len(rows))


ITEM_FN = {"0b": item_0b, "1": item_1, "2": item_2, "2b": item_2b, "3": item_3, "4": item_4, "3d": item_3d,
           "5": item_5}


# --------------------------------------------------------------------------------------------------------- main
def check_stage4_settings(src) -> None:
    """The selection gate's ratio, item 1's grid, n_boot and the random-control seeds come from these args: they must equal the
    pair's stage4_config.json (config.json holds only the generation config)."""
    p = src.p("stage4_config.json")
    if not os.path.exists(p):
        fail(f"{p} missing (think_steer stage 4 has not run)")
    s4 = json.load(open(p))
    want = json.loads(json.dumps({k: src.cfg[k] for k in TS.STAGE_KEYS[4]}))
    bad = sorted(k for k in want if s4.get(k) != want[k])
    if bad:
        fail(f"args {bad} differ from the pair's stage4_config.json ({ {k: s4.get(k) for k in bad} })")


def fu_dir(a, src) -> str:
    return os.path.join(a.fu_out_root, a.model, os.path.basename(src.out) + (f"_{a.fu_tag}" if a.fu_tag else ""))


def main(argv=None, backend=None) -> int:
    a = build_parser().parse_args(argv)
    if a.task != "gsm8k":
        fail("think_followups is GSM8K only")
    src = TE.load_src(a)                                 # read only; config.json must equal these arguments
    d = fu_dir(a, src)
    if os.path.abspath(d).startswith(os.path.abspath(src.out) + os.sep) or os.path.abspath(d) == os.path.abspath(src.out):
        fail("the follow-ups out dir must not be inside the think_steer pair dir")
    os.makedirs(d, exist_ok=True)
    dst = TS.Ctx(a, src.cfg, d, src.items, src.splits)
    C.check_or_init_config(os.path.join(d, "pair_config.json"), TS.gen_config(src.cfg))
    check_stage4_settings(src)
    run = Run(a, src, dst, backend)
    if a.item == "report":
        report(run)
        print("FU_DONE report", flush=True)
        return 0
    deps = {}
    for k in NEEDS.get(a.item, ()):
        r = run.load_item(k)
        deps[k] = r["settings_hash"]
    settings = item_settings(a, a.item, deps)
    h = F.chash(settings)
    run.settings_hash = h
    out_p = dst.p(f"item{a.item}.json")
    if os.path.exists(out_p):
        old = json.load(open(out_p))
        if old.get("complete") and old.get("settings_hash") == h:
            print(f"FU_RESUME item {a.item} complete (settings {h}); no model loaded", flush=True)
            print(f"FU_DONE {a.item}", flush=True)
            return 0
    run.led = K.Ledger(dst.p(f"item{a.item}", "ledger.jsonl"), tag=h)
    t0 = time.time()
    res = ITEM_FN[a.item](run)
    pk = run._b.peak_memory_mb() if (run._b is not None and hasattr(run._b, "peak_memory_mb")) else None
    res.update(item=a.item, complete=True, settings_hash=h, settings=settings, compute=run.led.to_json(),
               wall_s=round(time.time() - t0, 1), peak_mb=pk, model_loaded=run._b is not None)
    F.write_json(out_p, res)
    t = res["compute"]["totals"]
    print(f"FU_COMPUTE {a.model} item {a.item} gpu_h={t['gpu_h']:.3f} wall_h={res['wall_s'] / 3600:.3f} peak_mb={pk}",
          flush=True)
    print(f"FU_DONE {a.item}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
