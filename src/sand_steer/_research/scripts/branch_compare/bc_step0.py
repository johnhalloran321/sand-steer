"""branch_compare Step 0 (CPU, no model): where do two near-off samples diverge in CONTENT?

Stand-in samples = the stored near-off VAL arms of the pair (read only): think_steer val_off, val_const_L{7,11,15,19}_
s{0.025,0.05} (tiny constant pushes) and every qset_nudge val arm (answer-start nudges). For every question and every
pair of arms: the first event under each comparison rule (bc_core.Cmp: positional k-th checkpoint, containment with a
token lag, end-of-answer), exactly as the live decoder decides it (bc_core.detect). Reports numbers only:

    recall        P(an EARLY event: decided at an intermediate checkpoint before the longer sample ends | finals differ)
    false alarm   P(an early event | final answers agree)
    precision     P(final answers differ | an early event)
    detection     generated tokens per sample when the first disagreement is decided (t_k), and the tokens it saves
                  vs comparing only the finals (max(len_a, len_b) - t_k), for differing finals

    python scripts/branch_compare/bc_step0.py [--out FILE.json] [--max-arms N]
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bc_core as B   # noqa: E402

PAIR = "outputs/think_steer/qwen3-1.7b/gsm8k"
QSET = "outputs/qset_nudge/qwen3-1.7b/gsm8k"
TOKENIZER = "mlx-community/Qwen3-1.7B-bf16"
CMPS = ("pos-eq", "pos-any", "pos-line", "contain-eq-0", "contain-eq-25", "contain-eq-50", "contain-eq-100",
        "contain-eq-200", "contain-line-100", "contain-any-100", "end")


def load_piece(repo: str = TOKENIZER) -> B.PieceBytes:
    """The model's own vocab (tokenizer.json of the local HF snapshot; offline, no model weights)."""
    from huggingface_hub import snapshot_download
    p = snapshot_download(repo, allow_patterns=["tokenizer.json"], local_files_only=True)
    with open(os.path.join(p, "tokenizer.json")) as f:
        tj = json.load(f)
    vocab = dict(tj["model"]["vocab"])
    special = []
    for t in tj.get("added_tokens", []):
        vocab[t["content"]] = int(t["id"])
        if t.get("special"):
            special.append(int(t["id"]))
    return B.PieceBytes(vocab, special)


def read(path):
    out = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "header" in r:
                continue
            out[r["id"]] = r
    return out


def arms(root: str):
    paths = [os.path.join(root, PAIR, "gens", "val_off.jsonl")]
    paths += sorted(glob.glob(os.path.join(root, PAIR, "gens", "val_const_L*_s0.025.jsonl")))
    paths += sorted(glob.glob(os.path.join(root, PAIR, "gens", "val_const_L*_s0.05.jsonl")))
    paths += sorted(p for p in glob.glob(os.path.join(root, QSET, "gens", "val_fu_*.jsonl"))
                    if not p.endswith("_gc.jsonl"))          # never the loop-gate confirm files
    return paths


def q(x, p):
    return float(np.quantile(x, p)) if len(x) else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="")
    ap.add_argument("--max-arms", type=int, default=0)
    a = ap.parse_args(argv)
    piece = load_piece()
    paths = arms(a.root)
    if a.max_arms:
        paths = paths[:a.max_arms]
    recs = [read(p) for p in paths]
    ids = sorted(set.intersection(*[set(r) for r in recs]))
    # decode check: our byte-level text == the stored raw_text for every record (numbers only)
    n_chk = n_bad = 0
    for r in recs:
        for i in ids:
            t, _ = B.token_text(r[i]["token_ids"], piece)
            n_chk += 1
            n_bad += int(t != r[i]["raw_text"])
    res = dict(n_arms=len(paths), n_items=len(ids), decode_check=dict(n=n_chk, mismatches=n_bad),
               arms=[os.path.basename(p) for p in paths], rules={})
    cache = {}
    for name in CMPS:
        cmp = B.parse_cmp(name)
        rule = cmp.view_rule
        if rule not in cache:
            cache[rule] = [{i: B.rec_view(r[i], piece, rule) for i in ids} for r in recs]
        views = cache[rule]
        n_dis = n_agr = rec_hit = fa = trig_pre = 0
        t_dis, t_agr, saved, frac_t, n_cp = [], [], [], [], []
        for i in ids:
            for v in views:
                n_cp.append(len(v[i].cps))
            for x, y in itertools.combinations(range(len(views)), 2):
                va, vb = views[x][i], views[y][i]
                fin_same = B._same(va.final, vb.final)
                ev = B.detect([va, vb], cmp)
                early = ev is not None and not ev.finals_only and ev.t < max(va.n_gen, vb.n_gen)
                if fin_same:
                    n_agr += 1
                    if early:
                        fa += 1
                        t_agr.append(ev.t)
                else:
                    n_dis += 1
                    if early:
                        rec_hit += 1
                        t_dis.append(ev.t)
                        saved.append(max(va.n_gen, vb.n_gen) - ev.t)
                        frac_t.append(ev.t / max(va.n_gen, vb.n_gen))
                trig_pre += int(early)
        res["rules"][name] = dict(
            pairs=n_dis + n_agr, final_disagree=n_dis, final_agree=n_agr,
            checkpoints_per_answer=dict(mean=float(np.mean(n_cp)), median=float(np.median(n_cp))),
            recall=rec_hit / n_dis if n_dis else None,
            false_alarm=fa / n_agr if n_agr else None,
            precision=(rec_hit / trig_pre) if trig_pre else None,
            early_trigger_rate=trig_pre / (n_dis + n_agr),
            detect_tokens_final_disagree=dict(p25=q(t_dis, .25), median=q(t_dis, .5), p75=q(t_dis, .75),
                                              p90=q(t_dis, .9)),
            detect_tokens_final_agree=dict(median=q(t_agr, .5), p90=q(t_agr, .9)),
            detect_frac_of_answer_median=q(frac_t, .5),
            tokens_saved_vs_end_median=q(saved, .5), tokens_saved_vs_end_mean=float(np.mean(saved)) if saved else None)
        print("BC_STEP0", name, json.dumps({k: res["rules"][name][k] for k in
                                            ("recall", "false_alarm", "precision", "early_trigger_rate",
                                             "tokens_saved_vs_end_median")}), flush=True)
    if a.out:
        B.write_json(a.out, res)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
