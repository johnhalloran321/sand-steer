"""dart_budget cells: where each SAND cell's stored rows live, read-only (no store is opened for writing; never
think_core.RecordStore, which rewrites a torn file). Rows are streamed and their token_ids dropped unless asked for,
so a 20 MB thinking-on store stays small in memory. Never reads or prints dataset text (answer_text is dropped too).

A source is (glob under the cell's gens dir, record key). Record key: a recs-dict key ('off', 'plain', 'on', a nudge
config name) or, for branch_compare stores (recs = list), 'branch:<i>'. A glob must match exactly one file.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

LIVE = os.environ.get("SANDM_REPO", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

CELLS: Dict[str, dict] = {
    # the primary cell: Qwen3.5-0.8B GSM8K, loopfix_08b (nudge/sand3.json)
    "q35_08b_gsm8k": dict(
        model="qwen3.5-0.8b-loopfix", task="gsm8k", gens="outputs/loopfix_08b/qwen3.5-0.8b-loopfix/gsm8k/gens",
        on_cap=32768, off_cap=8192, sand_ref="outputs/loopfix_08b/qwen3.5-0.8b-loopfix/gsm8k/nudge/sand3.json",
        test=dict(A=("test_lf_offA_base_off_*.jsonl", "off"), B=("test_lf_offB_base_off_*.jsonl", "off"),
                  on=("test_lf_astra_on_*.jsonl", "on")),
        drafts2=dict(E=("test_lf_off_astra_off_*.jsonl", "off"), N=("test_lf_ntest_grid_*.jsonl", "n|L13|s0.4")),
        sand_ref_keys=dict(B="B (plain second sample)", E="E (Astra-edited off)", N="N n|L13|s0.4"),
        val=dict(A=("val_lf_nval_base_off_*.jsonl", "off"), B=("val_lf_nval_grid_*.jsonl", "plain"),
                 on=("val_lf_nval_astra_on_*.jsonl", "on")),
        gpu="loopfix_08b"),
    "qwen3_06b_gsm8k": dict(
        model="qwen3-0.6b", task="gsm8k", gens="outputs/sand_models/qwen3-0.6b/gsm8k/gens", on_cap=8192, off_cap=8192,
        test=dict(A=("test_pick_*.jsonl", "off"), B=("test_pick_*.jsonl", "plain"), on=("test_base_on_*.jsonl", "on")),
        drafts2=dict(N=("test_pick_*.jsonl", "n|L11|raw")),
        val=dict(A=("val_base_off_*.jsonl", "off"), B=("val_grid_*.jsonl", "plain"), on=("val_base_on_*.jsonl", "on")),
        gpu=None),
    "minicpm5_1b_gsm8k": dict(
        model="minicpm5-1b", task="gsm8k", gens="outputs/sand_models/minicpm5-1b/gsm8k/gens", on_cap=8192, off_cap=8192,
        test=dict(A=("test_base_off_*.jsonl", "off"), B=("test_pick_*.jsonl", "plain"), on=("test_base_on_*.jsonl", "on")),
        drafts2=dict(N=("test_pick_*.jsonl", "n|L13|s0.4")),
        val=dict(A=("val_base_off_*.jsonl", "off"), B=("val_grid_*.jsonl", "plain"), on=("val_base_on_*.jsonl", "on")),
        gpu=None),
    "qwen3_17b_gsm8k": dict(
        model="qwen3-1.7b", task="gsm8k", gens="outputs/branch_compare/qwen3-1.7b/gsm8k/gens", on_cap=16384,
        off_cap=8192,
        test=dict(A=("test_d_full_*.jsonl", "branch:0"), B=("test_branch_*.jsonl", "branch:1"),
                  on=("test_d_full_*.jsonl", "branch:2")),
        drafts2=dict(N=("test_d_full_*.jsonl", "branch:1")),
        val=dict(A=("val_d_full_*.jsonl", "branch:0"), B=("val_branch_*.jsonl", "branch:1"),
                 on=("val_d_full_*.jsonl", "branch:2")),
        gpu=None),
    # MATH-500 cells: no val split with two drafts + thinking-on -> calibration from the same model's GSM8K val
    # (calib_from; flagged deviation: App. F fits on a MATH-500 probe overlapping the evaluation set). Their stored
    # `correct` is the stage scorer; the headline grader / agreement rule live in sand_math500's smath_core.
    "qwen3_17b_math500": dict(
        model="qwen3-1.7b", task="math500", gens="outputs/sand_math500/qwen3-1.7b/cap16384_n300/gens", on_cap=16384,
        off_cap=8192,
        test=dict(A=("test_pick_*.jsonl", "off"), B=("test_pick_*.jsonl", "plain"), on=("test_base_on_*.jsonl", "on")),
        drafts2=dict(N=("test_pick_*.jsonl", "n|L11|raw")), val=None, calib_from="qwen3_17b_gsm8k", gpu=None),
    "qwen3_06b_math500": dict(
        model="qwen3-0.6b", task="math500", gens="outputs/sand_math500_models/qwen3-0.6b/gens", on_cap=16384,
        off_cap=8192,
        test=dict(A=("test_pick_*.jsonl", "off"), B=("test_pick_*.jsonl", "plain"), on=("test_base_on_*.jsonl", "on")),
        drafts2=dict(N=("test_pick_*.jsonl", "n|L11|raw")), val=None, calib_from="qwen3_06b_gsm8k", gpu=None),
    "minicpm5_1b_math500": dict(
        model="minicpm5-1b", task="math500", gens="outputs/sand_math500_models/minicpm5-1b/gens", on_cap=16384,
        off_cap=8192,
        test=dict(A=("test_pick_*.jsonl", "off"), B=("test_pick_*.jsonl", "plain"), on=("test_base_on_*.jsonl", "on")),
        drafts2=dict(N=("test_pick_*.jsonl", "n|L13|s0.4")), val=None, calib_from="minicpm5_1b_gsm8k", gpu=None),
}

DROP = ("answer_text", "extract")


def fail(msg: str):
    raise SystemExit(f"DART_FAIL {msg}")


def path_of(cell: dict, pat: str, root: Optional[str] = None) -> str:
    d = os.path.join(root or LIVE, cell["gens"])
    hits = sorted(p for p in glob.glob(os.path.join(d, pat)) if p.endswith(".jsonl"))
    if len(hits) != 1:
        fail(f"{cell['gens']}/{pat}: {len(hits)} stores match (need exactly 1)")
    return hits[0]


def _pick(recs, key: str) -> Optional[dict]:
    if key.startswith("branch:"):
        i = int(key.split(":", 1)[1])
        if not isinstance(recs, list):
            return None
        for r in recs:
            if int(r.get("branch", -1)) == i:
                return r
        return None
    return recs.get(key) if isinstance(recs, dict) else None


def read_rows(path: str, key: str, keep_tokens: bool = False, ids: Optional[set] = None,
              max_tok: Optional[int] = None) -> Dict[str, dict]:
    """{qid: record} for sample 0, the LAST stored row per (id, sample) winning (RecordStore's load rule). Read-only."""
    out: Dict[str, dict] = {}
    with open(path) as f:
        head = f.readline()
        if "header" not in json.loads(head):
            fail(f"{path}: no header line")
        for line in f:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue                                  # torn final line (RecordStore drops it)
            if int(obj.get("sample", 0)) != 0:
                continue
            q = obj["id"]
            if ids is not None and q not in ids:
                continue
            r = _pick(obj["recs"], key)
            if r is None:
                continue
            r = {k: v for k, v in r.items() if k not in DROP and (keep_tokens or k != "token_ids")}
            if max_tok is not None and "token_ids" in r:
                r["token_ids"] = r["token_ids"][:int(max_tok)]       # r8: only the first max_tok tokens (memory)
            r["id"] = q
            out[q] = r
    return out


def header(path: str) -> dict:
    with open(path) as f:
        return json.loads(f.readline())["header"]


def load_split(cell: dict, split: str, keep_tokens: bool = False, root: Optional[str] = None) -> Dict[str, Dict[str, dict]]:
    src = cell[split]
    if src is None:
        fail(f"cell has no {split} sources")
    return {k: read_rows(path_of(cell, pat, root), key, keep_tokens) for k, (pat, key) in src.items()}


def load_drafts2(cell: dict, root: Optional[str] = None) -> Dict[str, Dict[str, dict]]:
    return {k: read_rows(path_of(cell, pat, root), key) for k, (pat, key) in cell.get("drafts2", {}).items()}
