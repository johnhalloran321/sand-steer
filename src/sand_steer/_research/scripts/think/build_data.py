"""Build the data/think/ jsonl files from LOCAL copies of the pinned HF dataset files (no network; CPU only).

Inputs (as `hf download <id> --repo-type dataset --revision <sha> --local-dir <dir>` lays them out; formats from the
HF datasets-server /info API, fetched 2026-11-28):
  --gsm8k-dir  openai/gsm8k @ 740312add88f781978c0658806c59bc2815b9866: main/train-00000-of-00001.parquet,
               main/test-00000-of-00001.parquet; columns question, answer (string). Expected 7473 / 1319 rows.
  --math500-dir HuggingFaceH4/MATH-500 @ 6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be: test.jsonl; columns problem,
               solution, answer, subject, level (int64), unique_id. Expected 500 rows, 134 of level 5 (audit count).
  --math-dir   EleutherAI/hendrycks_math @ 21a5633873b6a120296cce3e2df9d5550074f4a3: <config>/{train,test}-00000-of-
               00001.parquet for the 7 configs; columns problem, level, type, solution (string). Expected 7500 / 5000.
Outputs (--out, default data/think): gsm8k/{train,test}.jsonl, math500/test.jsonl, math/{train,test}.jsonl (the 7
configs concatenated in sorted config order, keeping level and type, plus `config`).
Checks (fail loudly, nothing half-written: files are written to tmp names and renamed only when every check passed):
  row counts == expected (--expect off disables, for fixtures); Level-5 MATH test items minus the Level-5 MATH-500
  problems >= --min-l5-test (300); Level-5 MATH train items >= --min-l5-train (650 = n_fit + n_val).

    python scripts/think/build_data.py --gsm8k-dir data/think/raw/gsm8k --math500-dir data/think/raw/math500 \\
        --math-dir data/think/raw/hendrycks_math [--out data/think]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks as T  # noqa: E402

MATH_CONFIGS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                "prealgebra", "precalculus")
EXPECT = {"gsm8k/train": 7473, "gsm8k/test": 1319, "math500/test": 500, "math/train": 7500, "math/test": 5000}


class BuildError(RuntimeError):
    pass


def _read(path: str) -> List[dict]:
    if not os.path.exists(path):
        raise BuildError(f"missing input file {path}")
    return T.read_records(path)


def _need(rows: List[dict], cols, name: str) -> None:
    for r in rows[:1]:
        miss = [c for c in cols if c not in r]
        if miss:
            raise BuildError(f"{name}: missing columns {miss}")


def build(gsm8k_dir: str, math500_dir: str, math_dir: str) -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for split in ("train", "test"):
        rows = _read(os.path.join(gsm8k_dir, "main", f"{split}-00000-of-00001.parquet"))
        _need(rows, ("question", "answer"), f"gsm8k/{split}")
        out[f"gsm8k/{split}"] = [dict(question=r["question"], answer=r["answer"]) for r in rows]
    rows = _read(os.path.join(math500_dir, "test.jsonl"))
    _need(rows, ("problem", "answer", "level", "unique_id"), "math500/test")
    out["math500/test"] = [dict(r) for r in rows]
    for split in ("train", "test"):
        allr = []
        for cfg in MATH_CONFIGS:
            rows = _read(os.path.join(math_dir, cfg, f"{split}-00000-of-00001.parquet"))
            _need(rows, ("problem", "level", "type", "solution"), f"math/{cfg}/{split}")
            allr += [dict(problem=r["problem"], solution=r["solution"], level=r["level"], type=r["type"], config=cfg)
                     for r in rows]
        out[f"math/{split}"] = allr
    return out


def check(data: Dict[str, List[dict]], expect: bool, min_l5_test: int, min_l5_train: int) -> Dict[str, int]:
    counts = {k: len(v) for k, v in data.items()}
    if expect:
        bad = {k: (counts[k], n) for k, n in EXPECT.items() if counts.get(k) != n}
        if bad:
            raise BuildError(f"row counts differ from the pinned revisions (got, expected): {bad}")
    lv = lambda rows: sum(str(r.get("level", "")).strip() in ("5", "Level 5") for r in rows)
    l5_500, l5_test, l5_train = lv(data["math500/test"]), lv(data["math/test"]), lv(data["math/train"])
    if l5_test - l5_500 < min_l5_test:
        raise BuildError(f"MATH test Level 5 ({l5_test}) minus MATH-500 Level 5 ({l5_500}) < {min_l5_test}")
    if l5_train < min_l5_train:
        raise BuildError(f"MATH train Level 5 ({l5_train}) < {min_l5_train}")
    counts.update(l5_math500=l5_500, l5_math_test=l5_test, l5_math_train=l5_train)
    return counts


def write(data: Dict[str, List[dict]], out: str) -> None:
    tmps = []
    for k, rows in data.items():
        path = os.path.join(out, k + ".jsonl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        tmps.append((tmp, path))
    for tmp, path in tmps:
        os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gsm8k-dir", required=True)
    ap.add_argument("--math500-dir", required=True)
    ap.add_argument("--math-dir", required=True)
    ap.add_argument("--out", default="data/think")
    ap.add_argument("--expect", choices=["on", "off"], default="on")
    ap.add_argument("--min-l5-test", type=int, default=300)
    ap.add_argument("--min-l5-train", type=int, default=650)
    a = ap.parse_args(argv)
    try:
        data = build(a.gsm8k_dir, a.math500_dir, a.math_dir)
        counts = check(data, a.expect == "on", a.min_l5_test, a.min_l5_train)
        write(data, a.out)
    except BuildError as e:
        print(f"THINK_FAIL build_data: {e}", flush=True)
        return 2
    print("BUILD_DATA_OK " + json.dumps(counts, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
