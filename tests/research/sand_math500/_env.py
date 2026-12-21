"""Shared fixture of the sand_math500 CPU tests: FAKE MATH files, a fake frozen vector and a tiny random-weight
mlx_vlm Qwen3 behind the stage's St (MLX CPU; no real model). Sizes are shrunk; every other path is production code."""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

import _tiny as TT            # noqa: E402  (paths, CPU)
import smath_core as SC       # noqa: E402
import smath as SG            # noqa: E402
import think_core as C        # noqa: E402
import tasks as T             # noqa: E402

SUBJ = ["Algebra", "Counting & Probability", "Geometry", "Intermediate Algebra", "Number Theory", "Prealgebra",
        "Precalculus"]


@pytest.fixture()
def env(tmp_path, monkeypatch):
    d = tmp_path
    dd = d / "data"
    (dd / "math500").mkdir(parents=True)
    (dd / "math").mkdir(parents=True)
    with open(dd / "math500" / "test.jsonl", "w") as f:
        for i in range(8):
            f.write(json.dumps(dict(problem=f"Test problem {i}: compute {i}+1.", solution=f"so \\boxed{{{i + 1}}}",
                                    answer=str(i + 1), subject=SUBJ[i % 7], level=1 + i % 5,
                                    unique_id=f"test/x/{i}.json")) + "\n")
    with open(dd / "math" / "train.jsonl", "w") as f:
        for i in range(14):
            f.write(json.dumps(dict(problem=f"Train problem {i}?", solution=f"thus \\boxed{{{i}}}", level="Level 2",
                                    type="Algebra", config="algebra")) + "\n")
    v = np.random.default_rng(0).standard_normal(32).astype(np.float32)
    q = d / "qset"
    q.mkdir()
    np.savez(q / "qset_vectors.npz", hard_L11=v)
    monkeypatch.setattr(SC, "DATA_SHA1", dict(math500=T.file_sha1(str(dd / "math500" / "test.jsonl")),
                                              math_train=T.file_sha1(str(dd / "math" / "train.jsonl"))))
    monkeypatch.setattr(SC, "DATA_ROWS", dict(math500=8, math_train=14))
    monkeypatch.setattr(SC, "N_PROBE", 4)
    monkeypatch.setattr(SC, "HIDDEN", 32)
    monkeypatch.setattr(SC, "CAP_OFF", 16)
    monkeypatch.setattr(SC, "CAPS_ON", (20, 8192, 16384))
    nud = dict(SC.NUDGE, layer=1, vec_sha=SC.vec_sha(v))
    monkeypatch.setattr(SC, "NUDGE", nud)
    monkeypatch.setattr(SG, "NUDGE_CFG", dict(arm="nudge", name="n|L1|raw", layer=1, alpha=nud["alpha"],
                                              vec_sha=nud["vec_sha"]))
    monkeypatch.setattr(SC, "DECODER", dict(main=dict(max_rows=40, admit_rows=40, kv_budget=10 ** 7,
                                                      kv_fail_token_rows=2 * 10 ** 7),
                                            retry=dict(max_rows=20, admit_rows=20, kv_budget=10 ** 7,
                                                       kv_fail_token_rows=2 * 10 ** 7)))
    monkeypatch.setattr(SC, "STOP_IDS", [TT.EOS])

    def fake_ids(n_test):
        te = T.load_items(SC.TASK, str(dd / "math500" / "test.jsonl"), "test")
        tr = T.load_items(SC.TASK, str(dd / "math" / "train.jsonl"), "fitval")
        x = SC.make_ids(tr, te, n_test)
        return dict(seed=0, test300=x["test"], probe50=x["probe"])
    monkeypatch.setattr(SG, "load_ids", fake_ids)
    import think_steer as TS
    B0 = {}

    def backend():
        return B0.setdefault("b", TT.qwen3_chat(TT.tiny3()))

    def load(self):
        if self.b is None:
            self.b = backend()
            self.style = C.ThinkStyle("think_tag", TT.OPEN, TT.END, False)
            self.piece = TT.piece
            self.TS = TS
            self.rendered = dict(off_tail="", on_tail="")
        return self.b
    monkeypatch.setattr(SG.St, "load", load)
    monkeypatch.setattr(SG, "make_renderer", lambda repo: backend())
    monkeypatch.setattr(SG, "model_key", lambda repo: dict(repo=repo, tiny=True))
    return dict(d=d, data=str(dd), qset=str(q), out=str(d / "out"), smoke=str(d / "smoke"), v=v)


def args(e, step, extra=()):
    return ["--step", step, "--out-root", e["out"], "--smoke-out-root", e["smoke"], "--data-dir", e["data"],
            "--build-dir", str(e["d"] / "built"), "--qset-dir", e["qset"], "--cap-on", "20", "--n-boot", "200"] + \
        list(extra)


def outdir(e, root=None):
    return os.path.join(root or e["out"], SC.MODEL, "cap20_n300")


