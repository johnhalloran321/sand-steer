"""CPU parity tests (MLX on its CPU device, no model weights): the zero vector is no steering, the stage's steering
objects are think_followups' AnswerStartAdd (= think_steer's oracle answer_start path), and a vector equal to item 1's
mean:L11 under item 1's id gets item 1's arm name (checked against the REAL think_followups arms index, read only)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in ("think_followups", "think_edit", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", p))

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import fu_mlx as FM            # noqa: E402
import think_steer as TS       # noqa: E402
from steering.interventions import AddVector   # noqa: E402

REAL = os.environ.get("QSET_REAL_ROOT", os.environ["SAND_TEST_ROOT"])
FU_INDEX = os.path.join(REAL, "outputs/think_followups/qwen3-1.7b/gsm8k/arms_index.jsonl")
D = 48


def same(a, b):
    return bool(np.array_equal(np.array(a.astype(mx.float32)), np.array(b.astype(mx.float32))))


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_zero_vector_is_nosteer_every_phase(dtype):
    """AnswerStartAdd(0-vector, alpha 1) -- the gpu_check's c1 object -- leaves h bit-identical in every phase."""
    dt = getattr(mx, dtype)
    h = (mx.random.normal((3, 6, D)) * 40).astype(dt)
    sts = FM.build_steering([(11, np.zeros(D, np.float32), 1.0)], "answer_start")
    assert len(sts) == 1 and isinstance(sts[0].intervention, FM.AnswerStartAdd)
    iv = sts[0].intervention
    for ph, x in (("chunk", h), ("final", h), ("decode", h[:, :1]), (None, h)):
        assert same(iv.steer_mlx(x, ["a", "b", "c"], ph), x), ph


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_stage_steering_equals_answer_start_add_and_oracle_path(dtype):
    """The steering the stage builds (Run.steering -> fu_mlx.build_steering, policy answer_start) equals
    AnswerStartAdd(v, alpha) and think_steer's AnswerStartRowAdd({row: v}, alpha): the last column at 'final' only."""
    dt = getattr(mx, dtype)
    v = np.random.default_rng(1).normal(size=D).astype(np.float32) * 5
    al = 0.6293394367071443
    h = (mx.random.normal((2, 5, D)) * 40).astype(dt)
    rows = ["i1", "i2"]
    ours = FM.build_steering([(15, v, al)], "answer_start")[0].intervention
    fu = FM.AnswerStartAdd(v, al, "generated")
    ts = TS.AnswerStartRowAdd({r: v for r in rows}, al, "generated")
    assert isinstance(ours, AddVector)
    for ph, x in (("chunk", h), ("final", h), ("decode", h[:, :1])):
        a, b, c = ours.steer_mlx(x, rows, ph), fu.steer_mlx(x, rows, ph), ts.steer_mlx(x, rows, ph)
        assert same(a, b) and same(a, c), ph
        if ph == "final":
            assert same(a[:, :-1], x[:, :-1]) and not same(a[:, -1:], x[:, -1:])
        else:
            assert same(a, x)


@pytest.mark.skipif(not os.path.exists(FU_INDEX), reason="think_followups' arms index not present")
def test_item1_arm_name_parity_on_real_outputs(tmp_path):
    """The stage's naming path, fed item 1's mean:L11 at item 1's pick strength (0.4), reproduces item 1's arm name
    (fu_ef6728c402f2 = 'as|L11:s0.4'); the stage's own vectors get different, content-keyed names."""
    import qset_nudge as QN
    argv = ["--step", "fit", "--model", "qwen3-1.7b", "--task", "gsm8k",
            "--fit-data", os.path.join(REAL, "data/think/gsm8k/train.jsonl"),
            "--test-data", os.path.join(REAL, "data/think/gsm8k/test.jsonl"),
            "--out-root", os.path.join(REAL, "outputs/think_steer"),
            "--fu-out-root", os.path.join(REAL, "outputs/think_followups"),
            "--qset-out-root", str(tmp_path / "q"),
            "--qset-states-dir", (sorted(__import__("glob").glob(os.path.join(REAL, "outputs/onpolicy_edit/qwen3-1.7b/gsm8k/data/*/keep_*"))) or [""])[0],
            "--qset-off-labels", os.path.join(REAL, "outputs/onpolicy_edit/qwen3-1.7b/gsm8k/gens/opfit_op_none.jsonl")]
    a = QN.build_parser().parse_args(argv)
    S = QN.setup(a)
    par = QN.parity_arm(a, S)
    idx = [json.loads(l) for l in open(FU_INDEX) if l.strip()]
    want = [o["arm"] for o in idx if o["label"] == "as|L11:s0.4"]
    assert want and par["item1"] == want[-1] and par["ours"] == want[-1] and par["equal"] is True
    QN.load_fit(a, S, write=True)
    names = {g["arm"] for g in QN.grid(S)}
    assert len(names) == 18 and par["ours"] not in names and not (names & {o["arm"] for o in idx})
    labels = [g["label"] for g in QN.grid(S)]
    assert labels[0] == "as|L11:s0.2/qfull" and labels[-1] == "as|L19:raw/qhard"
    # raw = alpha 1 (the vector itself); relative strengths use item 1's normaliser
    for g in QN.grid(S):
        if g["strength"] == "raw":
            assert g["alpha"] == 1.0
        else:
            assert g["rel"] == pytest.approx(g["strength"], rel=1e-6)          # float32 vector norm
    # the pair dir was only read
    assert not os.path.exists(os.path.join(REAL, "outputs/think_steer/qwen3-1.7b/gsm8k/fit.json"))
