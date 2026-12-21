"""End to end on CPU: a think_steer pair made by think_steer itself with its FAKE backend (stages 0-4), synthetic
onpolicy_edit-format fit states taken from the fake's own hidden states at the thinking-off answer start, then every
qset_nudge step (fit, gpu_check, val, test, report) on the fake. No weights, no MLX model."""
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
sys.path.insert(0, os.path.join(ROOT, "tests", "think"))
sys.path.insert(0, HERE)

import qset_core as Q                  # noqa: E402
from test_qset_core import write_labels, write_states   # noqa: E402

LAYERS = (2, 4)


def snapshot(d):
    out = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            out[os.path.relpath(p, d)] = (os.path.getsize(p), os.path.getmtime(p))
    return out


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    from fake_think_backend import FakeBackend, args_for, write_gsm8k
    import think_steer as TS
    import think_edit as TE
    tmp = str(tmp_path_factory.mktemp("qset"))
    write_gsm8k(os.path.join(tmp, "train.jsonl"), 80, offset=0)
    write_gsm8k(os.path.join(tmp, "test.jsonl"), 20, offset=1000)
    base = args_for(tmp, n_fit=46)          # fit + val >= 50: length batching's threshold needs 50 predictor values
    assert TS.main(base + ["--stages", "0,1,2,3,4", "--ignore-gate", "--ignore-stop"], backend=FakeBackend()) == 0
    pdir = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    # the fake's thinking-off answer-start states (its own hidden() at the off sequence = what think_steer extracted)
    a = TS.build_parser().parse_args(base + ["--ignore-gate"])
    src = TE.load_src(a)
    fb = FakeBackend()
    ctx = TS.Ctx(a, src.cfg, os.path.join(tmp, "scratch_ctx"), src.items, src.splits)
    os.makedirs(ctx.out, exist_ok=True)
    TS.attach(ctx, fb)
    fit_ids = list(src.splits["fit"])
    keep, on_s, off_s, _, _ = TS.build_delta_inputs(ctx, TE.ro_open(src, "fit", "on"), fit_ids)
    assert keep == fit_ids
    H = {l: np.stack([fb.hidden(s, l) for s in off_s]).astype(np.float32) for l in LAYERS}
    drop = (fit_ids[1],)                                       # one fit item without a cached state (as on the real data)
    write_states(os.path.join(tmp, "states"), fit_ids, H, LAYERS, drop=drop)
    # thinking-off fit labels in onpolicy_edit's format: the fake's off answers are right for even question numbers
    off = {}
    for i in fit_ids:
        num = int(src.items[i]["question"].split("#")[1].split(" ")[0])
        off[i] = num % 2 == 0
    write_labels(os.path.join(tmp, "off_labels.jsonl"), off)
    return tmp, base, pdir, off, drop


def qargs(tmp, base, root="qs", extra=()):
    return base + ["--ignore-gate", "--qset-out-root", os.path.join(tmp, root), "--qset-layers", ",".join(map(str, LAYERS)),
                   "--qset-strengths", "0.4,raw", "--qset-states-dir", os.path.join(tmp, "states"),
                   "--qset-off-labels", os.path.join(tmp, "off_labels.jsonl"), "--qset-norm-tol", "0.02",
                   "--fu-out-root", os.path.join(tmp, "fu_none"), "--qset-parity-layer", "2", "--qset-parity-optional", "1"] + list(extra)


class NoGen:
    """A backend that must never be used (resume / CPU steps)."""
    def __getattr__(self, k):
        raise AssertionError(f"model used: {k}")


def test_pipeline(pair, capsys):
    from fake_think_backend import FakeBackend
    import qset_nudge as QN
    tmp, base, pdir, off, drop = pair
    before = snapshot(pdir)
    states_before = snapshot(os.path.join(tmp, "states"))
    A = qargs(tmp, base)
    d = os.path.join(tmp, "qs", "qwen3.5-2b", "gsm8k")
    # ---- fit (CPU)
    assert QN.main(A + ["--step", "fit"]) == 0
    out = capsys.readouterr().out
    assert "QSET_FIT counts_all=" in out and "QSET_PARITY_ARM" in out
    fj = json.load(open(os.path.join(d, "fit.json")))
    assert fj["n_states"] == len(fj["classes_used"]["E"]) + len(fj["classes_used"]["H"]) + \
        len(fj["classes_used"]["X"]) + len(fj["classes_used"]["W"])
    assert sum(fj["dropped_no_state"].values()) == 1 and fj["parity_arm"]["item1"] is None
    for l in map(str, LAYERS):
        assert fj["layers"][l]["identity_max_abs"] < 1e-9 and fj["layers"][l]["norm_check"]["ok"]
    assert set(json.load(open(os.path.join(d, "fit.json")))["vec_sha"]) == {f"{k}:L{l}" for k in ("full", "hard") for l in LAYERS}
    # ---- gpu_check on the fake (c1 zero == nosteer, c2 stage == fu_mlx == think_steer path)
    assert QN.main(A + ["--step", "gpu_check", "--qset-gc-tokens", "16"], backend=FakeBackend()) == 0
    gc = json.load(open(os.path.join(d, "gpu_check.json")))
    assert gc["ok"] and all(gc["c1"]["eq_nosteer"].values()) and gc["c2"]["eq_fu_answer_start_add"]
    assert gc["c2"]["eq_think_steer_answer_start_row_add"] and gc["c2"]["arm_eq_item1"] is None
    assert len(gc["c3"]["arms"]) == 2 * len(LAYERS) * 2
    # ---- val (8 arms) -> selection gate per vector
    assert QN.main(A + ["--step", "val"], backend=FakeBackend()) == 0
    vj = json.load(open(os.path.join(d, "val.json")))
    assert vj["complete"] and vj["n_arms"] == 8 and len(vj["rows"]) == 8 and set(vj["selection"]) == {"full", "hard"}
    gens = os.path.join(d, "gens")
    for f in os.listdir(gens):
        if f.startswith("val_fu_") and not f.endswith("_gc.jsonl"):
            hdr = json.loads(open(os.path.join(gens, f)).readline())["header"]
            assert "loop_gate" in hdr["steering"] and hdr["steering"]["conf"]["policy"] == "answer_start"
            assert hdr["steering"]["conf"]["entries"][0]["vec"].split(":")[0] in ("qfull", "qhard")
    # the fake answers right iff the push at the last prompt token has THINK_DIR >= 1: v_hard at raw carries the
    # thinking component (2.0), so its raw arm fixes every off-wrong val item
    hard_raw = [r for r in vj["rows"] if r["kind"] == "hard" and r["strength"] == "raw"]
    assert hard_raw and all(r["acc"] == 1.0 for r in hard_raw)
    assert vj["selection"]["hard"]["pick"] is not None
    # ---- test (each pick once, ungated)
    assert QN.main(A + ["--step", "test"], backend=FakeBackend()) == 0
    tj = json.load(open(os.path.join(d, "test.json")))
    assert tj["complete"]
    picked = [k for k, v in tj["vectors"].items() if v["pick"]]
    assert "hard" in picked
    for k in picked:
        p = os.path.join(gens, f"test_{tj['vectors'][k]['arm']}.jsonl")
        hdr = json.loads(open(p).readline())["header"]
        assert "loop_gate" not in hdr["steering"]
    n_test_files = len([f for f in os.listdir(gens) if f.startswith("test_fu_")])
    assert n_test_files == len(set(tj["vectors"][k]["arm"] for k in picked))
    # ---- report (CPU)
    assert QN.main(A + ["--step", "report"]) == 0
    rj = json.load(open(os.path.join(d, "qset_nudge.json")))
    assert rj["complete"] and len(rj["val_rows"]) == 8
    off_v = rj["off"]["val_metrics"]
    for r in rj["val_rows"]:
        assert r["acc"] - r["off_acc"] == pytest.approx((r["gains"] - r["losses"]) / r["n"])
        assert r["existence_acc"] == pytest.approx((r["off_right"] + r["gains"]) / r["n"])
        assert r["off_acc"] == pytest.approx(off_v["acc"])
        assert r["diff_vs_off"]["lo"] <= r["diff_vs_off"]["diff"] <= r["diff_vs_off"]["hi"]
    for k in picked:
        t = rj["picks"][k]["test"]
        assert t["n"] == len(json.load(open(os.path.join(pdir, "splits.json")))["test"])
        assert t["acc"] - t["off_acc"] == pytest.approx((t["gains"] - t["losses"]) / t["n"])
    ref = rj["thinking_on_reference"]
    assert set(ref) == {"val", "test"} and set(ref["val"]) == {"matched_cap", "full_cap"}
    md = open(os.path.join(d, "summary.md")).read()
    assert "SINGLE-SAMPLE" in md and "Reference: thinking-on vs thinking-off" in md and "existence acc" in md
    assert "random" not in md.lower().replace("no random baselines", "")
    # ---- resume: every step again without a model (no generation)
    for st in ("val", "test"):
        assert QN.main(A + ["--step", st], backend=NoGen()) == 0
        assert json.load(open(os.path.join(d, f"{st}_done.json")))["model_loaded"] is False
    # ---- inputs only read
    assert snapshot(pdir) == before and snapshot(os.path.join(tmp, "states")) == states_before


def test_fit_change_and_refusals(pair, capsys):
    import qset_nudge as QN
    tmp, base, pdir, off, drop = pair
    A = qargs(tmp, base, root="qs2")
    assert QN.main(A + ["--step", "fit"]) == 0
    # changed labels -> the recomputed fit differs -> val refuses until fit is rerun
    off2 = dict(off)
    k0 = sorted(i for i in off2 if not off2[i] and i not in drop)[0]
    off2[k0] = True
    write_labels(os.path.join(tmp, "off_labels2.jsonl"), off2)
    A2 = [x if x != os.path.join(tmp, "off_labels.jsonl") else os.path.join(tmp, "off_labels2.jsonl") for x in A]
    with pytest.raises(SystemExit, match="QSET_FAIL the recomputed fit differs"):
        QN.main(A2 + ["--step", "val"], backend=NoGen())
    with pytest.raises(SystemExit, match="QSET_FAIL .*fit.json missing"):
        QN.main(qargs(tmp, base, root="qs3") + ["--step", "val"], backend=NoGen())
    with pytest.raises(SystemExit, match="no random baselines"):
        QN.main(A + ["--step", "fit", "--random-baseline", "shared", "--shared-random-gens", "x.jsonl"])
    with pytest.raises(SystemExit, match="another stage's out-root"):
        QN.main(base + ["--ignore-gate", "--step", "fit", "--qset-out-root", os.path.join(tmp, "fu_none"),
                        "--fu-out-root", os.path.join(tmp, "fu_none")])
    with pytest.raises(SystemExit, match="smoke-only flag"):
        QN.main(A + ["--step", "fit", "--qset-smoke-test-anyway", "1"])
    with pytest.raises(SystemExit, match="loop gate is part of the protocol"):
        QN.main(A + ["--step", "fit", "--loop-gate-at", "0"])
    with pytest.raises(SystemExit, match="extra-val-items must be 0"):
        QN.main(A + ["--step", "fit", "--extra-val-items", "5"])
    with pytest.raises(SystemExit, match="no 0"):
        QN.main(A + ["--step", "fit", "--qset-strengths", "0,raw"])
    # the test step refuses without complete val stores
    with pytest.raises(SystemExit, match="val stores incomplete"):
        QN.main(A + ["--step", "test"], backend=NoGen())


def test_smoke_root_and_forced_test(pair, monkeypatch):
    from fake_think_backend import FakeBackend
    import qset_nudge as QN
    tmp, base, pdir, off, drop = pair
    monkeypatch.setattr(QN, "MAIN_ROOT", os.path.join(tmp, "qs_main"))
    with pytest.raises(SystemExit, match="needs its own --qset-out-root"):
        QN.main(qargs(tmp, base, root="qs_main", extra=["--smoke-items", "3"]) + ["--step", "fit"])
    # the smoke also runs with the queue's length-batching flags (scaled to the fake's tiny splits)
    A = qargs(tmp, base, root="qs_smoke", extra=["--smoke-items", "3", "--qset-smoke-test-anyway", "1",
                                                 "--qset-vectors", "full", "--qset-strengths", "0.4",
                                                 "--off-completion-batch-size", "2", "--test-big-batch", "4",
                                                 "--length-batch-val", "--length-short-batch", "4", "--length-batch-test",
                                                 "--length-long-batch", "2"])
    for st in ("fit", "val", "test", "report"):
        assert QN.main(A + ["--step", st], backend=FakeBackend() if st in ("val", "test") else None) == 0, st
    d = os.path.join(tmp, "qs_smoke", "qwen3.5-2b", "gsm8k")
    tj = json.load(open(os.path.join(d, "test.json")))
    assert tj["vectors"]["full"]["pick"] is not None            # picked or forced: the test path ran
    rj = json.load(open(os.path.join(d, "qset_nudge.json")))
    assert rj["smoke"] and rj["n_val"] == 3 and rj["n_test"] == 3 and len(rj["val_rows"]) == len(LAYERS)
    lb = [json.loads(l) for l in open(os.path.join(d, "gens", "length_batch_log.jsonl")) if l.strip()]
    assert {r["split"] for r in lb} == {"val", "test"}
    assert "\\|" in open(os.path.join(d, "summary.md")).read()          # labels escaped in the tables
