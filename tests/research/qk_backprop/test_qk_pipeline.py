"""End to end on CPU: a think_steer pair made by think_steer's FAKE backend, every think_followups item (0b .. 5) on
the follow-ups hybrid backend (fake generation + a tiny random Qwen3 for teacher forcing / training), then item 5b
and its report. Checks: item 5b's outputs, the follow-ups dir and the pair dir untouched, resume without a model,
the refusals (settings differ from item 5, overlapping out dir, missing item 5). No weights; MLX on its CPU device."""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for _p in ("qk_backprop", "think_followups", "think_edit", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", _p))
sys.path.insert(0, os.path.join(ROOT, "tests", "think"))

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)


def _fu_test_module():
    """think_followups' pipeline-test helpers (tiny model, hybrid backend, FU_ARGS), loaded under a unique name."""
    p = os.path.join(ROOT, "tests", "think_followups", "test_pipeline.py")
    spec = importlib.util.spec_from_file_location("qk_fu_pipeline_helpers", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FUT = _fu_test_module()
QK_ARGS = ["--qk-rank", "2", "--qk-lr", "5e-2"]


def snap(d):
    out = {}
    for r, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            out[os.path.relpath(p, d)] = (os.path.getsize(p), os.path.getmtime(p))
    return out


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from fake_think_backend import FakeBackend, args_for, write_gsm8k
    import think_steer as TS
    import think_followups as FU
    tmp = str(tmp_path_factory.mktemp("qk"))
    write_gsm8k(os.path.join(tmp, "train.jsonl"), 40, offset=0)
    write_gsm8k(os.path.join(tmp, "test.jsonl"), 20, offset=1000)
    base = args_for(tmp)
    assert TS.main(base + ["--stages", "0,1,2,3,4,5", "--ignore-gate", "--ignore-stop"], backend=FakeBackend()) == 0
    pair = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    FUT.write_tf(pair, "tf_fit", "fit")
    fu = base + FUT.FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu")]
    for item in ("0b", "1", "2", "2b", "3", "4", "3d", "5"):
        assert FU.main(fu + ["--item", item], backend=FUT.hybrid()) == 0, item
    qk = fu + QK_ARGS + ["--qk-out-root", os.path.join(tmp, "qk")]
    return tmp, pair, os.path.join(tmp, "fu", "qwen3.5-2b", "gsm8k"), qk


def test_item5b_end_to_end_resume_and_untouched_inputs(world, capsys):
    import qk_backprop as QB
    tmp, pair, fud, qk = world
    before_pair, before_fu = snap(pair), snap(fud)
    assert QB.main(qk + ["--item", "5b", "--qk-random-test", "2"], backend=FUT.hybrid()) == 0
    d = os.path.join(tmp, "qk", "qwen3.5-2b", "gsm8k")
    r = json.load(open(os.path.join(d, "item5b.json")))
    i5 = json.load(open(os.path.join(fud, "item5.json")))
    i3 = json.load(open(os.path.join(fud, "item3.json")))
    assert r["complete"] and r["policy"] == i3["policy"] == i5["policy"]
    assert (r["n_div"], r["n_agree"]) == (i5["n_div"], i5["n_agree"])            # item 5's training positions
    assert set(r["sets"]) == {"top3", "equi"}
    assert r["sets"]["top3"]["layers"] == i5["sets"]["top3"]["layers"]
    assert r["sets"]["equi"]["layers"] == i5["sets"]["equi"]["layers"]
    assert r["sets"]["top3"]["r0"] == i5["sets"]["top3"]["r0"]                    # item 5's push init
    for name, s in r["sets"].items():
        assert s["item5_reference"] == i5["sets"][name]["pick"]                    # comparison rows copied
        assert set(s["arms"]) == {"qk", "qkvo", "qkvo_push"}
        for arm, x in s["arms"].items():
            assert x["projs"] == (["q", "k"] if arm == "qk" else ["q", "k", "v", "o"])
            assert len(x["rows"]) == 1 and len(x["runs"]) == 1                     # FU_ARGS: one lam
            run = next(iter(x["runs"].values()))
            assert len(run["history"]) == 2 and all("rel_norm" in h for h in run["history"])
            assert os.path.exists(os.path.join(d, run["checkpoint"]))
            pk = x["pick"]
            assert "val" in pk and "test" in pk                                    # (val, test) for every arm
            row = x["rows"][0]
            assert row["conf"]["attn"]["arm"] == arm and row["label"].endswith(f"|{arm}#{row['conf']['attn']['sha'][:6]}")
            if arm == "qkvo_push":
                assert any(e["alpha"] == 1.0 for e in row["conf"]["entries"])     # learned pushes present
            else:
                assert all(e["alpha"] == 0.0 for e in row["conf"]["entries"])     # carriers only: no push
            if not pk.get("base") and pk.get("test"):
                assert len(pk["random"]["rows"]) == 2 and "beats" in pk["random"]["vs_random"]
    # the val arms are gated (shared loop gate), test arms never; content-keyed arms in OUR gens dir
    for f in os.listdir(os.path.join(d, "gens")):
        if f.startswith(("val_fu_", "test_fu_")):
            hdr = json.loads(open(os.path.join(d, "gens", f)).readline())["header"]["steering"]
            assert ("loop_gate" in hdr) == f.startswith("val_") and "attn" in hdr["conf"]
    assert snap(pair) == before_pair and snap(fud) == before_fu                   # read only
    # resume: no model, no work
    capsys.readouterr()
    assert QB.main(qk + ["--item", "5b", "--qk-random-test", "2"], backend=None) == 0
    assert "QK_RESUME item 5b complete" in capsys.readouterr().out
    # report
    assert QB.main(qk + ["--item", "report"], backend=None) == 0
    md = open(os.path.join(d, "summary.md")).read()
    assert "5b top3 qk" in md and "5b equi qkvo_push" in md and "item 5, pushes only; reference" in md


def test_checkpoints_are_reused_on_a_settings_preserving_rerun(world, capsys):
    """Deleting item5b.json (not the checkpoints) -> the rerun resumes every training from its checkpoint and every
    generation from its content-keyed store (no new rows)."""
    import qk_backprop as QB
    tmp, pair, fud, qk = world
    d = os.path.join(tmp, "qk2", "qwen3.5-2b", "gsm8k")
    args = [x if x != os.path.join(tmp, "qk") else os.path.join(tmp, "qk2") for x in qk] + ["--qk-arms", "qk",
                                                                                          "--qk-sets", "top3"]
    assert QB.main(args + ["--item", "5b"], backend=FUT.hybrid()) == 0
    gens = snap(os.path.join(d, "gens"))
    os.remove(os.path.join(d, "item5b.json"))
    capsys.readouterr()
    assert QB.main(args + ["--item", "5b"], backend=FUT.hybrid()) == 0
    out = capsys.readouterr().out
    assert "QK_RESUME checkpoint learned/top3_qk_lam1_" in out
    assert {k: v[0] for k, v in snap(os.path.join(d, "gens")).items() if not k.endswith("batch_log.jsonl")} == \
        {k: v[0] for k, v in gens.items() if not k.endswith("batch_log.jsonl")}


def test_checkpoint_key_ignores_non_training_settings(world, capsys):
    """Review rev 1, S3: turning on the random-control proposal (or changing arms / sets) re-uses the trained
    checkpoints; the training budget is part of the key (S4)."""
    import qk_backprop as QB
    tmp, pair, fud, qk = world
    args = [x if x != os.path.join(tmp, "qk") else os.path.join(tmp, "qk5") for x in qk] + ["--qk-sets", "top3"]
    assert QB.main(args + ["--item", "5b", "--qk-arms", "qk"], backend=FUT.hybrid()) == 0
    capsys.readouterr()
    assert QB.main(args + ["--item", "5b", "--qk-arms", "qk,qkvo", "--qk-random-test", "1"], backend=FUT.hybrid()) == 0
    out = capsys.readouterr().out
    assert "QK_RESUME checkpoint learned/top3_qk_lam1_" in out and "QK_RESUME checkpoint learned/top3_qkvo" not in out
    r = json.load(open(os.path.join(tmp, "qk5", "qwen3.5-2b", "gsm8k", "item5b.json")))
    run = next(iter(r["sets"]["top3"]["arms"]["qk"]["runs"].values()))
    assert run["train_tok_budget"] == 512
    capsys.readouterr()
    assert QB.main(args + ["--item", "5b", "--qk-arms", "qk", "--train-tok-budget", "256"], backend=FUT.hybrid()) == 0
    assert "QK_RESUME checkpoint" not in capsys.readouterr().out          # another budget: retrained


def test_refusals(world, tmp_path):
    import qk_backprop as QB
    tmp, pair, fud, qk = world
    # item 5's training protocol must be the same
    with pytest.raises(SystemExit, match="QK_FAIL item 5's training settings differ"):
        QB.main(qk + ["--item", "5b", "--train-steps", "6"], backend=FUT.hybrid())
    # the out dir may not overlap the follow-ups dir or the pair dir
    bad = [x if x != os.path.join(tmp, "qk") else os.path.join(tmp, "fu") for x in qk]
    with pytest.raises(SystemExit, match="must not overlap"):
        QB.main(bad + ["--item", "5b"], backend=FUT.hybrid())
    # a missing follow-ups dir
    miss = [x if x != os.path.join(tmp, "fu") else str(tmp_path / "nofu") for x in qk]
    with pytest.raises(SystemExit, match="think_followups dir .* missing"):
        QB.main(miss + ["--item", "5b"], backend=FUT.hybrid())
    # unknown arm
    with pytest.raises(SystemExit, match="unknown arms"):
        QB.main(qk + ["--item", "5b", "--qk-arms", "qk,zz", "--qk-out-root", str(tmp_path / "q3")],
                backend=FUT.hybrid())


def test_gpu_check_script_runs_on_the_hybrid(world):
    """The GPU-check script's code paths on the CPU hybrid (fake generation: q2 / q3 are trivial there; q1 memory,
    q4, q5 on the CPU device, q6 run for real on the tiny model)."""
    import qk_gpu_checks as QG
    tmp, pair, fud, qk = world
    args = [x if x != os.path.join(tmp, "qk") else os.path.join(tmp, "qk_smoke") for x in qk]
    rc = QG.main(args + ["--n-items", "2", "--gen-tokens", "8", "--steps", "2", "--tf-items", "4", "--q1b-items", "3",
                         "--q3-min-agree", "0", "--q5-sdpa-lens", "8,12"], backend=FUT.hybrid())
    r = json.load(open(os.path.join(tmp, "qk_smoke", "qwen3.5-2b", "gsm8k", "gpu_checks.json")))
    # the hybrid's generation is scripted (the deltas cannot change it): q3 must NOT pass vacuously (rev 3)
    q3 = r["q3_kv_cache_consistency"]
    assert rc == 1 and not r["ok"] and q3["changed_vs_nosteer_rows"] == 0 and q3["ok"] is False, r
    assert all(r[k].get("identical_rows") == r[k].get("rows") for k in r if k.startswith("q2_"))
    assert q3["attempts"] and q3["tokens"] > 0 and q3["slack"] == QG.q3_slack(q3["tokens"]), q3
    assert all(x["changed_vs_nosteer_rows"] == 0 and not x["powered"] for x in q3["attempts"])
    assert "flips" in q3 and q3["tf_edit_max_abs_logit_diff"] > 0
    q1b = r["q1b_eval_in_training"]
    assert q1b["eval_peak_gb"] <= q1b["mem_limit_gb"] and len(q1b["rel_norm"]) == 3 and len(q1b["max_rel_norm"]) == 3
    i3 = json.load(open(os.path.join(fud, "item3.json")))
    i3d = json.load(open(os.path.join(fud, "item3d.json")))
    assert r["layers"]["layers"] == min([i3["c"]["layers"], i3d["d"]["layers"]], key=min)
    assert r["q1_train_memory"]["L0_graph_start"] == min(r["layers"]["layers"]) - 1
    assert r["q4_forward_from"]["max_abs_diff"] == 0.0 and r["q5_metal_vjp"]["ok"]
    q5b = r["q5b_sdpa_vjp_real_shapes"]          # rev 5: the hybrid's tiny model's attention shapes on the CPU
    assert q5b["ok"] and q5b["lengths"] == [8, 12] and q5b["head_dim"] > 0, q5b
    assert q5b["n_heads"] % q5b["n_kv_heads"] == 0 and r["q5_metal_vjp"]["head_dim"] == 64
    assert len(r["q1b_eval_in_training"]["grad_norm_factors"]) == 3


def test_trimmed_smoke_args_exercise_every_5b_path(world, capsys):
    """rev 4: the queue's trimmed smoke (exact default args) runs item 5b end to end: training with a real checkpoint
    eval, deltas on all four projections + pushes, gated val generation, settle, a test run, report."""
    import qk_backprop as QB
    tmp, pair, fud, qk = world
    q = open(os.path.join(ROOT, "logs", "queue_qk_backprop.sh")).read()
    smoke = q.split("SMOKE_ARGS=${QK_SMOKE_ARGS:-")[1].split("}")[0].split()
    root = os.path.join(tmp, "qk_smoke_q")
    args = [x if x != os.path.join(tmp, "qk") else root for x in qk] + smoke
    assert QB.main(args + ["--item", "5b"], backend=FUT.hybrid()) == 0
    r = json.load(open(os.path.join(root, "qwen3.5-2b", "gsm8k", "item5b.json")))
    x = r["sets"]["top3"]["arms"]["qkvo_push"]
    assert list(r["sets"]) == ["top3"] and list(r["sets"]["top3"]["arms"]) == ["qkvo_push"]
    assert x["projs"] == ["q", "k", "v", "o"] and len(next(iter(x["runs"].values()))["history"]) == 1
    assert any(e["alpha"] == 1.0 for e in x["rows"][0]["conf"]["entries"]) and "val" in x["pick"]
    assert QB.main(args + ["--item", "report"], backend=None) == 0


def test_custom_layer_set_runs_delta_only_arms(world, capsys):
    import qk_backprop as QB
    tmp, pair, fud, qk = world
    args = qk + ["--qk-out-root", os.path.join(tmp, "qk4"), "--qk-sets", "top3", "--qk-extra-layers", "5,6",
                 "--qk-arms", "qk,qkvo_push"]
    capsys.readouterr()
    assert QB.main(args + ["--item", "5b"], backend=FUT.hybrid()) == 0
    r = json.load(open(os.path.join(tmp, "qk4", "qwen3.5-2b", "gsm8k", "item5b.json")))
    assert set(r["sets"]["custom"]["arms"]) == {"qk"} and r["sets"]["custom"]["layers"] == [5, 6]
    assert "QK_SKIP set custom arm qkvo_push" in capsys.readouterr().out
