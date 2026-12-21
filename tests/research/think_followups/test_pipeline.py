"""End to end on CPU: a think_steer pair made by think_steer itself with its FAKE backend (stages 0-5), then every
think_followups item on a hybrid backend (the fake's tokenizer / templates / scripted generation + a tiny random
Qwen3 for the teacher-forced forwards and the item-5 training). No weights, MLX on its CPU device."""
from __future__ import annotations

import json
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in ("think_followups", "think_edit", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", p))
sys.path.insert(0, os.path.join(ROOT, "tests", "think"))

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)


def tiny(d=64, nl=8, v=256):
    from mlx_vlm.models.qwen3.language import LanguageModel
    from mlx_vlm.models.qwen3.config import ModelConfig
    mx.random.seed(0)
    lm = LanguageModel(ModelConfig(model_type="qwen3", hidden_size=d, num_hidden_layers=nl, intermediate_size=96,
                                   num_attention_heads=4, rms_norm_eps=1e-6, vocab_size=v, num_key_value_heads=2,
                                   max_position_embeddings=1024, rope_theta=10000.0, head_dim=16,
                                   tie_word_embeddings=True))
    lm.set_dtype(mx.bfloat16)
    mx.eval(lm.parameters())
    return lm


def snapshot(d, skip=("extra_val", "extra_val_test")):
    """Every pre-existing file of the pair dir (the extra-val asset is a NEW subdir, excluded)."""
    out = {}
    for r, _, fs in os.walk(d):
        if os.path.relpath(r, d).split(os.sep)[0] in skip:
            continue
        for f in fs:
            p = os.path.join(r, f)
            out[os.path.relpath(p, d)] = (os.path.getsize(p), os.path.getmtime(p))
    return out


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    from fake_think_backend import FakeBackend, args_for, write_gsm8k
    import think_steer as TS
    tmp = str(tmp_path_factory.mktemp("fu"))
    write_gsm8k(os.path.join(tmp, "train.jsonl"), 40, offset=0)
    write_gsm8k(os.path.join(tmp, "test.jsonl"), 20, offset=1000)
    base = args_for(tmp)
    fb = FakeBackend()
    assert TS.main(base + ["--stages", "0,1,2,3,4,5", "--ignore-gate", "--ignore-stop"], backend=fb) == 0
    write_tf(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k"), "tf_fit", "fit")
    write_tf(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k"), "tf_wrong", "test", hsplit="fit")   # header claims fit; ids are test
    write_tf(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k"), "tf_badcfg", "fit", config="0123456789ab")
    write_tf(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k"), "tf_badsplit", "fit", hsplit="test")
    return tmp, base


def write_tf(pair_dir, name, split, config=None, hsplit=None):
    """A think_tf-format 'main' file (header + per-item rank lists) for the given split's ids (item 2b input)."""
    import think_core as C
    sp = json.load(open(os.path.join(pair_dir, "splits.json")))
    cfg = config or C.config_hash(json.load(open(os.path.join(pair_dir, "config.json"))))
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(pair_dir, name), exist_ok=True)
    with open(os.path.join(pair_dir, name, "main.jsonl"), "w") as f:
        f.write(json.dumps({"header": {"condition": "main", "tf_version": 1, "config": cfg, "split": hsplit or split}}) + "\n")
        ids = (sp[split] * 10)[:60] if split == "fit" else sp[split]
        for k, i in enumerate(ids):
            f.write(json.dumps(dict(id=i, sample=0, rank=[int(x) for x in (rng.random(40) < 0.3)], n_ans=40)) + "\n")


def hybrid():
    from fake_think_backend import FakeBackend
    from steering.backends import mlx_backend as MB
    fb = FakeBackend()
    lm = tiny()
    fb.lm, fb.layers, fb.mx, fb._controls = lm, lm.model.layers, mx, {}
    fb._control = types.MethodType(MB.MLXBackend._control, fb)
    fb._clear_controls = types.MethodType(MB.MLXBackend._clear_controls, fb)
    return fb


FU_ARGS = ["--ignore-gate", "--item1-layers", "2,4", "--item1-strengths", "raw,0.05", "--equi-layers", "3,5,7", "--fade-decays", "2,5",
           "--top-k", "2", "--tf-max-answer", "16", "--train-steps", "4", "--train-eval-every", "2",
           "--train-lams", "1", "--allow-item5-model", "--mem-limit-gb", "0", "--n-boot-accept", "200",
           "--shortlist", "2", "--tok-budget", "512", "--train-tok-budget", "512"]


def test_pipeline_all_items(pair, capsys):
    """(also: the extra val ids are checked disjoint from the FULL test set; FU_VAL400 in the output)"""
    import think_followups as FU
    tmp, base = pair
    pair_dir = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    before = snapshot(pair_dir)
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu")]
    for item in ("0b", "1", "2", "2b", "3", "4", "3d", "5", "report"):
        assert FU.main(fu + ["--item", item], backend=hybrid()) == 0, item
    d = os.path.join(tmp, "fu", "qwen3.5-2b", "gsm8k")
    j2b = json.load(open(os.path.join(d, "item2b.json")))
    assert j2b["complete"] and j2b["weights"]["buckets"][0] == [0, 1, 1.0] and len(j2b["rows"]) >= 1
    assert "test" in j2b["pick"] and all(r["label"].startswith("pw|") for r in j2b["rows"])
    # loop gate: every VAL steered arm header carries it; test arms never
    for f in os.listdir(os.path.join(d, "gens")):
        if f.startswith(("val_fu_", "test_fu_")):
            hdr = json.loads(open(os.path.join(d, "gens", f)).readline())["header"]["steering"]
            assert ("loop_gate" in hdr) == f.startswith("val_"), f
    J = {k: json.load(open(os.path.join(d, f"item{k}.json"))) for k in ("0b", "1", "2", "3", "4", "3d", "5")}
    assert all(j["complete"] for j in J.values())
    s4 = json.load(open(os.path.join(pair_dir, "step4.json")))
    assert len(J["0b"]["rows"]) == len(s4["select"]) and J["0b"]["think_steer_pick"] == s4["pick"]["arm"]
    # item 1: 2 layers x think_steer's 2 strengths, selection gate info, layer ranking, (val, test) + randoms when picked
    assert len(J["1"]["rows"]) == 4 and len(J["1"]["layer_rank"]) == 2
    pk = J["1"]["pick"]
    assert "val" in pk and "test" in pk and pk["test"]["length"]["max"] >= 0
    if not pk.get("base"):
        assert len(pk["random"]["rows"]) == 3
    # item 2: fading grid and a winner policy
    assert J["2"]["winner"]["policy"] in ("fading", "answer_start") and len(J["2"]["rows"]) >= 2
    # item 3: (b) alphas are the single-layer alphas / k exactly; (d) extracted the missing layer 7
    rank = J["1"]["layer_rank"][:2]
    assert J["3"]["b"]["alphas_over_k"] == [e["alpha"] / 2 for e in rank]
    assert set(J["3d"]["d_extract"]) == {"fit", "val", "test"} and "d" not in J["3"]
    z = np.load(os.path.join(d, "deltas_extra_fit.npz"))
    assert "d_7" in z.files and "d_3" not in z.files
    assert J["3"]["c"]["layers"] == [e["layer"] for e in rank] and J["3d"]["d"]["layers"] == [3, 5, 7]
    # rev 8: item 4's comparison sets 3(d)'s search mode (TF pick val acc >= generation pick val acc - k/n)
    tv = J["4"]["tf_vs_gen"]
    assert tv["k_items"] == 1 and tv["n_val"] == 8
    want = "teacher_forced" if tv["tf_val_acc"] >= tv["gen_val_acc"] - tv["k_items"] / tv["n_val"] - 1e-12 else "generation"
    assert tv["mode_3d"] == want and J["3d"]["mode"]["mode_3d"] == want
    assert "tf_pick_fallback" in tv and "3(d) search mode:" in open(os.path.join(d, "summary.md")).read()
    # item 4: every variant has a pick reported on (val, test); V5 folded into the 400 val (rev 7)
    assert set(J["4"]["variants"]) == {"V1", "V2", "V3", "V4"}
    for v, s in J["4"]["variants"].items():
        assert "test" in s["pick"] and "val" in s["pick"], v
    # rev 8: val = think_steer's 150 (here 8) for every item; no extra-val asset by default
    assert J["1"]["base_val"]["n"] == 8 and J["0b"]["base_val"]["n"] == 8
    assert not os.path.exists(os.path.join(pair_dir, "extra_val"))
    assert J["4"]["variants"]["V2"]["k_items"] == 1 and J["4"]["variants"]["V3"]["passes"] == [[0, 1]]

    # item 5: both layer sets trained, checkpoints saved, picks reported
    assert set(J["5"]["sets"]) == {"top3", "equi"}
    for s in J["5"]["sets"].values():
        assert s["runs"] and all(os.path.exists(os.path.join(d, r["checkpoint"])) for r in s["runs"].values())
    assert os.path.exists(os.path.join(d, "summary.md"))
    # content-keyed arms: the CA start state (one nonzero layer) reused item 1's arm (no second file per label)
    idx = [json.loads(l) for l in open(os.path.join(d, "arms_index.jsonl"))]
    labels = [r["label"] for r in idx if "/" not in r["label"]]     # mean-delta configs (learned / random differ)
    assert len(labels) == len(set(labels)) and len(idx) == len({r["arm"] for r in idx})
    # the think_steer pair dir is read only
    assert snapshot(pair_dir) == before
    # fading policy: 3(c) starts at item 2's fading pick (its layer first, its strength)
    fp = J["2"]["fading_pick_conf"]
    if fp:
        assert FU.main(fu + ["--item", "3", "--policy", "fading"], backend=hybrid()) == 0
        j3 = json.load(open(os.path.join(d, "item3.json")))
        c = j3["c"]
        assert c["layers"][0] == fp["layer"] and c["grid"][0][c["init"][0]] == fp["strength"]
        assert j3["policy"]["policy"] == "fading"
        assert FU.main(fu + ["--item", "3"], backend=hybrid()) == 0          # back to the default settings
    # teacher-forced cache keys carry the batch budget: a post-abort retry (smaller budget) rescores, never reuses
    tfp = os.path.join(d, "tf_scores.jsonl")
    n0 = len(open(tfp).read().splitlines())
    os.remove(os.path.join(d, "item4.json"))
    assert FU.main([x if x != "512" else "256" for x in fu] + ["--item", "4"], backend=hybrid()) == 0
    n1 = len(open(tfp).read().splitlines())
    assert n1 > n0
    os.remove(os.path.join(d, "item4.json"))
    assert FU.main(fu + ["--item", "4"], backend=hybrid()) == 0
    assert len(open(tfp).read().splitlines()) == n1          # same budget: all cached
    # resume: a finished item loads no model (backend None would fail on a load)
    capsys.readouterr()
    assert FU.main(fu + ["--item", "3"], backend=None) == 0
    assert "FU_RESUME item 3" in capsys.readouterr().out


def test_dependencies_refuse(pair):
    import think_followups as FU
    tmp, base = pair
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu_dep")]
    with pytest.raises(SystemExit, match="FU_FAIL item 1 has not run"):
        FU.main(fu + ["--item", "2"], backend=hybrid())
    with pytest.raises(SystemExit, match="GSM8K only"):
        FU.main([x if x != "gsm8k" else "math500" for x in fu] + ["--item", "1"], backend=hybrid())


def test_smoke_items_limit_and_0b_unchanged_no_model(pair, capsys):
    import think_followups as FU
    tmp, base = pair
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu_smoke"), "--smoke-items", "3"]
    assert FU.main(fu + ["--item", "0b"], backend=hybrid()) == 0
    j = json.load(open(os.path.join(tmp, "fu_smoke", "qwen3.5-2b", "gsm8k", "item0b.json")))
    assert j["base_val"]["n"] == 3
    if not j["changed"]:
        assert j["model_loaded"] is False


def test_stage4_settings_must_match(pair):
    import think_followups as FU
    tmp, base = pair
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu_s4"), "--token-ratio-max", "1.3"]
    with pytest.raises(SystemExit, match="stage4_config"):
        FU.main(fu + ["--item", "0b"], backend=hybrid())


def test_gpu_check_script_runs_on_the_hybrid(pair):
    """The G3 GPU-check script end to end on the CPU hybrid (code-path check; the real numbers come from the GPU)."""
    import fu_gpu_checks as G
    tmp, base = pair
    argv = base + ["--ignore-gate", "--fu-out-root", os.path.join(tmp, "fu_gpu"), "--check-layer", "2",
                   "--check-layers", "2,4", "--n-items", "3", "--gen-tokens", "16", "--steps", "2", "--tf-items", "4",
                   "--tf-max-answer", "16", "--train-tok-budget", "512", "--tok-budget", "512"]
    assert G.main(argv, backend=hybrid()) == 0
    j = json.load(open(os.path.join(tmp, "fu_gpu", "qwen3.5-2b", "gsm8k", "gpu_checks.json")))
    assert j["ok"] and j["c2_answer_start_eq_oracle_path"]["identical_rows"] == 3
    assert j["c5_forward_from"]["max_abs_diff"] < 0.1 * max(1.0, j["c5_forward_from"]["max_abs_state"])
    assert j["c6_train"]["peak_gb"] >= 0


def test_no_zero_in_grids_and_nonzero_starts(pair):
    """User rev 4: no strength grid holds 0; 3(c) starts at the best single + the other layers' weakest value; 3(d)
    starts every layer at the grid value nearest the best single's relative strength; the all-zero guard never fires."""
    import think_followups as FU
    tmp, base = pair
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu")]
    for item in ("0b", "1", "2", "3", "4", "3d"):
        assert FU.main(fu + ["--item", item], backend=hybrid()) == 0
    d = os.path.join(tmp, "fu", "qwen3.5-2b", "gsm8k")
    j3 = json.load(open(os.path.join(d, "item3.json")))
    j3d = json.load(open(os.path.join(d, "item3d.json")))
    j4 = json.load(open(os.path.join(d, "item4.json")))
    for g in j3["c"]["grid"] + j3d["d"]["grid"] + [x for v in j4["variants"].values() for x in v["grid"]]:
        assert 0 not in g and "0" not in g
    assert all(s != 0 for s in j3d["d_start"]["start"]) and len(j3d["d_start"]["start"]) == 3
    assert not j3["c"]["all_zero_fallback"]["fired"] and not j3d["d"]["all_zero_fallback"]["fired"]
    assert all(not v["all_zero_fallback"]["fired"] for v in j4["variants"].values())


def test_general_no_steer_fallback(pair, capsys, monkeypatch):
    """User rev 4: whenever selection returns base, the best within-cutoff setting is tested once, logged
    (FU_NO_STEER_FALLBACK) and flagged; with nothing within the cutoffs nothing is tested."""
    import fu_core as F
    import think_followups as FU
    tmp, base = pair
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu_nosteer")]
    orig = F.select_gate

    def never(rows, base_, ratio, accept=None):
        _, info = orig(rows, base_, ratio, accept)
        return None, dict(info, pick="base", reason="forced base (test)")
    monkeypatch.setattr(FU.F, "select_gate", never)
    capsys.readouterr()
    for item in ("0b", "1", "2", "2b", "3", "4", "3d", "5", "report"):
        assert FU.main(fu + ["--item", item], backend=hybrid()) == 0, item
    out = capsys.readouterr().out
    d = os.path.join(tmp, "fu_nosteer", "qwen3.5-2b", "gsm8k")
    J = {k: json.load(open(os.path.join(d, f"item{k}.json"))) for k in ("0b", "1", "2", "3", "4", "3d", "5")}
    picks = [J["1"]["pick"], J["2"]["pick"], J["3"]["b"]["pick"], J["3"]["c"]["pick"], J["3d"]["d"]["pick"]] + \
        [v["pick"] for v in J["4"]["variants"].values()] + [v["pick"] for v in J["5"]["sets"].values()]
    for pk in picks:
        assert pk["no_steer_fallback"]["fired"] and pk["no_steer_fallback"]["setting"]
        assert not pk.get("base") and "loop_rate" in pk["test"] and "loop_rate" in pk["val"]
    assert J["0b"]["no_steer_fallback"]["fired"]
    for it in ("item=0b", "item=item1", "item=item3c", "item=item4V1", "item=item5_top3"):
        assert f"FU_NO_STEER_FALLBACK {it} " in out, it
    md = open(os.path.join(d, "summary.md")).read()
    assert "WARNING: the rule compared fallback picks" in md                 # rev 9: 3(d) mode flag
    assert "[NO-STEER fallback]" in md and "2b pick (position-weighted, fit tf)" in md
    # nothing within the cutoffs: nothing tested
    monkeypatch.setattr(FU.F, "gate_ok", lambda r, b, x: False)
    fu2 = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu_nosteer2")]
    assert FU.main(fu2 + ["--item", "1"], backend=hybrid()) == 0
    j1 = json.load(open(os.path.join(tmp, "fu_nosteer2", "qwen3.5-2b", "gsm8k", "item1.json")))
    assert j1["pick"]["base"] and j1["pick"]["no_steer_fallback"]["setting"] is None
    assert "FU_NO_STEER_FALLBACK item=item1 none within the cutoffs: nothing tested" in capsys.readouterr().out


def test_item2b_refuses_non_fit_tf_data(pair):
    import think_followups as FU
    tmp, base = pair
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu")]
    with pytest.raises(SystemExit, match="not fit-split ids"):
        FU.main(fu + ["--item", "2b", "--pw-tf-dir", "tf_wrong"], backend=hybrid())
    with pytest.raises(SystemExit, match="missing"):
        FU.main(fu + ["--item", "2b", "--pw-tf-dir", "tf_none"], backend=hybrid())
    with pytest.raises(SystemExit, match="does not match the pair"):
        FU.main(fu + ["--item", "2b", "--pw-tf-dir", "tf_badcfg"], backend=hybrid())
    with pytest.raises(SystemExit, match="'split': 'test'"):
        FU.main(fu + ["--item", "2b", "--pw-tf-dir", "tf_badsplit"], backend=hybrid())


@pytest.mark.parametrize("k_flag,verdict", [(2, "confirmed ungated (<= confirm_max flagged)"),
                                            (3, "gate verdict (> confirm_max flagged)")])
def test_gate_confirmation(pair, capsys, monkeypatch, k_flag, verdict):
    """rev 6: an arm with <= 2 gate-flagged rows re-generates them ungated (batch 1, full cap) and uses the real
    outcome (FU_GATE_CONFIRM); >= 3 flagged rows keep the gate verdict (loop, cap hit, wrong, full-cap tokens)."""
    import loop_gate as FG
    import think_followups as FU
    tmp, base = pair
    state = {"left": k_flag, "on": False}               # the first k_flag gated-generation checks flag (first arm)
    orig_emul = FG.emulated_generate

    def flag(ids, at, n, m):
        if state["on"] and state["left"]:                 # never the base view (gate_view): it is not generation
            state["left"] -= 1
            return True
        return False

    def emul(*a, **k):
        state["on"] = True
        try:
            return orig_emul(*a, **k)
        finally:
            state["on"] = False
    monkeypatch.setattr(FG, "flag", flag)
    monkeypatch.setattr(FG, "emulated_generate", emul)
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, f"fu_gc{k_flag}"), "--loop-gate-at", "20"]
    capsys.readouterr()
    assert FU.main(fu + ["--item", "1"], backend=hybrid()) == 0
    out = capsys.readouterr().out
    j = json.load(open(os.path.join(tmp, f"fu_gc{k_flag}", "qwen3.5-2b", "gsm8k", "item1.json")))
    g = j["rows"][0]["gate"]
    assert g["verdict"] == verdict and g["flagged"] >= 1 and "p_any_false_alarm" in g
    if k_flag == 2:
        assert "FU_GATE_CONFIRM val" in out and g["false_alarms"] + g["confirmed_loops"] == g["flagged"]
        assert j["rows"][0]["loop_rate"] == 0.0                    # the fake never loops: real outcome restored
        assert any(f.endswith("_gc.jsonl") for f in os.listdir(os.path.join(tmp, f"fu_gc{k_flag}", "qwen3.5-2b",
                                                                              "gsm8k", "gens")))
    else:
        assert "FU_GATE_CONFIRM" not in out and j["rows"][0]["loop_rate"] > 0
        assert j["rows"][0]["length"]["max"] == 80                  # flagged rows counted at the full cap (fake: 80)
    assert "false_alarm_risk" in out


def test_3d_both_search_modes(pair, capsys):
    """rev 8: 3(d) runs the mode item 4 decided; flipping the stored decision runs the other branch (both give a
    tested pick and a strengths-only state for item 5)."""
    import think_followups as FU
    tmp, base = pair
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu")]
    d = os.path.join(tmp, "fu", "qwen3.5-2b", "gsm8k")
    p4 = os.path.join(d, "item4.json")
    j4 = json.load(open(p4))
    first = j4["tf_vs_gen"]["mode_3d"]
    other = "generation" if first == "teacher_forced" else "teacher_forced"
    for mode in (other, first):
        j4["tf_vs_gen"]["mode_3d"] = mode
        json.dump(j4, open(p4, "w"))
        os.remove(os.path.join(d, "item3d.json"))
        capsys.readouterr()
        assert FU.main(fu + ["--item", "3d"], backend=hybrid()) == 0
        assert f"FU_3D_MODE {mode}" in capsys.readouterr().out
        j = json.load(open(os.path.join(d, "item3d.json")))
        assert j["mode"]["mode_3d"] == mode and "test" in j["d"]["pick"] and len(j["d"]["pick_state"]) == 3


def test_extra_val_flag_still_works(pair, capsys):
    """The 400-val code stays behind --extra-val-items (off by default, a follow-up)."""
    import think_followups as FU
    tmp, base = pair
    fu = base + FU_ARGS + ["--fu-out-root", os.path.join(tmp, "fu_x"), "--extra-val-items", "4",
                           "--extra-val-dir", "extra_val_test"]
    assert FU.main(fu + ["--item", "1"], backend=hybrid()) == 0
    pair_dir = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    xv = json.load(open(os.path.join(pair_dir, "extra_val_test", "ids.json")))["val250"]
    sp = json.load(open(os.path.join(pair_dir, "splits.json")))
    assert len(xv) == 4 and not set(xv) & (set(sp["fit"]) | set(sp["val"]) | set(sp["test"]))
    j1 = json.load(open(os.path.join(tmp, "fu_x", "qwen3.5-2b", "gsm8k", "item1.json")))
    assert j1["base_val"]["n"] == 12 and "FU_VAL400 val = 8 think_steer + 4 extra" in capsys.readouterr().out
