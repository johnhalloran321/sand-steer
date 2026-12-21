"""CPU unit tests of te_answer_start (no model): the four picks rebuilt from the REAL stored outputs (read only; skipped
when absent) and verified against their stored headers, the commissioned names hard-asserted, loud failures on missing /
different inputs (tmp copies), run naming, selection gate, the random-baseline table."""
from __future__ import annotations

import json
import os
import shutil
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
_UP2 = os.environ["SAND_TEST_ROOT"]
_APPLIED = os.path.exists(os.path.join(_UP2, "scripts", "think", "think_steer.py"))
TREE = os.environ.get("ASE_TREE", _UP2 if os.path.exists(os.path.join(_UP2, "scripts", "think_edit",
                                                                        "answer_start_edits.py"))
                      else os.path.join(os.path.dirname(HERE), "tree"))
ROOT = os.environ.get("ASE_REPO", _UP2 if _APPLIED else os.environ["SAND_TEST_ROOT"])
for p in (os.path.join(ROOT, "scripts", "think"), os.path.join(ROOT, "scripts", "think_followups"),
          os.path.join(ROOT, "scripts", "think_edit"), os.path.join(TREE, "scripts", "think_edit")):
    if p in sys.path:
        sys.path.remove(p)
    sys.path.insert(0, p)

import te_answer_start as A     # noqa: E402
import ridge_edit as RE         # noqa: E402
import think_edit as TE         # noqa: E402

OUT = os.path.join(ROOT, "outputs")
TED = os.path.join(OUT, "think_edit", "qwen3-1.7b", "gsm8k")
RED = os.path.join(OUT, "ridge_edit", "qwen3-1.7b", "gsm8k")
OPD = os.path.join(OUT, "onpolicy_edit", "qwen3-1.7b", "gsm8k")
RCBD = os.path.join(OUT, "random_config_baseline", "qwen3-1.7b", "gsm8k")
DIRS = dict(te=TED, re=RED, op=OPD)
real = pytest.mark.skipif(not all(os.path.isdir(d) for d in DIRS.values()), reason="real stored outputs absent")


def _hdr(path):
    return json.loads(open(path).readline())["header"]["steering"]


@real
def test_e1_pick_rebuilt():
    row, info = A.load_edit("e1", DIRS, A.PICKS["e1"])
    assert row["name"] == "lpb_L27_e0.1_k8_s0.2" and row["kind"] == "lp" and row["layer"] == 27
    assert row["scale"] == 2.0 and A.edit_layers(row) == [27]
    for sp in ("val", "test"):
        assert _hdr(info["stores"][sp])["vec_sha"] == info["sha"] == TE.vsha(row["u"], row["v"])


@real
def test_rb_pick_rebuilt():
    row, info = A.load_edit("rb", DIRS, A.PICKS["rb"])
    assert row["name"] == "br_l0.2_kfull_s4" and row["key"] == "resid" and row["strength"] == 4.0
    assert row["edits"][27]["kind"] == "dense" and row["edits"][27]["W"].shape == (2048, 2048)
    assert RE.edits_sha(row["edits"]) == info["sha"] == _hdr(info["stores"]["test"])["edit_sha"]
    assert abs(info["test_acc"] - 0.8467) < 1e-3


@real
def test_op_pick_rebuilt():
    row, info = A.load_edit("op", DIRS, A.PICKS["op"])
    assert row["name"] == "last_r0_d_l0.2_k64_s4" and row["key"] == "down" and A.edit_layers(row) == [27]
    assert RE.edits_sha(row["edits"]) == info["sha"] == _hdr(info["stores"]["val"])["edit_sha"]


@real
def test_jlp_pick_rebuilt_multilayer():
    row, info = A.load_edit("jlp", DIRS, A.PICKS["jlp"])
    assert row["name"] == "opjlp_d2_e1_x2" and row["key"] == "down" and row["strength"] == 2.0
    assert A.edit_layers(row) == [10, 11, 12, 13, 14, 15, 16, 17, 19, 22, 23, 24]
    assert all(e["kind"] == "factors" and e["U"].shape[1] == 1 for e in row["edits"].values())
    assert RE.edits_sha(row["edits"]) == info["sha"] == _hdr(info["stores"]["test"])["edit_sha"]
    sts, taps = A.steering_parts(row, "answer_start")
    assert [s.layer for s in sts] == A.edit_layers(row) and len(taps) == 12
    assert all(isinstance(s.intervention, A.AnswerStartEdit) for s in sts)


@real
def test_wrong_pick_name_fails_loudly():
    for k in ("e1", "rb", "op", "jlp"):
        with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL"):
            A.load_edit(k, DIRS, "not_the_pick")


@real
def test_missing_or_changed_inputs_fail_loudly(tmp_path):
    # rb: the fit removed -> no stored fit reproduces the edit
    d = tmp_path / "re"
    os.makedirs(d / "gens")
    shutil.copy(os.path.join(RED, "ridge_b.json"), d / "ridge_b.json")
    for f in os.listdir(os.path.join(RED, "gens")):
        if "br_l0.2_kfull_s4_742de4d9" in f:
            shutil.copy(os.path.join(RED, "gens", f), d / "gens" / f)
    with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL.*0 stored fits"):
        A.load_rb_pick(str(d))
    os.remove(d / "ridge_b.json")
    with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL.*ridge_b.json missing"):
        A.load_rb_pick(str(d))
    # jlp: sums differ from the ones op_jlp recorded
    te = tmp_path / "te" / "cache" / "fit"
    os.makedirs(te)
    np.savez(te / "sums.npz", x=np.zeros(3))
    with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL.*sha256 differs"):
        A.load_jlp_pick(OPD, str(tmp_path / "te"))
    with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL"):
        A.load_edit("e1", dict(DIRS, te=str(tmp_path / "nothing")), A.PICKS["e1"])


def test_missing_header_field_fails_loudly(tmp_path):
    import json as _j
    f = tmp_path / "val_x.jsonl"
    f.write_text(_j.dumps(dict(header=dict(steering=dict(key="down", layers=[3])))) + "\n")
    row = dict(strength=4.0, key="down", edits={3: None})
    with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL.*lacks \\['strength'\\]"):
        A.check_header(row, dict(val=str(f)))
    assert abs(A.tv_distance(np.zeros(4), np.zeros(4))) < 1e-12 and A.tv_distance(np.array([9., 0]), np.array([0., 9])) > 0.99


def test_parsers_and_run_names():
    assert A.parse_mults("1,2,4,8") == [1.0, 2.0, 4.0, 8.0]
    assert A.parse_edits("e1,jlp") == ["e1", "jlp"]
    for bad in ("", "1,1"):
        with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL"):
            A.parse_mults(bad)
    with pytest.raises(SystemExit, match="ANSWER_START_EDITS_FAIL"):
        A.parse_edits("e1,xx")
    rng = np.random.default_rng(0)
    e = dict(kind="lp", name="lp_t", layer=3, u=rng.normal(size=8).astype(np.float32),
             v=rng.normal(size=16).astype(np.float32), scale=2.0, edit_key="e1")
    r1, r2, r1b = A.make_run("e1", e, 1.0), A.make_run("e1", e, 2.0), A.make_run("e1", dict(e), 1.0)
    assert r1["name"] == r1b["name"] and r1["name"] != r2["name"] and r1["name"].startswith("ase_e1_m1_")
    assert r2["edit"]["scale"] == 4.0 and r2["spec"]["edit"]["scale"] == 2.0 and r2["spec"]["mult"] == 2.0
    assert A.make_run("e1", e, 1.0, "generated")["name"] != r1["name"]
    e2 = dict(e, v=e["v"] * 2)
    assert A.make_run("e1", e2, 1.0)["name"] != r1["name"]           # content-keyed by the edit arrays


def test_gate_selection():
    base = dict(name="off", acc=0.833, mean_gen_tokens=300.0, loop_rate=0.0, cap_hit_rate=0.0)
    rows = [dict(name="m1", acc=0.84, mean_gen_tokens=310.0, loop_rate=0.0, cap_hit_rate=0.0, order=0, mult=1.0),
            dict(name="m2", acc=0.86, mean_gen_tokens=400.0, loop_rate=0.0, cap_hit_rate=0.0, order=1, mult=2.0),
            dict(name="m4", acc=0.88, mean_gen_tokens=320.0, loop_rate=0.0067, cap_hit_rate=0.0, order=2, mult=4.0),
            dict(name="m8", acc=0.84, mean_gen_tokens=305.0, loop_rate=0.0, cap_hit_rate=0.0, order=3, mult=8.0)]
    pick, info = A.select(rows, base, 1.15)
    assert pick["name"] == "m8"                    # m2: tokens > 1.15x, m4: loops; tie m1 / m8 -> fewer tokens
    assert info["excluded"] == {"m2": ["tokens"], "m4": ["loop"]}
    pick, info = A.select([dict(rows[0], acc=0.833)], base, 1.15)
    assert pick is None and "strictly" in info["reason"]       # must STRICTLY beat thinking-off


@pytest.mark.skipif(not os.path.isdir(RCBD), reason="random_config_baseline outputs absent")
def test_rcb_table_on_real_draws():
    import te_stack as SK
    import think_steer as TS
    import types
    a = types.SimpleNamespace(out_root=os.path.join(OUT, "think_steer"))
    src = TS.Ctx  # noqa: F841  (the table only needs the scorer callback)
    seen = []

    def cell(vp, tp):
        seen.append((vp, tp))
        return dict(val=dict(acc=0.8), test=dict(acc=0.7, cap_hit_rate=0.0, loop_rate=0.0), test_acc_items=None)
    t = A.rcb_table(RCBD, cell)
    assert len(t["draws"]) == 5 and t["test"]["ddof"] == 1 and t["test"]["median"] == 0.7
    assert [d["arm"] for d in t["draws"]] == ["rcb0_L19_s0.2", "rcb1_L19_s0.1", "rcb2_L15_raw", "rcb3_L11_s0.025",
                                             "rcb4_L7_s0.05"]
    assert all(os.path.exists(tp) for _, tp in seen) and SK.median([1, 2, 3]) == 2
    assert a.out_root
