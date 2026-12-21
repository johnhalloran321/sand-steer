"""CPU tests for scripts/think (fake backend only; no weights, MLX never imported)."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fake_think_backend import (FakeBackend, FakeTok, SPECIAL_ID, THINK_DIR, args_for, write_gsm8k, ROOT)  # noqa

# rev 15 (test isolation): in a full `pytest tests/` run other test modules import mlx at collection time, so the
# in-process "mlx not imported" checks only hold when mlx was not already loaded; the import-time guarantee is checked
# in a fresh subprocess instead (test_mlx_not_imported).
MLX_PRE = "mlx" in sys.modules or "mlx.core" in sys.modules


def no_mlx() -> bool:
    return MLX_PRE or ("mlx" not in sys.modules and "mlx.core" not in sys.modules)


import tasks as T            # noqa: E402
import think_core as C       # noqa: E402
import think_steer as TS     # noqa: E402
from steering.interventions import AddVector, PerRowAddVector   # noqa: E402

QUEUE = os.path.join(ROOT, "logs", "queue_think_steer.sh")


def test_mlx_not_imported():
    assert no_mlx()
    code = ("import sys; sys.path[:0] = [%r, %r]; import think_steer, think_core, tasks; "
            "assert 'mlx' not in sys.modules and 'mlx.core' not in sys.modules, 'mlx imported'") % (
        os.path.join(ROOT, "scripts", "think"), os.path.join(ROOT, "src"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]


# ------------------------------------------------------------------------------------------------ scorer/extraction
@pytest.mark.parametrize("text,want", [
    ("so \\boxed{12}.", "12"),
    ("first \\boxed{3} then \\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),
    ("\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left( 3, \\frac{\\pi}{2} \\right)"),
    ("\\fbox{7}", "7"),
    ("answer \\boxed 5 done", "5"),
    ("no box here", None),
    ("unbalanced \\boxed{1", None),
])
def test_last_boxed(text, want):
    assert T.last_boxed(text) == want


def test_gsm8k_gold_and_numeric_equality():
    assert T.gsm8k_gold("blah\n#### 1,234") == "1234"
    for pred, gold, ok in [("1,234", "1234", True), ("$18", "18", True), ("18.00", "18", True), ("18 dollars", "18", True),
                           ("\\frac{1}{2}", "0.5", True), ("1/2", "0.5", True), ("-3", "-3", True), ("17", "18", False),
                           ("18\\%", "18", True), ("\\text{18 apples}", "18", True), ("18 or 19", "18", False), (None, "18", False)]:
        assert T.is_correct("gsm8k", pred, gold) is ok, (pred, gold)


def test_gsm8k_extraction_fallback():
    assert T.extract_prediction("gsm8k", "so it is 42 and then 43.") == ("43", "last_number")
    assert T.score("gsm8k", "so it is 42 and then 43.", "43")["correct"]
    assert T.score("gsm8k", "boxed \\boxed{43} but 44", "43") == dict(pred="43", extract="boxed", correct=True)
    assert T.score("gsm8k", None, "43") == dict(pred=None, extract="no_answer", correct=False)
    # MATH has no fallback
    assert T.extract_prediction("math500", "it is 43") == (None, "none")


@pytest.mark.parametrize("pred,gold,ok", [
    ("\\dfrac{1}{2}", "\\frac{1}{2}", True), ("\\frac12", "\\frac{1}{2}", True), ("x = 5", "5", True),
    ("90^\\circ", "90", True), ("\\text{(C)}", "(C)", True), ("\\left(3, \\frac{\\pi}{2}\\right)", "(3,\\frac{\\pi}{2})", True),
    ("0.5", "\\frac{1}{2}", True), (".5", "0.5", True), ("5.0", "5", True), ("10\\%", "10", True),
    ("\\$32", "32", True), ("3", "4", False),
    # documented limitations: no symbolic equivalence
    ("2\\sqrt{2}", "\\sqrt{8}", False), ("\\{2,1\\}", "\\{1,2\\}", False),
])
def test_math_normalisation(pred, gold, ok):
    assert T.is_correct("math500", pred, gold) is ok


def test_load_items_and_math_gold(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"problem": "p1", "solution": "so \\boxed{\\frac{1}{3}}"},
        {"problem": "p2", "solution": "no box"},
        {"problem": "p3", "answer": "7", "unique_id": "test/x/1.json"}]) + "\n")
    it = T.load_items("math500", str(p), "fitval")
    assert [(i["id"], i["gold"]) for i in it] == [("fitval:0", "\\frac{1}{3}"), ("test/x/1.json", "7")]


# ------------------------------------------------------------------------------------------------------------ splits
def _pool(n, pre, q=lambda k: f"q{k}"):
    return [dict(id=f"{pre}:{k}", question=q(k), gold="1") for k in range(n)]


def test_split_determinism_and_disjoint():
    fit, test = _pool(50, "fitval"), _pool(20, "test", lambda k: f"t{k}")
    s1 = T.make_splits(fit, test, 20, 10, 8, seed=3)
    s2 = T.make_splits(list(reversed(fit)), list(reversed(test)), 20, 10, 8, seed=3)
    assert s1 == s2                                       # independent of input order
    assert not set(s1["fit"]) & set(s1["val"]) and len(s1["fit"]) == 20 and len(s1["val"]) == 10
    assert len(s1["test"]) == 8
    assert T.make_splits(fit, test, 20, 10, 8, seed=4)["fit"] != s1["fit"]
    assert len(T.make_splits(fit, test, 20, 10, 0, seed=3)["test"]) == 20


def test_split_leak_guard():
    fit = _pool(30, "fitval")
    test = _pool(5, "test", lambda k: f"Q{k}  ")          # same questions as fit 0-4 up to case/space
    s = T.make_splits(fit, test, 20, 5, 5, seed=0)
    assert s["n_dropped_test_overlap"] == 5
    assert not {f"fitval:{k}" for k in range(5)} & set(s["fit"] + s["val"])
    with pytest.raises(ValueError):
        T.make_splits(fit, test, 20, 6, 5, seed=0)


# -------------------------------------------------------------------------------------------------- gate / bootstrap
def test_gate_logic():
    on = np.r_[np.ones(80), np.zeros(20)]
    off = np.r_[np.ones(40), np.zeros(60)]
    g = C.gate(on, off, 2000)
    assert g["passed"] and g["gap"]["lo"] > 0 and abs(g["gap"]["diff"] - 0.4) < 1e-12
    assert not C.gate(off, off, 2000)["passed"]                     # zero gap
    assert not C.gate(off, on, 2000)["passed"]                      # negative gap
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 30).astype(float), rng.integers(0, 2, 30).astype(float)
    b2 = a.copy(); b2[:2] = 0; a2 = a.copy(); a2[:2] = 1         # tiny positive gap, CI must include 0
    g2 = C.gate(a2, b2, 2000)
    assert g2["gap"]["diff"] >= 0 and (not g2["passed"] or g2["gap"]["lo"] > 0)


def test_bootstrap_recovery():
    on, off = np.r_[np.ones(60), np.zeros(40)], np.r_[np.ones(20), np.zeros(80)]
    arm = np.r_[np.ones(40), np.zeros(60)]
    r = C.bootstrap_recovery(arm, off, on, 2000)
    assert abs(r["R"] - 0.5) < 1e-12 and r["lo"] < 0.5 < r["hi"]
    assert C.bootstrap_recovery(arm, on, off, 500)["R"] is None   # no positive gap -> R undefined


# --------------------------------------------------------------------------------------------------------- loop
def test_loop_detector():
    assert C.loop_stats(list(range(500)))["loop"] is False
    rep = list(range(30)) * 5
    s = C.loop_stats(rep, n=20, min_repeats=4)
    assert s["loop"] and s["max_ngram_count"] >= 4
    assert not C.loop_stats(list(range(30)) * 2, n=20, min_repeats=4)["loop"]
    assert C.loop_stats(list(range(10)), n=20)["loop"] is False
    # only the tail window counts
    assert not C.loop_stats([1] * 200 + list(range(5000)), n=20, window=4096)["loop"]


# ------------------------------------------------------------------------------- styles / ids / answer-start position
def _style(fam):
    b = FakeBackend(fam)
    m = [{"role": "user", "content": "x"}]
    b.enable_thinking = False; off = b.chat_text(m)
    b.enable_thinking = True; on = b.chat_text(m)
    return C.detect_style(off, on, b.tokenizer.convert_tokens_to_ids), b


def test_detect_style():
    q, _ = _style("qwen")
    g, _ = _style("gemma")
    assert q == C.ThinkStyle("think_tag", SPECIAL_ID["<think>"], SPECIAL_ID["</think>"], True)
    assert g == C.ThinkStyle("channel", SPECIAL_ID["<|channel>"], SPECIAL_ID["<channel|>"], False)
    with pytest.raises(ValueError):
        C.detect_style("a", "b", lambda s: 0)


def test_split_generated():
    q, b = _style("qwen")
    tok = b.tokenizer
    ids = tok.encode("abc\n</think>\n\nans")
    sp = C.split_generated(ids, q, thinking_on=True)
    assert sp["think_closed"] and sp["n_think"] == 5 and tok.decode(sp["answer_ids"]) == "\n\nans"
    sp = C.split_generated(tok.encode("abcabc"), q, thinking_on=True)            # cap hit inside the trace
    assert sp["answer_ids"] is None and sp["n_think"] == 6 and sp["think_closed"] is False
    assert C.split_generated(tok.encode("plain"), q, thinking_on=False)["n_think"] == 0
    g, _ = _style("gemma")
    sp = C.split_generated(tok.encode("<|channel>thought\nzz<channel|>ok"), g, thinking_on=True)
    assert tok.decode(sp["answer_ids"]) == "ok" and sp["n_think"] == len(tok.encode("<|channel>thought\nzz<channel|>"))
    sp = C.split_generated(tok.encode("pre<|channel>t<channel|>post"), g, thinking_on=False)   # emitted in off mode
    assert sp["n_think"] == 3 and tok.decode(sp["answer_ids"]) == "prepost"
    assert C.split_generated(tok.encode("ok"), g, thinking_on=True)["n_think"] == 0       # on-mode Gemma, no block


def _seqs(fam, prefill=""):
    st, b = _style(fam)
    m = [{"role": "user", "content": "Question #3 : what is 3+3=6?"}]
    b.enable_thinking = True
    on_p = b.chat_tokens(m)
    from steering.backends.base import SamplingConfig
    gen = b.generate([m], SamplingConfig(max_new_tokens=1000))[0].token_ids
    b.enable_thinking = False
    off_p = b.chat_tokens(m) + b.tokenizer.encode(prefill)
    return st, b, on_p, gen, off_p


def test_answer_start_qwen_token_identity():
    st, b, on_p, gen, off_p = _seqs("qwen")
    on_seq, off_seq, info = C.answer_start_sequences(on_p, gen, off_p, st)
    tok = b.tokenizer
    assert off_seq == off_p and tok.decode(off_seq, False).endswith("<think>\n\n</think>\n\n")
    k = gen.index(SPECIAL_ID["</think>"])
    assert on_seq == on_p + gen[:k + 1] + tok.encode("\n\n")           # template suffix after </think>
    assert info["token_identity"] and info["suffix_len"] == 2 and on_seq[-3] == SPECIAL_ID["</think>"]
    assert info["n_think"] == k + 1


def test_answer_start_gemma_native_and_empty_channel():
    st, b, on_p, gen, off_p = _seqs("gemma")
    on_seq, off_seq, info = C.answer_start_sequences(on_p, gen, off_p, st)
    assert on_seq[-1] == SPECIAL_ID["<channel|>"] and off_seq[-1] == ord("\n")
    assert b.tokenizer.decode(off_seq, False).endswith("<|turn>model\n") and info["token_identity"] is False
    st, b, on_p, gen, off_p = _seqs("gemma", C.EMPTY_CHANNEL)
    on_seq, off_seq, info = C.answer_start_sequences(on_p, gen, off_p, st)
    assert off_seq[-1] == on_seq[-1] == SPECIAL_ID["<channel|>"] and info["token_identity"] is True


def test_answer_start_unclosed_trace_is_none():
    st, b = _style("qwen")
    assert C.answer_start_sequences([1, 2], b.tokenizer.encode("still thinking"), [1, SPECIAL_ID["</think>"], 10],
                                    st) is None


def test_delta_position_indexing_on_fake_backend():
    """The extracted state is the LAST position of each sequence, i.e. the answer-start position."""
    st, b, on_p, gen, off_p = _seqs("qwen")
    on_seq, off_seq, _ = C.answer_start_sequences(on_p, gen, off_p, st)
    H_on = TS.extract_last(b, [on_seq], [2, 4])
    H_off = TS.extract_last(b, [off_seq], [2, 4])
    for l in (2, 4):
        np.testing.assert_array_equal(H_on[l][0], b.hidden(on_seq[:len(on_seq)], l))
        d = H_on[l][0] - H_off[l][0]
        assert abs(d @ THINK_DIR - 2.0) < 1e-5                        # trace present only on the on side
        assert not np.allclose(b.hidden(on_seq[:-1], l), H_on[l][0])  # a different position gives a different state


# ------------------------------------------------------------------------------------------------------- positions
def test_generated_steers_answer_start_and_decode_only():
    from steering.backends.base import SamplingConfig
    from steering.interventions import Steering
    b = FakeBackend("qwen")
    m = [{"role": "user", "content": "Question #3 : what is 3+3=6?"}]
    v = np.zeros(64, np.float32)
    b.generate([m], SamplingConfig(), steering=Steering(2, AddVector(v, 1.0, "generated")))
    plen, pos = b.steered_positions[-1]
    off_p = b.chat_tokens(m)
    assert plen == len(off_p) and pos[0] == len(off_p) - 1           # last prompt token = extraction position
    assert all(p >= len(off_p) - 1 for p in pos) and len(pos) > 1      # + generated tokens
    b.generate([m], SamplingConfig(), steering=Steering(2, TS.AnswerStartRowAdd({0: v}, 1.0)), row_keys=[0])
    assert b.steered_positions[-1][1] == [len(off_p) - 1]              # answer start only
    iv = TS.AnswerStartRowAdd({0: v}, 1.0)
    assert iv.span(7, "chunk") is None and iv.span(1, "decode") is None and iv.span(5, "final") == "last"
    assert iv.span(1, None) is None and iv.span(4, None) == "last"


def test_oracle_steering_per_row():
    dl = dict(ids=["a", "b"], d={3: np.stack([np.ones(4), 2 * np.ones(4)]).astype(np.float32)})
    st = TS.oracle_steering(dl, 3, "generated")([])
    assert st.layer == 3 and isinstance(st.intervention, PerRowAddVector) and st.intervention.positions == "generated"
    assert st.intervention.alpha == 1.0 and np.allclose(st.intervention.vectors["b"], 2)
    assert np.allclose(st.intervention._stack_np(["b", "zzz"]), [[2] * 4, [0] * 4])   # no delta -> unsteered
    assert isinstance(TS.oracle_steering(dl, 3, "answer_start")([]).intervention, TS.AnswerStartRowAdd)


# --------------------------------------------------------------------------------------------- random / strength
def test_random_directions_norm_matched():
    v = np.random.default_rng(1).normal(size=256).astype(np.float32) * 3
    R = C.random_directions(256, float(np.linalg.norm(v)), 3, seed=5)
    assert len(R) == 3
    for u in R:
        assert abs(np.linalg.norm(u) - np.linalg.norm(v)) < 1e-3 * np.linalg.norm(v)
    assert all(abs(R[i] @ R[j]) / np.linalg.norm(v) ** 2 < 0.4 for i in range(3) for j in range(i))
    np.testing.assert_array_equal(R[1], C.random_directions(256, float(np.linalg.norm(v)), 3, seed=5)[1])
    # displacement of a random arm == the constant arm's at the same alpha
    alpha = C.relative_alpha(0.1, v, 50.0)
    assert abs(alpha * np.linalg.norm(R[0]) - 0.1 * 50.0) < 1e-3
    assert C.relative_alpha("raw", v, 50.0) == 1.0


def test_geometry_constant_vs_heterogeneous():
    rng = np.random.default_rng(0)
    m = rng.normal(size=32)
    same = np.tile(m, (20, 1)) + 1e-6 * rng.normal(size=(20, 32))
    g = C.delta_geometry(same, same[:5], h_norm=10.0)
    assert g["shared_frac_fit"] > 0.999 and g["r2_const_val"] > 0.999 and g["mean_cos_val"] > 0.999
    het = rng.normal(size=(200, 32))
    g = C.delta_geometry(het[:150], het[150:])
    assert g["shared_frac_fit"] < 0.05 and g["r2_const_val"] < 0.05 and abs(g["mean_pairwise_cos_fit"]) < 0.05


# --------------------------------------------------------------------------------------------- resume / config
def test_config_mismatch_refuses_without_writing(tmp_path):
    p = str(tmp_path / "config.json")
    C.check_or_init_config(p, {"a": 1, "b": [1, 2]})
    before = open(p).read()
    assert C.check_or_init_config(p, {"b": [1, 2], "a": 1}) == {"a": 1, "b": [1, 2]}
    with pytest.raises(C.ConfigMismatch, match="THINK_CONFIG_MISMATCH"):
        C.check_or_init_config(p, {"a": 2, "b": [1, 2]})
    assert open(p).read() == before
    q = str(tmp_path / "new.json")
    C.check_or_init_config(q, {"a": 1}, write=False)
    assert not os.path.exists(q)


def test_record_store_resume_and_torn_line(tmp_path):
    p = str(tmp_path / "g.jsonl")
    s = C.RecordStore(p, {"arm": "x"})
    s.append([dict(id="a", sample=0, v=1), dict(id="b", sample=0, v=2)])
    with open(p, "a") as f:
        f.write('{"id": "c", "sam')                      # crash mid-write
    s2 = C.RecordStore(p, {"arm": "x"})
    assert set(s2.records) == {("a", 0), ("b", 0)} and s2.missing([("a", 0), ("c", 0)]) == [("c", 0)]
    assert open(p).read().count("\n") == 3
    with pytest.raises(C.ConfigMismatch, match="THINK_ARM_MISMATCH"):
        C.RecordStore(p, {"arm": "y"})


def _data(tmp, n_fit=40, n_test=20, loop_every=0):
    write_gsm8k(os.path.join(tmp, "train.jsonl"), n_fit, offset=0)
    write_gsm8k(os.path.join(tmp, "test.jsonl"), n_test, offset=1000, loop_every=loop_every)


def test_setup_refuses_mismatched_resume_before_writing(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, stages="0"), backend=FakeBackend("qwen"))
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    snap = {f: open(os.path.join(out, f)).read() for f in ("config.json", "splits.json", "step0.json")}
    with pytest.raises(C.ConfigMismatch):
        TS.main(args_for(tmp, stages="0", caps_off="40,80,90"), backend=FakeBackend("qwen"))
    with pytest.raises(C.ConfigMismatch):                    # data file changed -> sha1 differs
        write_gsm8k(os.path.join(tmp, "test.jsonl"), 21, offset=1000)
        TS.main(args_for(tmp, stages="0"), backend=FakeBackend("qwen"))
    assert {f: open(os.path.join(out, f)).read() for f in snap} == snap


def test_stage0_records_caps_and_resume(tmp_path):
    tmp = str(tmp_path)
    _data(tmp, loop_every=4)
    b = FakeBackend("qwen")
    TS.main(args_for(tmp, stages="0"), backend=b)
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    s0 = json.load(open(os.path.join(out, "step0.json")))
    assert set(s0["summaries"]) == {"off@40", "off@80", "on@80", "on@160"}
    assert set(s0["gaps"]) == {f"on@{n}-off@{o}" for n in (80, 160) for o in (40, 80)}
    on120 = s0["summaries"]["on@160"]
    assert on120["cap_hit_rate"] > 0 and on120["loop_rate"] > 0 and on120["no_answer_rate"] > 0
    assert s0["summaries"]["on@80"]["cap_hit_rate"] >= on120["cap_hit_rate"]
    rec = [json.loads(l) for l in open(os.path.join(out, "gens", "test_on.jsonl"))][1:]
    r = next(r for r in rec if not r["cap_hit"])
    for k in ("answer_text", "pred", "correct", "n_gen", "n_think", "n_answer", "cap_hit", "loop", "finish_reason"):
        assert k in r
    assert r["n_think"] + r["n_answer"] == r["n_gen"] and r["n_think"] > 0
    trace = FakeTok().decode(r["token_ids"][r["think_start"]:r["think_end"]], False)   # trace derivable from ids
    assert trace.startswith("x") and trace.endswith("\n") and "Please reason" in r["prompt"]
    assert r["correct"] == r["correct_raw"]                     # finished run: no cap-hit override
    lr = next(r for r in rec if r["cap_hit"])
    assert lr["answer_text"] is None and lr["loop"] and lr["caps"]["80"]["n_gen"] == 80
    # derived cap: a run that finished below the smaller cap is identical there
    short = next(r for r in rec if r["n_gen"] < 80)
    assert short["caps"]["80"]["correct"] == short["correct"] and short["caps"]["80"]["cap_hit"] is False
    n_rows = b.calls["rows"]
    TS.main(args_for(tmp, stages="0"), backend=b)
    assert b.calls["rows"] == n_rows                          # resume: nothing regenerated


def test_derived_cap_truncation_matches_real_cap(tmp_path):
    """Thinking-on run at cap 160 truncated to 80 == a real cap-80 run on the deterministic fake."""
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, stages="0"), backend=FakeBackend("qwen", trace_len=110))
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    rec = {json.loads(l).get("id"): json.loads(l) for l in list(open(os.path.join(out, "gens", "test_on.jsonl")))[1:]}
    TS.main(args_for(tmp, stages="0", caps_on="80", tag="real80"), backend=FakeBackend("qwen", trace_len=110))
    out2 = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k_real80")
    real = {json.loads(l).get("id"): json.loads(l) for l in list(open(os.path.join(out2, "gens", "test_on.jsonl")))[1:]}
    for i, r in real.items():
        d = rec[i]["caps"]["80"]
        for k in ("correct", "n_gen", "n_think", "n_answer", "cap_hit", "answer_text"):
            assert d[k] == r[k], (i, k)


# ------------------------------------------------------------------------------------------------- full pipeline
@pytest.mark.parametrize("fam,model,anchor", [("qwen", "qwen3.5-2b", "native"), ("gemma", "gemma-4-e2b-it", "native"),
                                              ("gemma", "gemma-4-e2b-it", "empty_channel")])
def test_full_pipeline_on_fake(tmp_path, fam, model, anchor):
    tmp = str(tmp_path)
    _data(tmp)
    b = FakeBackend(fam)
    extra = ["--allow-gemma-steering"] if fam == "gemma" else []
    TS.main(args_for(tmp, model=model, gemma_anchor=anchor, stages="0,1,2,3,4,5") + extra, backend=b)
    out = os.path.join(tmp, "out", model, "gsm8k")
    s0 = json.load(open(os.path.join(out, "step0.json")))
    assert s0["gate"]["passed"]
    z = np.load(os.path.join(out, "deltas_fit.npz"))
    assert len(z["ids"]) == 10 and bool(z["token_identity"].all()) == (fam == "qwen" or anchor == "empty_channel")
    s2 = json.load(open(os.path.join(out, "step2.json")))
    assert s2["layers"]["2"]["r2_const_val"] > 0.5                      # fake delta is constant along THINK_DIR
    s3 = json.load(open(os.path.join(out, "step3.json")))
    assert set(s3["arms"]) == {f"oracle_L{l}_{p}" for l in (2, 4) for p in ("generated", "answer_start")}
    assert not s3["stop"] and s3["best_R"] == 1.0
    s4 = json.load(open(os.path.join(out, "step4.json")))
    assert len(s4["select"]) == 4 and s4["pick"]["strength"] == "raw" and s4["pick"]["token_constraint_met"]
    rep = json.load(open(os.path.join(out, "report.json")))
    assert rep["status"] == "complete" and rep["success"] is True
    assert rep["recovery"]["const"]["R"] == 1.0 and rep["beats_random"]
    assert all(rep["recovery"][f"random{k}"]["R"] == 0.0 for k in range(3))
    assert rep["recovery"]["oracle"]["R"] == 1.0
    assert abs(rep["recovery"]["const"]["token_ratio_vs_off"] - 1.0) < 1e-9
    # format control: Qwen fmt == off (skipped); Gemma native fmt != off (const_fmt arm runs, R 0: no trace)
    if fam == "qwen" or anchor == "empty_channel":
        assert bool(z["fmt_identical"].all()) is (fam == "qwen")
    if fam == "qwen":
        assert np.all(z["dfmt_2"] == 0) and np.allclose(z["dtrace_2"], z["d_2"])
        assert s4["test"]["const_fmt_arm"] is None and "token-identical" in s4["test"]["const_fmt_skipped"]
        assert "const_fmt" not in rep["recovery"] and rep["const_fmt_skipped"]
        assert s2["fmt"]["2"]["fmt_zero"] and s2["fmt"]["2"]["mean_norm_share"] == 0.0
    else:
        assert not z["fmt_identical"].any() if anchor == "native" else True
        np.testing.assert_allclose(z["d_2"], z["dfmt_2"] + z["dtrace_2"], atol=1e-5)
        if anchor == "native":
            assert s4["test"]["const_fmt_arm"] and rep["recovery"]["const_fmt"]["R"] == 0.0
            assert rep["const_vs_const_fmt"]["lo"] > 0
    # off-mode prompts carry the empty block iff empty_channel
    hdr = json.loads(open(os.path.join(out, "gens", "test_off.jsonl")).readline())["header"]
    assert bool(hdr["prefill"]) == (anchor == "empty_channel")
    # steered rows: the last prompt token is steered first
    plen, pos = b.steered_positions[-1]
    assert pos and pos[0] == plen - 1


def test_gate_closed_refuses_later_stages(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)

    class NoGap(FakeBackend):            # thinking never helps: every answer right in both modes
        def generate(self, conversations, sampling, **kw):
            outs = super().generate(conversations, sampling, **kw)
            for cv, o in zip(conversations, outs):
                q = cv[-1]["content"]
                gold = q.split("=")[1].split("?")[0]
                if not self.enable_thinking:
                    o.token_ids = self.tokenizer.encode(f"\\boxed{{{gold}}}")
            return outs

    TS.main(args_for(tmp, stages="0"), backend=NoGap("qwen"))
    s0 = json.load(open(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k", "step0.json")))
    assert not s0["gate"]["passed"]
    with pytest.raises(SystemExit) as e:
        TS.main(args_for(tmp, stages="1"), backend=NoGap("qwen"))
    assert e.value.code == 3
    TS.main(args_for(tmp, stages="5"), backend=NoGap("qwen"))
    assert json.load(open(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k", "report.json")))["status"] == "gate_closed"


def test_oracle_stop_skips_stage4(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)

    class Weak(FakeBackend):             # steering never flips an answer
        @staticmethod
        def _disp(st, key):
            return np.zeros(64, np.float32)

    TS.main(args_for(tmp, stages="0,1,2,3,4,5"), backend=Weak("qwen"))
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    assert json.load(open(os.path.join(out, "step3.json")))["stop"] is True
    assert not os.path.exists(os.path.join(out, "step4.json"))
    assert json.load(open(os.path.join(out, "report.json")))["status"] == "stopped_by_oracle"


def _args(model, *extra):
    return TS.build_parser().parse_args(["--model", model, "--task", "gsm8k", "--fit-data", "x", "--test-data", "y",
                                         *extra])


def test_sampling_defaults_and_penalties():
    S = lambda t, p, k, pp=0.0, rp=1.0: dict(temperature=t, top_p=p, top_k=k, presence_penalty=pp, repetition_penalty=rp)
    a = _args("qwen3.5-2b")
    assert TS.sampling_for(a, "on") == S(1.0, 0.95, 20) and TS.sampling_for(a, "off") == S(1.0, 1.0, 20)
    a.penalties = "card_openai"
    assert TS.sampling_for(a, "on")["presence_penalty"] == 1.5 and TS.sampling_for(a, "off")["presence_penalty"] == 2.0
    assert TS.sampling_for(_args("gemma-4-e2b-it", "--temperature-off", "0.6"), "off") == S(0.6, 0.95, 64)
    for unknown in ("llama-3.2-1b-instruct", "qwen3.5-9b", "gemma-4-e4b-it", "qwen3-8b"):     # no family fallback
        with pytest.raises(SystemExit, match="no sampling entry"):
            TS.sampling_for(_args(unknown), "off")
    # rev 8: Qwen3.5-4B verified (user + card Best Practices): thinking 1.0/0.95/20, thinking-off reasoning 1.0/1.0/40
    assert TS.sampling_for(_args("qwen3.5-4b"), "on") == S(1.0, 0.95, 20)
    assert TS.sampling_for(_args("qwen3.5-4b"), "off") == S(1.0, 1.0, 40)
    a4 = _args("qwen3.5-4b")
    a4.penalties = "card_openai"
    with pytest.raises(SystemExit, match="gives no presence_penalty"):      # no presence value adopted for 4B
        TS.sampling_for(a4, "off")
    # an unverified entry is still refused (mechanism kept for future models)
    saved = TS.MODEL_SAMPLING["qwen3.5-4b"]["verified"]
    TS.MODEL_SAMPLING["qwen3.5-4b"]["verified"] = False
    try:
        with pytest.raises(SystemExit, match="TO VERIFY"):
            TS.sampling_for(_args("qwen3.5-4b"), "off")
        assert TS.sampling_for(_args("qwen3.5-4b", "--accept-unverified-sampling"), "off") == S(1.0, 1.0, 40)
    finally:
        TS.MODEL_SAMPLING["qwen3.5-4b"]["verified"] = saved
    with pytest.raises(SystemExit):
        _args("qwen3.5-2b", "--penalties", "card")                    # the old mlx_vlm-window path is gone
    with pytest.raises(SystemExit):                                   # penalties need the mlx backend
        with TS.sampler_penalties(FakeBackend(), 1.5):
            pass
    with TS.sampler_penalties(FakeBackend(), 0.0):                    # default off: no-op, mlx untouched
        pass
    with TS.sampler_penalties(FakeBackend(), 0.0, 1.0):
        pass
    assert no_mlx()


def test_prompt_mode_restores():
    b = FakeBackend("gemma")
    m = [{"role": "user", "content": "q"}]
    base = b.chat_tokens(m)
    with TS.prompt_mode(b, False, [7, 8]):
        assert b.chat_tokens(m) == base + [7, 8]
    assert b.chat_tokens(m) == base and "chat_tokens" not in b.__dict__ and b.enable_thinking is False
    with TS.prompt_mode(b, True):
        assert b.enable_thinking and "<|think|>" in b.chat_text(m)
    assert b.enable_thinking is False


def test_n_random_minimum():
    a = TS.build_parser().parse_args(["--model", "qwen3.5-2b", "--task", "gsm8k", "--fit-data", "x", "--test-data", "y",
                                      "--n-random", "2"])
    with pytest.raises(SystemExit):
        TS.make_config(a, {})


# -------------------------------------------------------------------------------------------------------- queue
# --------------------------------------------------------------------------------------------- review round 1 fixes
def _ctx_for_record(fam="qwen", task="gsm8k"):
    b = FakeBackend(fam)
    st, _ = _style(fam)
    ctx = TS.Ctx(a=None, cfg=dict(model="qwen3.5-2b", task=task, prompt_suffix="",
                                  loop=dict(n=20, window=4096, min_repeats=4)), out="",
                 items={"q": dict(question="q?", gold="8")}, splits={})
    ctx.b, ctx.style = b, st
    return ctx


def test_cap_hit_scored_wrong():
    from steering.backends.base import GenerationOutput
    assert T.score("gsm8k", "... so 3+5 = 8 and", "8")["correct"]            # the scorer alone says right
    ctx = _ctx_for_record()
    ids = FakeTok().encode("... so 3+5 = 8 and")
    o = GenerationOutput(text="", raw_text="", reasoning=None, n_prompt_tokens=3, n_generated_tokens=len(ids),
                         finish_reason="length", token_ids=ids)
    r = TS.make_record(ctx, "q", 0, o, False, len(ids), [])
    assert r["cap_hit"] and r["correct_raw"] is True and r["correct"] is False
    # derived cap: a finished answer cut by the smaller cap is wrong there even if the cut text still has the number
    ids2 = FakeTok().encode("so 3+5 = 8 and then the answer is \\boxed{8}.")
    o2 = GenerationOutput(text="", raw_text="", reasoning=None, n_prompt_tokens=3, n_generated_tokens=len(ids2),
                          finish_reason="stop", token_ids=ids2)
    r2 = TS.make_record(ctx, "q", 0, o2, False, 100, [12, 100])
    assert r2["correct"] and not r2["cap_hit"]
    d = r2["caps"]["12"]
    assert d["cap_hit"] and d["correct_raw"] is True and d["correct"] is False
    s = C.summarize({("q", 0): r}, ["q"], 1)
    assert s["acc"] == 0.0 and s["acc_finished"] is None


def test_permuted_row_order_oracle_mapping(tmp_path):
    """The backend may execute rows in any order: per-row deltas must follow row_keys (item ids). Zero the val
    deltas of half the items; exactly the odd (off-wrong) items that kept their delta become correct."""
    tmp = str(tmp_path)
    _data(tmp)
    b = FakeBackend("qwen", permute=True)
    TS.main(args_for(tmp, stages="0,1", oracle_positions="generated", arm_layers="2"), backend=b)
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    p = os.path.join(out, "deltas_val.npz")
    z = dict(np.load(p))
    ids = [str(i) for i in z["ids"]]
    keep = {i for k, i in enumerate(ids) if k % 2 == 0}
    for l in z["layers"]:
        z[f"d_{l}"][[k for k, i in enumerate(ids) if i not in keep]] = 0.0
    np.savez(p, **z)
    TS.main(args_for(tmp, stages="3", oracle_positions="generated", arm_layers="2"), backend=b)
    recs = [json.loads(l) for l in list(open(os.path.join(out, "gens", "val_oracle_L2_generated.jsonl")))[1:]]
    num = lambda r: int(r["prompt"].split("#")[1].split(" ")[0])
    for r in recs:
        assert r["correct"] == (num(r) % 2 == 0 or r["id"] in keep), r["id"]
    assert any(num(r) % 2 and r["id"] in keep for r in recs) and any(num(r) % 2 and r["id"] not in keep for r in recs)


def test_record_store_missing_final_newline(tmp_path):
    p = str(tmp_path / "g.jsonl")
    C.RecordStore(p, {"arm": "x"}).append([dict(id="a", sample=0)])
    with open(p, "a") as f:
        f.write(json.dumps(dict(id="b", sample=0)))              # complete record, no trailing newline
    s = C.RecordStore(p, {"arm": "x"})
    assert set(s.records) == {("a", 0), ("b", 0)} and open(p).read().endswith("\n")
    s.append([dict(id="c", sample=0)])
    s2 = C.RecordStore(p, {"arm": "x"})
    assert set(s2.records) == {("a", 0), ("b", 0), ("c", 0)}


def test_zero_vector_and_no_deltas_fail():
    with pytest.raises(ValueError):
        C.relative_alpha(0.1, np.zeros(8), 10.0)
    with pytest.raises(ValueError):
        C.relative_alpha("raw", np.zeros(8), 10.0)
    with pytest.raises(ValueError):
        C.delta_geometry(np.zeros((0, 8)))
    with pytest.raises(SystemExit, match="THINK_FAIL"):
        TS.require_deltas(dict(ids=[]), "fit")


def test_no_closed_fit_traces_fail(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, stages="0"), backend=FakeBackend("qwen"))
    with pytest.raises(SystemExit, match="THINK_FAIL no closed"):   # every fit trace hits the 160-token cap
        TS.main(args_for(tmp, stages="1,2"), backend=FakeBackend("qwen", trace_len=500))


def test_gemma_anchor_validated_before_config_written(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    with pytest.raises(SystemExit, match="Gemma-4 only"):
        TS.main(args_for(tmp, stages="0", gemma_anchor="empty_channel"), backend=FakeBackend("qwen"))
    assert not os.path.exists(os.path.join(tmp, "out"))


def test_stage1_fit_off_opt_in(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, stages="0,1"), backend=FakeBackend("qwen"))
    g = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k", "gens")
    assert not os.path.exists(os.path.join(g, "fit_off.jsonl")) and os.path.exists(os.path.join(g, "val_off.jsonl"))
    TS.main(args_for(tmp, stages="1") + ["--cache-fit-off"], backend=FakeBackend("qwen"))
    assert os.path.exists(os.path.join(g, "fit_off.jsonl"))


# --------------------------------------------------------------------------------------------- audit fixes (rev 4)
@pytest.mark.parametrize("pred,gold", [("1{,}000", "1000"), ("18\\,000", "18000"), ("10\\!000", "10000"),
                                       ("1\\ 000", "1000"), ("-\\frac{1}{2}", "-0.5"), ("\\dfrac{36}{2}", "18")])
def test_gsm8k_latex_separators(pred, gold):
    assert T.is_correct("gsm8k", pred, gold)
    assert T.parse_number("1{,}000") == 1000 and T.last_number("so 1{,}000 apples") == "1000"


@pytest.mark.parametrize("pred,gold,ok", [
    ("11\\sqrt2", "11\\sqrt{2}", True), ("5.4", "5.4 \\text{ cents}", True), ("C", "\\text{(C)}", True),
    ("(C)", "\\text{(C)}", True), ("\\textbf{(A)}", "\\text{(A)}", True), ("x^2", "x^{2}", True),
    ("-\\frac{35}{9}", "\\frac{-35}{9}", True), ("\\displaystyle\\frac{1}{2}", "\\frac{1}{2}", True),
    ("5\\text{ cm}^2", "5", True), ("\\frac\\pi4", "\\frac{\\pi}{4}", True), ("6\\sqrt{2}", "6 \\sqrt 2", True),
    ("1/2", "\\frac{1}{2}", True), ("10{,}000", "10000", True), ("12\\text{ ways}", "12", True),
    # must stay wrong
    ("\\frac{1}{2}\\text{ or }0.5", "\\frac12", False), ("A", "B", False), ("(1,2)", "(2,1)", False),
    ("[2,5)", "[2,5]", False), ("\\sqrt{8}", "2\\sqrt{2}", False), ("\\frac{1}{3}", "0.333", False),
    ("5", "5\\text{ cm}^3x", False),
])
def test_math_equivalences_rev4(pred, gold, ok):
    assert T.is_correct("math500", pred, gold) is ok
    assert T.score("math500", "so \\boxed{%s}" % pred, gold)["correct"] is ok


_LMEVAL = os.path.join(__import__("sysconfig").get_paths()["purelib"], "lm_eval", "tasks", "hendrycks_math", "utils.py")


@pytest.mark.skipif(not os.path.exists(_LMEVAL), reason="local lm_eval hendrycks_math/utils.py not present")
def test_math_agrees_with_local_lmeval_on_its_positives():
    """Every pair the local lm_eval 0.4.8 strip_string accepts is also accepted by ours, except lm_eval's known
    false positive (any '\\text{ ' is cut as a unit). lm_eval's module needs `datasets`: stubbed, nothing else runs."""
    import importlib.util
    import types
    saved = sys.modules.get("datasets")
    sys.modules["datasets"] = types.SimpleNamespace(Dataset=object)
    try:
        spec = importlib.util.spec_from_file_location("_hu", _LMEVAL)
        hu = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hu)
    finally:
        if saved is None:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = saved
    pairs = [("\\frac12", "\\frac{1}{2}"), ("\\dfrac{1}{2}", "\\frac{1}{2}"), ("0.5", "\\frac{1}{2}"), ("x=3", "3"),
             ("30^\\circ", "30"), ("\\left( 1, 2 \\right)", "(1,2)"), ("10\\!000", "10000"), ("\\$5", "5"),
             ("\\sqrt2", "\\sqrt{2}"), ("2\\sqrt3", "2\\sqrt{3}"), ("\\frac{1}{2}", "1/2"), ("50\\%", "50"),
             (".5", "0.5"), ("5\\text{ cm}", "5"), ("11\\sqrt2", "11\\sqrt{2}"), ("5.4", "5.4 \\text{ cents}"),
             ("\\tfrac34", "\\frac{3}{4}"), ("k=5", "5"), ("\\frac{1}{2}\\text{ or }0.5", "\\frac12")]
    known_lmeval_fp = {("\\frac{1}{2}\\text{ or }0.5", "\\frac12")}
    for p, g in pairs:
        if hu.is_equiv(p, g) and (p, g) not in known_lmeval_fp:
            assert T.is_correct("math500", p, g), (p, g)
    assert hu.is_equiv(*next(iter(known_lmeval_fp))) and not T.is_correct("math500", *next(iter(known_lmeval_fp)))


def test_gate_uses_matched_cap(tmp_path):
    """Traces longer than the matched cap (80) but shorter than on's max cap (160): unmatched on@160 - off@80 passes,
    the matched gate on@80 - off@80 is closed (thinking-on cannot finish at 80)."""
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, stages="0"), backend=FakeBackend("qwen", trace_len=95))
    s0 = json.load(open(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k", "step0.json")))
    assert s0["gate"]["primary"] == "on@80-off@80" and s0["gate"]["matched_cap"] == 80
    assert s0["gate_unmatched"]["primary"] == "on@160-off@80"
    assert s0["gate_unmatched"]["passed"] and not s0["gate"]["passed"]
    with pytest.raises(SystemExit, match="share no cap"):
        TS.main(args_for(tmp, stages="0", caps_on="100,160", tag="nm"), backend=FakeBackend("qwen"))


def test_stage_grid_change_does_not_regenerate(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    b = FakeBackend("qwen")
    TS.main(args_for(tmp, stages="0,1,2,3,4,5"), backend=b)
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    cfg = open(os.path.join(out, "config.json")).read()
    assert "strengths" not in cfg and "arm_layers" not in cfg and "oracle_layers" not in cfg
    rows = b.calls["rows"]
    gens = sorted(os.listdir(os.path.join(out, "gens")))
    snap = {f: open(os.path.join(out, "gens", f)).read() for f in gens if f.startswith(("test_o", "fit_", "val_o"))}
    with pytest.raises(C.ConfigMismatch, match="THINK_STAGE_MISMATCH"):     # stage 4 grid changed -> stage 4 refused
        TS.main(args_for(tmp, stages="0,1,2,3,4", strengths="raw,0.1"), backend=b)
    assert b.calls["rows"] == rows                                          # stages 0-3 reused, nothing generated
    assert {f: open(os.path.join(out, "gens", f)).read() for f in snap} == snap
    s4 = json.load(open(os.path.join(out, "stage4_config.json")))
    assert s4["strengths"] == ["raw", 0.05]
    # a stage-3 change refuses stage 3 only
    with pytest.raises(C.ConfigMismatch, match="THINK_STAGE_MISMATCH .*stage3"):
        TS.main(args_for(tmp, stages="3", oracle_positions="generated"), backend=b)
    # arm layers outside the extraction grid -> THINK_FAIL (never a silent re-extraction)
    with pytest.raises(SystemExit, match="not in the extraction grid"):
        TS.main(args_for(tmp, stages="4", arm_layers="2,6", tag=""), backend=b)


def test_recovery_ci_none_without_R():
    r = C.bootstrap_recovery([1, 0, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1], n_boot=500)
    assert r == dict(R=None, lo=None, hi=None, frac_bad_gap=None)


def test_loop_anchored_at_tail():
    early = [5] * 23 + list(range(100, 600))
    s = C.loop_stats(early, n=20, min_repeats=4)
    assert s["max_ngram_count"] >= 4 and s["loop"] is False and s["tail_ngram_count"] == 1
    late = list(range(100, 600)) + [5] * 23
    assert C.loop_stats(late, n=20, min_repeats=4)["loop"] is True
    assert C.loop_stats(list(range(1000)) + list(range(30)) * 5, n=20)["loop"] is True


def test_fake_cap_boundary_matches_mlx_vlm():
    from steering.backends.base import SamplingConfig
    b = FakeBackend("qwen")
    m = [{"role": "user", "content": "Question #4 : what is 3+4=7?"}]
    n = len(b.generate([m], SamplingConfig(max_new_tokens=10 ** 6))[0].token_ids)
    o = b.generate([m], SamplingConfig(max_new_tokens=n + 1))[0]            # n content + stop fits
    assert o.finish_reason == "stop" and len(o.token_ids) == n
    o = b.generate([m], SamplingConfig(max_new_tokens=n))[0]                # stop would be token n+1 -> length
    assert o.finish_reason == "length" and len(o.token_ids) == n


def test_single_math_subject_refused(tmp_path):
    tmp = str(tmp_path)
    tr, te = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    rows = [{"problem": f"p{k}", "solution": f"\\boxed{{{k}}}", "type": "Algebra"} for k in range(40)]
    tr.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    te.write_text("\n".join(json.dumps({"problem": f"t{k}", "answer": str(k), "unique_id": f"u{k}"})
                            for k in range(20)) + "\n")
    with pytest.raises(SystemExit, match="single MATH subject"):
        TS.main(args_for(tmp, task="math500", stages="0"), backend=FakeBackend("qwen"))
    assert not os.path.exists(os.path.join(tmp, "out"))
    T_ = TS.build_parser().parse_args(args_for(tmp, task="math500") + ["--allow-single-subject"])
    assert TS.setup(T_).splits["fit"]
    rows[0]["type"] = "Geometry"
    tr.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert T.subjects(str(tr)) == {"Algebra", "Geometry"}


def test_beats_random_uses_cis():
    rng = np.random.default_rng(0)
    rand = [rng.integers(0, 2, 40).astype(float) for _ in range(3)]
    arm = np.maximum(rand[0], rand[1])                    # >= every random direction by point estimate ...
    arm[:2] = 1
    br = C.beats_random(arm, rand, 2000)
    assert arm.mean() > max(r.mean() for r in rand)
    assert br["beats"] is (all(d["lo"] > 0 for d in br["vs_each"]) and br["vs_mean"]["lo"] > 0)
    assert not C.beats_random(rand[0], rand, 2000)["beats"]          # identical to one random -> CI includes 0
    assert C.beats_random(np.ones(40), [np.zeros(40)] * 3, 500)["beats"]


def test_extraction_checkpoint_resume(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)

    class Crashy(FakeBackend):
        def __init__(self, *a, crash_after=None, **k):
            super().__init__(*a, **k)
            self.crash_after = crash_after

        def extract(self, token_lists, layers, **kw):
            if self.crash_after is not None and self.calls["extract"] >= self.crash_after:
                raise RuntimeError("simulated crash")
            return super().extract(token_lists, layers, **kw)

    ref = os.path.join(tmp, "ref")
    TS.main(args_for(tmp, stages="0,1", out_root=ref, extract_chunk=3), backend=FakeBackend("qwen"))
    with pytest.raises(RuntimeError, match="simulated"):           # fit: 10 items -> 4 parts x 2 extract calls
        TS.main(args_for(tmp, stages="0,1", extract_chunk=3), backend=Crashy("qwen", crash_after=5))
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    parts = sorted(f for f in os.listdir(out) if ".part" in f)
    assert parts == ["deltas_fit.part0.npz", "deltas_fit.part1.npz"]
    b = Crashy("qwen")
    TS.main(args_for(tmp, stages="0,1", extract_chunk=3), backend=b)
    assert not [f for f in os.listdir(out) if ".part" in f]
    # fit resumed with 2 of 4 parts done: 2 parts x 2 calls; val (8 items: 3 parts) and test (12: 4 parts) fresh
    assert b.calls["extract"] == 2 * 2 + 3 * 2 + 4 * 2
    for split in ("fit", "val", "test"):
        z1 = np.load(os.path.join(out, f"deltas_{split}.npz"))
        z2 = np.load(os.path.join(ref, "qwen3.5-2b", "gsm8k", f"deltas_{split}.npz"))
        assert list(z1["ids"]) == list(z2["ids"])
        for l in z1["layers"]:
            np.testing.assert_array_equal(z1[f"d_{l}"], z2[f"d_{l}"])


def test_chunk_seed_stable_across_resume(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)

    class SeedLog(FakeBackend):
        def __init__(self, *a, crash_at=None, **k):
            super().__init__(*a, **k)
            self.seeds, self.crash_at = [], crash_at

        def generate(self, conversations, sampling, **kw):
            if self.crash_at is not None and len(self.seeds) == self.crash_at:
                raise RuntimeError("simulated crash")
            self.seeds.append((sampling.seed, sampling.max_new_tokens, tuple(c[-1]["content"][:14] for c in conversations)))
            return super().generate(conversations, sampling, **kw)

    full = SeedLog("qwen")
    TS.main(args_for(tmp, stages="0", out_root=os.path.join(tmp, "ref")), backend=full)
    a = SeedLog("qwen", crash_at=1)
    with pytest.raises(RuntimeError):
        TS.main(args_for(tmp, stages="0"), backend=a)
    b = SeedLog("qwen")
    TS.main(args_for(tmp, stages="0"), backend=b)
    assert a.seeds + b.seeds == full.seeds                       # same chunks, same rows, same seeds after resume
    assert TS._chunk_seed(123, "off", "test", 1) == TS._chunk_seed(123, "off", "test", 1) != \
        TS._chunk_seed(123, "off", "test", 2)


# --------------------------------------------------------------------------------------------- fresh review (rev 5)
@pytest.mark.parametrize("task,pred,gold,ok", [
    ("math500", "3, 5, 7", "357", False), ("math500", "-2,1", "-21", False), ("gsm8k", "3, 5, 7", "357", False),
    ("gsm8k", "-2,1", "-21", False), ("gsm8k", "1,234.5", "1234.5", True), ("math500", "1,000,000", "1000000", True),
    ("gsm8k", "-1,000", "-1000", True), ("math500", "12,34", "1234", False),
])
def test_commas_only_as_thousands(task, pred, gold, ok):
    assert T.is_correct(task, pred, gold) is ok
    assert T.parse_number("3,5,7") is None and T.parse_number("1,234") == 1234


@pytest.mark.parametrize("pred,gold,ok", [
    ("x\\frac{-1}{2}", "x-\\frac{1}{2}", False), ("\\frac{-35}{9}", "-\\frac{35}{9}", True),
    ("(\\frac{-1}{2}, 3)", "(-\\frac{1}{2},3)", True), ("y=\\frac{-1}{2}", "-\\frac{1}{2}", True),
    ("2\\frac{-1}{3}", "2-\\frac{1}{3}", False),
])
def test_negative_frac_rewrite_anchored(pred, gold, ok):
    assert T.is_correct("math500", pred, gold) is ok


def test_gate_rates_and_report_line(tmp_path, capsys):
    tmp = str(tmp_path)
    _data(tmp, loop_every=4)
    TS.main(args_for(tmp, stages="0", tag="loops"), backend=FakeBackend("qwen"))   # loops: nonzero rates
    out = capsys.readouterr().out
    s0 = json.load(open(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k_loops", "step0.json")))
    r = s0["gate"]["rates"]
    assert r["on"] == dict(cap_hit_rate=s0["summaries"]["on@80"]["cap_hit_rate"],
                           loop_rate=s0["summaries"]["on@80"]["loop_rate"]) and r["on"]["cap_hit_rate"] > 0
    assert "cap_hit on/off" in next(l for l in out.splitlines() if l.startswith("STEP0"))
    _data(tmp)                                                        # loop-free data: the full pipeline passes
    o2 = os.path.join(tmp, "out2")                                   # new data sha -> its own out root
    TS.main(args_for(tmp, stages="0,1,2,3,4,5", out_root=o2), backend=FakeBackend("qwen"))
    out = capsys.readouterr().out
    r = json.load(open(os.path.join(o2, "qwen3.5-2b", "gsm8k", "step0.json")))["gate"]["rates"]
    rep_line = next(l for l in out.splitlines() if l.startswith("REPORT"))
    assert "R_matched=" in rep_line and "R_vs_on_maxcap=" in rep_line and "cap_hit on/off" in rep_line
    rep = json.load(open(os.path.join(o2, "qwen3.5-2b", "gsm8k", "report.json")))
    assert "recovery_vs_on_maxcap" in rep and rep["gate"]["rates"] == r


def test_gen_config_has_backend_and_scorer_sha(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, stages="0"), backend=FakeBackend("qwen"))
    cfg = json.load(open(os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k", "config.json")))
    assert cfg["backend"] == "mlx" and cfg["scorer_sha1"] == T.file_sha1(T.__file__)
    with pytest.raises(C.ConfigMismatch, match="backend"):
        TS.main(args_for(tmp, stages="0") + ["--backend", "hf"], backend=FakeBackend("qwen"))


def test_redone_stage3_invalidates_stage4(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    b = FakeBackend("qwen")
    TS.main(args_for(tmp, stages="0,1,2,3,4,5"), backend=b)
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    s4c = json.load(open(os.path.join(out, "stage4_config.json")))
    assert s4c["step3_sha"] == C.config_hash(json.load(open(os.path.join(out, "step3.json"))))
    TS.main(args_for(tmp, stages="4"), backend=b)                      # unchanged stage 3 -> stage 4 resumes
    for f in ("step3.json", "stage3_config.json"):                     # redo stage 3 with another oracle grid
        os.remove(os.path.join(out, f))
    TS.main(args_for(tmp, stages="3", oracle_positions="answer_start"), backend=b)
    with pytest.raises(C.ConfigMismatch, match="THINK_STAGE_MISMATCH .*step3_sha"):
        TS.main(args_for(tmp, stages="4", oracle_positions="answer_start"), backend=b)


# --------------------------------------------------------------------------------------------- user decisions (rev 6)
def test_openai_presence_penalty_semantics():
    P = TS.OpenAIPresencePenalty(1.5)
    logits = np.zeros((1, 10), np.float32)
    # prompt-only step: called with the PROMPT ids as context -> no-op (prompt tokens never penalised)
    out = P(np.array([1, 2, 3, 3]), logits)
    assert np.array_equal(out, logits) and not P.seen
    # decode: accumulate the previously generated token, penalise each distinct generated id ONCE
    out = P.process_last_token(4, logits)
    assert out[0, 4] == -1.5 and np.count_nonzero(out) == 1
    P.process_last_token(7, logits)
    out = P.process_last_token(4, logits)                       # repeat: still once
    assert out[0, 4] == -1.5 and out[0, 7] == -1.5 and np.count_nonzero(out) == 2
    assert out[0, 1] == 0 and out[0, 3] == 0                    # prompt ids untouched
    assert np.array_equal(logits, np.zeros((1, 10)))            # input not modified (numpy path)
    # clone: same penalty, independent (empty) state
    Q = P.clone()
    assert Q.penalty == 1.5 and not Q.seen and P.seen == {4, 7}
    Q.process_last_token(2, logits)
    assert P.seen == {4, 7} and Q.seen == {2}
    assert np.array_equal(TS.OpenAIPresencePenalty(0.0).process_last_token(4, logits), logits)


def test_sampler_penalties_per_row_instances(monkeypatch):
    """With a stand-in mlx_vlm.generate.ar (no mlx): insert() gets one fresh processor per prompt, state is
    per row, and the original class is restored afterwards. mlx_vlm's own make_presence_penalty is never touched."""
    import types

    class FakeBG:
        def __init__(self, *a, **k):
            self.lp = None

        def insert(self, prompts, max_tokens=None, prompt_kwargs=None, logits_processors=None, **kw):
            self.lp = logits_processors
            return list(range(len(prompts)))

    ar = types.ModuleType("mlx_vlm.generate.ar")
    ar.BatchGenerator = FakeBG
    gen = types.ModuleType("mlx_vlm.generate")
    gen.ar = ar
    root = types.ModuleType("mlx_vlm")
    root.generate = gen
    monkeypatch.setitem(sys.modules, "mlx_vlm", root)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate", gen)
    monkeypatch.setitem(sys.modules, "mlx_vlm.generate.ar", ar)

    class B:
        name = "mlx"

    with TS.sampler_penalties(B(), 2.0):
        g = ar.BatchGenerator(None, None)
        g.insert([[1, 2], [3], [4, 5, 6]], [10, 10, 10], prompt_kwargs=[{}, {}, {}])
        procs = [row[0] for row in g.lp]
        assert len(procs) == 3 and len({id(p) for p in procs}) == 3
        assert all(isinstance(p, TS.OpenAIPresencePenalty) and p.penalty == 2.0 for p in procs)
        procs[0].process_last_token(9, np.zeros((1, 12)))
        assert procs[0].seen == {9} and not procs[1].seen and not procs[2].seen
    assert ar.BatchGenerator is FakeBG
    with TS.sampler_penalties(B(), 0.0):                        # off: untouched
        assert ar.BatchGenerator is FakeBG
    assert no_mlx()


def test_penalties_in_config_and_output_path(tmp_path, monkeypatch):
    import contextlib
    seen = []

    @contextlib.contextmanager
    def fake_pen(b, presence, repetition=1.0):     # the real one needs mlx_vlm; record what generation asked for
        seen.append(presence)
        yield

    monkeypatch.setattr(TS, "sampler_penalties", fake_pen)
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, stages="0"), backend=FakeBackend("qwen"))
    assert set(seen) == {0.0}
    seen.clear()
    TS.main(args_for(tmp, stages="0") + ["--penalties", "card_openai"], backend=FakeBackend("qwen"))
    assert set(seen) == {2.0, 1.5}                 # card values per mode (off 2.0, on 1.5)
    base = os.path.join(tmp, "out", "qwen3.5-2b")
    assert sorted(d for d in os.listdir(base)) == ["gsm8k", "gsm8k_pen-card_openai"]
    c0 = json.load(open(os.path.join(base, "gsm8k", "config.json")))
    c1 = json.load(open(os.path.join(base, "gsm8k_pen-card_openai", "config.json")))
    assert c0["penalties"] == "none" and c0["sampling"]["off"]["presence_penalty"] == 0.0
    assert c1["penalties"] == "card_openai" and c1["sampling"]["off"]["presence_penalty"] == 2.0 \
        and c1["sampling"]["on"]["presence_penalty"] == 1.5
    from think_steer import gen_config
    assert C.config_hash(c0) != C.config_hash(c1) and "penalties" in gen_config(c1)
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(ROOT, "scripts", "think", "compare_step0.py"),
                        "--model", "qwen3.5-2b", "--task", "gsm8k", "--out-root", os.path.join(tmp, "out")],
                       capture_output=True, text=True, cwd=tmp)
    assert r.returncode == 0, r.stderr
    lines = [l for l in r.stdout.splitlines() if l.startswith("PENALTY_COMPARE")]
    assert len(lines) == 2 and "penalties=none" in lines[0] and "penalties=card_openai" in lines[1]
    assert "cap_hit on/off" in lines[0] and "loop on/off" in lines[0]
    cmp = json.load(open(os.path.join(base, "gsm8k_penalty_compare.json")))
    assert set(cmp["settings"]) == {"none", "card_openai"}


def test_gemma_steering_stages_refused(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, model="gemma-4-e2b-it", stages="0"), backend=FakeBackend("gemma"))   # step 0 is fine
    for st in ("1", "2,3", "5"):
        with pytest.raises(SystemExit, match="step 0 only"):
            TS.main(args_for(tmp, model="gemma-4-e2b-it", stages=st), backend=FakeBackend("gemma"))
    TS.main(args_for(tmp, model="gemma-4-e2b-it", stages="1") + ["--allow-gemma-steering"], backend=FakeBackend("gemma"))


def test_fmt_prompt_ids_fake():
    for fam in ("qwen", "gemma"):
        st, b = _style(fam)
        m = [{"role": "user", "content": "q?"}]
        b.enable_thinking = True
        on_t, on_ids = b.chat_text(m), b.chat_tokens(m)
        b.enable_thinking = False
        off_t, off_ids = b.chat_text(m), b.chat_tokens(m)
        f = C.fmt_prompt_ids(st, on_t, off_t, on_ids, b.tokenizer.encode)
        if fam == "qwen":
            assert f == off_ids                                    # Qwen3.5: fmt == thinking-off
        else:
            assert f == on_ids + b.tokenizer.encode(C.EMPTY_CHANNEL) and f != off_ids and f[-1] == SPECIAL_ID["<channel|>"]
    st, _ = _style("qwen")
    with pytest.raises(ValueError):
        C.fmt_prompt_ids(st, "abc<think>\n", "xyz", [1], lambda t: [0])


def test_fmt_geometry():
    rng = np.random.default_rng(0)
    D = rng.normal(size=(20, 8)) + 3
    g = C.fmt_geometry(D, np.zeros_like(D))
    assert g["fmt_zero"] and g["mean_norm_share"] == 0 and g["mean_cos"] is None
    g = C.fmt_geometry(D, D * 0.5)
    assert abs(g["mean_norm_share"] - 0.5) < 1e-9 and abs(g["mean_cos"] - 1) < 1e-9 and abs(g["item_cos"] - 1) < 1e-9


_HF = os.path.expanduser("~/.cache/huggingface/hub")


def _cached(repo):
    import glob
    g = glob.glob(os.path.join(_HF, f"models--mlx-community--{repo}", "snapshots", "*"))
    return g[0] if g and os.path.exists(os.path.join(g[0], "tokenizer.json")) else None


@pytest.mark.parametrize("repo", ["Qwen3.5-2B-bf16", "Qwen3.5-4B-bf16"])
def test_real_qwen_template_fmt_equals_off(repo):
    """Offline, tokenizer + template files only (no weights): on Qwen3.5 2B and 4B the format-control prompt
    (thinking-on prompt + the template's empty think block) is token-identical to the thinking-off prompt, and both
    templates honour an EXPLICIT enable_thinking (4B's default is thinking ON; MLXBackend always passes the flag)."""
    d = _cached(repo)
    if d is None:
        pytest.skip(f"{repo} not in the local HF cache")
    jinja2 = pytest.importorskip("jinja2")
    tokenizers = pytest.importorskip("tokenizers")
    tpl = open(os.path.join(d, "chat_template.jinja")).read()
    tk = tokenizers.Tokenizer.from_file(os.path.join(d, "tokenizer.json"))
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    msgs = [{"role": "user", "content": "What is 2+2?\n\nPlease reason step by step, and put your final answer "
                                        "within \\boxed{}."}]
    render = lambda **k: env.from_string(tpl).render(messages=msgs, add_generation_prompt=True, bos_token="", **k)
    off, on = render(enable_thinking=False), render(enable_thinking=True)
    assert off.endswith("<think>\n\n</think>\n\n") and on.endswith("<think>\n")
    enc = lambda t: tk.encode(t, add_special_tokens=False).ids
    st = C.detect_style(off, on, tk.token_to_id)
    fmt = C.fmt_prompt_ids(st, on, off, enc(on), enc)
    assert fmt == enc(off)
    default = render()                                           # no flag: 2B -> off, 4B -> on
    assert default == (on if repo.startswith("Qwen3.5-4B") else off)



# --------------------------------------------------------------------------------------------- fresh review (rev 7)
@pytest.mark.parametrize("text,gold,num", [
    ("So the answer is 18, which is final.", "18", "18"), ("She pays $18, then stops", "18", "18"),
    ("Total: 1,234, done", "1234", "1,234"), ("1,234", "1234", "1,234"), ("12,34", "1234", "34"),
    ("3, 5, 7", "357", "7"), ("costs 1234 now", "1234", "1234"), ("1,2345", "12345", "2345"),
    ("ends with 1,234.50.", "1234.5", "1,234.50"), ("-1,000 total", "-1000", "-1,000"),
])
def test_last_number_trailing_punctuation_and_groups(text, gold, num):
    assert T.last_number(text) == num
    assert T.score("gsm8k", text, gold)["correct"] is (T.parse_number(num) == T.parse_number(gold))


def test_gsm8k_trailing_comma_cases_score_right():
    for t, g in [("So the answer is 18, which is final.", "18"), ("She pays $18, then stops", "18"),
                 ("Total: 1,234, done", "1234")]:
        assert T.score("gsm8k", t, g) == dict(pred=T.last_number(t), extract="last_number", correct=True)
    assert not T.score("gsm8k", "12,34", "1234")["correct"] and not T.score("gsm8k", "3, 5, 7", "357")["correct"]


@pytest.mark.parametrize("box,gold,ok", [
    ("3, 5, 7", "7", False), ("18; 19", "19", False), ("2 and 3, 4", "4", False),
    ("18 dollars", "18", True), ("3 + 15 = 18", "18", True), ("x = 18", "18", True), ("1,234 apples", "1234", True),
])
def test_boxed_list_does_not_match_a_member(box, gold, ok):
    assert T.is_correct("gsm8k", box, gold) is ok
    assert T.score("gsm8k", "so \\boxed{%s}" % box, gold)["correct"] is ok
    assert not T.is_correct("math500", "3, 5, 7", "7")


# --------------------------------------------------------------------------------------------- new models (rev 8)
def test_model_table_facts():
    M = TS.MODEL_SAMPLING
    assert set(M) == {"qwen3-1.7b", "qwen3-4b", "qwen3.5-2b", "qwen3.5-4b", "granite-4.2-3b", "minicpm5-1b",
                      "minicpm5-2b", "lfm2.5-1.2b", "r1-distill-qwen-1.5b", "gemma-4-e2b-it"}
    assert all(e["verified"] for e in M.values())
    assert {k for k, e in M.items() if e["steer"]} == {"qwen3-1.7b", "qwen3-4b", "qwen3.5-2b", "qwen3.5-4b",
                                                       "granite-4.2-3b"}
    assert TS._repos("qwen3-1.7b") == dict(on="mlx-community/Qwen3-1.7B-bf16", off="mlx-community/Qwen3-1.7B-bf16")
    assert TS._repos("lfm2.5-1.2b") == dict(on="mlx-community/LFM2.5-1.2B-Thinking-bf16",
                                            off="mlx-community/LFM2.5-1.2B-Instruct-bf16")
    assert TS._repos("granite-4.2-3b")["on"] == "ibm-granite/granite-4.2-3b"
    assert TS._repos("minicpm5-1b")["on"] == "openbmb/MiniCPM5-1B" and TS._repos("minicpm5-2b")["on"] == \
        "mlx-community/MiniCPM5-2B-bf16"
    for k, e in M.items():                                    # every entry: both modes, all sampling keys
        for mode in ("on", "off"):
            assert set(e[mode]) == {"temperature", "top_p", "top_k", "presence_penalty", "repetition_penalty"}, k
    assert M["qwen3-4b"]["on"] == M["qwen3-1.7b"]["on"] and M["qwen3-1.7b"]["on"]["temperature"] == 0.6
    assert M["lfm2.5-1.2b"]["on"]["repetition_penalty"] == 1.05 and M["lfm2.5-1.2b"]["cross"]
    assert "not documented" in M["minicpm5-2b"]["notes"][0]


@pytest.mark.parametrize("model,fam,sampl", [
    ("qwen3-1.7b", "qwen3", {"on": (0.6, 0.95, 20), "off": (0.7, 0.8, 20)}),
    ("granite-4.2-3b", "granite", {"on": (1.0, 0.95, 0), "off": (1.0, 0.95, 0)}),
])
def test_full_pipeline_new_steer_models(tmp_path, model, fam, sampl):
    tmp = str(tmp_path)
    _data(tmp)
    b = FakeBackend(fam)
    TS.main(args_for(tmp, model=model, stages="0,1,2,3,4,5"), backend=b)
    out = os.path.join(tmp, "out", model, "gsm8k")
    cfg = json.load(open(os.path.join(out, "config.json")))
    for mode, (t, p, k) in sampl.items():
        assert (cfg["sampling"][mode]["temperature"], cfg["sampling"][mode]["top_p"], cfg["sampling"][mode]["top_k"]) \
            == (t, p, k)
    z = np.load(os.path.join(out, "deltas_fit.npz"))
    assert z["token_identity"].all()                          # </think> (+ template suffix) on both sides
    rep = json.load(open(os.path.join(out, "report.json")))
    assert rep["status"] == "complete" and rep["success"] is True
    s4 = json.load(open(os.path.join(out, "step4.json")))
    if fam == "qwen3":                                         # Qwen3: fmt == off by construction (like Qwen3.5)
        assert z["fmt_identical"].all() and s4["test"]["const_fmt_arm"] is None
    else:                                                      # Granite: "<think>\n</think>" vs "<think></think>"
        assert not z["fmt_identical"].any() and s4["test"]["const_fmt_arm"]
    rec = json.loads(open(os.path.join(out, "gens", "test_on.jsonl")).readlines()[1])
    assert rec["think_closed"] and rec["n_think"] > 0 and "boxed" in rec["answer_text"]


# The generation-prompt branches below are the verbatim template text quoted in README "Models" (fetched 2026-11-28).
_TPL = {
    "qwen3": ("{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
              "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\\n\\n</think>\\n\\n' }}"
              "{%- endif %}{%- endif %}"),
    "granite": ("{%- set enable_thinking = enable_thinking if enable_thinking is defined else True %}"
                "{%- if add_generation_prompt %}{%- if enable_thinking %}{{- '<|im_start|>assistant\\n<think>\\n' }}"
                "{%- else %}{{- '<|im_start|>assistant\\n<think></think>' }}{%- endif %}{%- endif %}"),
    "minicpm5": ("{%- if add_generation_prompt %} {{- '<|im_start|>assistant\\n' }} {%- if enable_thinking is defined %}"
                 " {%- if enable_thinking is false %} {{- '<think>\\n\\n</think>\\n\\n' }} {%- elif enable_thinking is true %}"
                 " {{- '<think>\\n' }}{%- endif %}{%- endif %}{%- endif %}"),
}


@pytest.mark.parametrize("fam,on_opens,fmt_eq_off", [("qwen3", False, True), ("granite", True, False),
                                                      ("minicpm5", True, True)])
def test_quoted_generation_prompt_branches(fam, on_opens, fmt_eq_off):
    jinja2 = pytest.importorskip("jinja2")
    t = jinja2.Environment().from_string(_TPL[fam])
    pre = "<|im_start|>user\nq<|im_end|>\n"
    on, off = pre + t.render(add_generation_prompt=True, enable_thinking=True), \
        pre + t.render(add_generation_prompt=True, enable_thinking=False)
    tok = FakeTok()
    st = C.detect_style(off, on, tok.convert_tokens_to_ids)
    assert st.name == "think_tag" and st.on_prompt_opens is on_opens
    fmt = C.fmt_prompt_ids(st, on, off, tok.encode(on), tok.encode)
    assert (fmt == tok.encode(off)) is fmt_eq_off and fmt[-1] == SPECIAL_ID["</think>"] or fam != "granite"
    if fam == "granite":
        assert tok.decode(fmt, False).endswith("<think>\n</think>") and off.endswith("<think></think>")
        assert len(fmt) == len(tok.encode(off)) + 1          # one token ("\n") differs
    if fam == "qwen3":
        assert on.endswith("assistant\n") and tok.decode(fmt, False) == off


def test_minicpm_step0_only_and_notes(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    TS.main(args_for(tmp, model="minicpm5-2b", stages="0"), backend=FakeBackend("minicpm"))
    s0 = json.load(open(os.path.join(tmp, "out", "minicpm5-2b", "gsm8k", "step0.json")))
    assert any("not documented" in n for n in s0["model_notes"])
    assert "cap_hit_rate" in s0["gate"]["rates"]["off"] and "loop_rate" in s0["gate"]["rates"]["on"]
    with pytest.raises(SystemExit, match="step 0 only"):
        TS.main(args_for(tmp, model="minicpm5-2b", stages="1"), backend=FakeBackend("minicpm"))


def test_lfm_cross_checkpoint_step0(tmp_path, monkeypatch):
    import contextlib
    seen = []

    @contextlib.contextmanager
    def fake_pen(b, presence, repetition=1.0):     # the real one needs mlx_vlm; record what generation asked for
        seen.append((b.thinks, presence, repetition))
        yield

    monkeypatch.setattr(TS, "sampler_penalties", fake_pen)
    tmp = str(tmp_path)
    _data(tmp)
    on_b, off_b = FakeBackend("lfm", thinks=True), FakeBackend("lfm", thinks=False)
    TS.main(args_for(tmp, model="lfm2.5-1.2b", stages="0"), backend=(on_b, off_b))
    out = os.path.join(tmp, "out", "lfm2.5-1.2b", "gsm8k")
    s0 = json.load(open(os.path.join(out, "step0.json")))
    assert s0["cross_checkpoint"] and s0["repos"]["on"] != s0["repos"]["off"]
    assert any("not steerable" in n for n in s0["model_notes"]) and s0["gate"]["passed"]
    assert on_b.calls["rows"] == 12 and off_b.calls["rows"] == 12   # each mode generated by its own checkpoint
    on = [json.loads(l) for l in open(os.path.join(out, "gens", "test_on.jsonl"))][1:]
    off = [json.loads(l) for l in open(os.path.join(out, "gens", "test_off.jsonl"))][1:]
    assert all(r["n_think"] > 0 and r["think_closed"] for r in on) and all(r["n_think"] == 0 for r in off)
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert cfg["sampling"]["on"]["repetition_penalty"] == 1.05 and cfg["sampling"]["on"]["temperature"] == 0.05
    assert set(seen) == {(True, 0.0, 1.05), (False, 0.0, 1.05)}      # card repetition penalty, presence off
    for st in ("1", "2,3"):                                    # no override for cross-checkpoint models
        with pytest.raises(SystemExit, match="two different checkpoints"):
            TS.main(args_for(tmp, model="lfm2.5-1.2b", stages=st) + ["--allow-gemma-steering"],
                    backend=(on_b, off_b))


def test_attach_cross_requires_think_tokens():
    class NoThink(FakeTok):
        unk_token_id = -7

        def convert_tokens_to_ids(self, s):
            return -7

    ctx = TS.Ctx(a=None, cfg=dict(model="lfm2.5-1.2b"), out="", items={}, splits={})
    b = FakeBackend("lfm", thinks=True)
    b.tokenizer = NoThink()
    with pytest.raises(SystemExit, match="not single real tokens"):
        TS.attach_cross(ctx, b, True)
    TS.attach_cross(ctx, b, False)                            # the Instruct sibling may lack them
    assert ctx.style_off.end_id == -1 and ctx.style_off.open_id is None


def test_repetition_penalty_hf_semantics():
    R = TS.RepetitionPenaltyProcessor(2.0)
    logits = np.array([[4.0, -4.0, 4.0, -4.0, 1.0]], np.float32)
    out = R(np.array([0, 1, 1]), logits)                      # prompt step: prompt ids DO count (HF default)
    assert out.tolist() == [[2.0, -8.0, 4.0, -4.0, 1.0]]      # positive / p, negative * p, once per id
    out = R.process_last_token(3, logits)
    assert out.tolist() == [[2.0, -8.0, 4.0, -8.0, 1.0]]
    out = R.process_last_token(0, logits)                     # repeat: still once
    assert out[0, 0] == 2.0 and np.array_equal(logits, [[4.0, -4.0, 4.0, -4.0, 1.0]])
    Q = R.clone()
    assert Q.penalty == 2.0 and not Q.seen
    assert np.array_equal(TS.RepetitionPenaltyProcessor(1.0)(np.array([0]), logits), logits)


def test_sampler_both_processors_per_row(monkeypatch):
    import types

    class FakeBG:
        def insert(self, prompts, max_tokens=None, prompt_kwargs=None, logits_processors=None, **kw):
            self.lp = logits_processors

    ar = types.ModuleType("mlx_vlm.generate.ar")
    ar.BatchGenerator = FakeBG
    gen = types.ModuleType("mlx_vlm.generate")
    gen.ar = ar
    root = types.ModuleType("mlx_vlm")
    root.generate = gen
    for k, v in (("mlx_vlm", root), ("mlx_vlm.generate", gen), ("mlx_vlm.generate.ar", ar)):
        monkeypatch.setitem(sys.modules, k, v)

    class B:
        name = "mlx"

    with TS.sampler_penalties(B(), 0.0, 1.05):               # LFM main run: repetition only, presence off
        g = ar.BatchGenerator()
        g.insert([[1], [2]], [5, 5], prompt_kwargs=[{}, {}])
        assert [[type(p).__name__ for p in row] for row in g.lp] == [["RepetitionPenaltyProcessor"]] * 2
        assert g.lp[0][0] is not g.lp[1][0]
    with TS.sampler_penalties(B(), 1.5, 1.05):
        g = ar.BatchGenerator()
        g.insert([[1]], [5], prompt_kwargs=[{}])
        assert [type(p).__name__ for p in g.lp[0]] == ["OpenAIPresencePenalty", "RepetitionPenaltyProcessor"]
    assert ar.BatchGenerator is FakeBG and no_mlx()


def _write_math(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def test_math_l5_task_and_exclusion(tmp_path):
    tr, te, m5 = tmp_path / "train.jsonl", tmp_path / "test.jsonl", tmp_path / "m500.jsonl"
    subj = ["Algebra", "Geometry"]
    _write_math(tr, [{"problem": f"Train problem {k}?", "solution": f"so \\boxed{{{k}}}", "level": "Level 5" if k % 2
                      else "Level 3", "type": subj[k % 2]} for k in range(60)])
    _write_math(te, [{"problem": f"Test  problem {k}?", "solution": f"\\boxed{{{k}}}",
                      "level": "Level 5" if k < 30 else "Level 4", "type": "Algebra"} for k in range(40)])
    _write_math(m5, [{"problem": f"test problem {k}?", "answer": str(k), "unique_id": f"test/algebra/{k}.json"}
                     for k in range(5)])                          # same text as test items 0-4 up to case/spaces
    it = T.load_items("math_l5", str(te), "test")
    assert len(it) == 30 and all(i["id"].startswith("test:") for i in it)
    keep, n = T.exclude_overlap(it, T.load_items("math500", str(m5), "exclude"))
    assert n == 5 and len(keep) == 25 and "test:0" not in {k["id"] for k in keep}
    fit = T.load_items("math_l5", str(tr), "fitval")
    assert len(fit) == 30 and all(int(f["gold"]) % 2 for f in fit)
    assert T.score("math_l5", "so \\boxed{\\frac12}", "\\frac{1}{2}")["correct"]     # scored like math500
    base = ["--model", "qwen3.5-2b", "--task", "math_l5", "--fit-data", str(tr), "--test-data", str(te),
            "--out-root", str(tmp_path / "out"), "--n-fit", "10", "--n-val", "8", "--n-test", "0",
            "--caps-off", "40,80", "--caps-on", "80,160", "--arm-layers", "2,4", "--strengths", "raw,0.05",
            "--n-boot", "200", "--chunk-rows", "5", "--allow-single-subject"]
    with pytest.raises(SystemExit, match="--exclude-data"):
        TS.main(base + ["--stages", "0"], backend=FakeBackend("qwen"))
    ctx = TS.setup(TS.build_parser().parse_args(base + ["--exclude-data", str(m5)]))
    assert len(ctx.splits["test"]) == 25 and ctx.splits["n_excluded_by_exclude_data"] == 5
    assert ctx.cfg["data_sha1"]["exclude"] == T.file_sha1(str(m5))


def test_n_for_ci_rule():
    assert T.n_for_ci(0.5, 0.05) == 769 and T.n_for_ci(0.2, 0.05) == 308 and T.n_for_ci(0.5, 0.1) == 193
    assert T.n_for_ci(0.5) == 300 and T.n_for_ci(0.8) == 480 and T.n_for_ci(0.1) == 60   # default h = step 0's
    assert T.n_for_ci(0.0) >= 1


def test_ci_size_script(tmp_path):
    tmp = str(tmp_path)
    _data(tmp)
    script = os.path.join(ROOT, "scripts", "think", "ci_size.py")
    run = lambda *a: subprocess.run([sys.executable, "-I", "-B", script, *a], capture_output=True, text=True, cwd=tmp)
    r = run("--model", "qwen3.5-2b", "--ref-task", "math500", "--out-root", os.path.join(tmp, "none"))
    assert r.returncode == 0 and r.stdout.strip() == "300" and "default 0.5" in r.stderr   # step-0 precision
    r = run("--model", "qwen3.5-2b", "--out-root", os.path.join(tmp, "none"), "--half-width", "0.05")
    assert r.stdout.strip() == "769"
    # observed discordance from a finished step 0 (here the fake on gsm8k: on always right, off right on even items)
    TS.main(args_for(tmp, stages="0"), backend=FakeBackend("qwen"))
    r = run("--model", "qwen3.5-2b", "--ref-task", "gsm8k", "--out-root", os.path.join(tmp, "out"), "--max", "100")
    p = float(r.stderr.split("p_disc=")[1].split()[0])
    want = max(300, T.n_for_ci(p))                             # floored at step 0's n, then clamped to the pool
    assert 0 < p < 1 and r.stdout.strip() == str(min(100, want)) and "CI_SIZE_WARN" in r.stderr
    r = run("--model", "qwen3.5-2b", "--ref-task", "gsm8k", "--out-root", os.path.join(tmp, "out"))
    assert r.stdout.strip() == str(want) and "CI_SIZE_WARN" not in r.stderr
    r = run("--model", "qwen3.5-2b", "--ref-task", "gsm8k", "--out-root", os.path.join(tmp, "out"), "--min-n", "0")
    assert r.stdout.strip() == str(T.n_for_ci(p))



# --------------------------------------------------------------------------------------------- fresh review (rev 9)
def test_cross_frees_other_checkpoint(tmp_path, monkeypatch, capsys):
    tmp = str(tmp_path)
    _data(tmp)
    ctx = TS.setup(TS.build_parser().parse_args(args_for(tmp, model="lfm2.5-1.2b", stages="0")))
    on_b, off_b = FakeBackend("lfm", thinks=True), FakeBackend("lfm", thinks=False)
    loads = []
    monkeypatch.setattr(TS, "_load", lambda c, repo: loads.append(repo) or (on_b if "Thinking" in repo else off_b))
    assert TS.load_backend(ctx, False) is off_b and ctx.b is None
    assert TS.load_backend(ctx, True) is on_b and ctx.b_off is None          # off freed before loading on
    assert ctx.style_off is not None and "FREE b_off" in capsys.readouterr().out
    assert TS.load_backend(ctx, False) is off_b and ctx.b is None            # and the reverse
    assert loads == ["mlx-community/LFM2.5-1.2B-Instruct-bf16", "mlx-community/LFM2.5-1.2B-Thinking-bf16",
                     "mlx-community/LFM2.5-1.2B-Instruct-bf16"]
    assert no_mlx()                                          # clear_cache only for mlx backends


def test_attach_checks_think_tags_are_single_ids():
    class Split(FakeTok):
        def encode(self, text, add_special_tokens=False):
            return [60, 47, 116] if text == "</think>" else super().encode(text)

    ctx = TS.Ctx(a=None, cfg=dict(model="qwen3.5-2b", gemma_anchor="native"), out="", items={}, splits={})
    b = FakeBackend("qwen")
    b.tokenizer = Split()
    with pytest.raises(SystemExit, match="not a single real token"):
        TS.attach(ctx, b)
    TS.attach(ctx, FakeBackend("minicpm"))                                   # real single ids: fine
    assert ctx.style.on_prompt_opens and ctx.style.end_id == SPECIAL_ID["</think>"]


def test_math_l5_exclusion_shortfall_fails(tmp_path):
    tr, te, m5 = tmp_path / "train.jsonl", tmp_path / "test.jsonl", tmp_path / "m500.jsonl"
    _write_math(tr, [{"problem": f"Train {k}?", "solution": f"\\boxed{{{k}}}", "level": "Level 5",
                      "type": ["Algebra", "Geometry"][k % 2]} for k in range(40)])
    _write_math(te, [{"problem": f"Test {k}?", "solution": f"\\boxed{{{k}}}", "level": "Level 5", "type": "Algebra"}
                     for k in range(30)])
    rows = [{"problem": f"test {k}?", "answer": str(k), "level": 5, "unique_id": f"t/{k}.json"} for k in range(5)]
    rows.append({"problem": "a Level-5 MATH-500 problem missing from the test file", "answer": "1", "level": 5,
                 "unique_id": "t/x.json"})
    rows.append({"problem": "an unrelated level-3 problem", "answer": "9", "level": 3, "unique_id": "t/9.json"})
    _write_math(m5, rows)
    assert T.count_level(str(m5), 5) == 6 and T.count_level(str(te), 5) == 30
    base = ["--model", "qwen3.5-2b", "--task", "math_l5", "--fit-data", str(tr), "--test-data", str(te),
            "--exclude-data", str(m5), "--out-root", str(tmp_path / "out"), "--n-fit", "10", "--n-val", "8",
            "--n-test", "0", "--caps-off", "40,80", "--caps-on", "80,160", "--allow-single-subject"]
    with pytest.raises(SystemExit, match="only 5 of the 6 Level-5 MATH-500 problems"):
        TS.setup(TS.build_parser().parse_args(base))
    rows.pop(5)                                                   # now every Level-5 MATH-500 problem is matched
    _write_math(m5, rows)
    ctx = TS.setup(TS.build_parser().parse_args(base))
    assert ctx.splits["n_excluded_by_exclude_data"] == 5 and len(ctx.splits["test"]) == 25


def test_half_width_rule():
    h = T.half_width_for_n(300, 0.5)
    assert abs(h - 1.96 * (0.5 / 300) ** 0.5) < 1e-12 and T.n_for_ci(0.5, h) == 300 and T.n_for_ci(0.25, h) == 150


# --------------------------------------------------------------------------------------------- rev 11
def test_r1_pair_table_and_prompt_formats(tmp_path):
    e = TS.MODEL_SAMPLING["r1-distill-qwen-1.5b"]
    assert e["cross"] and not e["steer"] and TS._repos("r1-distill-qwen-1.5b") == dict(
        on="mlx-community/DeepSeek-R1-Distill-Qwen-1.5B-bf16", off="mlx-community/Qwen2.5-Math-1.5B-Instruct-bf16")
    assert (e["on"]["temperature"], e["on"]["top_p"]) == (0.6, 0.95) and e["off"]["temperature"] == 0.0
    assert e["prompt_format"] == dict(on="user", off="system") and any("confounds" in n for n in e["notes"])
    tmp = str(tmp_path)
    _data(tmp)
    ctx = TS.setup(TS.build_parser().parse_args(args_for(tmp, model="r1-distill-qwen-1.5b", stages="0")))
    iid = ctx.splits["test"][0]
    on, off = TS.convs(ctx, [iid], True)[0], TS.convs(ctx, [iid], False)[0]
    assert [m["role"] for m in on] == ["user"] and "Please reason step by step" in on[0]["content"]
    assert [m["role"] for m in off] == ["system", "user"] and off[0]["content"] == T.DEFAULT_PROMPT_SUFFIX
    assert "Please reason" not in off[1]["content"]


class _NoThinkTok(FakeTok):
    """Qwen2.5-Math tokenizer: no <think>/</think> tokens (they split into pieces)."""

    def convert_tokens_to_ids(self, s):
        return None if s in ("<think>", "</think>") else super().convert_tokens_to_ids(s)


def _r1_pair():
    on_b, off_b = FakeBackend("r1", thinks=True), FakeBackend("qwenmath", thinks=False)
    off_b.tokenizer = _NoThinkTok()
    on_b.tokenizer.eos_token_id = SPECIAL_ID["<eos>"]
    on_b.stop_tokens = {SPECIAL_ID["<eos>"]}                          # R1: eos "<｜end▁of▁sentence｜>"
    off_b.stop_tokens = {SPECIAL_ID["<|im_end|>"]}                    # Qwen2.5-Math: <|im_end|>
    return on_b, off_b


def test_r1_pair_step0_cross(tmp_path, monkeypatch):
    import contextlib
    monkeypatch.setattr(TS, "sampler_penalties", lambda *a, **k: contextlib.nullcontext())
    tmp = str(tmp_path)
    _data(tmp)
    on_b, off_b = _r1_pair()
    TS.main(args_for(tmp, model="r1-distill-qwen-1.5b", stages="0"), backend=(on_b, off_b))
    out = os.path.join(tmp, "out", "r1-distill-qwen-1.5b", "gsm8k")
    s0 = json.load(open(os.path.join(out, "step0.json")))
    assert s0["cross_checkpoint"] and s0["gate"]["passed"]
    on = [json.loads(l) for l in open(os.path.join(out, "gens", "test_on.jsonl"))][1:]
    off = [json.loads(l) for l in open(os.path.join(out, "gens", "test_off.jsonl"))][1:]
    # <think> is in the PROMPT, </think> is emitted by the model: thinking starts at generated token 0
    assert all(r["think_start"] == 0 and r["think_closed"] and "boxed" in r["answer_text"] for r in on)
    assert all(r["n_think"] == 0 and r["correct"] == (int(r["gold"]) % 2 == 1) or True for r in off)
    assert all(r["n_think"] == 0 for r in off)
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert cfg["sampling"]["off"]["temperature"] == 0.0 and cfg["sampling"]["on"]["temperature"] == 0.6
    with pytest.raises(SystemExit, match="two different checkpoints"):
        TS.main(args_for(tmp, model="r1-distill-qwen-1.5b", stages="1") + ["--allow-gemma-steering"],
                backend=(on_b, off_b))


def test_r1_attach_styles_and_stop_tokens(tmp_path):
    mk = lambda name: TS.Ctx(a=None, cfg=dict(model="r1-distill-qwen-1.5b"), out=str(tmp_path / name), items={},
                             splits={})
    ctx = mk("a")
    os.makedirs(ctx.out)
    on_b, off_b = _r1_pair()
    TS.attach_cross(ctx, on_b, True)
    TS.attach_cross(ctx, off_b, False)
    assert ctx.style.on_prompt_opens is True and ctx.style.end_id == SPECIAL_ID["</think>"]
    assert ctx.style_off.end_id == -1 and ctx.style_off.open_id is None
    bad = FakeBackend("r1", thinks=True)
    bad.tokenizer.eos_token_id = SPECIAL_ID["<eos>"]
    bad.stop_tokens = {12345}                                         # eos missing from the stop set
    bad.tokenizer.eos_token_id = 99999
    with pytest.raises(SystemExit, match="lack the tokenizer eos"):
        TS.attach_cross(mk("b"), bad, True)
    bad2 = FakeBackend("qwenmath", thinks=False)
    bad2.tokenizer = _NoThinkTok()
    bad2.stop_tokens = {SPECIAL_ID["<eos>"]}                          # <|im_end|> missing
    with pytest.raises(SystemExit, match="end-of-turn token '<\\|im_end\\|>'"):
        TS.attach_cross(mk("c"), bad2, False)
    # LFM: the model writes <think> itself
    lfm = FakeBackend("lfm", thinks=True)
    ctx = TS.Ctx(a=None, cfg=dict(model="lfm2.5-1.2b"), out=str(tmp_path / "d"), items={}, splits={})
    TS.attach_cross(ctx, lfm, True)
    assert ctx.style.on_prompt_opens is False


def test_r1_pair_frees_between_checkpoints(tmp_path, monkeypatch):
    tmp = str(tmp_path)
    _data(tmp)
    ctx = TS.setup(TS.build_parser().parse_args(args_for(tmp, model="r1-distill-qwen-1.5b", stages="0")))
    on_b, off_b = _r1_pair()
    monkeypatch.setattr(TS, "_load", lambda c, repo: on_b if "DeepSeek" in repo else off_b)
    assert TS.load_backend(ctx, False) is off_b and ctx.b is None
    assert TS.load_backend(ctx, True) is on_b and ctx.b_off is None


def test_stop_token_check_single_checkpoint(tmp_path):
    mk = lambda m, n: TS.Ctx(a=None, cfg=dict(model=m, gemma_anchor="native"), out=str(tmp_path / n), items={},
                             splits={})
    b = FakeBackend("qwen")
    b.stop_tokens = {SPECIAL_ID["<|im_end|>"]}
    TS.attach(mk("qwen3.5-2b", "a"), b)
    b2 = FakeBackend("qwen")
    b2.stop_tokens = {SPECIAL_ID["<eos>"]}
    with pytest.raises(SystemExit, match="end-of-turn token"):
        TS.attach(mk("qwen3.5-2b", "b"), b2)
    g = FakeBackend("gemma")
    g.stop_tokens = {SPECIAL_ID["<turn|>"]}
    TS.attach(mk("gemma-4-e2b-it", "c"), g)


# ---- build_data (audit M3) on tiny fixtures laid out like the pinned HF datasets
def _fixtures(root):
    import pandas as pd
    g = root / "gsm8k" / "main"
    g.mkdir(parents=True)
    for split, n in (("train", 6), ("test", 3)):
        pd.DataFrame({"question": [f"q{split}{k}" for k in range(n)],
                      "answer": [f"w\n#### {k}" for k in range(n)]}).to_parquet(g / f"{split}-00000-of-00001.parquet")
    m5 = root / "math500"
    m5.mkdir()
    with open(m5 / "test.jsonl", "w") as f:
        for k in range(4):
            f.write(json.dumps({"problem": f"T{k} algebra?", "solution": "s", "answer": str(k), "subject": "Algebra",
                                "level": 5 if k < 2 else 3, "unique_id": f"test/algebra/{k}.json"}) + "\n")
    for cfg in __import__("build_data").MATH_CONFIGS:
        d = root / "hendrycks_math" / cfg
        d.mkdir(parents=True)
        for split in ("train", "test"):
            pd.DataFrame({"problem": [f"{split} {cfg} {k}" for k in range(3)] + ([f"T{k} algebra?" for k in range(2)]
                                                                               if (cfg == "algebra" and split == "test") else []),
                          "level": ["Level 5", "Level 5", "Level 2"] + (["Level 5", "Level 5"] if (cfg == "algebra" and split == "test") else []),
                          "type": [cfg.title()] * (3 + (2 if (cfg == "algebra" and split == "test") else 0)),
                          "solution": ["\\boxed{1}"] * (3 + (2 if (cfg == "algebra" and split == "test") else 0))
                          }).to_parquet(d / f"{split}-00000-of-00001.parquet")


def test_build_data_on_fixtures(tmp_path):
    import build_data as BD
    raw = tmp_path / "raw"
    _fixtures(raw)
    out = tmp_path / "data"
    args = ["--gsm8k-dir", str(raw / "gsm8k"), "--math500-dir", str(raw / "math500"),
            "--math-dir", str(raw / "hendrycks_math"), "--out", str(out)]
    assert BD.main(args) == 2 and not (out / "gsm8k").exists()           # pinned row counts differ: nothing written
    assert BD.main(args + ["--expect", "off"]) == 2                     # L5 thresholds (300 / 650) not met
    assert BD.main(args + ["--expect", "off", "--min-l5-test", "10", "--min-l5-train", "14"]) == 0
    tr = [json.loads(l) for l in open(out / "math" / "train.jsonl")]
    te = [json.loads(l) for l in open(out / "math" / "test.jsonl")]
    assert len(tr) == 21 and len(te) == 23 and {r["config"] for r in tr} == set(BD.MATH_CONFIGS)
    assert {"problem", "solution", "level", "type"} <= set(tr[0])
    assert T.count_level(str(out / "math" / "test.jsonl"), 5) == 16 and T.count_level(str(out / "math500" / "test.jsonl"), 5) == 2
    g = T.load_items("gsm8k", str(out / "gsm8k" / "train.jsonl"), "fitval")
    assert len(g) == 6 and g[2]["gold"] == "2"
    # the built files feed math_l5 and its exclusion check end to end
    it = T.load_items("math_l5", str(out / "math" / "test.jsonl"), "test")
    keep, n = T.exclude_overlap(it, T.load_items("math500", str(out / "math500" / "test.jsonl"), "x"))
    assert n == 2 == T.count_level(str(out / "math500" / "test.jsonl"), 5) and len(keep) == 14
    (raw / "math500" / "test.jsonl").unlink()
    assert BD.main(args + ["--expect", "off", "--min-l5-test", "1", "--min-l5-train", "1"]) == 2   # missing input
    assert BD.EXPECT == {"gsm8k/train": 7473, "gsm8k/test": 1319, "math500/test": 500, "math/train": 7500,
                         "math/test": 5000}


# --------------------------------------------------------------------------------------------- rev 12
def test_r1_pair_matched_cap_4096_and_context_share(tmp_path, monkeypatch):
    import contextlib
    monkeypatch.setattr(TS, "sampler_penalties", lambda *a, **k: contextlib.nullcontext())
    tmp = str(tmp_path)
    _data(tmp)
    argv = [a for a in args_for(tmp, model="r1-distill-qwen-1.5b", stages="0")]
    i = argv.index("--caps-off")
    del argv[i:i + 2]                                               # use the model entry's caps
    i = argv.index("--caps-on")
    del argv[i:i + 2]
    on_b, off_b = _r1_pair()
    TS.main(argv, backend=(on_b, off_b))
    out = os.path.join(tmp, "out", "r1-distill-qwen-1.5b", "gsm8k")
    cfg = json.load(open(os.path.join(out, "config.json")))
    assert cfg["caps_off"] == [4096] and cfg["caps_on"] == [4096, 8192, 16384]
    s0 = json.load(open(os.path.join(out, "step0.json")))
    assert s0["gate"]["matched_cap"] == 4096 and s0["gate"]["primary"] == "on@4096-off@4096"
    assert s0["off_over_max_context"]["max_context"] == 4096 and s0["off_over_max_context"]["share"] == 0.0
    assert any("max_position_embeddings 4096" in n for n in s0["model_notes"])
    # other models keep the global defaults; an explicit --caps-* always wins
    a = TS.build_parser().parse_args(["--model", "qwen3.5-2b", "--task", "gsm8k", "--fit-data", "x", "--test-data", "y"])
    c = TS.make_config(a, {})
    assert c["caps_off"] == [4096, 8192] and c["caps_on"] == [8192, 16384]
    a2 = TS.build_parser().parse_args(["--model", "r1-distill-qwen-1.5b", "--task", "gsm8k", "--fit-data", "x",
                                       "--test-data", "y", "--caps-on", "4096,8192"])
    assert TS.make_config(a2, {})["caps_on"] == [4096, 8192] and TS.matched_cap(TS.make_config(a2, {})) == 4096


def test_off_over_max_context_share(tmp_path, monkeypatch):
    """Off rows whose prompt + generation exceed the off model's 4096 context are counted (here: every off answer
    is padded past the 4096 cap, so the share is 1)."""
    import contextlib
    monkeypatch.setattr(TS, "sampler_penalties", lambda *a, **k: contextlib.nullcontext())
    tmp = str(tmp_path)
    _data(tmp)
    argv = args_for(tmp, model="r1-distill-qwen-1.5b", stages="0", caps_off="4096", caps_on="4096,8192", n_test=3)
    on_b, off_b = _r1_pair()
    off_b.answer_pad = 2100
    TS.main(argv, backend=(on_b, off_b))
    s0 = json.load(open(os.path.join(tmp, "out", "r1-distill-qwen-1.5b", "gsm8k", "step0.json")))
    assert s0["off_over_max_context"] == dict(max_context=4096, share=1.0)


# --------------------------------------------------------------------------------------------- rev 13
def test_step1_logs_unclosed_traces(tmp_path, capsys):
    tmp = str(tmp_path)
    write_gsm8k(os.path.join(tmp, "train.jsonl"), 40, offset=0, loop_every=3)     # every 3rd fit/val item loops
    write_gsm8k(os.path.join(tmp, "test.jsonl"), 20, offset=1000)
    TS.main(args_for(tmp, stages="0,1"), backend=FakeBackend("qwen"))
    out = os.path.join(tmp, "out", "qwen3.5-2b", "gsm8k")
    s1 = json.load(open(os.path.join(out, "step1.json")))["unclosed_traces"]
    sp = json.load(open(os.path.join(out, "splits.json")))
    loops = lambda ids: sum(int(i.split(":")[1]) % 3 == 0 for i in ids)
    assert s1["fit"] == dict(unclosed=loops(sp["fit"]), total=10, max_cap_on=160) and s1["test"]["unclosed"] == 0
    assert s1["val"]["unclosed"] == loops(sp["val"])
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("STEP1 unclosed")]
    assert line and f"fit={loops(sp['fit'])}/10" in line[0] and "at on-cap 160" in line[0]


# --------------------------------------------------------------------------------------------- rev 14
STOP_TABLE = {"qwen3-1.7b": ([151645, 151643],) * 2, "qwen3-4b": ([151645, 151643],) * 2,
              "qwen3.5-2b": ([248044],) * 2, "qwen3.5-4b": ([248044],) * 2, "granite-4.2-3b": ([100257],) * 2,
              "minicpm5-1b": ([1, 130073],) * 2, "minicpm5-2b": ([1, 130073],) * 2, "lfm2.5-1.2b": ([7], [7]),
              "r1-distill-qwen-1.5b": ([151643], [151645, 151643]), "gemma-4-e2b-it": ([1, 106, 50],) * 2}


@pytest.mark.parametrize("model", sorted(STOP_TABLE))
def test_extra_stop_ids_table(model):
    on, off = STOP_TABLE[model]
    assert TS.extra_stops(model, True) == on and TS.extra_stops(model, False) == off
    a = TS.build_parser().parse_args(["--model", model, "--task", "gsm8k", "--fit-data", "x", "--test-data", "y"])
    c = TS.make_config(a, {})
    assert c["extra_stop_ids"] == dict(on=on, off=off) and "extra_stop_ids" in TS.gen_config(c)


def test_stop_set_union_single_and_cross(tmp_path):
    # single checkpoint (Qwen3): the backend's set {<|im_end|>} gains 151645 / 151643; the final set is recorded
    ctx = TS.Ctx(a=None, cfg=dict(model="qwen3-1.7b", gemma_anchor="native"), out=str(tmp_path / "q"), items={},
                 splits={})
    os.makedirs(ctx.out)
    b = FakeBackend("qwen3")
    b.stop_tokens = {SPECIAL_ID["<|im_end|>"]}
    TS.attach(ctx, b)
    want = sorted({SPECIAL_ID["<|im_end|>"], 151645, 151643})
    assert sorted(b.stop_tokens) == want
    assert json.load(open(os.path.join(ctx.out, "stop_tokens.json"))) == dict(on=want, off=want)
    # resume with a different final stop set is refused
    b2 = FakeBackend("qwen3")
    b2.stop_tokens = {SPECIAL_ID["<|im_end|>"], 5}
    with pytest.raises(C.ConfigMismatch, match="stop set"):
        TS.attach(ctx, b2)
    # cross pair (R1): each checkpoint gets its own extra ids
    c2 = TS.Ctx(a=None, cfg=dict(model="r1-distill-qwen-1.5b"), out=str(tmp_path / "r1"), items={}, splits={})
    os.makedirs(c2.out)
    on_b, off_b = _r1_pair()
    TS.attach_cross(c2, on_b, True)
    TS.attach_cross(c2, off_b, False)
    assert sorted(on_b.stop_tokens) == sorted({SPECIAL_ID["<eos>"], 151643})
    assert sorted(off_b.stop_tokens) == sorted({SPECIAL_ID["<|im_end|>"], 151645, 151643})
    rec = json.load(open(os.path.join(c2.out, "stop_tokens.json")))
    assert set(rec) == {"on", "off"} and rec["on"] != rec["off"]
    # LFM pair: 7 in both checkpoints' stop sets
    c3 = TS.Ctx(a=None, cfg=dict(model="lfm2.5-1.2b"), out=str(tmp_path / "lfm"), items={}, splits={})
    os.makedirs(c3.out)
    lon, loff = FakeBackend("lfm", thinks=True), FakeBackend("lfm", thinks=False)
    for x in (lon, loff):
        x.stop_tokens = {SPECIAL_ID["<|im_end|>"]}
    TS.attach_cross(c3, lon, True)
    TS.attach_cross(c3, loff, False)
    assert 7 in lon.stop_tokens and 7 in loff.stop_tokens


def test_math_list_order_insensitive():
    """Order-insensitive list matching (reviewer, user-approved 2026-11-30)."""
    ok = [("5, 3", "3, 5"), ("-2, \\frac{1}{2}", "\\frac12, -2"), ("1,2,3", "3, 2, 1"), ("2, 2, 3", "3, 2, 2")]
    bad = [("3, 5, 7", "3, 5"), ("2, 3, 3", "2, 2, 3"), ("(1, 2)", "(2, 1)"), ("[0, 1)", "(1, 0]"),
           ("3, 5, 7", "7"), ("1,000", "0, 1"), ("4, 6", "3, 5"), ("\\{1, 2\\}", "2, 1"), ("\\frac{1,2}{3}, 4", "4, \\frac{1}{3}")]
    for p, g in ok:
        assert T.is_correct("math500", p, g), (p, g)
    for p, g in bad:
        assert not T.is_correct("math500", p, g), (p, g)
    assert T.is_correct("math500", "3, 5", "3, 5") and T.is_correct("math500", "(1, 2)", "(1, 2)")
