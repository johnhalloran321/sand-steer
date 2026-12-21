"""The optimized backend on tiny random-weight models (MLX on CPU, fp32; the paged engines use the pure-MLX reference
attention, so no Metal kernel runs here):

* paged vs padded (bf16): token-identical greedy rows, Qwen3 and Llama;
* quantized caches (8bit, rot4): the paged pool vs the padded cache with the same quantizer, at the research tolerance
  (greedy rows equal on all but at most one question per row type: fp re-association can flip a near-tie);
* cascade (Algorithm 2) vs live (Algorithm 1) on the paged engine: the same answers;
* the deploy policy (youngest parks, re-admission by allocation) leaves the rows unchanged;
* the support matrix refuses unsupported combinations loudly; sizing; the kernel selections' stamps.
"""
import numpy as np
import pytest

import _tiny_sand as TS
from sand_steer.sand import accounting as A
from sand_steer.sand import engines, kernels, runner, sizing


def _rows(S, ids, nz):
    return [[S.row(q, "off"), S.row(q, "nudge", nz)] for q in ids] + [[S.row(q, "on")] for q in ids]


def _decode(S, ids, nz, o):
    out = runner.decode_groups(S, _rows(S, ids, nz)[:len(ids)], nz, o)
    st = runner.decode_groups.last_stats            # the drafts pass's stats
    on = runner.decode_groups(S, _rows(S, ids, nz)[len(ids):], None, o, pass_name="fallback")
    return {q: [r["token_ids"] for r in out[q]] + [on[q][0]["token_ids"]] for q in ids}, st


@pytest.mark.parametrize("family", ["qwen3", "llama"])
def test_paged_equals_padded_bf16_token_identical(family):
    S, ids = TS.setup(n=4, greedy=True, family=family, cap_off=20, cap_on=28)
    nz = TS.nudge(S.b, scale=5.0)
    pad, _ = _decode(S, ids, nz, TS.opts("padded"))
    pag, st = _decode(S, ids, nz, TS.opts("paged"))
    assert pag == pad
    assert st["paged"] == 1 and st["kernel"] == "ref" and st["paged_leak_blocks"] == 0


@pytest.mark.parametrize("family,kv", [("qwen3", "8bit"), ("qwen3", "rot4"), ("llama", "8bit"), ("llama", "rot4")])
def test_quantized_paged_vs_padded_within_tolerance(family, kv, monkeypatch):
    S, ids = TS.setup(n=4, greedy=True, family=family, cap_off=20, cap_on=28)
    nz = TS.nudge(S.b, scale=5.0)
    if family == "llama":      # the padded quantized Llama caches are not offered; built here only as the reference
        monkeypatch.setattr(engines, "SUPPORTED", engines.SUPPORTED | {("llama", "padded", kv)})
    pad, _ = _decode(S, ids, nz, TS.opts("padded", kv))
    pag, st = _decode(S, ids, nz, TS.opts("paged", kv))
    for j in range(3):          # off, nudge, on
        same = sum(pag[q][j] == pad[q][j] for q in ids)
        assert same >= len(ids) - 1, (j, same)
    assert st["qpaged"] == engines.SCHEME[kv] and st["qpaged_quant_writes"] > 0


@pytest.mark.parametrize("kv", ["bf16", "8bit"])
def test_cascade_and_live_same_answers_on_the_paged_engine(kv):
    S, ids = TS.setup(n=4)
    nz = TS.nudge(S.b, scale=50.0)
    c = runner.run(S, ids, nz, TS.opts("paged", kv), mode="cascade")
    lv = runner.run(S, ids, nz, TS.opts("paged", kv), mode="live")
    for q in ids:
        rc, rl = c["results"][q], lv["results"][q]
        assert (rc["fired"], rc["pred"], rc["correct"]) == (rl["fired"], rl["pred"], rl["correct"])
        assert c["records"][q]["off"]["token_ids"] == lv["records"][q]["off"]["token_ids"]
        assert c["records"][q]["nudge"]["token_ids"] == lv["records"][q]["nudge"]["token_ids"]
        # Algorithm 2's fire set: disagreement or no extractable answer
        off, nud = c["records"][q]["off"], c["records"][q]["nudge"]
        assert rc["fired"] == (off["pred"] is None or off["pred"] != nud["pred"])
        assert (c["records"][q]["on"] is not None) == rc["fired"]
    t = runner.timing(c)
    assert t["decode_tokens"] > 0 and set(t["per_pass"]) <= {"drafts", "fallback"}


def test_no_extractable_answer_fires():
    assert not A.agree(None, None) and not A.agree(None, "3") and A.agree("3", "3")


def test_deploy_policy_parks_and_readmits_without_changing_rows():
    """Single-row groups with ~230-token prompts at a budget that admits all six but cannot hold their growth: the
    policy parks the youngest rows and they are re-admitted; keyed RNG + greedy: every row equals the
    unconstrained run's."""
    S, ids = TS.setup(n=6, greedy=True, cap_off=24, lo=220, hi=240)
    grp = [[S.row(q, "off")] for q in ids]
    big = runner.decode_groups(S, grp, None, TS.opts("paged"))
    tight = TS.opts("paged", rows=6, admit_rows=6, kv_budget=6 * 256, kv_fail_token_rows=4000,
                    paged_pool_tokens=4000, admit_margin=0)
    got = runner.decode_groups(S, grp, None, tight)
    st = runner.decode_groups.last_stats
    assert {q: got[q][0]["token_ids"] for q in ids} == {q: big[q][0]["token_ids"] for q in ids}
    assert st["parks"] > 0 and st.get("deploy_youngest_parks", 0) > 0   # (re-admission here: the engine's own test)
    runner.decode_groups(S, grp, None, engines.replace(tight, park="longest", readmit="engine"))
    st2 = runner.decode_groups.last_stats
    assert st2.get("deploy_youngest_parks", 0) == 0


def test_fallback_order_longest_draft_first():
    S, ids = TS.setup(n=4)
    drafts = {q: [dict(n_gen=10 * i), dict(n_gen=3)] for i, q in enumerate(ids)}
    grp, pre = runner.fallback_groups(S, ids, drafts, TS.opts("paged"))
    assert pre and [g[0].group for g in grp] == list(reversed(ids))
    grp, pre = runner.fallback_groups(S, ids, drafts, TS.opts("padded"))
    assert not pre and [g[0].group for g in grp] == list(ids)


def test_support_matrix_refuses_loudly():
    for e in engines.ENGINES:
        for c in engines.KV_CACHES:
            engines.check_supported("qwen3", e, c)
    for c in engines.KV_CACHES:
        engines.check_supported("llama", "paged", c)
    engines.check_supported("llama", "padded", "bf16")
    for c in ("8bit", "rot4"):
        with pytest.raises(SystemExit, match="not supported"):
            engines.check_supported("llama", "padded", c)
    with pytest.raises(SystemExit, match="not supported"):
        engines.check_supported("qwen3.5", "paged", "bf16")
    with pytest.raises(SystemExit):
        engines.check_supported("qwen3", "paged", "4bit")


def test_sizing_uses_the_research_sizes_on_the_paper_machine():
    for (t, m, sch), rs in sizing.RESEARCH_SIZES.items():
        pl = sizing.plan(m, t, "paged", sch, 28 if m.startswith("qwen3") else 24, 8192, device_gib=16.0)
        assert pl["source"] == "research"
        for pn, (r, b) in rs.items():
            z = pl[pn]
            assert (z["max_rows"], z["admit_rows"], z["kv_budget"]) == (r, r, b)
            assert z["kv_fail_token_rows"] == z["paged_pool_tokens"] == b + 64 * r
    import sm_core as SC
    reg = SC.MODELS["qwen3-1.7b"]["decoder"]["main"]
    pd = sizing.plan("qwen3-1.7b", "gsm8k", "padded", "bf16", 28, 8192, registry_profile=reg, device_gib=16.0)
    assert pd["source"] == "registry" and pd["drafts"]["kv_budget"] == reg["kv_budget"]
    assert pd["drafts"]["max_rows"] == reg["max_rows"] and pd["drafts"]["admit_rows"] == reg["admit_rows"]
    assert sizing.plan("qwen3-1.7b", "gsm8k", "paged", "bf16", 28, 8192, device_gib=32.0)["source"] == "fit"
    assert sizing.plan("qwen3-1.7b", "gsm8k", "paged", "bf16", 28, 8192, rows=8, device_gib=16.0)["source"] == "fit"


def test_sizing_fits_the_line():
    pl = sizing.plan("qwen3-1.7b", "gsm8k", "paged", "bf16", 28, 8192, line_gib=9.0)
    assert (pl["drafts"]["max_rows"], pl["fallback"]["max_rows"]) == (48, 32)
    for pn in ("drafts", "fallback"):
        z = pl[pn]
        assert z["predicted_gib"] <= 9.0 and z["kv_budget"] % 500 == 0
        assert sizing.footprint("qwen3-1.7b", z["kv_budget"] + 500, z["max_rows"]) > 9.0
        assert z["paged_pool_tokens"] == z["kv_budget"] + 2 * z["max_rows"] * 32 == z["kv_fail_token_rows"]
    q8 = sizing.plan("qwen3-1.7b", "gsm8k", "paged", "kv8", 28, 8192, line_gib=9.0)
    assert q8["drafts"]["kv_budget"] > pl["drafts"]["kv_budget"] and q8["drafts"]["predicted_gib"] <= 9.0
    mc = sizing.plan("minicpm5-1b", "math500", "paged", "kv4rot", 24, 16384, line_gib=9.0)
    assert (mc["drafts"]["max_rows"], mc["fallback"]["max_rows"]) == (64, 32)
    pd = sizing.plan("qwen3-0.6b", "gsm8k", "padded", "bf16", 28, 8192, line_gib=9.0, registry_rows=(16, 2))
    assert pd["drafts"]["max_rows"] == 16 and pd["drafts"]["kv_fail_token_rows"] == pd["drafts"]["kv_budget"] + 2000
    ov = sizing.plan("qwen3-1.7b", "gsm8k", "paged", "bf16", 28, 8192, rows=8, kv_budget=4000, line_gib=9.0)
    assert ov["drafts"]["max_rows"] == ov["fallback"]["max_rows"] == 8 and ov["fallback"]["kv_budget"] == 4000
    with pytest.raises(SystemExit, match="no KV budget"):
        sizing.plan("qwen3-1.7b", "gsm8k", "paged", "bf16", 28, 8192, line_gib=4.0)
    assert 0 < sizing.mem_line() < sizing.device_memory_gib()


def test_kernel_selections_match_the_stamp_rules():
    import ds_paged_llama_g8 as PG8
    import ds_paged_q as QP
    for b, sel in kernels.QWEN3.items():
        assert QP.stamp_of(b, sel).split("-", 1)[1] == sel["stamp"].split("-", 1)[1]
        assert QP.nblk_for(sel, 100) == 16
    for b, sel in kernels.G8.items():
        assert PG8.g8_stamp(b, sel) == sel["stamp"]
    assert QP.nblk_for(kernels.QWEN3[8], 5000) == 32 and QP.nblk_for(kernels.G8[8], 9000) == 32
    before = (dict(QP.SELECTED), QP.qpaged_attention_selected)
    before_kv = QP.kernel_version
    with kernels.selected("llama"):
        assert set(QP.SELECTED) == {4, 8} and set(PG8.G8_SELECTED) == {4, 8}
        assert getattr(QP.qpaged_attention_selected, "_g8", False)
        assert QP.kernel_version("kv8") == kernels.G8[8]["stamp"]
        assert QP.kernel_version("kv4rot") == kernels.G8[4]["stamp"]
    assert (dict(QP.SELECTED), QP.qpaged_attention_selected) == before and not PG8.G8_SELECTED
    with kernels.selected("qwen3"):
        assert QP.kernel_version("kv8") == kernels.QWEN3[8]["stamp"]
        assert QP.kernel_version("kv4rot") == kernels.QWEN3[4]["stamp"]
    assert QP.kernel_version is before_kv


def test_zero_nudge_paged_equals_plain_second_sample():
    S, ids = TS.setup(n=3)
    z = dict(layer=1, alpha=1.0, vector=np.zeros(S.b.hidden_size, np.float32))
    g1 = runner.decode_groups(S, [[S.row(q, "nudge", z)] for q in ids], z, TS.opts("paged"))
    g0 = runner.decode_groups(S, [[S.row(q, "nudge", None)] for q in ids], None, TS.opts("paged"))
    for q in ids:
        assert g1[q][0]["token_ids"] == g0[q][0]["token_ids"]


def test_sampling_per_model_matches_the_paper():
    import sm_core as SC
    want = {"qwen3-1.7b": dict(off=(0.7, 0.8, 20), on=(0.6, 0.95, 20)),
            "qwen3-0.6b": dict(off=(0.7, 0.8, 20), on=(0.6, 0.95, 20)),
            "minicpm5-1b": dict(off=(0.7, 0.95, 0), on=(0.9, 0.95, 0))}       # top_k 0 = no top-k filtering
    for m, w in want.items():
        smp = SC.MODELS[m]["sampling"]
        for mode in ("off", "on"):
            assert (smp[mode]["temperature"], smp[mode]["top_p"], smp[mode]["top_k"]) == w[mode], (m, mode)
            assert not smp[mode].get("min_p") and not smp[mode].get("presence_penalty")
    from sand_steer.sand.runner import GEN_SEED
    assert GEN_SEED == 123 and SC.CAP_OFF == SC.CAP_ON == 8192
    from sand_steer.eval import math500
    assert (math500.CAP_OFF, math500.CAP_ON) == (8192, 16384)


def test_ladder_halves_merge_and_sum():
    from sand_steer.sand import pipeline
    S, ids = TS.setup(n=4, greedy=True)
    nz = TS.nudge(S.b, scale=5.0)
    one = runner.run(S, ids, nz, TS.opts("paged"), mode="cascade")
    two = pipeline.run_halves(S, ids, nz, TS.opts("paged"), "cascade")
    assert set(two["results"]) == set(ids)
    for q in ids:
        assert two["records"][q]["off"]["token_ids"] == one["records"][q]["off"]["token_ids"]
    assert {"drafts_h1", "drafts_h2"} <= set(two["stats"])
    t = runner.timing(two)
    assert t["decode_tokens"] == sum(int(v.get("decode_tokens", 0)) for v in two["stats"].values() if v)
