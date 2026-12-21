"""SAND on a tiny random-weight Qwen3 (MLX CPU, fp32): zero nudge == unsteered bit-exact, cascade vs live give the same
answers on the same samples (keyed RNG) and their accounting follows Eq. casc / the live accounting, the optimized engines'
CPU paths (paged reference attention, 8-bit KV) run, and a live chat turn routes as Algorithm 1."""
import numpy as np
import pytest

import _tiny_sand as TS
from sand_steer import artifacts
from sand_steer.sand import accounting as A
from sand_steer.sand import runner


def test_zero_nudge_equals_plain_second_sample_bit_exact():
    S, ids = TS.setup(n=3)
    z = dict(layer=1, alpha=1.0, vector=np.zeros(S.b.hidden_size, np.float32))
    g1 = runner.decode_groups(S, [[S.row(q, "nudge", z)] for q in ids], z, TS.opts())
    g0 = runner.decode_groups(S, [[S.row(q, "nudge", None)] for q in ids], None, TS.opts())
    for q in ids:
        assert g1[q][0]["token_ids"] == g0[q][0]["token_ids"]


def test_nudge_changes_tokens():
    S, ids = TS.setup(n=3, greedy=True)
    nz = TS.nudge(S.b, scale=50.0)
    g1 = runner.decode_groups(S, [[S.row(q, "nudge", nz)] for q in ids], nz, TS.opts())
    g0 = runner.decode_groups(S, [[S.row(q, "nudge", None)] for q in ids], None, TS.opts())
    assert any(g1[q][0]["token_ids"] != g0[q][0]["token_ids"] for q in ids)


@pytest.mark.parametrize("scale", [0.0, 50.0])
def test_cascade_and_live_same_answers_and_accounting(scale):
    S, ids = TS.setup(n=4)
    nz = TS.nudge(S.b, scale=scale) if scale else dict(layer=1, alpha=0.0, vector=np.zeros(S.b.hidden_size, np.float32))
    c = runner.run(S, ids, nz, TS.opts(), mode="cascade")
    lv = runner.run(S, ids, nz, TS.opts(), mode="live")
    for q in ids:
        rc, rl = c["results"][q], lv["results"][q]
        assert rc["fired"] == rl["fired"]
        assert rc["pred"] == rl["pred"] and rc["correct"] == rl["correct"]
        assert c["records"][q]["off"]["token_ids"] == lv["records"][q]["off"]["token_ids"]
        assert c["records"][q]["nudge"]["token_ids"] == lv["records"][q]["nudge"]["token_ids"]
        off, nud = c["records"][q]["off"], c["records"][q]["nudge"]
        a = A.agree(off["pred"], nud["pred"])
        on_n = c["records"][q]["on"]["n_gen"] if c["records"][q]["on"] is not None else None
        # Eq. casc from the cascade's own rows
        want = dict(tokens=off["n_gen"] + nud["n_gen"] + (0 if a else on_n),
                    steps=max(off["n_gen"], nud["n_gen"]) + (0 if a else on_n))
        assert rc["casc"] == want
        if not a:      # fired: the live thinking-on row is the full row (same keyed draws)
            assert lv["records"][q]["on"]["token_ids"] == c["records"][q]["on"]["token_ids"]
            assert rl["live"] == A.live(off["n_gen"], nud["n_gen"], on_n, False)
        else:          # agreed: thinking-on was halted when both drafts had finished
            n_d = max(off["n_gen"], nud["n_gen"])
            assert lv["records"][q]["on"]["n_gen"] <= n_d + 1
            assert rl["live"]["tokens"] == off["n_gen"] + nud["n_gen"] + min(lv["records"][q]["on"]["n_gen"], n_d)
    s = runner.summarize(c, ids, n_boot=200)
    assert 0.0 <= s["fire_rate"] <= 1.0


def test_identical_drafts_agree_and_never_think():
    # greedy, zero nudge: both drafts are the same greedy row -> they agree unless no answer was extracted
    S, ids = TS.setup(n=4, greedy=True)
    z = dict(layer=1, alpha=0.0, vector=np.zeros(S.b.hidden_size, np.float32))
    c = runner.run(S, ids, z, TS.opts(), mode="cascade")
    for q in ids:
        r = c["results"][q]
        assert r["fired"] == (c["records"][q]["off"]["pred"] is None)


@pytest.mark.parametrize("engine,kv", [("paged", "bf16"), ("padded", "8bit")])
def test_optimized_engines_run_on_cpu(engine, kv):
    S, ids = TS.setup(n=3, greedy=True)
    nz = TS.nudge(S.b, scale=5.0)
    base = runner.run(S, ids, nz, TS.opts("padded"), mode="cascade")
    got = runner.run(S, ids, nz, TS.opts(engine, kv), mode="cascade")
    if engine == "paged":   # paged bf16 (CPU reference attention): equal greedy tokens up to fp re-association
        same = sum(got["records"][q]["off"]["token_ids"] == base["records"][q]["off"]["token_ids"] for q in ids)
        assert same >= len(ids) - 1
        assert got["stats"]["drafts"].get("paged") == 1 and got["stats"]["drafts"]["kernel"] == "ref"
    assert set(got["results"]) == set(ids)
    if kv == "8bit":        # padded 8-bit: built inside kv_applied with ds_kv8.cap_prefill (prefill chunks counted)
        assert got["stats"]["drafts"].get("ds_prefill_chunks", 0) >= 1


def test_paged_8bit_runs_on_cpu():
    """The quantized paged pool (CPU reference attention) really runs and writes 8-bit KV; its greedy drafts match the
    padded 8-bit engine's (same quantizer) on most questions."""
    S, ids = TS.setup(n=3, greedy=True)
    nz = TS.nudge(S.b, scale=5.0)
    got = runner.run(S, ids, nz, TS.opts("paged", "8bit"), mode="cascade")
    st = got["stats"]["drafts"]
    assert st.get("qpaged") == "kv8" and st.get("qpaged_quant_writes", 0) > 0 and st.get("paged_leak_blocks") == 0
    ref = runner.run(S, ids, nz, TS.opts("padded", "8bit"), mode="cascade")
    same = sum(got["records"][q]["off"]["token_ids"] == ref["records"][q]["off"]["token_ids"] for q in ids)
    assert same >= len(ids) - 1


def test_artifact_roundtrip(tmp_path):
    v = np.arange(8, dtype=np.float32)
    man = artifacts.save_nudge(str(tmp_path / "a"), v, "qwen3-1.7b", "repo/x", 11, "raw", 1.0, dict(s=1), "test")
    got = artifacts.load_nudge(str(tmp_path / "a"), "qwen3-1.7b")
    assert np.array_equal(got["vector"], v) and got["run_key"] == man["run_key"] and got["alpha"] == 1.0
    with pytest.raises(SystemExit):
        artifacts.load_nudge(str(tmp_path / "a"), "qwen3-0.6b")


def test_chat_session_sand_fixed_and_routes():
    from sand_steer.chat.session import ChatSession
    S, ids = TS.setup(n=1, greedy=True)

    def render_conv(msgs, thinking):
        ids_ = [1 + (ord(c) % 50) for c in "".join(m["content"] for m in msgs)][-20:]
        return ids_ + ([TS.OPEN] if thinking else [TS.OPEN, TS.END, 22])
    z = dict(layer=1, alpha=0.0, vector=np.zeros(S.b.hidden_size, np.float32))
    sess = ChatSession(S, render_conv, True, z, TS.opts(), append_suffix=False)
    r = sess.ask("2+3?")
    assert r["route"] in ("agree", "think") and len(sess.history) == 2
    with pytest.raises(AttributeError):
        sess.sand = False
    plain = ChatSession(S, render_conv, False, None, TS.opts(), append_suffix=False)
    assert plain.ask("hi")["route"] == "plain-off"
