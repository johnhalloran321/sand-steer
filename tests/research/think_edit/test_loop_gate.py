"""CPU tests of the shared 800-token val loop gate (scripts/think/loop_gate.py) and its wiring into think_edit
(stage think_edit_gate): the gated generation loop against a per-row-deterministic stub of mlx_vlm's BatchGenerator
(no model), flagged-row accounting, the false-alarm confirm, the same-scorer rescoring of stored arms, test runs never
gated, and the sampling preflight. No weights are loaded."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ["SAND_TEST_ROOT"]
for p in ("think_edit", "think"):
    sys.path.insert(0, os.path.join(ROOT, "scripts", p))
sys.path.insert(0, os.path.join(ROOT, "tests", "think"))
mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)
import loop_gate as LG   # noqa: E402

STOP = 999


# ------------------------------------------------------------------------------------- stub BatchGenerator
def script(kind, k):
    """Per-row token stream: 'loop' repeats a 10-token cycle forever; 'long' is long and never repeats a 20-gram;
    'short' stops after 30 tokens; 'late' loops only after 900 tokens (not flagged at 800); 'eos800' loops and has
    exactly 800 content tokens followed by EOS (checked at 800: EOS arrives on the next step)."""
    if kind == "loop":
        return [(k * 7 + t % 10) % 500 for t in range(3000)]
    if kind == "long":
        return [(k * 13 + t * 7) % 997 + 1000 for t in range(1500)] + [STOP]
    if kind == "short":
        return list(range(1, 31)) + [STOP]
    if kind == "late":
        return [t + 2000 for t in range(900)] + [5, 6, 7] * 400 + [STOP]
    if kind == "eos800":
        return [(t % 10) + 3000 for t in range(800)] + [STOP]
    raise ValueError(kind)


class StubBG:
    """Continuous-batching stub with BatchGenerator's API (insert / has_work / next / remove / close); each row's
    tokens depend only on that row (per-row deterministic), so gated and ungated runs compare token by token."""
    removed = []

    def __init__(self, model, processor, sampler=None, max_tokens=8192, completion_batch_size=2, **kw):
        self.max_tokens, self.cb = max_tokens, completion_batch_size

    def insert(self, prompts, max_tokens, prompt_kwargs=None):
        self.rows = {u: dict(seq=script(p[0], u), pos=0) for u, p in enumerate(prompts)}
        self.queue = list(self.rows)
        self.active = []
        return list(self.rows)

    @property
    def has_work(self):
        return bool(self.queue or self.active)

    def next(self):
        while self.queue and len(self.active) < self.cb:
            self.active.append(self.queue.pop(0))
        out = []
        for u in list(self.active):
            r = self.rows[u]
            tok = r["seq"][r["pos"]]
            r["pos"] += 1
            fin = "stop" if tok == STOP else ("length" if r["pos"] >= self.max_tokens else None)
            out.append(SimpleNamespace(uid=u, token=tok, finish_reason=fin))
            if fin:
                self.active.remove(u)
        return [], out

    def remove(self, uid):
        StubBG.removed.append(uid)
        if uid in self.active:
            self.active.remove(uid)
            return True
        return False

    def close(self):
        pass


class Tok:
    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


def stub_backend():
    b = SimpleNamespace(name="mlx", mx=mx, prefill_batch_size=2, completion_batch_size=2, stop_tokens={STOP},
                        prefill_step_size=None, model=SimpleNamespace(), processor=None, tokenizer=Tok(),
                        _controls={})
    b.chat_tokens = lambda c: [c]
    b._prompt_kwargs = lambda p: {}
    b._clear_controls = lambda: None
    return b


KINDS = ["loop", "long", "short", "late", "loop", "short", "eos800"]


def run(at, monkeypatch, kinds=KINDS):
    from mlx_vlm.generate import ar
    monkeypatch.setattr(ar, "BatchGenerator", StubBG)
    StubBG.removed = []
    ev = []
    smp = SimpleNamespace(seed=0, temperature=0.0, top_p=1.0, top_k=0, max_new_tokens=2500)
    outs = LG.gated_generate(stub_backend(), kinds, smp, row_keys=[f"r{k}" for k in range(len(kinds))], at=at,
                             events=ev)
    return outs, ev, list(StubBG.removed)


def test_unflagged_rows_token_identical_and_flagged_rows_are_the_ungated_prefix(monkeypatch):
    base, ev0, rm0 = run(0, monkeypatch)
    gated, ev, rm = run(800, monkeypatch)
    assert ev0 == [] and rm0 == []
    flagged = [k for k, o in enumerate(gated) if o.finish_reason == LG.GATE_REASON]
    assert flagged == [0, 4, 6] and sorted(e["row"] for e in ev) == ["r0", "r4", "r6"] and len(rm) == 3
    for k in flagged:
        assert len(gated[k].token_ids) == 800 and gated[k].token_ids == base[k].token_ids[:800]
    for k in range(len(KINDS)):
        if k not in flagged:                    # parity: unflagged rows identical to the ungated run
            assert gated[k].token_ids == base[k].token_ids and gated[k].finish_reason == base[k].finish_reason
            assert gated[k].raw_text == base[k].raw_text
    assert base[3].finish_reason == "stop" and len(base[3].token_ids) > 800     # 'late' loop: not flagged at 800


def test_emulation_and_stored_rescoring_agree_with_the_online_gate(monkeypatch):
    """Same decision online (stub BatchGenerator), in the non-MLX emulation, and on stored ungated records,
    including the edge case of exactly 800 tokens followed by EOS (checked online)."""
    base, _, _ = run(0, monkeypatch)
    gated, _, _ = run(800, monkeypatch)
    online = [o.finish_reason == LG.GATE_REASON for o in gated]

    def orig(convs, smp, steering=None, row_keys=None, desc="", show_progress=False):
        return base
    em = LG.emulated_generate(orig, KINDS, None, row_keys=list(range(len(KINDS))), at=800)
    assert [o.finish_reason == LG.GATE_REASON for o in em] == online
    recs = {(f"r{k}", 0): dict(token_ids=o.token_ids, finish_reason=o.finish_reason, n_gen=len(o.token_ids))
            for k, o in enumerate(base)}
    keys = list(recs)
    fl = LG.emulate_flags(recs, keys, LG.gate_spec(800, 20, 3, 2))
    assert [k in fl for k in keys] == online
    assert LG.checked_at(800, "stop", 800) and not LG.checked_at(800, "length", 800) and LG.checked_at(801, "length", 800)


def test_flag_rule_matches_spec():
    cyc = [1, 2, 3, 4, 5] * 160                           # 800 tokens, period 5: last 20-gram occurs many times
    assert LG.flag(cyc, 800, 20, 3)
    rnd = list(np.random.default_rng(0).integers(0, 50000, 800))
    assert not LG.flag(rnd, 800, 20, 3)
    two = list(range(1000, 1760)) + list(range(1740, 1760)) * 2   # the tail 20-gram occurs exactly 3 times
    assert len(two) == 800 and LG.flag(two, 800, 20, 3) and not LG.flag(two, 800, 20, 4)
    assert LG.gate_spec(0, 20, 3, 2) is None
    assert LG.gate_spec(800, 20, 3, 2) == dict(at=800, n=20, min_repeats=3, confirm_max=2)
    for bad in ((10, 20, 3, 2), (800, 20, 1, 2), (800, 20, 3, -1)):
        with pytest.raises(ValueError):
            LG.gate_spec(*bad)


def test_gated_record_counts_full_cap():
    from steering.backends.base import GenerationOutput

    def fake_make_record(ctx, iid, sample, o, on, cap, derived_caps=()):
        hit = o.finish_reason == "length"
        return dict(id=iid, sample=sample, n_gen=len(o.token_ids), cap_hit=hit, loop=False, correct=not hit,
                    caps={"4096": dict(n_gen=len(o.token_ids), cap_hit=hit, loop=False, correct=not hit)})
    mk = LG.gated_record(fake_make_record)
    o = GenerationOutput("", "", None, 10, 800, LG.GATE_REASON, token_ids=[1] * 800)
    r = mk(None, "a", 0, o, False, 8192, (4096,))
    assert r["n_gen"] == 8192 and r["n_gen_real"] == 800 and r["loop"] and r["cap_hit"] and not r["correct"]
    assert r["loop_gate"] and r["finish_reason"] == LG.GATE_REASON
    assert r["caps"]["4096"] == dict(n_gen=4096, cap_hit=True, loop=True, correct=False)
    o2 = GenerationOutput("", "", None, 10, 30, "stop", token_ids=[1] * 30)
    assert mk(None, "b", 0, o2, False, 8192)["n_gen"] == 30


def test_rescore_records_same_scorer_with_confirm_rule():
    gate = LG.gate_spec(800, 20, 3, 2)
    loop = [7, 8, 9, 10] * 1000
    clean = list(range(5000, 5300))

    def rec(ids, fin, correct):
        return dict(token_ids=ids, finish_reason=fin, n_gen=len(ids), loop=fin == "length", cap_hit=fin == "length",
                    correct=correct, caps={"4096": dict(n_gen=min(len(ids), 4096), loop=False, cap_hit=False,
                                                        correct=correct)})
    for n_loop, confirmed in ((0, False), (2, True), (3, False)):
        recs = {(f"i{k}", 0): rec(loop[:4000], "stop", True) for k in range(n_loop)}
        recs.update({(f"c{k}", 0): rec(clean, "stop", True) for k in range(5)})
        keys = list(recs)
        out, info = LG.rescore_records(recs, keys, gate, 8192)
        assert info["flagged"] == n_loop and info["confirmed"] is confirmed and info["emulated"]
        for k in keys:
            if k[0].startswith("i") and not confirmed:
                assert out[k]["loop"] and out[k]["cap_hit"] and not out[k]["correct"] and out[k]["n_gen"] == 8192
                assert out[k]["n_gen_real"] == 800 and out[k]["n_gen_ungated"] == 4000
                assert out[k]["caps"]["4096"]["n_gen"] == 4096 and out[k]["caps"]["4096"]["loop"]
            else:
                assert out[k] is recs[k]                       # kept: the real ungated outcome
    with pytest.raises(ValueError):
        LG.rescore_records({("x", 0): dict(n_gen=900, finish_reason="stop")}, [("x", 0)], gate, 8192)


def test_merge_confirmed_and_loop_gate_context_restores():
    recs = {("a", 0): dict(loop_gate=True, n_gen=8192), ("b", 0): dict(n_gen=10)}
    out = LG.merge_confirmed(recs, {("a", 0): dict(n_gen=300, correct=True)}, [("a", 0)])
    assert out[("a", 0)] == dict(n_gen=300, correct=True, loop_gate_confirmed=True) and out[("b", 0)] is recs[("b", 0)]
    with pytest.raises(KeyError):
        LG.merge_confirmed(recs, {}, [("a", 0)])
    TSm = SimpleNamespace(make_record=lambda *a: "orig")

    class B:
        name = "fake"

        def generate(self, *a, **k):
            return "orig"
    b = B()
    with LG.loop_gate(b, TSm, 800, 20, 3, []):
        assert "generate" in b.__dict__ and TSm.make_record(None, "x", 0, SimpleNamespace(finish_reason="stop"),
                                                            False, 8, ()) == "orig"
        with pytest.raises(RuntimeError, match="nested"):
            with LG.loop_gate(b, TSm, 800, 20, 3, []):
                pass
    assert "generate" not in b.__dict__ and b.generate() == "orig" and TSm.make_record() == "orig"


# ------------------------------------------------------------------------------------- think_edit wiring (fake pair)
LOOP = [65, 66, 67, 68]


def _fake_cls():
    from fake_think_backend import FakeBackend

    class LoopFake(FakeBackend):
        """FakeBackend whose thinking-off rows in `loop_keys` loop to the cap ('length'); in a confirm run
        (desc '...__lgconfirm') they loop only if `confirm_loops`. Records the completion batch per call."""
        loop_keys = set()
        confirm_loops = False

        def generate(self, conversations, sampling, steering=None, row_keys=None, desc="", show_progress=False):
            self.seen.append((desc, getattr(self, "completion_batch_size", None), list(row_keys or [])))
            outs = super().generate(conversations, sampling, steering, row_keys, desc, show_progress)
            conf = "__lgconfirm" in desc
            for i, (k, o) in enumerate(zip(row_keys, outs)):
                if k in self.loop_keys and not self.enable_thinking and (self.confirm_loops or not conf):
                    ids = (LOOP * sampling.max_new_tokens)[:sampling.max_new_tokens]
                    outs[i] = o.__class__(text="", raw_text=self.tokenizer.decode(ids, False), reasoning=None,
                                          n_prompt_tokens=o.n_prompt_tokens, n_generated_tokens=len(ids),
                                          finish_reason="length", token_ids=ids)
            return outs
    return LoopFake


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    import think_steer as TS
    from fake_think_backend import FakeBackend, args_for, write_gsm8k
    tmp = str(tmp_path_factory.mktemp("pair"))
    write_gsm8k(os.path.join(tmp, "train.jsonl"), 40, offset=0)
    write_gsm8k(os.path.join(tmp, "test.jsonl"), 20, offset=1000)
    base = args_for(tmp)
    assert TS.main(base + ["--stages", "0,1", "--ignore-gate"], backend=FakeBackend()) == 0
    return tmp, base


def setup_te(pair, tag, extra=(), loop_keys=(), confirm_loops=False):
    import think_steer as TS
    import think_edit as TE
    import te_core as K
    tmp, base = pair
    a = TE.build_parser().parse_args(base + ["--te-out-root", os.path.join(tmp, "te"), "--te-tag", tag,
                                             "--loop-gate-at", "30", "--loop-gate-n", "5", "--ignore-gate",
                                             "--step", "e1"] + list(extra))
    src = TE.load_src(a)
    samp = TE.check_sampling(a, src)
    dst = TS.Ctx(a, src.cfg, TE.te_dir(a, src), src.items, src.splits)
    dst.sampling_preflight = samp
    os.makedirs(dst.out, exist_ok=True)
    fb = _fake_cls()()
    fb.seen, fb.completion_batch_size = [], 2
    fb.layers = [SimpleNamespace(mlp=SimpleNamespace(down_proj=SimpleNamespace())) for _ in range(fb.num_layers)]
    fb.loop_keys, fb.confirm_loops = set(loop_keys), confirm_loops
    b = TE.get_backend(dst, fb)
    led = K.Ledger(dst.p("e1", "ledger.jsonl"), tag=tag)
    return TE, TS, a, src, dst, b, led


ROW = dict(name="x", kind="const", layer=2, vec=np.zeros(64, np.float32), alpha=1.0)


def test_val_gate_flagged_accounting_and_unflagged_parity(pair, capsys):
    tmp, _ = pair
    TE, TS, a, src, dst, b, led = setup_te(pair, "off", ["--loop-gate-at", "0"])
    vids = dst.splits["val"]
    loopy = set(vids[:3])
    b.loop_keys = loopy
    ungated = TE.gen_arm(dst, b, led, "e1", "val", dict(ROW), gate=TE.loop_gate_cfg(a))
    import think_core as C
    assert TE.loop_gate_cfg(a) is None and isinstance(ungated, C.RecordStore)
    TE2, TS2, a2, src2, dst2, b2, led2 = setup_te(pair, "on", loop_keys=loopy)
    gate = TE2.loop_gate_cfg(a2)
    assert gate == dict(at=30, n=5, min_repeats=3, confirm_max=2)
    v = TE2.gen_arm(dst2, b2, led2, "e1", "val", dict(ROW), gate=gate)
    assert isinstance(v, LG.GatedView) and v.gate["flagged"] == 3 and not v.gate["confirmed"]
    cap = max(dst2.cfg["caps_off"])
    for i in vids:
        r, u = v.records[(i, 0)], ungated.records[(i, 0)]
        if i in loopy:
            assert r["loop_gate"] and r["loop"] and r["cap_hit"] and not r["correct"] and r["n_gen"] == cap
            assert r["n_gen_real"] == 30 and r["token_ids"] == u["token_ids"][:30]
            assert all(c["n_gen"] == int(k) and c["cap_hit"] and c["loop"] for k, c in r["caps"].items())
        else:
            assert {k: r[k] for k in ("token_ids", "correct", "n_gen", "cap_hit", "loop")} == \
                   {k: u[k] for k in ("token_ids", "correct", "n_gen", "cap_hit", "loop")}
    assert not any("__lgconfirm" in d for d, _, _ in b2.seen)                     # 3 > confirm_max: no confirm
    hdr = json.loads(open(v.path).readline())["header"]
    assert hdr["steering"]["loop_gate"] == dict(at=30, n=5, min_repeats=3)     # confirm_max: not in the arm spec
    s = TE2.gen_summary(dst2, v, "val")
    su = TE.gen_summary(dst, ungated, "val")
    assert s["loop_gate"]["flagged"] == 3 and s["cap_hit_rate"] == su["cap_hit_rate"]
    assert s["mean_gen_tokens"] == su["mean_gen_tokens"]                  # flagged rows count at the full cap
    out = capsys.readouterr().out
    assert "TE_LOOP_GATE e1 val x rows_flagged=3/8" in out and "confirm=no" in out
    # a gated / ungated mix of the same arm is refused on resume
    with pytest.raises(Exception, match="THINK_ARM_MISMATCH"):
        TE2.gen_arm(dst2, b2, led2, "e1", "val", dict(ROW), gate=None)


@pytest.mark.parametrize("confirm_loops", [False, True])
def test_false_alarm_confirm_reruns_flagged_rows_ungated_batch1(pair, capsys, confirm_loops):
    TE, TS, a, src, dst, b, led = setup_te(pair, f"conf{int(confirm_loops)}", confirm_loops=confirm_loops)
    vids = dst.splits["val"]
    b.loop_keys = set(vids[:2])
    gate = TE.loop_gate_cfg(a)
    v = TE.gen_arm(dst, b, led, "e1", "val", dict(ROW), gate=gate)
    assert v.gate["flagged"] == 2 and v.gate["confirmed"] and v.gate["confirm_loops"] == (2 if confirm_loops else 0)
    conf = [(d, cb, rk) for d, cb, rk in b.seen if "__lgconfirm" in d]
    assert conf and all(cb == 1 for _, cb, _ in conf) and sorted(sum((rk for _, _, rk in conf), [])) == sorted(vids[:2])
    cap = max(dst.cfg["caps_off"])
    for i in vids[:2]:
        r = v.records[(i, 0)]
        assert r["loop_gate_confirmed"] and not r.get("loop_gate")
        assert r["n_gen"] == (cap if confirm_loops else len(r["token_ids"])) and r["cap_hit"] is confirm_loops
    cpath = dst.p("gens", "val_e1_x__lgconfirm.jsonl")
    ch = json.loads(open(cpath).readline())["header"]
    assert ch["steering"]["loop_gate"] is None and ch["steering"]["confirm_of"] == "e1_x"
    assert "confirm=ungated rerun of 2 rows" in capsys.readouterr().out
    # resume: nothing is regenerated
    n = len(b.seen)
    v2 = TE.gen_arm(dst, b, led, "e1", "val", dict(ROW), gate=gate)
    assert len(b.seen) == n and v2.records == v.records


def test_test_and_final_runs_never_gated(pair):
    TE, TS, a, src, dst, b, led = setup_te(pair, "test")
    tids = dst.splits["test"]
    b.loop_keys = set(tids[:3])
    gate = TE.loop_gate_cfg(a)
    assert gate is not None
    with pytest.raises(SystemExit, match="only val"):
        TE.gen_arm(dst, b, led, "e1", "test", dict(ROW), gate=gate)
    res = TE.test_block(dst, src, b, led, "e1", dict(ROW), 7, lambda r: None)
    assert not any("__lgconfirm" in d for d, _, _ in b.seen)
    for f in os.listdir(dst.p("gens")):
        if f.startswith("test_"):
            h = json.loads(open(dst.p("gens", f)).readline())["header"]
            assert "loop_gate" not in h["steering"]
            for line in open(dst.p("gens", f)).readlines()[1:]:
                r = json.loads(line)
                assert "loop_gate" not in r and r["finish_reason"] != LG.GATE_REASON
                if r["id"] in b.loop_keys:
                    assert r["n_gen"] == max(dst.cfg["caps_off"]) and len(r["token_ids"]) == r["n_gen"]
    assert "loop_gate" not in res["summary"] and len(res["random"]) == a.n_random_test


def test_val_select_scores_base_with_the_same_rule(pair, monkeypatch, capsys):
    TE, TS, a, src, dst, b, led = setup_te(pair, "base")
    seen = []
    orig = LG.rescore_records

    def spy(records, keys, gate, cap):
        seen.append((len(keys), gate, cap))
        return orig(records, keys, gate, cap)
    monkeypatch.setattr(LG, "rescore_records", spy)
    pick, info, rows = TE.val_select(dst, src, b, led, "e1", [dict(ROW)])
    assert seen and seen[0][1] == TE.loop_gate_cfg(a) and seen[0][0] == len(dst.splits["val"])
    assert info["val_off"]["loop_gate"]["emulated"] and "TE_LOOP_GATE base val off" in capsys.readouterr().out
    assert rows[0]["val"]["loop_gate"]["flagged"] == 0
    # gate off: the base row is the plain summary (no loop_gate key)
    TE0, _, a0, src0, dst0, b0, led0 = setup_te(pair, "base0", ["--loop-gate-at", "0"])
    _, info0, rows0 = TE0.val_select(dst0, src0, b0, led0, "e1", [dict(ROW)])
    assert "loop_gate" not in info0["val_off"] and "loop_gate" not in rows0[0]["val"]


def test_gate_flags_enter_the_step_settings_hash(pair):
    import think_edit as TE
    import te_core as K
    tmp, base = pair
    h = [K.cfg_hash(TE.step_settings(TE.build_parser().parse_args(base + ["--step", "e1"] + x), "e1"))
         for x in ([], ["--loop-gate-at", "0"], ["--loop-gate-confirm-max", "1"])]
    assert len(set(h)) == 3


def test_sampling_preflight(pair, tmp_path):
    import shutil
    import think_edit as TE
    import think_steer as TS
    tmp, base = pair
    a = TE.build_parser().parse_args(base + ["--step", "e1", "--ignore-gate"])
    src = TE.load_src(a)
    info = TE.check_sampling(a, src)
    assert info["sampling_off"] == src.cfg["sampling"]["off"] and info["n_headers"] >= 2
    # a CLI sampling override differs from the pair: refused
    with pytest.raises((SystemExit, Exception)):
        TE.load_src(TE.build_parser().parse_args(base + ["--step", "e1", "--ignore-gate", "--temperature-off", "0.5"]))
    # a stored think_steer thinking-off arm generated with other sampling: refused loudly
    cp = str(tmp_path / "out")
    shutil.copytree(os.path.join(tmp, "out"), cp)
    b2 = [x if x != os.path.join(tmp, "out") else cp for x in base]
    a2 = TE.build_parser().parse_args(b2 + ["--step", "e1", "--ignore-gate"])
    src2 = TE.load_src(a2)
    vo = os.path.join(src2.out, "gens", "val_off.jsonl")
    lines = open(vo).read().split("\n")
    h = json.loads(lines[0])
    h["header"]["sampling"]["top_p"] = 0.5
    lines[0] = json.dumps(h)
    open(vo, "w").write("\n".join(lines))
    with pytest.raises(SystemExit, match="sampling-mismatch"):
        TE.check_sampling(a2, src2)
    # rev 6: a malformed ARM header fails loudly (in the copied pair only)
    lines[0] = json.dumps(dict(header=dict(arm="off")))
    open(vo, "w").write("\n".join(lines))
    with pytest.raises(SystemExit, match="malformed arm header"):
        TE.check_sampling(a2, src2)
    lines[0] = "{not json"
    open(vo, "w").write("\n".join(lines))
    with pytest.raises(SystemExit, match="no readable header"):
        TE.check_sampling(a2, src2)
    # non-arm .jsonl files in gens/ are ignored, not a failure (audit rev 3 nit 2)
    open(os.path.join(src.out, "gens", "some_log.jsonl"), "w").write(json.dumps(dict(event="x")) + "\n")
    open(os.path.join(src.out, "gens", "junk.jsonl"), "w").write("not json\n")
    assert TE.check_sampling(a, src)["n_headers"] == info["n_headers"]
    # the prefill after the backend attaches must equal think_steer's
    dst = TS.Ctx(a, src.cfg, TE.te_dir(a, src), src.items, src.splits)
    dst.sampling_preflight = dict(info, prefill=[1, 2])
    os.makedirs(dst.out, exist_ok=True)
    from fake_think_backend import FakeBackend
    with pytest.raises(SystemExit, match="prefill"):
        TE.get_backend(dst, FakeBackend())


def test_report_lists_gate_rows():
    import think_edit as TE
    g = dict(n_rows=150, flagged=2, flagged_rows=[["q1", 0], ["q2", 0]], confirmed=True, confirm_loops=1,
             emulated=False)
    gb = dict(n_rows=150, flagged=0, flagged_rows=[], confirmed=False, emulated=True)
    exps = dict(e1=dict(selection=dict(dim=dict(val_off=dict(loop_gate=gb))), val=dict(dim=[dict(name="a", val=dict(
        loop_gate=g))])), e4=None, e2=dict(selection=dict(val_off=dict(loop_gate=gb)), val=[dict(name="b", val={})]),
        e3=None)
    rows = TE.loop_gate_rows(exps)
    assert [(r["exp"], r["arm"], r["flagged"]) for r in rows] == [("E1", "base (thinking off)", 0), ("E1", "a", 2),
                                                                   ("E2", "base (thinking off)", 0)]


def test_gpu_check_row_picker_and_parser():
    import te_gate_gpu_check as G
    gate = LG.gate_spec(800, 20, 3, 2)
    recs = {(f"i{k}", 0): dict(token_ids=([1, 2, 3] * 400) if k % 3 == 0 else list(range(100)), finish_reason="stop")
            for k in range(9)}
    fl, cl = G.pick_rows(recs, [f"i{k}" for k in range(9)], gate, 4)
    assert fl == ["i0", "i3"] and cl == ["i1", "i2"]
    fl, cl = G.pick_rows(recs, [f"i{k}" for k in range(9)], gate, 8)
    assert fl == ["i0", "i3", "i6"] and len(cl) == 5


# ----------------------------------------------------- the REAL gated loop through think_steer.run_arm (reviewer 3)
class RunArmBG:
    """Stub BatchGenerator for gen_arm on an 'mlx'-named backend: a row loops (4-token cycle) iff its question number
    is in `loop_nums`, else answers and stops. Logs each instance's completion batch and prompts."""
    loop_nums, log, stop = set(), [], 201

    def __init__(self, model, processor, sampler=None, max_tokens=80, completion_batch_size=2, **kw):
        self.max_tokens, self.cb = max_tokens, completion_batch_size
        RunArmBG.log.append(dict(cb=completion_batch_size, prompts=None, removed=[]))

    def insert(self, prompts, max_tokens, prompt_kwargs=None):
        from fake_think_backend import FakeTok
        RunArmBG.log[-1]["prompts"] = [list(p) for p in prompts]
        self.rows = {}
        for u, p in enumerate(prompts):
            num = int(FakeTok().decode(p).split("#")[1].split(" ")[0])
            seq = LOOP * 1000 if num in RunArmBG.loop_nums else FakeTok().encode("The answer is \\boxed{3}.") + [self.stop]
            self.rows[u] = dict(seq=seq, pos=0)
        self.queue, self.active = list(self.rows), []
        return list(self.rows)

    has_work = StubBG.has_work
    close = StubBG.close

    def next(self):
        while self.queue and len(self.active) < self.cb:
            self.active.append(self.queue.pop(0))
        out = []
        for u in list(self.active):
            r = self.rows[u]
            tok = r["seq"][r["pos"]]
            r["pos"] += 1
            fin = "stop" if tok == self.stop else ("length" if r["pos"] >= self.max_tokens else None)
            out.append(SimpleNamespace(uid=u, token=tok, finish_reason=fin))
            if fin:
                self.active.remove(u)
        return [], out

    def remove(self, uid):
        RunArmBG.log[-1]["removed"].append(uid)
        if uid in self.active:
            self.active.remove(uid)
            return True
        return False


@pytest.mark.parametrize("n_loop", [2, 3])
def test_gen_arm_real_gated_loop_through_run_arm(pair, monkeypatch, n_loop):
    from mlx_vlm.generate import ar
    from fake_think_backend import FakeTok
    TE, TS, a, src, dst, b, led = setup_te(pair, f"mlxpath{n_loop}", ["--off-completion-batch-size", "3"])
    monkeypatch.setattr(ar, "BatchGenerator", RunArmBG)
    b.name, b.mx, b.prefill_batch_size, b.prefill_step_size = "mlx", mx, 2, None
    b.model, b.processor, b._prompt_kwargs = SimpleNamespace(), None, (lambda p: {})
    b._clear_controls = lambda: None
    b._control = lambda idx: SimpleNamespace(intervention=None, uid_to_key={})
    b.stop_tokens = set(getattr(b, "stop_tokens", None) or ()) | {RunArmBG.stop}
    vids = dst.splits["val"]
    loop_ids = vids[:n_loop]
    RunArmBG.loop_nums = {int(src.items[i]["question"].split("#")[1].split(" ")[0]) for i in loop_ids}
    RunArmBG.log = []
    v = TE.gen_arm(dst, b, led, "e1", "val", dict(ROW), gate=TE.loop_gate_cfg(a))
    gated_calls = [c for c in RunArmBG.log if c["prompts"] is not None]
    assert gated_calls and all(c["cb"] == min(3, len(c["prompts"])) for c in gated_calls)    # per-mode off batch
    off_suffix = FakeTok().encode("<think>\n\n</think>\n\n")                                 # prompt_mode(off)
    assert all(p[-len(off_suffix):] == off_suffix for c in gated_calls for p in c["prompts"])
    assert sum(len(c["removed"]) for c in gated_calls) == n_loop and v.gate["flagged"] == n_loop
    cap = max(dst.cfg["caps_off"])
    for i in vids:
        r = v.records[(i, 0)]
        if i in loop_ids and n_loop > 2:
            assert r["loop_gate"] and r["n_gen"] == cap and r["n_gen_real"] == 30 and not r["correct"]
        elif i in loop_ids:                  # confirmed through the backend's own ungated generate, batch 1
            assert r["loop_gate_confirmed"] and not r.get("loop_gate")
        else:
            assert not r.get("loop_gate") and r["finish_reason"] == "stop"
    conf = [x for x in b.seen if "__lgconfirm" in x[0]]
    assert (len(conf) > 0 and all(cb == 1 for _, cb, _ in conf)) if n_loop <= 2 else not conf
    assert b.completion_batch_size == 2 and "generate" not in b.__dict__                   # restored


def test_e2_reused_arm_rescored(pair, tmp_path):
    import think_edit as TE
    import think_core as C
    TE_, TS, a, src, dst, b, led = setup_te(pair, "reuse")
    vids = src.splits["val"]
    gate = TE.loop_gate_cfg(a)
    cap = max(src.cfg["caps_off"])
    for n_loop, flagged_scored in ((0, False), (2, False), (3, True)):
        pth = str(tmp_path / f"val_reused{n_loop}.jsonl")
        with open(pth, "w") as f:
            f.write(json.dumps({"header": {"steering": {"type": "const"}}}) + "\n")
            for k, i in enumerate(vids):
                loop = k < n_loop
                ids = (LOOP * 20)[:cap] if loop else [5, 6, 7]
                f.write(json.dumps(dict(id=i, sample=0, token_ids=ids, finish_reason="length" if loop else "stop",
                                        n_gen=len(ids), loop=loop, cap_hit=loop, correct=not loop, answer_text="x",
                                        n_think=0, n_answer=1, extract="boxed", caps={})) + "\n")
        stv = TE.ROStore(pth)
        view = TE.reused_view(src, stv, gate, f"r{n_loop}")
        assert view.gate["flagged"] == n_loop and view.gate["emulated"]
        assert view.gate["confirmed"] is (n_loop in (1, 2))
        s = TE.gen_summary(src, view, "val")
        assert s["loop_gate"]["flagged"] == n_loop
        for k, i in enumerate(vids[:n_loop]):
            assert bool(view.records[(i, 0)].get("loop_gate")) is flagged_scored
        assert TE.reused_view(src, stv, None, "x") is stv
        assert s["acc"] == C.summarize(stv.records, vids, 1)["acc"]      # loops were already wrong + capped here


def test_pdhg_port_matches_highs_and_barry_selection():
    """Barry's PDHG (ported to numpy) reaches the HiGHS optimum of the same LP on a small problem; the Barry column
    selection keeps <= k columns ranked by |v| * std, and re-solves with L1 cost 1e-3."""
    import te_core as K
    r = np.random.default_rng(1)
    Ad = np.abs(r.standard_normal((80, 40))) * 0.5 + r.standard_normal((80, 40)) * 0.2
    Aa = r.standard_normal((60, 40)) * 0.3
    for eps in (0.1, 1.0):
        v, i = K.solve_lp(Ad, Aa, 1.0, eps, 10.0)
        w, j = K.pdhg(Ad, Aa, 1.0, eps, 10.0, iters=20000)
        assert abs(j["objective"] - i["objective"]) <= 2e-3 * i["objective"]
    vb, ib = K.lp_fit_barry(Ad, Aa, 1.0, 1.0, 10.0, k=8)
    assert vb is not None and (np.abs(vb) > 0).sum() <= 8 and set(ib["columns"]) <= set(range(40))
    sc = np.concatenate([Ad, Aa]).std(0)
    top = set(np.argsort(-(np.abs(K.pdhg(Ad, Aa, 1.0, 1.0, 10.0, cost=1.0)[0]) * sc))[:8].tolist())
    assert set(ib["columns"]) <= top and ib["stage2"]["div_satisfied"] >= 0.9
    import think_edit as TE
    X = r.standard_normal((5000, 7)).astype(np.float32)
    assert np.allclose(TE.col_std(X), X.astype(np.float64).std(0), rtol=1e-6)


def test_barry_vmax_is_relative_to_delta_and_counted():
    """rev 6 (audit must-fix): Barry's |v| <= 10 at delta ~ 1 is ported as v_max = 10 x delta; columns at the bound
    are counted per solve."""
    import te_core as K
    r = np.random.default_rng(2)
    Ad = np.abs(r.standard_normal((60, 20))) * 0.01           # tiny activations: v must be large to reach delta
    Aa = r.standard_normal((40, 20)) * 0.001
    v1, i1 = K.pdhg(Ad, Aa, 1.0, 1.0, 10.0, v_max=10.0, iters=4000)
    assert i1["v_max"] == 10.0 and i1["n_at_vmax"] >= 1 and np.abs(v1).max() <= 10.0 + 1e-5
    vb, ib = K.lp_fit_barry(Ad * 50, Aa * 50, 50.0, 50.0, 10.0, k=8, iters=4000)   # delta 50 -> v_max 500
    assert ib["stage1"]["v_max"] == 500.0 and ib["stage2"]["v_max"] == 500.0
    import think_edit as TE
    a = TE.build_parser().parse_args(["--step", "e1", "--model", "qwen3-1.7b", "--task", "gsm8k", "--fit-data", "x",
                                      "--test-data", "y"])
    assert TE.barry_key(a)["v_max_x_delta"] == 10.0 and "v_max" not in TE.barry_key(a)
    S = SimpleNamespace(sel=dict(div=np.array([True, False, True])))
    assert TE.labelled_rows(S).tolist() == [0, 1, 2]
    S.sel["labelled"] = np.array([True, False, True])
    assert TE.labelled_rows(S).tolist() == [0, 2]
