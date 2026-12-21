"""End-to-end CPU test of scripts/sand_models/sand_models.py (step0 -> fit -> val -> select -> test -> report ->
aggregate, the step-0 stop, smoke, resume, refusals, preflight on a fake snapshot, gpu_check and refcheck code paths)
on a FAKE pair directory with a tiny random-weight mlx_vlm Qwen3 (MLX CPU; no real model, no GPU). The model load is
replaced by the tiny backend and the stage's sizes (layers, splits, caps, grid) are shrunk; every other path is
production code. The fit labels are set by rewriting the stored fit base rows (a random tiny model never closes a think
block): a TEST FIXTURE only."""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pytest

import _tiny as TT            # noqa: E402  (paths, CPU)
from _tiny import mx          # noqa: E402
import sm_core as SC          # noqa: E402
import sand_models as SG      # noqa: E402
import think_core as C        # noqa: E402
import tasks as T             # noqa: E402

NAME = "tiny-qwen3"
TINY = dict(family="qwen3", repo="tiny/qwen3", upstream="tiny", n_layers=4, hidden=32, kv_heads=2, head_dim=8, vocab=64,
            tie=True, sampling=SC.MODELS["qwen3-4b-8bit"]["sampling"], extra_stop_ids=[TT.EOS], stop_ids=[TT.EOS],
            ids={"<|im_end|>": TT.EOS, "<|endoftext|>": 62, "<think>": TT.OPEN, "</think>": TT.END},
            off_suffix="", on_suffix="", on_prompt_opens=False, weights_bytes=1234, weights_gb=0.01,
            decoder=dict(main=dict(max_rows=40, admit_rows=40, kv_budget=10 ** 7, kv_fail_token_rows=2 * 10 ** 7),
                         retry=dict(max_rows=20, admit_rows=20, kv_budget=10 ** 7, kv_fail_token_rows=2 * 10 ** 7)))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    d = tmp_path
    data = d / "data"
    data.mkdir()
    for name, n in (("train", 14), ("test", 6)):
        with open(data / f"{name}.jsonl", "w") as f:
            for i in range(n):
                f.write(json.dumps(dict(question=f"Q{name}{i} what is {i}+1?", answer=f"x #### {i + 1}")) + "\n")
    fit = T.load_items("gsm8k", str(data / "train.jsonl"), "fitval")
    tst = T.load_items("gsm8k", str(data / "test.jsonl"), "test")
    pair = d / "pair"
    pair.mkdir()
    cfg = dict(task="gsm8k", gen_seed=123, prompt_suffix="Please reason.", loop=dict(n=20, window=4096, min_repeats=4),
               data_sha1=dict(fit=T.file_sha1(str(data / "train.jsonl")), test=T.file_sha1(str(data / "test.jsonl"))),
               sampling=dict(off=dict(SC.MODELS["qwen3-4b-8bit"]["sampling"]["off"]),
                             on=dict(SC.MODELS["qwen3-4b-8bit"]["sampling"]["on"])))
    (pair / "config.json").write_text(json.dumps(cfg))
    splits = dict(fit=[it["id"] for it in fit[:8]], val=[it["id"] for it in fit[8:12]],
                  test=[it["id"] for it in tst[:4]])
    (pair / "splits.json").write_text(json.dumps(splits))
    monkeypatch.setitem(SC.MODELS, NAME, TINY)
    for k, v in dict(ORDER=(NAME,), REF_LAYERS=(1, 3), REF_N_LAYERS=4, STRENGTHS=("raw", 0.2), CAP_OFF=20, CAP_ON=24,
                     SPLIT_N=dict(fit=8, val=4, test=4), GATE=dict(at=12, n=4, min_repeats=3),
                     CAP_RATE_MAX=1.0, CLOSED_MIN=0.0, PROBE_ITEMS=2).items():   # a random toy never closes a block
        monkeypatch.setattr(SC, k, v)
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
            self._check_stop_file([TT.EOS])
        return self.b
    monkeypatch.setattr(SG.St, "load", load)
    monkeypatch.setattr(SG, "make_renderer", lambda repo: backend())
    monkeypatch.setattr(SG, "model_key", lambda repo: dict(repo=repo, tiny=True))
    return dict(d=d, pair=str(pair), data=data, splits=splits, out=str(d / "out"), smoke=str(d / "smoke"))


def args(e, step, extra=(), model=NAME):
    return ["--step", step, "--model", model, "--out-root", e["out"], "--smoke-out-root", e["smoke"],
            "--pair-dir", e["pair"], "--fit-data", str(e["data"] / "train.jsonl"),
            "--test-data", str(e["data"] / "test.jsonl"), "--n-boot", "200", "--min-hard", "2",
            "--step0-margin", "-1", "--gc-speed-tokens", "8", "--gc-tokens", "10"] + list(extra)


def rewrite_fit_labels(e, out_root):
    """TEST FIXTURE: closed think blocks on every fit thinking-on row (the model opens <think> itself, Qwen3 style);
    the first 3 fit items become hard."""
    gd = os.path.join(out_root, NAME, "gsm8k", "gens")
    for kind in ("on", "off"):
        [f] = [x for x in os.listdir(gd) if x.startswith(f"fit_base_{kind}_") and x.endswith(".jsonl")]
        p = os.path.join(gd, f)
        lines = open(p).read().splitlines()
        out = [lines[0]]
        for line in (l for l in lines[1:] if l.strip()):
            r = json.loads(line)
            if kind == "on":
                r["recs"]["on"].update(token_ids=[TT.OPEN, 5, 6, TT.END, TT.NL2, 3], n_gen=6, think_closed=True,
                                       correct=True, cap_hit=False, loop=False)
            else:
                r["recs"]["off"]["correct"] = r["id"] not in e["splits"]["fit"][:3]
            out.append(json.dumps(r))
        open(p, "w").write("\n".join(out) + "\n")


def test_full_pipeline_resume_refusals_and_aggregate(env, monkeypatch, capsys):
    e = env
    monkeypatch.setattr(SG, "select_src", lambda: "fixed")       # rev 12: the test swaps selection functions below
    out = os.path.join(e["out"], NAME, "gsm8k")
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "fit"))                          # step0 has not run
    assert SG.main(args(e, "step0")) == 0
    s0 = json.load(open(os.path.join(out, "step0.json")))
    assert s0["cont"] and {"off_acc", "on_acc", "gap", "lo", "hi"} <= set(s0)
    # fit: base fit rows first (decoded here), then the labels are rewritten and the capture is redone
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "fit"))                          # random tiny model: no hard items
    rewrite_fit_labels(e, e["out"])
    assert SG.main(args(e, "fit")) == 0
    cap = json.load(open(os.path.join(out, "capture.json")))
    assert cap["classes"]["H"] == 3 and len(cap["hard_ids"]) == 3 and cap["layers"] == [1, 3]
    z = np.load(os.path.join(out, "vectors.npz"))
    assert sorted(z.files) == ["v_hard_L1", "v_hard_L3"]
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "select"))                       # val grid not stored: a CPU step never decodes
    assert SG.main(args(e, "val")) == 0
    import sm_mlx as SM
    with monkeypatch.context() as m:                     # resume: nothing left to decode
        m.setattr(SM.SandEngine, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("decoded")))
        assert SG.main(args(e, "val")) == 0
        assert SG.main(args(e, "select")) == 0
    v = json.load(open(os.path.join(out, "val.json")))
    assert len(v["nudge"]) == 4 and len(v["sand"]) == 4 and v["plain"]["name"] == "SAND(plain, v=0)"
    gd = os.path.join(out, "gens")
    [gf] = [x for x in os.listdir(gd) if x.startswith("val_grid_") and x.endswith(".jsonl")]
    rr = [json.loads(l) for l in open(os.path.join(gd, gf)).read().splitlines()[1:] if l.strip()]
    assert all(len(r["recs"]) == 5 and r["recs"]["plain"]["stream"] == "nudge" for r in rr)   # 4 configs + plain
    assert all(rec["stream"] == "nudge" for r in rr for rec in r["recs"].values())
    # base rows are decoded once: val base stores are the step0 stores
    assert len([x for x in os.listdir(gd) if x.startswith("val_base_") and x.endswith(".jsonl")]) == 2
    # force a SAND pick with no nudge pick (FALLBACK label) to exercise test / report
    with monkeypatch.context() as m:
        m.setattr(SC, "select_sand", lambda rows, base, plain: rows[0])
        m.setattr(SC, "select_nudge", lambda rows, base: None)
        assert SG.main(args(e, "select")) == 0
    v = json.load(open(os.path.join(out, "val.json")))
    assert v["picks"]["nudge"] is None and v["picks"]["sand"] == "n|L1|raw" and v["picks"]["sand_label"].startswith(
        "FALLBACK")
    assert glob.glob(os.path.join(out, "val.*.json"))                 # the older selection was archived
    assert SG.main(args(e, "test")) == 0
    assert SG.main(args(e, "report")) == 0
    rep = json.load(open(os.path.join(out, "sand_models.json")))
    names = [r["name"] for r in rep["headline"]]
    assert names[:2] == ["thinking-off", "thinking-on (cap 8192)"]
    assert "nudge alone n|L1|raw" in names and "SAND(n|L1|raw)" in names and "SAND(plain, v=0)" in names
    for r in rep["headline"]:
        assert "steps" in r and r["steps"]["mean"] is not None
    sand = [r for r in rep["headline"] if r["name"] == "SAND(n|L1|raw)"][0]
    assert "FALLBACK" in sand["note"] and sand["lo"] is not None
    md = open(os.path.join(out, "summary.md")).read()
    assert "SAND(plain, v=0)" in md and "random" not in md.replace("No random baselines", "")
    assert SG.main(args(e, "aggregate")) == 0
    agg = json.load(open(os.path.join(e["out"], "aggregate.json")))
    assert agg["models"][NAME]["status"] == "reported"


def test_step0_stop(env, capsys):
    e = env
    a = [x for x in args(e, "step0")]
    a[a.index("--step0-margin") + 1] = "0.5"
    assert SG.main(a) == 0
    assert "SANDM_STOP tiny-qwen3 step0" in capsys.readouterr().out
    out = os.path.join(e["out"], NAME, "gsm8k")
    assert json.load(open(os.path.join(out, "step0.json")))["cont"] is False
    b = [x for x in args(e, "fit")]
    b[b.index("--step0-margin") + 1] = "0.5"
    with pytest.raises(SC.SandFail) as ei:
        SG.main(b)
    assert "step0 said stop" in str(ei.value)
    assert SG.main(b[:1] + ["aggregate"] + b[2:]) == 0
    agg = json.load(open(os.path.join(e["out"], "aggregate.json")))
    assert agg["models"][NAME]["status"].startswith("SANDM_STOP")


def test_smoke_runs_every_step_on_its_own_root(env, monkeypatch):
    e = env
    orig = SG.step_fit_smoke              # rev 27: smoke's fit is step_fit_smoke (thinking-on on every smoke question)

    def fit_with_fixture(S):
        SG.base_both(S, "fit")
        rewrite_fit_labels(e, e["smoke"])
        return orig(S)
    monkeypatch.setattr(SG, "step_fit_smoke", fit_with_fixture)
    a = args(e, "smoke", ["--smoke-items", "3"])
    a[a.index("--step0-margin") + 1] = "0.9"                 # smoke records step0 but never gates on it
    assert SG.main(a) == 0
    so = os.path.join(e["smoke"], NAME, "gsm8k")
    assert os.path.exists(os.path.join(so, "summary.md")) and not os.path.exists(os.path.join(e["out"], NAME))
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "step0", ["--smoke-items", "3"]))      # --smoke-items is for the smoke step only


def test_preflight_on_fake_snapshot(env, monkeypatch, tmp_path):
    e = env
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text(json.dumps(dict(model_type="qwen3", num_hidden_layers=4, hidden_size=32,
                                                      num_key_value_heads=2, head_dim=8, vocab_size=64,
                                                      tie_word_embeddings=True, eos_token_id=TT.EOS)))
    (snap / "tokenizer.json").write_text(json.dumps(dict(added_tokens=[dict(id=i, content=t) for t, i in
                                                                       TINY["ids"].items()], model=dict(vocab={}))))
    tpl = ("{%- if enable_thinking is defined and enable_thinking is false %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}"
           "\n    {%- endif %}")
    (snap / "tokenizer_config.json").write_text(json.dumps(dict(eos_token="<|im_end|>", chat_template=tpl)))
    (snap / "model.safetensors").write_bytes(b"\0" * 1234)
    monkeypatch.setattr(SG, "snapshot_dir", lambda repo: str(snap))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    a = args(e, "preflight")
    # the fake pair's suffix / split sizes differ from the real ones: preflight must name exactly those checks
    with pytest.raises(SC.SandFail):
        SG.main(a)
    f = json.load(open(os.path.join(e["out"], NAME, "gsm8k", "facts.json")))
    bad = sorted(k for k, c in f["checks"].items() if not c["ok"])
    assert bad == ["prompt suffix", "splits 500/150/300"], bad
    assert f["checks"]["template rendered: thinking-off / thinking-on end with the verified suffixes"]["ok"]
    assert f["checks"]["weights bytes (all *.safetensors)"]["ok"]


@pytest.mark.parametrize("variant", ["opt_in", "opt_out", "llama_opt_out"])
def test_rev24_preflight_renders_both_template_forms(env, monkeypatch, tmp_path, variant):
    """rev 24 (live failure 2026-12-07 20:12): an opt-IN template (Qwen3.5-0.8B / 2B) passes the preflight like an
    opt-OUT one (Qwen3.5-4B, MiniCPM5); MiniCPM5's llama facts (model_type, architectures, no auto_map, bf16, eos list,
    tokenizer eos </s>) are checked."""
    e = env
    llama = variant.startswith("llama")
    entry = dict(TINY, off_suffix="<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 on_suffix="<|im_start|>assistant\n<think>\n", on_prompt_opens=True)
    if llama:
        entry.update(family="llama", stop_ids=sorted([1, TT.EOS]), extra_stop_ids=sorted([1, TT.EOS]))
    monkeypatch.setitem(SC.MODELS, NAME, entry)
    snap = tmp_path / "snap"
    snap.mkdir()
    cfg = dict(model_type="llama" if llama else "qwen3", num_hidden_layers=4, hidden_size=32, num_key_value_heads=2,
               head_dim=8, vocab_size=64, tie_word_embeddings=True, eos_token_id=sorted([1, TT.EOS]) if llama else TT.EOS)
    if llama:
        cfg.update(architectures=["LlamaForCausalLM"], torch_dtype="bfloat16")
    (snap / "config.json").write_text(json.dumps(cfg))
    (snap / "tokenizer.json").write_text(json.dumps(dict(added_tokens=[dict(id=i, content=t) for t, i in
                                                                       TINY["ids"].items()], model=dict(vocab={}))))
    sw = "true" if variant == "opt_in" else "false"
    first, second = ("'<think>\\n'", "'<think>\\n\\n</think>\\n\\n'") if sw == "true" else \
        ("'<think>\\n\\n</think>\\n\\n'", "'<think>\\n'")
    tpl = ("{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
           "{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}"
           f"{{%- if enable_thinking is defined and enable_thinking is {sw} %}}{{{{- {first} }}}}"
           f"{{%- else %}}{{{{- {second} }}}}{{%- endif %}}{{%- endif %}}")
    (snap / "tokenizer_config.json").write_text(json.dumps(dict(eos_token="</s>" if llama else "<|im_end|>",
                                                                chat_template=tpl)))
    (snap / "model.safetensors").write_bytes(b"\0" * 1234)
    monkeypatch.setattr(SG, "snapshot_dir", lambda repo: str(snap))
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "preflight"))
    f = json.load(open(os.path.join(e["out"], NAME, "gsm8k", "facts.json")))
    bad = sorted(k for k, c in f["checks"].items() if not c["ok"])
    assert bad == ["prompt suffix", "splits 500/150/300"], (variant, bad)
    if llama:
        assert f["checks"]["no auto_map (no custom code)"]["ok"] and f["checks"]["architectures"]["ok"]


def test_rekeyed_base_store_refuses_without_allow_rekey(env, monkeypatch):
    """review rev 1 #4: a decode-code change re-keys the base stores; the stage refuses to re-decode them silently."""
    e = env
    assert SG.main(args(e, "step0")) == 0
    monkeypatch.setattr(SG, "DECODE_VERSION", 99)
    with pytest.raises(SC.SandFail) as ei:
        SG.main(args(e, "step0"))
    assert "--allow-rekey" in str(ei.value)
    assert SG.main(args(e, "step0", ["--allow-rekey"])) == 0


def test_step0_runaway_thinking_stops(env, monkeypatch, capsys):
    """rev 3 (audit S2) / rev 18: thinking-on rows that OPEN a block and never close it (runaway thinking) stop the
    model at step0; rows with NO block (answered directly) do not count as unclosed."""
    e = env
    monkeypatch.setattr(SC, "CLOSED_MIN", 0.85)
    orig = SG.on_rows

    def unclosed(S, split, ids=None):
        return {q: dict(r, think_closed=False) for q, r in orig(S, split, ids).items()}
    monkeypatch.setattr(SG, "on_rows", unclosed)
    assert SG.main(args(e, "step0")) == 0
    out = capsys.readouterr().out
    assert "SANDM_STOP tiny-qwen3 step0: unclosed-thought rate 1.000 > 0.15" in out
    s0 = json.load(open(os.path.join(e["out"], NAME, "gsm8k", "step0.json")))
    assert s0["cont"] is False and s0["on_unclosed"] == 1.0 and "on_cap" in s0 and "on_no_block" in s0


def test_on_health_no_block_is_not_unclosed():
    """rev 18 (Gemma-4-E4B probe: 4 / 24 thinking-on rows answered with NO thought block, think_closed None): only
    think_closed False (opened, never closed) is runaway thinking."""
    recs = [dict(cap_hit=False, think_closed=True)] * 20 + [dict(cap_hit=False, think_closed=None)] * 4
    h = SC.on_health(recs)
    assert h["stop_reasons"] == [] and h["on_no_block"] == pytest.approx(4 / 24) and h["on_unclosed"] == 0.0
    h = SC.on_health([dict(cap_hit=False, think_closed=True)] * 20 + [dict(cap_hit=False, think_closed=False)] * 4)
    assert h["stop_reasons"] and h["on_unclosed"] == pytest.approx(4 / 24)


def test_hold_q1_probe_then_user_decision(env, monkeypatch, capsys):
    """rev 3 (audit S2): a hold_q1 model runs a PROBE_ITEMS thinking-on probe, then HOLDS for the user's presence-penalty
    decision; with --q1-decided the full step0 runs and reuses the probe rows."""
    e = env
    monkeypatch.setitem(SC.MODELS, NAME, dict(TINY, hold_q1=True))
    assert SG.main(args(e, "step0")) == 0
    out = capsys.readouterr().out
    assert "SANDM_STEP0_PROBE tiny-qwen3" in out and "SANDM_HOLD_USER tiny-qwen3" in out
    s0 = json.load(open(os.path.join(e["out"], NAME, "gsm8k", "step0.json")))
    assert s0["hold"] is True and s0["cont"] is False and s0["probe_items"] == 2
    gd = os.path.join(e["out"], NAME, "gsm8k", "gens")
    assert all(len(open(os.path.join(gd, x)).read().splitlines()) == 1                # header only: only the probe
               for x in os.listdir(gd) if x.startswith("val_base_off_") and x.endswith(".jsonl"))
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "fit"))
    import sm_mlx as SM
    seen = []
    orig = SM.SandEngine.run

    def spy(self, groups, **k):
        seen.extend(r.meta["qid"] for g in groups for r in g if r.thinking)
        return orig(self, groups, **k)
    monkeypatch.setattr(SM.SandEngine, "run", spy)
    assert SG.main(args(e, "step0", ["--q1-decided"])) == 0
    assert sorted(seen) == sorted(e["splits"]["val"][2:])                         # the 2 probe rows are reused
    assert json.load(open(os.path.join(e["out"], NAME, "gsm8k", "step0.json")))["cont"] is True


def test_cascade_fit_and_test_rows(env, monkeypatch):
    """rev 3 (S3): fit thinking-on only on off-wrong items; test off rides in the pick group (stream b0, same prefill as
    the nudge rows); test thinking-on is a separate pass over every test question."""
    e = env
    assert SG.main(args(e, "step0")) == 0
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "fit"))
    rewrite_fit_labels(e, e["out"])
    assert SG.main(args(e, "fit")) == 0
    gd = os.path.join(e["out"], NAME, "gsm8k", "gens")
    [onf] = [x for x in os.listdir(gd) if x.startswith("fit_base_on_") and x.endswith(".jsonl")]
    assert len(open(os.path.join(gd, onf)).read().splitlines()) - 1 == 8    # all off-wrong in the toy's first fit pass
    assert SG.main(args(e, "val")) == 0
    assert SG.main(args(e, "select")) == 0
    assert SG.main(args(e, "test")) == 0
    [pf] = [x for x in os.listdir(gd) if x.startswith("test_pick_") and x.endswith(".jsonl")]
    rr = [json.loads(l) for l in open(os.path.join(gd, pf)).read().splitlines()[1:] if l.strip()]
    assert all(r["recs"]["off"]["stream"] == "b0" and r["recs"]["plain"]["stream"] == "nudge" for r in rr)
    assert not [x for x in os.listdir(gd) if x.startswith("test_base_off_") and x.endswith(".jsonl")
               and len(open(os.path.join(gd, x)).read().splitlines()) > 1]
    [tf] = [x for x in os.listdir(gd) if x.startswith("test_base_on_") and x.endswith(".jsonl")]
    assert len(open(os.path.join(gd, tf)).read().splitlines()) - 1 == 4


def test_stores_keyed_by_weights_content(env, monkeypatch):
    """rev 10: every store / run key carries the weights content (blob sha256 names), so rows decoded with other
    weights (the abandoned bf16 4B runs) are never reused: a weights change re-keys the stores; the base passes refuse to
    re-decode silently (--allow-rekey), and with it decode anew into NEW stores."""
    e = env
    W = {"w": "sha256-of-bf16-weights"}
    monkeypatch.setattr(SG, "model_key", lambda repo: dict(repo=repo, weights=[["model.safetensors", W["w"], 1]],
                                                           weights_content=W["w"][:8]))
    assert SG.main(args(e, "step0")) == 0
    gd = os.path.join(e["out"], NAME, "gsm8k", "gens")
    before = {x for x in os.listdir(gd) if x.endswith(".jsonl")}
    W["w"] = "sha256-of-8bit-weights"
    with pytest.raises(SC.SandFail) as ei:
        SG.main(args(e, "step0"))
    assert "--allow-rekey" in str(ei.value)
    import sm_mlx as SM
    ran = []
    orig = SM.SandEngine.run
    monkeypatch.setattr(SM.SandEngine, "run", lambda self, g, **k: (ran.append(len(g)), orig(self, g, **k))[1])
    assert SG.main(args(e, "step0", ["--allow-rekey"])) == 0
    after = {x for x in os.listdir(gd) if x.endswith(".jsonl")}
    new = after - before
    assert ran and len([x for x in new if x.startswith("val_base_")]) == 2           # off + on decoded anew
    for f in new:
        if f.startswith("val_base_"):
            hdr = json.loads(open(os.path.join(gd, f)).readline())["header"]
            assert hdr["model"]["weights"][0][1] == "sha256-of-8bit-weights"


def test_rev21_hold_ack_probe_then_user_approval(env, monkeypatch, capsys):
    """rev 21 (rev 20 audit M1): a hold_ack model (Qwen3.5-4B-8bit) HOLDS after a healthy probe; only --q35-step0-ack
    (in its step0 key) runs the full step0, logged SANDM_Q35_STEP0_ACK."""
    e = env
    monkeypatch.setitem(SC.MODELS, NAME, dict(TINY, hold_ack=True))
    assert SG.main(args(e, "step0")) == 0
    out = capsys.readouterr().out
    assert "SANDM_HOLD_USER tiny-qwen3" in out and "SM_Q35_STEP0_ACK=1" in out and "SANDM_Q35_STEP0_ACK" not in out
    p = os.path.join(e["out"], NAME, "gsm8k", "step0.json")
    s0 = json.load(open(p))
    assert s0["hold"] is True and s0["cont"] is False and s0["key"]["step0_ack"] is False
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "fit"))                                   # held: nothing later runs
    assert SG.main(args(e, "step0", ["--q35-step0-ack"])) == 0
    out = capsys.readouterr().out
    assert "SANDM_Q35_STEP0_ACK tiny-qwen3" in out and "SANDM_HOLD_USER" not in out
    s0 = json.load(open(p))
    assert s0["cont"] is True and not s0.get("hold") and s0["key"]["step0_ack"] is True


def test_rev22_hold_ack_unhealthy_probe_stops(env, monkeypatch, capsys):
    """rev 22: a hold_ack model whose probe is UNHEALTHY stops (STOP, not HOLD), with or without the ack, with the
    unclosed / no-block counts in the reason."""
    e = env
    monkeypatch.setitem(SC.MODELS, NAME, dict(TINY, hold_ack=True))
    monkeypatch.setattr(SC, "CLOSED_MIN", 0.85)
    real = SC.on_health
    monkeypatch.setattr(SC, "on_health", lambda rs: real([dict(cap_hit=True, think_closed=False)] * 2))
    for extra in ([], ["--q35-step0-ack"]):
        assert SG.main(args(e, "step0", extra)) == 0
        out = capsys.readouterr().out
        s0 = json.load(open(os.path.join(e["out"], NAME, "gsm8k", "step0.json")))
        assert s0["cont"] is False and not s0.get("hold") and "unclosed 2/2" in s0["reason"]
        assert "SANDM_STOP tiny-qwen3 step0" in out and "SANDM_Q35_STEP0_ACK" not in out


def test_rev23_step0_on_the_full_test_set_holds_for_the_user_and_baselines_are_reused(env, monkeypatch, capsys):
    """rev 23 (USER): a step0_split="test" model decides on ALL test questions (probe first, pre-approved, logged), with
    the CI rule; a pass HOLDS for the user (--post-step0-ack); the stored test rows are the test baselines, reused by
    the test step (never re-decoded; a missing row fails loudly)."""
    e = env
    monkeypatch.setitem(SC.MODELS, NAME, dict(TINY, step0_split="test", preapproved=True, post_step0_ack=True))
    real = SC.step0_gate
    calls = []

    def gate(off, on, margin=None, n_boot=10000):
        calls.append(len(off))
        return dict(real(off, on, margin, n_boot), lo=0.05, hi=0.4, gap=0.2, cont=True)   # a passing gap
    monkeypatch.setattr(SC, "step0_gate", gate)
    assert SG.main(args(e, "step0")) == 0
    out = capsys.readouterr().out
    assert "SANDM_STEP0_PREAPPROVED tiny-qwen3" in out and "SANDM_HOLD_USER tiny-qwen3" in out
    assert calls == [len(e["splits"]["test"])]                                     # the full test set
    p = os.path.join(e["out"], NAME, "gsm8k", "step0.json")
    s0 = json.load(open(p))
    assert s0["hold"] and not s0["cont"] and s0["gate_cont"] and s0["split"] == "test" and s0["key"]["split"] == "test"
    assert "SM_POST_STEP0_ACK=1" in s0["reason"]
    gd = os.path.join(e["out"], NAME, "gsm8k", "gens")
    assert sorted(f[:13] for f in os.listdir(gd) if f.endswith(".jsonl")) == ["test_base_off", "test_base_on_"]
    with pytest.raises(SC.SandFail):
        SG.main(args(e, "fit"))                                                     # held: fit needs the user
    assert SG.main(args(e, "step0", ["--post-step0-ack"])) == 0
    s0 = json.load(open(p))
    assert s0["cont"] is True and not s0.get("hold") and s0["key"]["post_ack"] is True
    S = SG.make_state(SG.build_parser().parse_args(args(e, "test", ["--post-step0-ack"])))
    import sm_mlx as SM
    monkeypatch.setattr(SM.SandEngine, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("re-decode")))
    base = SG.test_baselines(S, {})                                                 # reused, nothing decoded
    assert sorted(base) == sorted(e["splits"]["test"]) and all(set(b) == {"off", "on"} for b in base.values())
    assert SG.test_groups(S, dict(picks=dict(nudge=None, sand=None), grid=[]))[0]["arm"] != "off"
    # a missing stored row fails loudly instead of decoding
    f = [x for x in os.listdir(gd) if x.startswith("test_base_off_") and x.endswith(".jsonl")][0]
    lines = open(os.path.join(gd, f)).read().splitlines()
    open(os.path.join(gd, f), "w").write("\n".join(lines[:-1]) + "\n")
    with pytest.raises(SC.SandFail, match="never re-decoded"):
        SG.test_baselines(S, {})


def test_rev23_ci_rule_stops_when_the_ci_includes_zero(env, monkeypatch, capsys):
    e = env
    monkeypatch.setitem(SC.MODELS, NAME, dict(TINY, step0_split="test", preapproved=True, post_step0_ack=True))
    real = SC.step0_gate
    monkeypatch.setattr(SC, "step0_gate", lambda off, on, margin=None, n_boot=10000:
                        dict(real(off, on, margin, n_boot), lo=-0.05, hi=0.4, gap=0.2, cont=True))
    assert SG.main(args(e, "step0")) == 0
    s0 = json.load(open(os.path.join(e["out"], NAME, "gsm8k", "step0.json")))
    assert s0["cont"] is False and not s0.get("hold") and "includes 0" in s0["reason"]
    assert "SANDM_STOP tiny-qwen3 step0" in capsys.readouterr().out


def rewrite_smoke_fit(root, off_right, on_closed):
    """TEST FIXTURE (rev 27): set the stored smoke fit rows: thinking-off correct iff off_right(id); thinking-on rows
    closed (Qwen3-style block, correct) iff on_closed(id), else capped without closing."""
    gd = os.path.join(root, NAME, "gsm8k", "gens")
    for kind in ("on", "off"):
        [f] = [x for x in os.listdir(gd) if x.startswith(f"fit_base_{kind}_") and x.endswith(".jsonl")]
        p = os.path.join(gd, f)
        lines = open(p).read().splitlines()
        out = [lines[0]]
        for line in (l for l in lines[1:] if l.strip()):
            r = json.loads(line)
            if kind == "on":
                if on_closed(r["id"]):
                    r["recs"]["on"].update(token_ids=[TT.OPEN, 5, 6, TT.END, TT.NL2, 3], n_gen=6, think_closed=True,
                                           correct=True, cap_hit=False, loop=False)
                else:
                    r["recs"]["on"].update(token_ids=[TT.OPEN, 5, 6, 7], n_gen=4, think_closed=False, correct=False,
                                           cap_hit=True, loop=False)
            else:
                r["recs"]["off"]["correct"] = bool(off_right(r["id"]))
            out.append(json.dumps(r))
        open(p, "w").write("\n".join(out) + "\n")


@pytest.mark.parametrize("case", ["all_off_right", "only_wrong_capped_unclosed"])
def test_rev27_smoke_fit_decodes_thinking_on_for_every_question(env, monkeypatch, capsys, case):
    """rev 27 (LIVE minicpm5-1b smoke: the only off-wrong smoke fit question ran to the cap unclosed -> no hard set,
    no fallback). Smoke decodes thinking-on for EVERY smoke fit question and falls back on any question whose block
    closed: (a) every question off-right; (b) the only off-wrong question capped without closing. Both pass smoke.
    The main fit stays the cascade (thinking-on for off-wrong questions only)."""
    e = env
    orig = SG.step_fit_smoke
    seen = {}

    def fit_with_fixture(S):
        ids = S.ids("fit")
        SG.base_both(S, "fit")                                   # off + on for all smoke fit questions (stored)
        if case == "all_off_right":
            rewrite_smoke_fit(e["smoke"], lambda q: True, lambda q: True)
        else:
            rewrite_smoke_fit(e["smoke"], lambda q: q != ids[0], lambda q: q != ids[0])
        seen["ids"] = ids
        return orig(S)
    monkeypatch.setattr(SG, "step_fit_smoke", fit_with_fixture)
    a = args(e, "smoke", ["--smoke-items", "3"])
    a[a.index("--step0-margin") + 1] = "0.9"
    assert SG.main(a) == 0
    cap = json.load(open(os.path.join(e["smoke"], NAME, "gsm8k", "capture.json")))
    assert cap["smoke_hard_fallback"] is True and cap["smoke_on_all"] is True and cap["hard_ids"]
    if case != "all_off_right":
        assert seen["ids"][0] not in cap["hard_ids"]            # the capped, unclosed question is never used
    assert "SANDM_SMOKE_DONE" in capsys.readouterr().out


def test_rev27_main_fit_stays_the_cascade_and_fails_loudly(env, monkeypatch):
    """The main fit decodes thinking-on only for the off-wrong fit questions, and with too few hard items it fails
    loudly (no fallback, no silent pick)."""
    e = env
    assert SG.main(args(e, "step0")) == 0
    asked = []
    real = SG.on_rows

    def spy(S, split, ids=None):
        if split == "fit":
            asked.append(None if ids is None else list(ids))
        return real(S, split, ids)
    monkeypatch.setattr(SG, "on_rows", spy)
    with pytest.raises(SC.SandFail, match="hard set has"):
        SG.main(args(e, "fit"))
    S = SG.make_state(SG.build_parser().parse_args(args(e, "fit")))
    off = SG.base_pass(S, "fit", "off")
    wrong = [q for q in S.ids("fit") if not off[q]["off"]["correct"]]
    assert asked and asked[0] == wrong                          # the cascade: off-wrong questions only
