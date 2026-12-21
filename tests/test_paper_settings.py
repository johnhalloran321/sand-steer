"""The paper's per-model settings: decoder profiles of the stored sand_models runs, and the runtime tables' sizes."""
import pytest

from sand_steer import _research, registry

_research.activate()
import sm_core as SC  # noqa: E402

from sand_steer.sand import engines, sizing  # noqa: E402

# runs[].decoder of every stored outputs/sand_models/<model>/gsm8k/gens/*.meta.json (the paper's rows); Qwen3-1.7B: the
# registry profile of its SAND-base decodes
STORED_DECODER = {"minicpm5-1b": dict(max_rows=8, admit_rows=8, kv_budget=60000, kv_fail_token_rows=80000),
                  "qwen3-0.6b": dict(max_rows=64, admit_rows=32, kv_budget=42000, kv_fail_token_rows=56000),
                  "qwen3-1.7b": dict(max_rows=48, admit_rows=24, kv_budget=40000, kv_fail_token_rows=52000)}


def test_registry_profiles_equal_the_stored_runs():
    registry.apply_paper_profiles(SC)
    for m, d in STORED_DECODER.items():
        assert SC.MODELS[m]["decoder"]["main"] == d, m
    assert SC.MODELS["minicpm5-1b"]["on_rows"] == 8
    assert (SC.SOFT_GIB, SC.HARD_GIB) == (9.5, 10.5)
    registry.patch_research_registries("minicpm5-1b")
    assert SC.MODELS["minicpm5-1b"]["decoder"]["main"] == STORED_DECODER["minicpm5-1b"]


@pytest.mark.parametrize("engine,sch,want", [
    ("padded", "bf16", (48, 24, 28000, 37000)), ("padded", "kv8", (48, 24, 49000, 64000)),
    ("padded", "kv4rot", (48, 24, 80500, 105000)), ("paged", "bf16", (48, 24, 28000, 37000)),
    ("paged", "kv8", (48, 24, 50000, 64000)), ("paged", "kv4rot", (48, 24, 85000, 105000))])
def test_val_ladder_sizes(engine, sch, want):
    pl = sizing.plan("qwen3-1.7b", "gsm8k", engine, sch, 28, 8192, device_gib=16.0, split="val",
                     registry_profile=STORED_DECODER["qwen3-1.7b"])
    assert pl["source"] == "ladder"
    for pn in ("drafts", "fallback"):
        z = pl[pn]
        assert (z["max_rows"], z["admit_rows"], z["kv_budget"], z["kv_fail_token_rows"]) == want
        assert z["paged_pool_tokens"] == want[2] + 2 * 48 * 32


def test_split_selects_the_sizes():
    t = sizing.plan("qwen3-1.7b", "gsm8k", "paged", "kv8", 28, 8192, device_gib=16.0, split="test")
    assert t["source"] == "research" and t["drafts"]["kv_budget"] == 56500 and t["fallback"]["kv_budget"] == 59500
    v = sizing.plan("qwen3-0.6b", "gsm8k", "paged", "kv8", 28, 8192, device_gib=16.0, split="val")
    assert v["source"] == "fit"                              # no paper table for this cell


def test_ladder_runs_without_the_deploy_policy(monkeypatch):
    monkeypatch.setattr(sizing, "paper_device", lambda device_gib=None: True)
    o = engines.EngineOpts(model="qwen3-1.7b")
    v = engines.for_split(o, "val")
    assert (v.split, v.park, v.readmit, v.fallback_order) == ("val", "longest", "engine", "prompt")
    t = engines.for_split(o, "test")
    assert (t.park, t.readmit, t.fallback_order) == ("youngest", "alloc", "draft")
    assert engines.for_split(engines.EngineOpts(model="qwen3-1.7b", rows=8), "val").park == "youngest"


def test_explicit_policy_flags_are_honoured_with_a_warning(monkeypatch, capsys):
    monkeypatch.setattr(sizing, "paper_device", lambda device_gib=None: True)
    o = engines.EngineOpts(model="qwen3-1.7b", park="youngest", explicit_policy=("park",))
    v = engines.for_split(o, "val")
    assert v.ladder and (v.park, v.readmit, v.fallback_order) == ("youngest", "engine", "prompt")
    assert "differ from the paper" in capsys.readouterr().out
    assert not engines.for_split(o, "test").ladder


def test_padded_bf16_registry_profile_on_both_splits():
    for m in ("qwen3-0.6b", "minicpm5-1b"):
        for split in ("val", "test"):
            pl = sizing.plan(m, "gsm8k", "padded", "bf16", 28, 8192, device_gib=16.0, split=split,
                             registry_profile=STORED_DECODER[m])
            assert pl["source"] == "registry" and pl["drafts"]["kv_budget"] == STORED_DECODER[m]["kv_budget"]


def test_ladder_halves_are_the_sorted_ids_split_at_75():
    from sand_steer.sand import pipeline
    import random
    ids = [f"gsm8k-train-{i}" for i in random.Random(0).sample(range(7000), 150)]
    h1, h2 = pipeline.halves(ids)
    assert h1 == sorted(ids)[:75] and h2 == sorted(ids)[75:] and len(h1) == len(h2) == 75
