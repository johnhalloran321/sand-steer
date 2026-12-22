"""The paper's GSM8K split ships with the package, so `sand-data` + `sand-test --nudge-from-hub` needs no sand-train /
sand-validate outputs. Nothing here loads a model or touches the network (snapshot_download and the runner are
patched)."""
import hashlib
import json
import os
import re
import types

import numpy as np
import pytest

import huggingface_hub
from sand_steer import artifacts, paths
from sand_steer.cli import main as M
from sand_steer.sand import pipeline as P

# the released nudges (Hub manifests): layer, alpha, hidden size
RELEASED = {"qwen3-1.7b": (11, 1.0, 2048), "qwen3-0.6b": (11, 1.0, 1024), "minicpm5-1b": (13, 0.9587120673230778, 1536)}


def test_shipped_split_is_ids_only():
    sp = json.load(open(P.PAPER_SPLITS))
    assert set(sp) == {"seed", "fit", "val", "test", "n_fit_pool", "n_test_pool", "n_dropped_test_overlap",
                       "data_sha1", "n_excluded_by_exclude_data"}
    assert sp["seed"] == 0 and (len(sp["fit"]), len(sp["val"]), len(sp["test"])) == (500, 150, 300)
    assert set(sp["data_sha1"]) == {"fit", "test"}
    assert all(re.fullmatch(r"fitval:\d+", q) for q in sp["fit"] + sp["val"])
    assert all(re.fullmatch(r"test:\d+", q) for q in sp["test"])
    assert len(set(sp["fit"]) | set(sp["val"])) == 650 and len(set(sp["test"])) == 300


@pytest.fixture
def work(tmp_path, monkeypatch):
    """A work dir as `sand-data` leaves it (stand-in jsonl files) and a split file recording their sha1s."""
    w = tmp_path / "work"
    for rel in (paths.GSM8K_TRAIN, paths.GSM8K_TEST, paths.MATH500_TEST, paths.MATH_TRAIN):
        os.makedirs(os.path.dirname(w / rel), exist_ok=True)
        (w / rel).write_text(f"{rel}\n")
    sha = {k: hashlib.sha1((w / rel).read_bytes()).hexdigest()
           for k, rel in (("fit", paths.GSM8K_TRAIN), ("test", paths.GSM8K_TEST))}
    sp = dict(seed=0, fit=["fitval:1"], val=["fitval:2"], test=["test:3", "test:4"], data_sha1=sha)
    (tmp_path / "splits.json").write_text(json.dumps(sp))
    monkeypatch.setattr(P, "PAPER_SPLITS", str(tmp_path / "splits.json"))
    return w


@pytest.fixture
def fake_run(monkeypatch):
    """Patch the model-loading half of test_deploy; record what would be decoded."""
    from sand_steer.sand import runner, sizing
    seen = {}
    monkeypatch.setattr(sizing, "paper_device", lambda: False)
    monkeypatch.setattr(P, "gsm8k_items", lambda work: {})
    monkeypatch.setattr(runner, "load_setup", lambda model, repo, items=None: types.SimpleNamespace(model=model))

    def run(setup, ids, art, opts, mode):
        seen.update(ids=list(ids), layer=art["layer"], alpha=art["alpha"], vec_sha=art["vec_sha"], model=opts.model,
                    engine=opts.engine, kv_cache=opts.kv_cache, mode=mode)
        return dict(results={}, stats={}, records={}, wall=0.0)
    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(runner, "summarize", lambda out, ids, **k: dict(
        acc=0.0, off_acc=0.0, vs_off=dict(diff=0.0, lo=0.0, hi=0.0), fire_rate=0.0, casc_tokens_mean=0.0))
    monkeypatch.setattr(runner, "timing", lambda out: dict(wall_s=0.0, tok_s=0.0))
    return seen


def _hub(tmp_path, monkeypatch, model):
    L, alpha, hidden = RELEASED[model]
    snap = tmp_path / f"hub_{model}"
    man = artifacts.save_nudge(str(snap), np.linspace(-1, 1, hidden, dtype=np.float32), model, "repo", L,
                               "raw", alpha, source=dict(stage="test"), selected_by="test")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo_id, revision=None, allow_patterns=None: str(snap))
    return man


@pytest.mark.parametrize("model", sorted(RELEASED))
def test_sand_test_from_hub_needs_no_train_outputs(model, tmp_path, monkeypatch, work, fake_run):
    man = _hub(tmp_path, monkeypatch, model)
    assert not os.path.exists(work / paths.OUT) and not os.path.exists(work / paths.ARTIFACTS)
    assert M.test_main(["--method", "sand", "--model", model, "--nudge-from-hub", f"sand-steer/{model}-sand-nudge",
                        "--work-dir", str(work)]) == 0
    L, alpha, _ = RELEASED[model]
    assert fake_run == dict(ids=["test:3", "test:4"], layer=L, alpha=alpha, vec_sha=man["vec_sha"], model=model,
                            engine="paged", kv_cache="bf16", mode="cascade")
    assert not os.path.exists(work / paths.OUT / "think_steer") and not os.path.exists(work / paths.ARTIFACTS)
    out = os.listdir(work / paths.OUT / "sand" / model / "gsm8k")
    assert len(out) == 1 and out[0].endswith("_hub.json")      # never overwrites a local pick's result


def test_shipped_split_refuses_other_data(tmp_path, monkeypatch, work, fake_run):
    _hub(tmp_path, monkeypatch, "qwen3-0.6b")
    (work / paths.GSM8K_TEST).write_text("other\n")
    with pytest.raises(SystemExit, match="differs from the data"):
        M.test_main(["--method", "sand", "--model", "qwen3-0.6b", "--nudge-from-hub", "sand-steer/x",
                     "--work-dir", str(work)])


def test_sand_train_splits_win_when_present(work):
    d = work / P.PAIR_DIR
    os.makedirs(d)
    (d / "splits.json").write_text(json.dumps(dict(test=["test:9"])))
    assert P.split_ids(str(work), "test") == ["test:9"]
