"""--nudge-from-hub: the released nudges are fetched with huggingface_hub.snapshot_download (patched here, no network)
and checked against --model and the manifest's vec_sha before anything loads."""
import json
import os

import numpy as np
import pytest

import huggingface_hub
from sand_steer import artifacts
from sand_steer.cli import main as M

REPO = "sand-steer/qwen3-0.6b-sand-nudge"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A fake Hub snapshot holding a Qwen3-0.6B nudge; records every snapshot_download call."""
    snap = tmp_path / "snapshot"
    artifacts.save_nudge(str(snap), np.arange(1024, dtype=np.float32) / 1024, "qwen3-0.6b",
                         "mlx-community/Qwen3-0.6B-bf16", 11, "raw", 1.0, source=dict(stage="test"),
                         selected_by="test")
    (snap / "README.md").write_text("card")
    calls = []

    def fake(repo_id, revision=None, allow_patterns=None, **kw):
        calls.append(dict(repo_id=repo_id, revision=revision, allow_patterns=allow_patterns))
        return str(snap)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return snap, calls


def test_fetch_downloads_only_the_artifact_files(hub):
    snap, calls = hub
    assert artifacts.fetch_hub_nudge(REPO, "qwen3-0.6b", revision="v1") == str(snap)
    assert calls == [dict(repo_id=REPO, revision="v1", allow_patterns=["nudge.npz", "manifest.json"])]


def test_fetch_refuses_another_models_nudge(hub):
    with pytest.raises(SystemExit, match="artifact is for qwen3-0.6b, not qwen3-1.7b"):
        artifacts.fetch_hub_nudge(REPO, "qwen3-1.7b")


def test_fetch_refuses_a_vector_that_does_not_match_the_manifest(hub):
    snap, _ = hub
    man = json.load(open(snap / "manifest.json"))
    man["vec_sha"] = "0" * 16
    json.dump(man, open(snap / "manifest.json", "w"))
    with pytest.raises(SystemExit, match="vec_sha"):
        artifacts.fetch_hub_nudge(REPO, "qwen3-0.6b")


def test_fetch_refuses_a_repo_without_the_files(hub):
    snap, _ = hub
    os.remove(snap / "nudge.npz")
    with pytest.raises(SystemExit, match="no nudge.npz"):
        artifacts.fetch_hub_nudge(REPO, "qwen3-0.6b")


def test_flag_is_exclusive_with_the_other_nudge_sources(tmp_path, hub):
    with pytest.raises(SystemExit):
        M.phase_parser("test").parse_args(["--nudge-from-hub", REPO, "--nudge-vector", "v.npz"])
    with pytest.raises(SystemExit):
        M.math500_parser().parse_args(["--nudge-from-hub", REPO, "--nudge-vector", "v.npz"])
    with pytest.raises(SystemExit):
        M.chat_parser().parse_args(["--nudge-from-hub", REPO, "--artifact", "d"])
    with pytest.raises(SystemExit, match="mutually exclusive"):
        M.test_main(["--model", "qwen3-0.6b", "--nudge-from-hub", REPO, "--artifact", "d",
                     "--work-dir", str(tmp_path), "--dry-run"])
    for extra, msg in ((["--protocol", "paper"], "needs --method sand --protocol deploy"),
                       (["--nudge-layer", "15"], "from the released manifest"), (["--pick", "nudge"], "drop --pick")):
        with pytest.raises(SystemExit, match=msg):
            M.test_main(["--model", "qwen3-0.6b", "--nudge-from-hub", REPO, "--work-dir", str(tmp_path), "--dry-run"]
                        + extra)
    with pytest.raises(SystemExit, match="needs --nudge-from-hub"):
        M.test_main(["--model", "qwen3-0.6b", "--nudge-revision", "v1", "--work-dir", str(tmp_path), "--dry-run"])


def test_dry_run_downloads_nothing(tmp_path, hub, capsys):
    _, calls = hub
    assert M.test_main(["--model", "qwen3-0.6b", "--nudge-from-hub", REPO, "--nudge-revision", "v1",
                        "--work-dir", str(tmp_path), "--dry-run"]) == 0
    assert f"artifact=hf://{REPO}@v1" in capsys.readouterr().out and calls == []


def test_math500_and_chat_use_the_fetched_nudge(tmp_path, hub, monkeypatch, capsys):
    snap, calls = hub
    from sand_steer.eval import math500
    seen = {}
    monkeypatch.setattr(math500, "evaluate", lambda work, model, repo, art, *a, **k: seen.update(model=model, art=art))
    assert M.math500_main(["--model", "qwen3-0.6b", "--nudge-from-hub", REPO, "--work-dir", str(tmp_path)]) == 0
    assert seen == dict(model="qwen3-0.6b", art=str(snap))
    with pytest.raises(SystemExit, match="not qwen3-1.7b"):
        M.math500_main(["--model", "qwen3-1.7b", "--nudge-from-hub", REPO, "--work-dir", str(tmp_path)])
    import subprocess
    cmds = []
    monkeypatch.setattr(subprocess, "call", lambda cmd: cmds.append(cmd) or 0)
    assert M.chat_main(["--model", "qwen3-0.6b", "--nudge-from-hub", REPO, "--work-dir", str(tmp_path)]) == 0
    cmd = cmds[0]
    assert cmd[cmd.index("--artifact") + 1] == str(snap)
    assert all(c["allow_patterns"] == ["nudge.npz", "manifest.json"] for c in calls) and len(calls) == 3
