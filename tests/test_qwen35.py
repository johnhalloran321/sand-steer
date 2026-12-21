"""Qwen3.5-0.8B entry points (sand-loopfix, sand-paged35) and the in-process preparation of their driver processes.
No model, no MLX array work, no network: parsers, dry runs, refusals, the driver's own step lists and profiles, the
effects of qwen35.prepare(), and the reproduction scripts' syntax and argument plans (stub commands)."""
import os
import subprocess
import sys

import pytest

from sand_steer import qwen35 as Q
from sand_steer.cli import main as M

HERE = os.path.dirname(os.path.abspath(__file__))
GH = os.path.dirname(HERE)


def _dry(main, argv, tmp_path, capsys):
    assert main(list(argv) + ["--work-dir", str(tmp_path), "--dry-run"]) == 0
    return capsys.readouterr().out


def test_loopfix_dry_run_builds_the_driver_command(tmp_path, capsys):
    out = _dry(M.loopfix_main, ["--step", "lean", "--engine", "paged35", "--decoder-profile", "fit35", "--chunk", "8",
                                "--n-base-on", "48"], tmp_path, capsys)
    assert "sand_steer.qwen35:loopfix_step --step lean --engine paged35 --decoder-profile fit35 --chunk 8" in out
    assert out.rstrip().endswith("--n-base-on 48")                 # unknown options reach the driver unchanged
    assert "--research-yield" not in out
    out = _dry(M.loopfix_main, ["--step", "nudge_fit", "--on-engine", "paged35", "--decoder-profile", "fit_f2",
                                "--research-yield"], tmp_path, capsys)
    assert "--step nudge_fit --research-yield --on-engine paged35 --decoder-profile fit_f2" in out
    out = _dry(M.loopfix_main, ["--sand-step", "val"], tmp_path, capsys)
    assert f"sand_steer.qwen35:sand_step --model {Q.VARIANT} --step val" in out
    with pytest.raises(SystemExit, match="--sand-step only"):
        M.loopfix_main(["--step", "lean", "--variant", Q.VARIANTS[1], "--work-dir", str(tmp_path), "--dry-run"])


@pytest.mark.parametrize("argv,msg", [
    (["--step", "lean", "--decoder-profile", "fit35"], "paged35 only"),
    (["--step", "lean", "--engine", "paged35", "--decoder-profile", "fit_f2"], "padded engine only"),
    (["--step", "lean", "--chunk", "0"], "--chunk"),
    (["--sand-step", "val", "--engine", "paged35"], "--sand-step takes"),
])
def test_loopfix_refusals_before_anything_runs(argv, msg, tmp_path):
    with pytest.raises(SystemExit, match=msg):
        M.loopfix_main(argv + ["--work-dir", str(tmp_path), "--dry-run"])


def test_loopfix_needs_exactly_one_of_step_and_sand_step(tmp_path):
    for argv in ([], ["--step", "lean", "--sand-step", "val"], ["--step", "not_a_step"]):
        with pytest.raises(SystemExit) as ex:
            M.loopfix_main(argv + ["--work-dir", str(tmp_path), "--dry-run"])
        assert ex.value.code == 2


def test_paged35_dry_run(tmp_path, capsys):
    out = _dry(M.paged35_main, ["--step", "engine35", "--legs", "abd", "--plan"], tmp_path, capsys)
    assert "sand_steer.qwen35:paged35_step --step engine35 --dry-run --legs abd" in out
    assert "--require-watchdog" not in out
    out = _dry(M.paged35_main, ["--status", "--out", "outputs/x"], tmp_path, capsys)
    assert "sand_steer.qwen35:paged35_status --out outputs/x" in out
    with pytest.raises(SystemExit):
        M.paged35_main(["--work-dir", str(tmp_path)])              # neither --step nor --status


def test_help_names_every_route_step(capsys):
    with pytest.raises(SystemExit):
        M.loopfix_main(["--help"])
    out = capsys.readouterr().out
    for s, _, _ in Q.LOOPFIX_ROUTE:
        assert s in out
    for flag in ("--engine", "--on-engine", "--decoder-profile", "--chunk", "--research-yield", "--sand-step"):
        assert flag in out
    with pytest.raises(SystemExit):
        M.paged35_main(["--help"])
    out = capsys.readouterr().out
    for s, _ in Q.PAGED35_STEPS:
        assert s in out


def test_exec_runs_a_named_function(tmp_path):
    """python -m sand_steer._exec <module>:<function>: the function gets argv and its return value is the exit code."""
    (tmp_path / "fake_drv.py").write_text("def go(argv):\n    return 7 if argv == ['a', 'b'] else 1\n"
                                          "def main(argv):\n    return 3\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(GH, "src"), str(tmp_path)]))
    for target, rc in (("fake_drv:go", 7), ("fake_drv", 3)):
        r = subprocess.run([sys.executable, "-m", "sand_steer._exec", target, "a", "b"], cwd=tmp_path, env=env)
        assert r.returncode == rc


def _isolate(monkeypatch, tmp_path):
    """Everything prepare() changes in this process is restored after the test (other test files may share it)."""
    from sand_steer import _research
    monkeypatch.chdir(tmp_path)
    for k in ("DS_ROOT", "DS_GATE_LOG", "LF_NO_YIELD"):
        monkeypatch.setenv(k, os.environ.get(k, ""))
    monkeypatch.setenv("DS_ROOT", str(tmp_path))       # before the first ds_* import, as prepare() does
    _research.activate()
    import ds_check_q35paged as D2
    import sm_core as SC
    import sm_loopfix as LX
    monkeypatch.setattr(D2, "watchdog_running", D2.watchdog_running)
    monkeypatch.setattr(LX, "ROOT", LX.ROOT)
    monkeypatch.setitem(SC.MODELS[Q.MODEL], "decoder", dict(SC.MODELS[Q.MODEL]["decoder"]))
    for k in ("SOFT_GIB", "HARD_GIB"):
        monkeypatch.setattr(SC, k, getattr(SC, k))


def test_lists_match_the_vendored_drivers(tmp_path, monkeypatch):
    """The CLI's step / engine / profile choices are the drivers' own; prepare() points the drivers at the work
    directory, applies the research run's base profile and switches the research-only plumbing off."""
    _isolate(monkeypatch, tmp_path)
    Q.prepare()
    import ds_check_q35paged as D2
    import loopfix as LF
    import sm_core as SC
    import sm_loopfix as LX
    assert set(Q.LOOPFIX_STEPS) <= set(LF.STEPS) and len(set(Q.LOOPFIX_STEPS)) == len(Q.LOOPFIX_STEPS)
    assert set(LF.STEPS) == set(Q.LOOPFIX_STEPS)
    ap = LF.parser()
    choices = {a.dest: a.choices for a in ap._actions}
    assert tuple(choices["engine"]) == Q.LOOPFIX_ENGINES == tuple(choices["on_engine"])
    assert tuple(choices["decoder_profile"]) == Q.LOOPFIX_PROFILES
    assert set(LF.FIT_PROFILES) == {"fit35", "fit_f2"} and LF.FIT_ENGINE == dict(fit35="paged35", fit_f2="padded")
    assert (LF.FIT35["max_rows"], LF.FIT35["kv_budget"], LF.FIT35["kv_fail_token_rows"]) == (32, 322000, 326000)
    assert (LF.FIT_F2["max_rows"], LF.FIT_F2["kv_budget"], LF.FIT_F2["kv_fail_token_rows"]) == (20, 310000, 320000)
    assert LX.NAMES == Q.VARIANTS and LX.BASE == Q.MODEL and D2.MODELS == (Q.MODEL,)
    assert tuple(s for s, _ in Q.PAGED35_STEPS) == tuple(D2.STEPS)
    assert SC.MODELS[Q.MODEL]["repo"] == Q.BASE_MLX_REPO
    import lf_astra as LA
    assert LA.EDIT_REPO == Q.EDIT_REPO
    # prepare(): work-directory paths, the research run's base profile and guard lines, plumbing off
    assert os.environ["DS_ROOT"] == os.getcwd() and os.environ["LF_NO_YIELD"] == "1"
    assert LX.pick_path() == os.path.join(os.getcwd(), LX.PICK)
    assert SC.MODELS[Q.MODEL]["decoder"] == Q.BASE_DECODER and (SC.SOFT_GIB, SC.HARD_GIB) == (9.5, 10.5)
    assert LF.yield_reason(str(tmp_path)) is None
    os.makedirs(tmp_path / "logs")
    (tmp_path / "logs" / "gpu_hold").write_text("")
    assert LF.yield_reason(str(tmp_path)) is None                  # the hold file is ignored unless asked for
    assert D2.watchdog_running() is True
    Q.prepare(research_yield=True)
    assert "LF_NO_YIELD" not in os.environ and LF.yield_reason(str(tmp_path)) == "logs/gpu_hold"


def test_paged35_status_without_pass_files(tmp_path, monkeypatch, capsys):
    _isolate(monkeypatch, tmp_path)
    assert Q.paged35_status(["--out", "outputs/decode_speed"]) == 1
    out = capsys.readouterr().out
    assert "PAGED35_STATUS not ready" in out and "kernel35.json missing" in out


STUB = """#!/bin/bash
echo "$(basename "$0") $*" >> "$TRACE"
if [ "$(basename "$0")" = sand-loopfix ] && [ -n "${YIELD_ONCE:-}" ] && [ ! -e "$TRACE.y" ]; then touch "$TRACE.y"; exit 75; fi
exit 0
"""


def _run_script(tmp_path, script, **env):
    bind = tmp_path / "bin"
    bind.mkdir(exist_ok=True)
    for name in ("sand-data", "sand-loopfix", "sand-paged35"):
        (bind / name).write_text(STUB)
        os.chmod(bind / name, 0o755)
    trace = tmp_path / f"trace_{len(os.listdir(tmp_path))}"
    e = dict(os.environ, PATH=f"{bind}{os.pathsep}{os.environ['PATH']}", TRACE=str(trace), WORK=str(tmp_path / "w"),
             YIELD_SLEEP="0", **env)
    r = subprocess.run(["bash", os.path.join(GH, "script", script)], env=e, capture_output=True, text=True, timeout=60)
    lines = trace.read_text().splitlines() if trace.exists() else []
    return r, [l for l in lines if not l.startswith("sand-data")]


def test_run_loopfix_script_plans(tmp_path):
    r, lines = _run_script(tmp_path, "run_loopfix_08b.sh", ENGINE="paged35", DECODER="fit35", CHUNK="8")
    assert r.returncode == 0, r.stderr
    steps = [l.split()[2] for l in lines]
    assert steps == [s for s, _, _ in Q.LOOPFIX_ROUTE]
    by = dict(zip(steps, lines))
    assert "--engine paged35 --decoder-profile fit35 --chunk 8" in by["lean"]
    assert "--engine paged35 --decoder-profile fit35" in by["memfit"]
    assert "--decoder-profile fit_f2 --on-engine paged35" in by["nudge_fit"]      # the nudge steps decode padded
    assert "--decoder-profile fit_f2" in by["nudge_test"] and "--on-engine" not in by["nudge_test"]
    assert "--engine" not in by["off"] and "--decoder-profile" not in by["onboard"]
    r2, lines2 = _run_script(tmp_path, "run_loopfix_08b.sh", ENGINE="paged35", DECODER="fit35", CHUNK="8")
    assert r2.returncode == 0 and lines2 == []                     # every step has its marker: nothing runs again
    r3, lines3 = _run_script(tmp_path, "run_loopfix_08b.sh", ENGINE="paged35", DECODER="fit35", LF_ARGS="--n-sel 8",
                             STEPS="onboard lean")
    assert len(lines3) == 2 and all("--n-sel 8" in l for l in lines3)   # other driver arguments: its own markers
    r, lines = _run_script(tmp_path, "run_loopfix_08b.sh", STEPS="memfit lean")
    assert [l.split()[2] for l in lines] == ["lean"] and "skip memfit" in r.stdout   # main is not a memory-fit profile
    assert "--engine padded --decoder-profile main" in lines[0]
    r, lines = _run_script(tmp_path, "run_loopfix_08b.sh", STEPS="off", YIELD="1", YIELD_ONCE="1", LF_ARGS="--n-sel 4")
    assert r.returncode == 0 and len(lines) == 2 and "--research-yield" in lines[0]  # exit 75 -> resumed once
    for bad in (dict(DECODER="fit35"), dict(ENGINE="paged35", DECODER="fit_f2"), dict(CHUNK="0"), dict(ENGINE="x")):
        r, lines = _run_script(tmp_path, "run_loopfix_08b.sh", **bad)
        assert r.returncode == 2 and lines == []


def test_run_paged35_script_plan(tmp_path):
    r, lines = _run_script(tmp_path, "run_paged35_check.sh", CHECK_ARGS="--mem-line 9.0")
    assert r.returncode == 0, r.stderr
    assert [l.split()[2] for l in lines[:3]] == ["kernel35", "engine35", "engine35_summary"]
    assert all("--mem-line 9.0" in l for l in lines[:3]) and "--status" in lines[3]
