"""Every entry point parses; every method's train / validate / test plan builds (dry run, nothing executed)."""
import os

import pytest

from sand_steer import methods
from sand_steer.cli import main as M


@pytest.mark.parametrize("phase", ["train", "validate", "test"])
def test_phase_parsers(phase):
    a = M.phase_parser(phase).parse_args(["--method", "sand", "--model", "qwen3-0.6b"])
    assert a.method == "sand" and a.model == "qwen3-0.6b"
    if phase == "test":      # QuickSAND by default: paged engine, bf16 KV, cascade, memory-fit sizing
        assert (a.engine, a.kv_cache, a.sand_mode, a.protocol) == ("paged", "bf16", "cascade", "deploy")
        assert a.rows is None and a.kv_budget is None and a.mem_line_gib is None
        o = M.engine_opts(a)
        assert (o.park, o.readmit, o.fallback_order, o.explicit_policy) == ("youngest", "alloc", "draft", ())
        e = M.engine_opts(M.phase_parser(phase).parse_args(["--park", "longest"]))
        assert e.park == "longest" and e.explicit_policy == ("park",)
        assert o.paged() and o.scheme() == "bf16" and o.mem_guard is None and o.model == "qwen3-0.6b"
        a = M.phase_parser(phase).parse_args(["--sand-mode", "live", "--engine", "padded", "--kv-cache", "rot4",
                                              "--kv-budget", "1000", "--rows", "4", "--fallback-rows", "2",
                                              "--nudge-layer", "11", "--no-mem-guard"])
        assert a.sand_mode == "live" and a.kv_budget == 1000 and a.nudge_layer == 11 and a.rows == 4
        o = M.engine_opts(a)
        assert o.scheme() == "kv4rot" and not o.paged() and o.fallback_rows == 2 and o.mem_guard is False
        assert M.phase_parser(phase).parse_args(["--max-rows", "7"]).rows == 7       # the old flag name
        for bad in (["--engine", "opt-kv8"], ["--kv-cache", "4bit"], ["--sand-mode", "fast"]):
            with pytest.raises(SystemExit):
                M.phase_parser(phase).parse_args(bad)


def test_other_parsers():
    a = M.math500_parser().parse_args(["--levels", "1,2,3,4"])
    assert a.levels == "1,2,3,4" and (a.engine, a.kv_cache, a.sand_mode) == ("paged", "bf16", "cascade")
    assert M.speed_parser().parse_args(["--models", "qwen3-1.7b"]).split == "val"
    c = M.chat_parser().parse_args([])
    assert (c.engine, c.kv_cache) == ("paged", "bf16")
    assert M.data_parser().parse_args([]).force is False
    assert M.jlens_parser().parse_args([]).model == "qwen3-1.7b"
    assert M.chat_parser().parse_args(["--port", "9000"]).port == 9000
    assert M.methods_parser().parse_args(["--results"]).results


def test_method_ids_cover_table3():
    assert len(methods.METHODS) == 22
    assert set(m.key for m in methods.METHODS.values()) == {
        "dimgen", "rdo", "jlsel", "as", "fade", "ml3c", "lrn3", "lpb", "lp4b", "jlp", "rbr", "rad", "opr", "tfr",
        "opo", "ndt", "ncf", "qk3", "qkvoe", "asejlp", "qfull", "qhard"}


@pytest.mark.parametrize("mid", sorted(methods.METHODS))
@pytest.mark.parametrize("phase", ["train", "validate", "test"])
def test_every_method_plans(mid, phase, tmp_path):
    plan = methods.plan(mid, "qwen3-1.7b", phase, jlens="j.npz", work=str(tmp_path))   # nothing resolved yet
    for module, argv, step in plan:
        assert argv[:2] == ["--model", "qwen3-1.7b"] and "--fit-data" in argv
        if step.jlens:
            assert argv[argv.index("--jlens") + 1] == "j.npz"
    own = methods.STAGES[methods.METHODS[mid].needs[-1][0]]
    assert all(s.phase == phase for (_m, _a, s) in plan if s in own.steps) or phase == "train"


def test_qset_inputs_resolved_lazily(tmp_path):
    """qset's onpolicy_edit inputs are found when the step runs (after onpolicy_edit's data step), not at planning."""
    plan = methods.plan("qset_vhard", "qwen3-1.7b", "train", work=str(tmp_path))
    step = next(s for (_m, _a, s) in plan if s.resolve is not None)
    with pytest.raises(SystemExit):
        methods.finalize([], step, str(tmp_path), "qwen3-1.7b")
    base = tmp_path / "outputs" / "onpolicy_edit" / "qwen3-1.7b" / "gsm8k"
    (base / "data" / "k1" / "keep_k2").mkdir(parents=True)
    (base / "gens").mkdir()
    (base / "gens" / "opfit_op_none.jsonl").write_text("")
    got = methods.finalize([], step, str(tmp_path), "qwen3-1.7b")
    assert got[0] == "--qset-states-dir" and got[1].endswith("keep_k2")


@pytest.mark.parametrize("phase", ["train", "validate", "test"])
def test_dry_run_qset_fresh_workdir(phase, tmp_path):
    assert M.run_phase(phase, ["--method", "qset_vfull", "--work-dir", str(tmp_path), "--dry-run"]) == 0


def test_jlens_methods_require_lens():
    with pytest.raises(SystemExit):
        methods.plan("dim_jlens", "qwen3-1.7b", "validate", jlens=None, work=".")


@pytest.mark.parametrize("phase", ["train", "validate", "test"])
def test_dry_run_sand_and_wsp(phase, tmp_path, capsys):
    assert M.run_phase(phase, ["--method", "sand", "--work-dir", str(tmp_path), "--dry-run"]) == 0
    assert M.run_phase(phase, ["--method", "dim_gen", "--work-dir", str(tmp_path), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "SAND_STEP" in out


PARSERS = [lambda: M.phase_parser("train"), lambda: M.phase_parser("validate"), lambda: M.phase_parser("test"),
           M.math500_parser, M.data_parser, M.jlens_parser, M.chat_parser, M.methods_parser, M.speed_parser,
           M.loopfix_parser, M.loopvec_parser, M.paged35_parser]
MAINS = [M.train_main, M.validate_main, M.test_main, M.math500_main, M.data_main, M.jlens_main, M.chat_main,
         M.methods_main, M.speed_main, M.loopfix_main, M.loopvec_main, M.paged35_main]


@pytest.mark.parametrize("main", MAINS)
def test_entry_point_help(main, capsys):
    with pytest.raises(SystemExit) as ex:
        main(["--help"])
    assert ex.value.code == 0 and "usage:" in capsys.readouterr().out


def test_test_help_documents_the_flags(capsys):
    with pytest.raises(SystemExit):
        M.test_main(["--help"])
    out = capsys.readouterr().out
    for flag in ("--engine", "--kv-cache", "--sand-mode", "--rows", "--fallback-rows", "--kv-budget", "--mem-line-gib",
                 "--park", "--readmit", "--fallback-order"):
        assert flag in out


def test_dry_run_deploy_prints_the_settings(tmp_path, capsys):
    assert M.test_main(["--method", "sand", "--work-dir", str(tmp_path), "--dry-run", "--kv-cache", "8bit"]) == 0
    assert "engine=paged kv_cache=8bit" in capsys.readouterr().out


def test_speed_table_empty(tmp_path, capsys):
    assert M.speed_main(["--work-dir", str(tmp_path)]) == 0
    assert "no timed results" in capsys.readouterr().out


def test_chat_dry_run_passes_engine(tmp_path, capsys):
    assert M.chat_main(["--work-dir", str(tmp_path), "--dry-run", "--kv-cache", "8bit"]) == 0
    out = capsys.readouterr().out
    assert "--engine paged --kv-cache 8bit" in out and "app.py" in out


def test_unsupported_combination_refused_before_anything_runs(tmp_path):
    with pytest.raises(SystemExit, match="not supported"):
        M.test_main(["--method", "sand", "--model", "minicpm5-1b", "--engine", "padded", "--kv-cache", "8bit",
                     "--work-dir", str(tmp_path), "--dry-run"])
    with pytest.raises(SystemExit, match="not supported"):
        M.math500_main(["--model", "minicpm5-1b", "--engine", "padded", "--kv-cache", "rot4",
                        "--work-dir", str(tmp_path), "--dry-run"])
    assert M.test_main(["--method", "sand", "--model", "minicpm5-1b", "--kv-cache", "rot4",
                        "--work-dir", str(tmp_path), "--dry-run"]) == 0


def test_loopvec_dry_run_plans_every_step_on_an_empty_work_dir(tmp_path, capsys):
    """sand-loopvec --dry-run: every step prints its driver command (cwd = the work dir) and runs nothing; stage options
    pass through unchanged; nothing is written to the (empty) work dir."""
    from sand_steer import qwen35 as Q
    assert Q.LOOPVEC_STEPS == ("key", "plan", "gpu_check", "smoke", "fit_sample", "fit_vec", "val_grid", "test", "report")
    for step in Q.LOOPVEC_STEPS:
        assert M.loopvec_main(["--step", step, "--work-dir", str(tmp_path), "--dry-run"]) == 0
        line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("SAND_STEP")][-1]
        assert line.startswith(f"SAND_STEP cwd={tmp_path} ")
        assert line.endswith(f"sand_steer._exec sand_steer.qwen35:loopvec_step --step {step}")
    assert os.listdir(tmp_path) == []
    assert M.loopvec_main(["--step", "val_grid", "--chunk", "8", "--out-root", "outputs/lv", "--research-yield",
                           "--grid-layers", "15", "--modes", "gproj", "--work-dir", str(tmp_path), "--dry-run"]) == 0
    assert ("sand_steer.qwen35:loopvec_step --step val_grid --chunk 8 --out-root outputs/lv --research-yield "
            "--grid-layers 15 --modes gproj") in capsys.readouterr().out
    for stage, step in (("loopfix", "memfit_plan"), ("math500_08b", "math_eon"), ("m08_32k", "cont")):
        assert M.loopvec_main(["--stage", stage, "--step", step, "--work-dir", str(tmp_path), "--dry-run"]) == 0
        assert f"sand_steer.qwen35:loopvec_step --stage {stage} --step {step}" in capsys.readouterr().out
    assert M.loopvec_main(["--stage", "m08_32k", "--step", "cont", "--chunk", "0", "--work-dir", str(tmp_path),
                           "--dry-run"]) == 0
    with pytest.raises(SystemExit):
        M.loopvec_main(["--step", "lean", "--work-dir", str(tmp_path), "--dry-run"])        # not a loopvec step
    with pytest.raises(SystemExit):
        M.loopvec_main(["--stage", "sand_models", "--step", "key", "--work-dir", str(tmp_path), "--dry-run"])
    with pytest.raises(SystemExit):
        M.loopvec_main(["--step", "key", "--chunk", "0", "--work-dir", str(tmp_path), "--dry-run"])
    with pytest.raises(SystemExit):
        M.loopvec_main(["--work-dir", str(tmp_path), "--dry-run"])                          # --step is required
