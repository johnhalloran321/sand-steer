"""The research stages' own CPU tests (tiny random models, MLX on CPU), copied from the research repository with their
repository root replaced by a throw-away overlay: <tmp>/scripts and <tmp>/src -> the vendored
src/sand_steer/_research tree, <tmp>/tests -> this directory. They exercise each Table 3 method's fit / apply code and
SAND's engines on tiny models. Tests of research-only scaffolding are skipped with a reason: the queue shell scripts
(logs/queue_*.sh, not shipped), patch files, and the paper run's stored outputs (not shipped)."""
from __future__ import annotations

import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GH = os.path.abspath(os.path.join(HERE, "..", ".."))
VENDORED = os.path.join(GH, "src", "sand_steer", "_research")

if not os.environ.get("SAND_TEST_ROOT"):
    _root = tempfile.mkdtemp(prefix="sand_test_root_")
    os.symlink(os.path.join(VENDORED, "scripts"), os.path.join(_root, "scripts"))
    os.symlink(os.path.join(VENDORED, "src"), os.path.join(_root, "src"))
    os.symlink(HERE, os.path.join(_root, "tests"))
    os.environ["SAND_TEST_ROOT"] = _root
for _k in ("SANDM_REPO", "SMATH_REPO", "ASE_REPO", "QSET_REAL_ROOT", "Q35_REPO"):
    os.environ.setdefault(_k, os.environ["SAND_TEST_ROOT"])
_src = os.path.join(GH, "src")
if _src not in sys.path:
    sys.path.insert(0, _src)

STORED = "needs the paper run's stored outputs (not shipped)"
QUEUE = "tests a research queue shell script (logs/queue_*.sh, not shipped)"
GATE = "needs ds_check, the research gate / ladder driver (not shipped)"
GPUCHK = "tests a research GPU-check script (qk_gpu_checks / ridge_gpu_check / te_gate_gpu_check / fu_gpu_checks; " \
         "not shipped: the CLI runs no gpu_check step)"
DIAG = "runs a research analysis script (compare_step0.py / ci_size.py, not shipped)"
PATCHTREE = "asserts that a module was imported from a per-revision research patch tree (one copy is shipped)"
EXT = "needs third-party reference files (model-card text, weight-space-lp's source; not shipped)"
SUPERSEDED = "written against an earlier revision's interfaces; a later revision's test of the same behaviour runs"
# Explicit node ids (file::test); every other copied test runs. Reviewed one by one against the originals.
SKIP = {
    "qset_nudge/test_qset_mlx.py::test_item1_arm_name_parity_on_real_outputs": STORED,
    "qk_backprop/test_qk_mlx.py::test_patch_touches_no_existing_file": "checks a research patch file (not shipped)",
    "qk_backprop/test_qk_pipeline.py::test_trimmed_smoke_args_exercise_every_5b_path": QUEUE,
    "decode_speed/test_ds_kv8.py::test_bf16_precondition_reproduces_the_stored_results": STORED,
    "decode_speed/test_ds_kv8.py::test_bf16_precondition_is_hard": STORED,
    "decode_speed/test_ds_kv8.py::test_queue_kv8_steps": QUEUE,
    "decode_speed/test_ds_paged.py::test_pool_relief_restarts_instead_of_failing_and_capture_is_positional": GATE,
    "decode_speed/test_ds_qpaged.py::test_no_silent_dense_fallback": GATE,
    "decode_speed/test_ds_qpaged.py::test_opt_arms_exist_on_a1_only_and_need_the_gates": GATE,
    "decode_speed/test_ds_qpaged.py::test_queue_phase2_steps": QUEUE,
    "qk_backprop/test_qk_mlx.py::test_q3_rev5_rule_tolerates_a_bf16_near_tie_needs_power_and_catches_no_op_edits": GPUCHK,
    "qk_backprop/test_qk_mlx.py::test_explicit_sdpa_matches_mx_fast_forward": GPUCHK,
    "qk_backprop/test_qk_mlx.py::test_q5_rev5_passes_on_cpu_and_explains_the_rev4_failure": GPUCHK,
    "qk_backprop/test_qk_mlx.py::test_q5_catches_a_wrong_factor_gradient": GPUCHK,
    "qk_backprop/test_qk_mlx.py::test_q5_catches_a_small_gradient_error_shared_with_the_explicit_reference": GPUCHK,
    "qk_backprop/test_qk_mlx.py::test_q5_and_q5b_catch_a_wrong_sdpa_vjp": GPUCHK,
    "qk_backprop/test_qk_mlx.py::test_q5b_real_attention_shapes_pass_on_cpu": GPUCHK,
    "qk_backprop/test_qk_pipeline.py::test_gpu_check_script_runs_on_the_hybrid": GPUCHK,
    "ridge_edit/test_ridge_pipeline.py::test_gpu_check_script_runs_on_cpu": GPUCHK,
    "think_edit/test_loop_gate.py::test_gpu_check_row_picker_and_parser": GPUCHK,
    "think_followups/test_pipeline.py::test_gpu_check_script_runs_on_the_hybrid": GPUCHK,
    "think/test_think_steer.py::test_penalties_in_config_and_output_path": DIAG,
    "think/test_think_steer.py::test_ci_size_script": DIAG,
    # ---- loopfix_08b (Qwen3.5-0.8B). The research tests were written per revision against per-revision patch trees.
    "loopfix_08b/test_lf_engine_v4g.py::test_imports_are_4g": PATCHTREE,
    "loopfix_08b/test_lf_engine_v4i.py::test_imports_are_4i": PATCHTREE,
    "loopfix_08b/test_lf_fit_v4k1.py::test_imports_are_4k": PATCHTREE,
    "loopfix_08b/test_lf_lean_v4j.py::test_imports_are_4j": PATCHTREE,
    "loopfix_08b/test_lf_memfit_v4l2.py::test_imports": PATCHTREE,
    "loopfix_08b/test_lf_on_engine_v4m.py::test_imports": PATCHTREE,
    "loopfix_08b/test_lf_off_v4f.py::test_imports_are_4f": PATCHTREE,
    "loopfix_08b/test_lf_nudge_v4h.py::test_imports_are_4h": PATCHTREE,
    "loopfix_08b/test_lf_wrapped_v4e2.py::test_imports_are_4e": PATCHTREE,
    "loopfix_08b/test_lf_nudge_read_v4l1.py::test_imports": PATCHTREE,
    "loopfix_08b/test_lf_astra.py::test_card_values": EXT,
    "loopfix_08b/test_lf_off_v4f.py::test_settings_and_streams": EXT,
    "loopfix_08b/test_lf_loops.py::test_source_verbatim": EXT,
    "loopfix_08b/test_lf_engine_v4g.py::test_enter_engine": SUPERSEDED,
    "loopfix_08b/test_lf_engine_v4i.py::test_enter_engine_paths": SUPERSEDED,
    "loopfix_08b/test_lf_yield.py::test_yield_reason_and_chunks": SUPERSEDED,
}


def pytest_collection_modifyitems(config, items):
    for it in items:
        rel = os.path.relpath(str(it.fspath), HERE).replace(os.sep, "/")
        why = SKIP.get(f"{rel}::{it.originalname or it.name}")
        if why:
            it.add_marker(pytest.mark.skip(reason=f"research scaffolding: {why}"))
