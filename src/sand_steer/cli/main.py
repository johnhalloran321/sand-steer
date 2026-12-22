"""Entry points: sand-data, sand-methods, sand-train, sand-validate, sand-test, sand-eval-math500, sand-jlens,
sand-chat, sand-speed, sand-loopfix, sand-loopvec, sand-paged35. Every parser is built by a `*_parser()` function (tested
without running anything)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from .. import paths, registry
from ..methods import ALL_METHODS, METHODS, PHASES

ENGINE_NOTE = ("QuickSAND is the default: --engine paged (paged KV pool, block tables, copy-on-write "
               "prefixes, the paged Metal attention kernel, chunked re-admission, longest-first admission and the "
               "deploy scheduling policy) with a bf16 KV cache, memory-fit sized per pass. --engine padded is SAND-base "
               "(mlx-vlm's padded cache), kept for comparison. Unsupported engine / cache / model combinations are "
               "refused before the model loads (README: support matrix).")


def _common(ap: argparse.ArgumentParser, method: bool = True) -> None:
    if method:
        ap.add_argument("--method", default="sand", choices=ALL_METHODS,
                        help="sand (default) or a Table 3 method id (`sand-methods` lists them)")
    ap.add_argument("--model", default=registry.DEFAULT_MODEL, choices=sorted(registry.MODELS))
    ap.add_argument("--repo", default=None, help="checkpoint repo id / local path (default: the registry's)")
    ap.add_argument("--work-dir", default=None, help="runs root (default $SAND_STEER_HOME or XDG data dir)")
    ap.add_argument("--dry-run", action="store_true", help="print the research steps, run nothing")


def _hub_args(src, g) -> None:
    src.add_argument("--nudge-from-hub", default=None, metavar="REPO_ID",
                     help="released nudge from the Hugging Face Hub, e.g. sand-steer/qwen3-1.7b-sand-nudge (checked "
                          "against --model and its manifest's vec_sha)")
    g.add_argument("--nudge-revision", default=None, help="--nudge-from-hub: branch, tag or commit (default main)")


def _hub_artifact(a) -> Optional[str]:
    """--nudge-from-hub: download + check the released nudge, return its local directory (None without the flag)."""
    if not getattr(a, "nudge_from_hub", None):
        if getattr(a, "nudge_revision", None):
            raise SystemExit("--nudge-revision needs --nudge-from-hub")
        return None
    if a.artifact:
        raise SystemExit("--nudge-from-hub and --artifact are mutually exclusive")
    if getattr(a, "nudge_layer", None) is not None or getattr(a, "nudge_alpha", None) is not None:
        raise SystemExit("--nudge-from-hub takes layer and alpha from the released manifest (drop --nudge-layer / "
                         "--nudge-alpha)")
    if getattr(a, "pick", "sand") != "sand":
        raise SystemExit("--nudge-from-hub replaces the local pick (drop --pick)")
    if a.dry_run:
        return f"hf://{a.nudge_from_hub}" + (f"@{a.nudge_revision}" if a.nudge_revision else "")
    from .. import artifacts
    return artifacts.fetch_hub_nudge(a.nudge_from_hub, a.model, a.nudge_revision)


def _engine_args(ap: argparse.ArgumentParser) -> None:
    from ..sand.engines import DEFAULT_ENGINE, DEFAULT_KV_CACHE, ENGINES, KV_CACHES
    from ..sand.policy import FALLBACK_ORDER, PARK, READMIT
    g = ap.add_argument_group("SAND decoding (QuickSAND by default)", ENGINE_NOTE)
    g.add_argument("--sand-mode", default="cascade", choices=("cascade", "live"),
                   help="cascade (default for batched runs; Algorithm 2: both drafts first, thinking-on only where they "
                        "disagree or give no answer) | live (Algorithm 1: three rows in lockstep, thinking-on stopped "
                        "when the drafts agree)")
    g.add_argument("--engine", default=DEFAULT_ENGINE, choices=ENGINES,
                   help="paged (default: QuickSAND) | padded (SAND-base, for comparison)")
    g.add_argument("--kv-cache", default=DEFAULT_KV_CACHE, choices=KV_CACHES,
                   help="bf16 (default) | 8bit (8-bit, group 64, last layer bf16) | rot4 (Hadamard-rotated 4-bit, "
                        "first and last layers bf16)")
    g.add_argument("--rows", "--max-rows", dest="rows", type=int, default=None,
                   help="concurrent rows of the draft pass (and of the fallback pass unless --fallback-rows); default: "
                        "the per-pass memory-fit rows of the model")
    g.add_argument("--fallback-rows", type=int, default=None, help="concurrent rows of the thinking-on fallback pass")
    g.add_argument("--kv-budget", type=int, default=None,
                   help="KV token budget per pass (default: the largest that fits the memory line)")
    g.add_argument("--mem-line-gib", type=float, default=None,
                   help="predicted-peak memory line for sizing (default: 9/16 of the device memory, 9.0 GiB on 16 GB)")
    g.add_argument("--park", default=None, choices=PARK, help="paged: which row to park when memory runs short (default youngest)")
    g.add_argument("--readmit", default=None, choices=READMIT, help="paged: re-admission test for parked rows (default alloc)")
    g.add_argument("--fallback-order", default=None, choices=FALLBACK_ORDER,
                   help="paged cascade: admit fired questions longest draft first (draft, default) or longest prompt "
                        "first")
    g.add_argument("--no-mem-guard", action="store_true", help="disable the in-process memory guard")
    g.add_argument("--admit-rows", type=int, default=None, help="advanced: admission wave size (default: rows)")
    g.add_argument("--kv-fail-token-rows", type=int, default=None, help="advanced: absolute fail line")
    g.add_argument("--paged-pool-tokens", type=int, default=None, help="advanced: pool size in tokens")
    g.add_argument("--prefill-step", type=int, default=512)
    g.add_argument("--paged-block-size", type=int, default=32)
    g.add_argument("--paged-impl", default="auto", choices=("auto", "metal", "ref"),
                   help="paged attention: auto (Metal kernel on the GPU, pure-MLX reference on CPU) | metal | ref")
    src = g.add_mutually_exclusive_group()
    src.add_argument("--nudge-vector", default=None, help="npz with array `vector` (overrides the artifact)")
    _hub_args(src, g)
    g.add_argument("--nudge-layer", type=int, default=None)
    g.add_argument("--nudge-alpha", type=float, default=None, help="multiplier on the vector (raw = 1)")
    g.add_argument("--artifact", default=None, help="nudge artifact dir (default artifacts/<model>/<pick>_pick)")
    g.add_argument("--limit", type=int, default=0, help="first N questions only (smoke)")


def engine_opts(a):
    from ..sand.engines import EngineOpts
    return EngineOpts(engine=a.engine, kv_cache=a.kv_cache, rows=a.rows, fallback_rows=a.fallback_rows,
                      kv_budget=a.kv_budget, mem_line_gib=a.mem_line_gib, admit_rows=a.admit_rows,
                      kv_fail_token_rows=a.kv_fail_token_rows, paged_pool_tokens=a.paged_pool_tokens,
                      prefill_step=a.prefill_step, paged_block_size=a.paged_block_size, paged_impl=a.paged_impl,
                      park=a.park or "youngest", readmit=a.readmit or "alloc",
                      fallback_order=a.fallback_order or "draft",
                      explicit_policy=tuple(k for k in ("park", "readmit", "fallback_order") if getattr(a, k)),
                      mem_guard=False if a.no_mem_guard else None,
                      mem_soft_gib=getattr(a, "mem_soft_gib", None), mem_hard_gib=getattr(a, "mem_hard_gib", None),
                      model=a.model)


def phase_parser(phase: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=f"sand-{phase}", description=f"{phase} phase of a method (selection on the "
                                 "validation split by the selection gate, one evaluation on test; see README)")
    _common(ap)
    ap.add_argument("--jlens", default=None, help="converted J-lens npz (J-lens methods; default: sand-jlens output)")
    ap.add_argument("--only-own", action="store_true", help="WSP: skip prerequisite stages (train phase)")
    g = ap.add_argument_group("SAND train / validate (sand_models driver)")
    g.add_argument("--skip-preflight", action="store_true", help="skip sand_models' CPU fact checks of the snapshot")
    g.add_argument("--mem-soft-gib", type=float, default=None, help="in-process memory guard soft line (GiB)")
    g.add_argument("--mem-hard-gib", type=float, default=None, help="hard line: BC_MEM_FAIL")
    if phase == "test":
        g.add_argument("--protocol", default="deploy", choices=("deploy", "paper"),
                       help="deploy (default): decode the pick once on test with --sand-mode / --engine; paper: "
                            "sand_models test + report (full rows, derived accountings, base engine)")
        g.add_argument("--pick", default="sand", choices=("sand", "nudge"), help="which val pick to test")
        g.add_argument("--split", default="test", choices=("test", "val"),
                       help="deploy: decode on test (default; on 16 GB at the research deploy sizes, paper tab:runtimegsm) "
                            "or val (Qwen3-1.7B on 16 GB: the runtime ladder's sizes and no deploy policy, tab:speeda1)")
        _engine_args(ap)
    return ap


def _sm_extra(a) -> List[str]:
    out = []
    if a.mem_soft_gib is not None:
        out += ["--mem-soft-gib", str(a.mem_soft_gib)]
    if a.mem_hard_gib is not None:
        out += ["--mem-hard-gib", str(a.mem_hard_gib)]
    return out


def _jlens_arg(a, work) -> Optional[str]:
    if a.jlens:
        return a.jlens
    from .. import jlens
    if a.model in jlens.SUPPORTED and os.path.exists(jlens.npz_path(work, a.model)):
        return os.path.relpath(jlens.npz_path(work, a.model), work)
    return None


def run_phase(phase: str, argv=None) -> int:
    a = phase_parser(phase).parse_args(argv)
    work = paths.work_dir(a.work_dir)
    repo = a.repo or registry.get(a.model).repo
    if (getattr(a, "nudge_from_hub", None) or getattr(a, "nudge_revision", None)) and (
            a.method != "sand" or a.protocol == "paper"):
        raise SystemExit("--nudge-from-hub needs --method sand --protocol deploy")
    if a.method == "sand":
        from ..sand import pipeline as P
        if phase == "train":
            P.train(a.model, repo, work, _sm_extra(a), a.skip_preflight, a.dry_run)
        elif phase == "validate":
            P.validate(a.model, repo, work, _sm_extra(a), a.dry_run)
        elif a.protocol == "paper":
            P.test_paper(a.model, repo, work, _sm_extra(a), a.dry_run)
        else:
            from ..sand.engines import check_supported
            check_supported(registry.get(a.model).family, a.engine, a.kv_cache)
            hub = _hub_artifact(a)
            if a.dry_run:
                print(f"SAND_STEP deploy test {a.model} mode={a.sand_mode} engine={a.engine} kv_cache={a.kv_cache} "
                      f"pick={a.pick}" + (f" artifact={hub}" if hub else ""))
                return 0
            art = hub or a.artifact
            if a.nudge_vector:
                art = _adhoc_artifact(a, work, repo)
            P.test_deploy(a.model, repo, work, a.sand_mode, engine_opts(a), pick="hub" if hub else a.pick, limit=a.limit, artifact=art,
                          split=a.split)
        return 0
    from .. import methods, research
    m = METHODS[a.method]
    if not registry.get(a.model).wsp_tested:
        print(f"SAND_WARN {a.method} on {a.model}: Table 3 methods were only run on qwen3-1.7b (UNTESTED here)",
              flush=True)
    jl = _jlens_arg(a, work) if m.jlens else None
    for module, argv_, step in methods.plan(a.method, a.model, phase, jlens=jl, work=work,
                                            include_prereqs=not a.only_own):
        if step.resolve is not None:
            argv_ = argv_ + ["<resolved at run time>"] if a.dry_run else methods.finalize(argv_, step, work, a.model)
        rc = research.run(module, argv_, work, model=a.model, repo=a.repo, dry_run=a.dry_run)
        if rc != 0:
            print(f"SAND_FAIL {module} step {step.sid} exited {rc}", file=sys.stderr)
            return rc
    if phase == "test" and not a.dry_run:
        print(json.dumps(methods.read_result(work, a.method, a.model), indent=1, default=str)[:4000])
    return 0


def _adhoc_artifact(a, work, repo) -> str:
    import numpy as np
    from .. import artifacts
    if a.nudge_layer is None or a.nudge_alpha is None:
        raise SystemExit("--nudge-vector needs --nudge-layer and --nudge-alpha")
    v = np.load(a.nudge_vector)["vector"]
    d = os.path.join(work, paths.ARTIFACTS, a.model, "adhoc")
    artifacts.save_nudge(d, v, a.model, repo, a.nudge_layer, "custom", a.nudge_alpha,
                         source=dict(file=os.path.basename(a.nudge_vector)), selected_by="user (CLI)")
    return d


def train_main(argv=None) -> int:
    return run_phase("train", argv)


def validate_main(argv=None) -> int:
    return run_phase("validate", argv)


def test_main(argv=None) -> int:
    return run_phase("test", argv)


def data_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sand-data", description="fetch the pinned GSM8K / MATH-500 / MATH datasets "
                                 "from the Hugging Face Hub and build the jsonl files")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--force", action="store_true")
    return ap


def data_main(argv=None) -> int:
    from .. import data
    a = data_parser().parse_args(argv)
    data.fetch(paths.work_dir(a.work_dir), force=a.force)
    return 0


def methods_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sand-methods", description="list methods, their stages and stored results")
    ap.add_argument("--model", default=registry.DEFAULT_MODEL, choices=sorted(registry.MODELS))
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--results", action="store_true", help="also print each method's stored val / test result")
    return ap


def methods_main(argv=None) -> int:
    from .. import methods
    a = methods_parser().parse_args(argv)
    print("sand            SAND (Algorithm 1), optimized decoding by default")
    for mid, m in METHODS.items():
        stages = " -> ".join(s for s, _ in m.needs)
        print(f"{mid:18s} {m.row}  [{m.key}]  stages: {stages}{'  (needs J-lens)' if m.jlens else ''}")
        if a.results:
            print("    ", json.dumps(methods.read_result(paths.work_dir(a.work_dir), mid, a.model), default=str)[:300])
    return 0


def math500_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sand-eval-math500", description="MATH-500 transfer evaluation of a GSM8K "
                                 "nudge artifact with SAND (Hendrycks is_equiv grading)")
    _common(ap, method=False)
    ap.add_argument("--levels", default="1,2,3,4,5", help="MATH levels to keep (paper headline: 1,2,3,4)")
    ap.add_argument("--n-test", type=int, default=300, help="test ids by the GSM8K split rule (500 = all)")
    ap.add_argument("--pick", default="sand", choices=("sand", "nudge"))
    ap.add_argument("--plain", action="store_true", help="also run SAND with the plain v = 0 second sample")
    ap.add_argument("--on-reference", action="store_true", help="also decode thinking-on alone on every question")
    _engine_args(ap)
    return ap


def math500_main(argv=None) -> int:
    from ..eval import math500
    a = math500_parser().parse_args(argv)
    work = paths.work_dir(a.work_dir)
    repo = a.repo or registry.get(a.model).repo
    levels = [int(x) for x in a.levels.split(",") if x.strip()]
    from ..sand.engines import check_supported
    check_supported(registry.get(a.model).family, a.engine, a.kv_cache)
    hub = _hub_artifact(a)
    art = hub or (_adhoc_artifact(a, work, repo) if a.nudge_vector else (
        a.artifact or os.path.join(work, paths.ARTIFACTS, a.model, f"{a.pick}_pick")))
    if a.dry_run:
        print(f"SAND_STEP math500 {a.model} artifact={art} levels={levels} mode={a.sand_mode} engine={a.engine} "
              f"kv_cache={a.kv_cache}")
        return 0
    math500.evaluate(work, a.model, repo, art, a.sand_mode, engine_opts(a), n_test=a.n_test, levels=levels,
                     limit=a.limit, plain=a.plain, on_reference=a.on_reference)
    return 0


def jlens_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sand-jlens", description="fetch Neuronpedia's pinned pre-fitted Qwen3-1.7B "
                                 "Jacobian lens (Apache-2.0, sha256-checked) and convert it (needs the [jlens] extra)")
    ap.add_argument("--model", default="qwen3-1.7b", choices=["qwen3-1.7b"])
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap


def jlens_main(argv=None) -> int:
    from .. import jlens
    a = jlens_parser().parse_args(argv)
    print(jlens.fetch(paths.work_dir(a.work_dir), a.model, dry=a.dry_run))
    return 0


def chat_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sand-chat", description="launch the Streamlit multi-turn chat UI (needs the "
                                 "[ui] extra); SAND on/off is chosen before the session starts (live mode)")
    _common(ap, method=False)
    from ..sand.engines import DEFAULT_ENGINE, DEFAULT_KV_CACHE, ENGINES, KV_CACHES
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--artifact", default=None, help="nudge artifact (default artifacts/<model>/sand_pick)")
    _hub_args(src, ap)
    ap.add_argument("--engine", default=DEFAULT_ENGINE, choices=ENGINES, help="default engine shown in the UI")
    ap.add_argument("--kv-cache", default=DEFAULT_KV_CACHE, choices=KV_CACHES, help="default KV cache shown in the UI")
    ap.add_argument("--port", type=int, default=8501)
    return ap


def chat_main(argv=None) -> int:
    import subprocess
    a = chat_parser().parse_args(argv)
    app = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chat", "app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", app, "--server.port", str(a.port), "--",
           "--model", a.model, "--work-dir", paths.work_dir(a.work_dir)]
    if a.repo:
        cmd += ["--repo", a.repo]
    art = _hub_artifact(a) or a.artifact
    if art:
        cmd += ["--artifact", art]
    cmd += ["--engine", a.engine, "--kv-cache", a.kv_cache]
    if a.dry_run:
        print(" ".join(cmd))
        return 0
    return subprocess.call(cmd)


def speed_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="sand-speed", description="print the runtime table (engine x KV cache x model) "
                                 "from the stored `sand-test` results of one split (script/run_speed.sh runs them)")
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--models", default=None, help="comma-separated models (default: every model with results)")
    ap.add_argument("--split", default="val", choices=("val", "test"))
    ap.add_argument("--sand-mode", default="cascade", choices=("cascade", "live"))
    ap.add_argument("--pick", default="sand", choices=("sand", "nudge"))
    ap.add_argument("--json", action="store_true", help="print JSON rows instead of a table")
    return ap


def speed_main(argv=None) -> int:
    from ..sand import pipeline as P
    a = speed_parser().parse_args(argv)
    models = [m for m in (a.models or "").split(",") if m] or None
    rows = P.speed_table(paths.work_dir(a.work_dir), models, a.split, a.sand_mode, a.pick)
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    base = {r["model"]: r for r in rows if r["engine"] == "padded" and r["kv_cache"] == "bf16"}
    print("| model | engine | KV cache | n | acc | fire | tokens | tok/s | wall (s) | vs padded bf16 | peak GiB | kernel |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        b = base.get(r["model"])
        ratio = f"{r['wall_s'] / b['wall_s']:.2f}x wall" if b and b["wall_s"] else "-"
        print(f"| {r['model']} | {r['engine']} | {r['kv_cache']} | {r['n']} | {100 * r['acc']:.1f} | "
              f"{100 * r['fire']:.1f} | {r['tokens']:.0f} | {r['tok_s']} | {r['wall_s']} | {ratio} | "
              f"{r['mx_peak_gib']} | {r['kernels']} |")
    if not rows:
        print("(no timed results: run script/run_speed.sh first)")
    return 0


def loopfix_parser() -> argparse.ArgumentParser:
    from .. import qwen35 as Q
    route = "\n".join(f"  {s:13s} {kind:8s} {what}" for s, kind, what in Q.LOOPFIX_ROUTE)
    ap = argparse.ArgumentParser(
        prog="sand-loopfix", formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"Qwen3.5-0.8B loop-fix stage: SAND on the model carrying the released weight edit "
                    f"({Q.EDIT_REPO}; fetched and verified at run time, never shipped). One step per call; steps "
                    f"resume from per-question stores.\n\nsteps of the reported route, in order:\n{route}\n\n"
                    f"other driver steps: {', '.join(Q.LOOPFIX_OTHER)}\n\nAny option not listed below is passed to "
                    f"the stage driver unchanged (e.g. --n-sel, --mem-soft-gib; README: Qwen3.5-0.8B).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--step", choices=Q.LOOPFIX_STEPS, help="a loop-fix stage step")
    g.add_argument("--sand-step", choices=Q.SAND_STEPS, help="instead: one step of the full SAND pipeline (as "
                   "sand-train / sand-validate / sand-test run it) on the edited variant; needs `--step onboard` first")
    ap.add_argument("--variant", default=Q.VARIANT, choices=Q.VARIANTS, help="--sand-step only: thinking-on cap "
                    "32,768 (default) or 8,192 (-c8k)")
    ap.add_argument("--engine", choices=Q.LOOPFIX_ENGINES, default=None, help="lean / memfit: padded (default) or "
                    "paged35, the Qwen3.5 paged KV engine; used only if its checks passed for the current code "
                    "(`sand-paged35`), else the step says so and runs padded")
    ap.add_argument("--on-engine", choices=Q.LOOPFIX_ENGINES, default=None, help="nudge_fit / nudge_val: engine of "
                    "their unsteered thinking-on passes")
    ap.add_argument("--decoder-profile", choices=Q.LOOPFIX_PROFILES, default=None, help="main (default), retry, or a "
                    "memory-fit profile: fit35 (paged35 only: 32 rows, 322,000 / 326,000 token-rows) or fit_f2 "
                    "(padded only: 20 rows, 310,000 / 320,000)")
    ap.add_argument("--chunk", type=int, default=None, help="questions per resumable chunk (driver default 16; not "
                    "part of any store key)")
    ap.add_argument("--out-root", default=None, help="stage outputs, relative to the work directory (default "
                    "outputs/loopfix_08b)")
    ap.add_argument("--research-yield", action="store_true", help="research-only: before each chunk, stop with exit "
                    "code 75 if <work-dir>/logs/gpu_hold exists or a demo-video job is queued / running (re-run to "
                    "resume). Off by default")
    ap.add_argument("--work-dir", default=None, help="runs root (default $SAND_STEER_HOME or XDG data dir)")
    ap.add_argument("--dry-run", action="store_true", help="print the driver command, run nothing")
    return ap


def loopfix_main(argv=None) -> int:
    from .. import qwen35 as Q, research
    a, extra = loopfix_parser().parse_known_args(argv)
    if a.chunk is not None and a.chunk < 1:
        raise SystemExit("--chunk must be >= 1")
    if a.decoder_profile == "fit35" and a.engine != "paged35":
        raise SystemExit("--decoder-profile fit35 is for --engine paged35 only (padded: fit_f2)")
    if a.decoder_profile == "fit_f2" and a.engine == "paged35":
        raise SystemExit("--decoder-profile fit_f2 is for the padded engine only (paged35: fit35)")
    work = paths.work_dir(a.work_dir)
    opts: List[str] = []
    if a.research_yield:
        opts.append("--research-yield")
    if a.step and a.variant != Q.VARIANT:
        raise SystemExit("--variant applies to --sand-step only")
    if a.sand_step:
        if a.engine or a.on_engine or a.chunk or a.out_root or a.decoder_profile in ("fit35", "fit_f2"):
            raise SystemExit("--sand-step takes --variant, --decoder-profile main|retry and the SAND pipeline's own "
                             "options only")
        dp = ["--decoder-profile", a.decoder_profile] if a.decoder_profile else []
        return research.run("sand_steer.qwen35:sand_step", ["--model", a.variant, "--step", a.sand_step] + dp + opts
                            + extra, work, dry_run=a.dry_run)
    for flag, v in (("--engine", a.engine), ("--on-engine", a.on_engine), ("--decoder-profile", a.decoder_profile),
                    ("--chunk", a.chunk), ("--out-root", a.out_root)):
        if v is not None:
            opts += [flag, str(v)]
    return research.run("sand_steer.qwen35:loopfix_step", ["--step", a.step] + opts + extra, work, dry_run=a.dry_run)


def loopvec_parser() -> argparse.ArgumentParser:
    from .. import qwen35 as Q
    route = "\n".join(f"  {s:11s} {kind:4s} {what}" for s, kind, what in Q.LOOPVEC_ROUTE)
    ap = argparse.ArgumentParser(
        prog="sand-loopvec", formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"Loop-vector stage on {Q.MODEL} carrying the released weight edit: a loop vector fitted on the "
                    f"edited model's own thinking-on loops on MATH-train, applied on top of the edit (projection or "
                    f"subtraction, ungated or switched on at the first loop fire) and evaluated on MATH-500 at the "
                    f"32,768 cap, alone and as SAND's thinking-on fallback, against a forced `</think>` at the first "
                    f"fire. One step per call; steps resume from per-question stores.\n\nsteps, in order:\n{route}"
                    f"\n\nThe stage reads the stored rows of three earlier stages, run first with --stage on the same "
                    f"code: loopfix (onboard, the GSM8K nudge steps, memfit_plan), math500_08b (math_eon and the "
                    f"drafts), m08_32k (cont); their steps are checked by their drivers. Every step builds "
                    f"<work-dir>/data/think/math500/ids_seed0.json once from the sand-data files (checked against "
                    f"its pinned sha1).\n\nAny option not listed below is passed to the stage driver unchanged (e.g. "
                    f"--grid-layers, --modes, --strengths, --k, --mem-soft-gib; its settings enter the store keys).")
    ap.add_argument("--stage", default="loopvec", choices=tuple(Q.LOOPVEC_STAGES), help="loopvec (default) or a "
                    "prerequisite stage run on the loop-vector stage's code")
    ap.add_argument("--step", required=True, help="a step of the stage (loopvec: " + ", ".join(Q.LOOPVEC_STEPS) + ")")
    ap.add_argument("--chunk", type=int, default=None, help="rows per engine run (driver default; not part of any "
                    "store key)")
    ap.add_argument("--out-root", default=None, help="stage outputs, relative to the work directory (default "
                    "outputs/<stage>)")
    ap.add_argument("--research-yield", action="store_true", help="research-only: before each engine run, stop with "
                    "exit code 75 if <work-dir>/logs/gpu_hold exists or a demo-video job is queued / running (re-run to "
                    "resume). Off by default")
    ap.add_argument("--work-dir", default=None, help="runs root (default $SAND_STEER_HOME or XDG data dir)")
    ap.add_argument("--dry-run", action="store_true", help="print the driver command, run nothing")
    return ap


def loopvec_main(argv=None) -> int:
    from .. import qwen35 as Q, research
    ap = loopvec_parser()
    a, extra = ap.parse_known_args(argv)
    if a.stage == "loopvec" and a.step not in Q.LOOPVEC_STEPS:
        ap.error(f"argument --step: invalid choice: {a.step!r} (choose from {', '.join(Q.LOOPVEC_STEPS)})")
    if a.chunk is not None and a.chunk < (0 if a.stage == "m08_32k" else 1):
        raise SystemExit("--chunk must be >= 1 (m08_32k: >= 0, 0 = one run)")
    work = paths.work_dir(a.work_dir)
    opts: List[str] = ([] if a.stage == "loopvec" else ["--stage", a.stage]) + ["--step", a.step]
    for flag, v in (("--chunk", a.chunk), ("--out-root", a.out_root)):
        if v is not None:
            opts += [flag, str(v)]
    if a.research_yield:
        opts.append("--research-yield")
    return research.run("sand_steer.qwen35:loopvec_step", opts + extra, work, dry_run=a.dry_run)


def paged35_parser() -> argparse.ArgumentParser:
    from .. import qwen35 as Q
    steps = "\n".join(f"  {s:17s} {what}" for s, what in Q.PAGED35_STEPS)
    ap = argparse.ArgumentParser(
        prog="sand-paged35", formatter_class=argparse.RawDescriptionHelpFormatter,
        description=f"Checks of paged35, the paged KV engine for Qwen3.5 ({Q.MODEL} only). `sand-loopfix --engine "
                    f"paged35` uses the engine only when kernel35.json and engine35.json exist for the current code "
                    f"and MLX versions.\n\nsteps, in order (each loads the model, except engine35_summary):\n{steps}"
                    f"\n\nAny option not listed below is passed to the check driver unchanged (e.g. --legs, --dtype, "
                    f"--pool-tokens, --mem-line).")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--step", choices=[s for s, _ in Q.PAGED35_STEPS])
    g.add_argument("--status", action="store_true", help="say whether the stored pass files hold for the current "
                   "code (no model load; exit 0 = ready)")
    ap.add_argument("--out", default=None, help="check outputs, relative to the work directory (default "
                    "outputs/decode_speed)")
    ap.add_argument("--plan", action="store_true", help="print the step's memory plan and exit (the driver's own "
                    "--dry-run: no MLX import, no model)")
    ap.add_argument("--require-watchdog", action="store_true", help="research-only: refuse to start unless an "
                    "external memory-watchdog process (mem_watchdog.sh / memguard.sh) is running. Off by default")
    ap.add_argument("--work-dir", default=None, help="runs root (default $SAND_STEER_HOME or XDG data dir)")
    ap.add_argument("--dry-run", action="store_true", help="print the driver command, run nothing")
    return ap


def paged35_main(argv=None) -> int:
    from .. import research
    a, extra = paged35_parser().parse_known_args(argv)
    work = paths.work_dir(a.work_dir)
    out = ["--out", a.out] if a.out else []
    if a.status:
        return research.run("sand_steer.qwen35:paged35_status", out, work, dry_run=a.dry_run)
    opts = ["--step", a.step] + out + (["--dry-run"] if a.plan else []) \
        + (["--require-watchdog"] if a.require_watchdog else [])
    return research.run("sand_steer.qwen35:paged35_step", opts + extra, work, dry_run=a.dry_run)


if __name__ == "__main__":
    sys.exit(test_main())
