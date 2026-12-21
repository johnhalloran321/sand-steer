"""decode_speed rev 3 launcher: run a SAND stage step with the exact speedups of DS_SPEEDUPS for its model's family.

  python -I -u scripts/decode_speed/ds_launch.py --speedups paged,f1,f2 --stage NAME --model M --roots R1,R2 \
      --code <the stage's decode key for M> -- scripts/<stage>/<script>.py <the step's own arguments>
  python -I scripts/decode_speed/ds_launch.py --preflight --speedups ... --models "m1 m2 ..."
  python -I scripts/decode_speed/ds_launch.py --print-variant --speedups ... --model M --roots ... --code K

Run mode, BEFORE anything loads or decodes: (1) the model's family (sand_models' sm_core registry); (2) the wanted
variant = the switches of that family; (3) the effective variant (ds_speedups.effective_variant over the model's TABLE =
its stores under the stage roots with header code == --code): a fresh table takes the wanted variant, a table already
holding baseline rows FALLS BACK to the baseline (DS_FALLBACK, logged; the user's rule: a switch applies only to tables
that have not started), a table with rows of another speedup variant is refused (DS_VARIANT_FAIL rc 1); (4) gate: each
switch actually used needs its passed, current (fingerprinted) phase A check for THIS model, else DS_FAIL rc 1; (5) the
switches are applied, every think_core.RecordStore is guarded (check before the first append, sidecar after it), and
the step's script runs as __main__ (runpy) with sys.argv as if started directly (python -I: no script dir on sys.path;
the stage scripts insert their own). The stage's code, keys and outputs are untouched; under the baseline the step runs
exactly as without the launcher. --print-variant: (1)-(3) only, prints "<variant>\t<reason>" (the queues log it and
key their gpu_check gate marker on a non-baseline variant). --gate-only: (4) for --model / --stage. --preflight: the
model-independent prerequisites (paged: kernel.json + engine.json) for the families of --models.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def loud_fallback(stage, model, switch, why):
    """rev 14: DS_FALLBACK_LOUD on stdout and one line appended to <repo>/logs/stage_gate.log (DS_GATE_LOG overrides
    the path: the CPU tests point it at a temp dir so a launcher run from the patch tree never writes into it)."""
    import time
    line = f"DS_FALLBACK_LOUD {time.strftime('%F %T')} {stage} {model}: {switch} REFUSED by its gate -> baseline ({why})"
    print(line, flush=True)
    try:
        lp = os.environ.get("DS_GATE_LOG") or os.path.join(ROOT, "logs", "stage_gate.log")
        os.makedirs(os.path.dirname(lp), exist_ok=True)
        with open(lp, "a") as f:
            f.write(line + "\n")
    except OSError as e:
        print(f"DS_WARN could not append to logs/stage_gate.log: {e}", flush=True)


def _paths():
    """This directory, then sand_models' (the repo's, else the working directory's: the queues run from the repo root);
    rev 6: plus ds_paths.bootstrap (every stage dir the switches import: bc_mlx, think_core, ...)."""
    sm = os.path.join(ROOT, "scripts", "sand_models")
    if not os.path.isdir(sm):
        sm = os.path.join(os.getcwd(), "scripts", "sand_models")
    for p in (sm, HERE):
        if p not in sys.path:
            sys.path.insert(0, p)
    import ds_paths
    ds_paths.bootstrap(ROOT)


def family_of(model: str) -> str:
    _paths()
    import sm_core as SC
    return SC.model(model)["family"]


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        i = argv.index("--")
        argv, rest = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--speedups", default="")
    ap.add_argument("--stage", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--roots", default="")
    ap.add_argument("--code", default=None, help="the stage's decode key of the model (its stores' header code)")
    ap.add_argument("--models", default="")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--print-variant", action="store_true")
    ap.add_argument("--fp-ok", default=None, help="rc 0 iff this gate file carries the current fingerprint of "
                    "--speedups (one switch); the decode_speed queue re-runs a step whose file is stale")
    ap.add_argument("--gate-only", action="store_true", help="rc 0 iff the switches of --model's family pass the gate "
                    "for --stage (the queues decide parity re-runs / fallback with it)")
    ap.add_argument("--ds-out", default="outputs/decode_speed")
    a = ap.parse_args(argv)
    _paths()
    import ds_speedups as DSS
    try:
        sw = DSS.parse(a.speedups)
        if a.fp_ok:
            d = DSS._load(a.fp_ok)
            return 0 if (len(sw) == 1 and DSS._fp_ok(d, DSS.fingerprint(sw[0]))) else 1
        if a.preflight:
            models = {m: family_of(m) for m in a.models.split()}
            bad = DSS.gate_global(sw, sorted(set(models.values())), a.ds_out)
            for line in bad:
                print(line, flush=True)
            used = {s: [m for m, f in models.items() if f == DSS.SWITCH_FAMILY[s]] for s in sw}
            print(f"DS_SPEEDUPS_PREFLIGHT switches={sw} models_per_switch={used} ok={not bad}", flush=True)
            return 1 if bad else 0
        if a.gate_only:
            fam = family_of(a.model)
            bad = DSS.gate(sw, {a.model: fam}, a.stage, a.ds_out)
            for line in bad:
                print(line, flush=True)
            return 1 if bad else 0
        if not a.model or not a.roots:
            print("DS_FAIL launcher needs --model and --roots", flush=True)
            return 2
        fam = family_of(a.model)
        roots = [r for r in a.roots.split(",") if r]
        wanted = DSS.variant(sw, fam)
        if wanted != "baseline" and not a.code:   # rev 4 review #7: an empty code would make every store "fresh"
            print(f"DS_FAIL launcher: --code (the stage's decode key for {a.model}) is required", flush=True)
            return 2
        if wanted == "baseline" and not a.code:   # key / CPU steps (no decode key yet): no table to check
            var, why = "baseline", "no engine switch for this family"
        else:
            var, why = DSS.effective_variant(roots, a.model, a.code, wanted)
        if a.print_variant:
            print(f"{var}\t{why}", flush=True)
            return 0
        if not rest:
            print("DS_FAIL launcher needs -- <script> <args>", flush=True)
            return 2
        use = [s for s in DSS.applicable(sw, fam) if s in DSS.ENGINE_SWITCHES] if var != "baseline" else []
        prof = [s for s in DSS.applicable(sw, fam) if s in DSS.PROFILE_SWITCHES]   # rev 17: q35prof | q35xl
        if prof:                              # scheduling switch: applied only with its passed check, else skipped
            pb = DSS.gate(prof, {a.model: fam}, a.stage, a.ds_out)
            if pb:
                print(f"DS_FALLBACK {a.stage} {a.model}: {prof[0]} not applied ({pb[0]})", flush=True)
                # rev 14: a switch named in DS_SPEEDUPS that its gate refuses is LOUD (stdout + logs/stage_gate.log);
                # DS_STRICT=1 stops instead (rc 3) so the orchestrator can choose not to run slow
                loud_fallback(a.stage, a.model, prof[0], pb[0])
                if os.environ.get("DS_STRICT") == "1":
                    print(f"DS_STRICT_STOP {a.stage} {a.model}: {prof[0]} refused by its gate; not falling back", flush=True)
                    return 3
                # rev 17 (review MINOR 5): a refused q35xl falls back to q35prof when q35prof's own gate passes (still
                # loud), not to the slower registry profile
                if prof[0] == "q35xl" and not DSS.gate(["q35prof"], {a.model: fam}, a.stage, a.ds_out):
                    print(f"DS_FALLBACK_TO_Q35PROF {a.stage} {a.model}: q35xl refused, q35prof's gate passes -> q35prof",
                          flush=True)
                    print(f"DS_PROFILE {a.stage} {a.model} q35prof {DSS.Q35_PROFILES[a.model]}", flush=True)
                    use = use + ["q35prof"]
                elif prof[0] == "q35xl":    # rev 18 (audit note): e.g. the 0.8B -- live has no q35prof gate for it
                    print(f"DS_FALLBACK_TO_REGISTRY {a.stage} {a.model}: q35xl refused and no passing q35prof gate for "
                          f"this model -> the REGISTRY profile (not q35prof)", flush=True)
            else:
                print(f"DS_PROFILE {a.stage} {a.model} {prof[0]} {DSS.profile_table(prof[0])[a.model]}", flush=True)
                use = use + prof
        if var != wanted:
            print(f"DS_FALLBACK {a.stage} {a.model}: wanted {wanted}, running {var} ({why})", flush=True)
        if "old-key rows ignored" in why:
            print(f"DS_FRESH_REKEY {a.stage} {a.model}: fresh under the current key {a.code}; old-key rows ignored "
                  f"({why})", flush=True)
        bad = DSS.gate([s for s in use if s not in DSS.PROFILE_SWITCHES], {a.model: fam}, a.stage, a.ds_out)
        if bad:
            for line in bad:
                print(line, flush=True)
            return 1
        print(f"DS_VARIANT {a.stage} {a.model} {var} ({why})", flush=True)
        script = rest[0]
        sys.argv = [script] + rest[1:]
        guard = DSS.store_guard(var, dict(stage=a.stage, model=a.model, code=a.code)) if a.code else \
            contextlib.nullcontext()
        with DSS.applied(use, fam, a.model), guard:
            try:
                runpy.run_path(script, run_name="__main__")
            except SystemExit as e:
                code = e.code
                if isinstance(code, str):            # as the interpreter does for sys.exit("message")
                    print(code, file=sys.stderr, flush=True)
                    return 1
                return 0 if code is None else int(code)
        return 0
    except DSS.SpeedupFail as e:
        print(str(e), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
