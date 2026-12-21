#!/usr/bin/env bash
# Qwen3.5-0.8B loop-fix stage (README "Qwen3.5-0.8B"): SAND on the model carrying the released weight edit
# (Hugging Face RikiyaT/Qwen3.5-0.8B-weight-space-programming, fetched and sha256-verified by the onboard step; nothing
# is shipped here). One `sand-loopfix --step` per step, resumably: a finished step leaves a marker, an interrupted step
# resumes from its per-question stores when the script is run again.
#   WORK=~/sand-runs script/run_loopfix_08b.sh                       # default route, padded engine
#   STEPS="onboard gpu_check off" script/run_loopfix_08b.sh          # the cheap thinking-off part only
#   ENGINE=paged35 DECODER=fit35 script/run_loopfix_08b.sh           # paged KV engine (script/run_paged35_check.sh first)
#   DECODER=fit_f2 CHUNK=8 script/run_loopfix_08b.sh                 # padded engine, memory-fit profile, 8-question chunks
# Env:
#   STEPS    default "onboard gpu_check off memfit lean lean_report nudge_fit nudge_val nudge_select nudge_test nudge_report"
#   ENGINE   padded (default) | paged35: lean and memfit decode on the Qwen3.5 paged engine, and the unsteered
#            thinking-on passes of nudge_fit / nudge_val run on it at fit35. If the paged35 checks have not passed for
#            the current code, each step says so and runs padded.
#   DECODER  main (default) | retry | fit35 (needs ENGINE=paged35) | fit_f2: the decoder profile of lean, memfit and
#            the nudge decode steps. The nudge steps run padded, so with DECODER=fit35 they use fit_f2. memfit runs
#            only with a memory-fit profile (fit35 / fit_f2).
#   CHUNK    questions per resumable chunk (driver default 16).
#   LF_ARGS  extra options for every step (e.g. "--mem-soft-gib 8.5 --mem-hard-gib 9.0").
#   YIELD=1  research-only: a step stops with exit code 75 while <work>/logs/gpu_hold exists (or a demo-video job is
#            queued / running); this script then waits YIELD_SLEEP seconds (default 60) and resumes it.
# Needs: `sand-data`, and the base checkpoint in the local Hugging Face cache (hf download mlx-community/Qwen3.5-0.8B-bf16).
set -euo pipefail
WORK=${WORK:-${SAND_STEER_HOME:-}}
STEPS=${STEPS:-"onboard gpu_check off memfit lean lean_report nudge_fit nudge_val nudge_select nudge_test nudge_report"}
ENGINE=${ENGINE:-padded}
DECODER=${DECODER:-main}
CHUNK=${CHUNK:-}
read -r -a XARGS <<< "${LF_ARGS:-}"
case "$ENGINE" in padded|paged35) ;; *) echo "ENGINE=$ENGINE: choose padded or paged35" >&2; exit 2 ;; esac
case "$DECODER" in main|retry|fit_f2) ;;
  fit35) [ "$ENGINE" = paged35 ] || { echo "DECODER=fit35 needs ENGINE=paged35 (padded: fit_f2)" >&2; exit 2; } ;;
  *) echo "DECODER=$DECODER: choose main, retry, fit35 or fit_f2" >&2; exit 2 ;;
esac
if [ "$DECODER" = fit_f2 ] && [ "$ENGINE" = paged35 ]; then
  echo "DECODER=fit_f2 is the padded engine's profile (ENGINE=paged35: fit35)" >&2; exit 2
fi
case "$CHUNK" in ""|*[!0-9]*) [ -z "$CHUNK" ] || { echo "CHUNK=$CHUNK is not a positive integer" >&2; exit 2; } ;;
  0) echo "CHUNK=0" >&2; exit 2 ;; esac
WD=()
if [ -n "$WORK" ]; then WD=(--work-dir "$WORK"); fi
STATE=${WORK:-${XDG_DATA_HOME:-$HOME/.local/share}/sand-steer}/script_state
mkdir -p "$STATE"
sand-data ${WD[@]+"${WD[@]}"}
for s in $STEPS; do
  EA=()
  PADDED_DEC=$DECODER
  if [ "$DECODER" = fit35 ]; then PADDED_DEC=fit_f2; fi
  case $s in
    lean|memfit)
      if [ "$s" = memfit ] && [ "$DECODER" != fit35 ] && [ "$DECODER" != fit_f2 ]; then
        echo "skip memfit (DECODER=$DECODER is not a memory-fit profile)"; continue
      fi
      EA+=(--engine "$ENGINE" --decoder-profile "$DECODER") ;;
    nudge_fit|nudge_val)
      EA+=(--decoder-profile "$PADDED_DEC")
      if [ "$ENGINE" = paged35 ]; then EA+=(--on-engine paged35); fi ;;
    nudge_test) EA+=(--decoder-profile "$PADDED_DEC") ;;
  esac
  if [ -n "$CHUNK" ]; then EA+=(--chunk "$CHUNK"); fi
  if [ "${YIELD:-0}" = 1 ]; then EA+=(--research-yield); fi
  tag=""       # the marker names what the step ran with: engine / profile where they apply, and LF_ARGS if any
  case $s in lean|memfit|nudge_fit|nudge_val|nudge_test) tag="__${ENGINE}_${DECODER}" ;; esac
  if [ -n "${LF_ARGS:-}" ]; then tag="${tag}__$(printf '%s' "$LF_ARGS" | cksum | cut -d' ' -f1)"; fi
  mark="$STATE/loopfix_08b__${s}${tag}.done"
  if [ -f "$mark" ]; then echo "skip $s (done)"; continue; fi
  echo "== loopfix_08b $s"
  while :; do
    rc=0
    sand-loopfix --step "$s" ${EA[@]+"${EA[@]}"} ${XARGS[@]+"${XARGS[@]}"} ${WD[@]+"${WD[@]}"} || rc=$?
    if [ "$rc" != 75 ]; then break; fi
    echo "   $s yielded (exit 75); resuming in ${YIELD_SLEEP:-60}s"
    sleep "${YIELD_SLEEP:-60}"
  done
  if [ "$rc" != 0 ]; then echo "loopfix_08b $s failed (exit $rc)" >&2; exit "$rc"; fi
  date > "$mark"
done
