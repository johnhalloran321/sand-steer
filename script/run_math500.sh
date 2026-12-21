#!/usr/bin/env bash
# MATH-500 transfer evaluation of each model's GSM8K SAND pick (run script/run_sand.sh first), resumably, with
# QuickSAND (paged engine, bf16 KV, cascade) unless ENGINE / KV_CACHE / MODE say otherwise.
# Paper headline: LEVELS=1,2,3,4 (chosen after partial results; report all levels too).
#   WORK=~/sand-runs MODELS="qwen3-1.7b qwen3-0.6b minicpm5-1b" LEVELS=1,2,3,4 script/run_math500.sh
set -euo pipefail
WORK=${WORK:-${SAND_STEER_HOME:-}}
MODELS=${MODELS:-"qwen3-1.7b qwen3-0.6b minicpm5-1b"}
LEVELS=${LEVELS:-1,2,3,4,5}
ENGINE=${ENGINE:-paged}
KV_CACHE=${KV_CACHE:-bf16}
MODE=${MODE:-cascade}
read -r -a XARGS <<< "${TEST_ARGS:-}"
WD=()
if [ -n "$WORK" ]; then WD=(--work-dir "$WORK"); fi
STATE=${WORK:-${XDG_DATA_HOME:-$HOME/.local/share}/sand-steer}/script_state
mkdir -p "$STATE"
sand-data ${WD[@]+"${WD[@]}"}
for model in $MODELS; do
  mark="$STATE/math500__${model}__${MODE}_${ENGINE}_${KV_CACHE}_L${LEVELS//,/}.done"
  if [ -f "$mark" ]; then echo "skip $model (done)"; continue; fi
  sand-eval-math500 --model "$model" --levels "$LEVELS" --sand-mode "$MODE" --engine "$ENGINE" \
    --kv-cache "$KV_CACHE" --plain --on-reference ${XARGS[@]+"${XARGS[@]}"} ${WD[@]+"${WD[@]}"}
  date > "$mark"
done
