#!/usr/bin/env bash
# Runtime tables: SAND (Algorithm 2 cascade, the validated pick) on GSM8K for every engine x KV cache x model, one fresh
# decode each, then the table (sand-speed). Run script/run_sand.sh first (the picks).
#   SPLIT=val (default): on a 16 GB machine, the Qwen3-1.7B cells run as the paper's tab:speeda1 runs did: the
#     validation ladder's sizes, no deploy policy, and two halves of 75 sorted ids (each a drafts pass then a fallback
#     pass; walls and tokens summed). Other models' val cells: padded bf16 at the registry profile, the rest at the
#     fitted sizing (no paper table).
#   SPLIT=test: the paged cells run at the research deploy runs' per-pass sizes with the deploy policy (paper
#     tab:runtimegsm; tab:runtimemath is sand-eval-math500 --levels 1,2,3,4, see script/run_math500.sh).
# Unsupported combinations (e.g. padded + 8bit on MiniCPM5) are skipped, as the CLI refuses them.
#   WORK=~/sand-runs MODELS="qwen3-1.7b" ENGINES="padded paged" CACHES="bf16 8bit rot4" script/run_speed.sh
# Run on an otherwise idle machine: wall-clock times are the measurement.
set -euo pipefail
WORK=${WORK:-${SAND_STEER_HOME:-}}
MODELS=${MODELS:-"qwen3-1.7b qwen3-0.6b minicpm5-1b"}
ENGINES=${ENGINES:-"padded paged"}
CACHES=${CACHES:-"bf16 8bit rot4"}
MODE=${MODE:-cascade}
SPLIT=${SPLIT:-val}
read -r -a XARGS <<< "${TEST_ARGS:-}"
WD=()
if [ -n "$WORK" ]; then WD=(--work-dir "$WORK"); fi
STATE=${WORK:-${XDG_DATA_HOME:-$HOME/.local/share}/sand-steer}/script_state
mkdir -p "$STATE"
for model in $MODELS; do
  for engine in $ENGINES; do
    for kv in $CACHES; do
      if [ "$model" = minicpm5-1b ] && [ "$engine" = padded ] && [ "$kv" != bf16 ]; then
        echo "skip $model $engine $kv (unsupported)"; continue
      fi
      mark="$STATE/speed__${model}__${SPLIT}_${MODE}_${engine}_${kv}.done"
      if [ -f "$mark" ]; then echo "skip $model $engine $kv (done)"; continue; fi
      echo "== $model $engine $kv"
      sand-test --method sand --model "$model" --split "$SPLIT" --sand-mode "$MODE" --engine "$engine" --kv-cache "$kv" \
        ${XARGS[@]+"${XARGS[@]}"} ${WD[@]+"${WD[@]}"}
      date > "$mark"
    done
  done
done
sand-speed --split "$SPLIT" --sand-mode "$MODE" ${WD[@]+"${WD[@]}"}
