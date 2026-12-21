#!/usr/bin/env bash
# Checks of paged35, the paged KV engine for Qwen3.5 (Qwen3.5-0.8B only; README "Engines"). `sand-loopfix --engine
# paged35` uses the engine only when these pass files exist for the current code and MLX versions:
#   kernel35          the paged attention kernel (head dim 256, 4 query heads per KV head) vs the MLX reference
#   engine35          padded vs paged35 on the SAND engine, legs a-h (bf16)
#   engine35_summary  the gate file
# Optional (STEPS="... parity mem"): stage parity and the memory legs.
#   WORK=~/sand-runs script/run_paged35_check.sh
#   STEPS="kernel35" CHECK_ARGS="--mem-line 9.0" script/run_paged35_check.sh
# Each step loads the 0.8B model (except engine35_summary). Run on an otherwise idle machine.
set -euo pipefail
WORK=${WORK:-${SAND_STEER_HOME:-}}
STEPS=${STEPS:-"kernel35 engine35 engine35_summary"}
read -r -a XARGS <<< "${CHECK_ARGS:-}"
WD=()
if [ -n "$WORK" ]; then WD=(--work-dir "$WORK"); fi
sand-data ${WD[@]+"${WD[@]}"}
for s in $STEPS; do
  echo "== paged35 $s"
  sand-paged35 --step "$s" ${XARGS[@]+"${XARGS[@]}"} ${WD[@]+"${WD[@]}"}
done
sand-paged35 --status ${WD[@]+"${WD[@]}"}
