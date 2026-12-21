#!/usr/bin/env bash
# SAND train / validate / test on every model in MODELS (default: the paper's three), resumably. The test phase runs
# QuickSAND (paged engine, bf16 KV, Algorithm 2 cascade, memory-fit sizing) unless ENGINE / KV_CACHE say otherwise;
# LIVE=1 also runs the live setting (Algorithm 1); PAPER=1 adds the paper's full-decode protocol.
#   WORK=~/sand-runs MODELS="qwen3-1.7b qwen3-0.6b minicpm5-1b" script/run_sand.sh
#   ENGINE=padded KV_CACHE=8bit script/run_sand.sh          # SAND-base with the 8-bit cache, for comparison
# Extra sand-test flags (e.g. --rows 32 --mem-line-gib 8.5) go in TEST_ARGS.
set -euo pipefail
WORK=${WORK:-${SAND_STEER_HOME:-}}
MODELS=${MODELS:-"qwen3-1.7b qwen3-0.6b minicpm5-1b"}
ENGINE=${ENGINE:-paged}
KV_CACHE=${KV_CACHE:-bf16}
read -r -a XARGS <<< "${TEST_ARGS:-}"
WD=()
if [ -n "$WORK" ]; then WD=(--work-dir "$WORK"); fi
STATE=${WORK:-${XDG_DATA_HOME:-$HOME/.local/share}/sand-steer}/script_state
mkdir -p "$STATE"
sand-data ${WD[@]+"${WD[@]}"}
step(){   # $1 mark name, rest: command
  local mark="$STATE/$1.done"; shift
  if [ -f "$mark" ]; then echo "skip $(basename "$mark" .done) (done)"; return 0; fi
  "$@"
  date > "$mark"
}
for model in $MODELS; do
  step "sand__${model}__train" sand-train --method sand --model "$model" ${WD[@]+"${WD[@]}"}
  step "sand__${model}__validate" sand-validate --method sand --model "$model" ${WD[@]+"${WD[@]}"}
  step "sand__${model}__test_cascade_${ENGINE}_${KV_CACHE}" sand-test --method sand --model "$model" \
    --sand-mode cascade --engine "$ENGINE" --kv-cache "$KV_CACHE" ${XARGS[@]+"${XARGS[@]}"} ${WD[@]+"${WD[@]}"}
  if [ "${LIVE:-0}" = 1 ]; then
    step "sand__${model}__test_live_${ENGINE}_${KV_CACHE}" sand-test --method sand --model "$model" \
      --sand-mode live --engine "$ENGINE" --kv-cache "$KV_CACHE" ${XARGS[@]+"${XARGS[@]}"} ${WD[@]+"${WD[@]}"}
  fi
  if [ "${PAPER:-0}" = 1 ]; then
    step "sand__${model}__test_paper" sand-test --method sand --model "$model" --protocol paper ${WD[@]+"${WD[@]}"}
  fi
done
