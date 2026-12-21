#!/usr/bin/env bash
# Train / validate / test every Table 3 method (or METHODS="a b c") on every model in MODELS, resumably.
# Each research step is itself resumable (settings-keyed stores); a finished (method, model, phase) is also marked
# with a .done file under $WORK/script_state so a rerun skips it.
#   WORK=~/sand-runs MODELS="qwen3-1.7b" METHODS="dim_gen rdo_last" script/run_table3.sh
# SAND=1 also runs SAND's row (script/run_sand.sh: QuickSAND by default; ENGINE / KV_CACHE / TEST_ARGS pass through).
set -euo pipefail
WORK=${WORK:-${SAND_STEER_HOME:-}}
MODELS=${MODELS:-qwen3-1.7b}
METHODS=${METHODS:-$(sand-methods | awk 'NR>1 {print $1}')}
PHASES=${PHASES:-"train validate test"}
WD=()
if [ -n "$WORK" ]; then WD=(--work-dir "$WORK"); fi
STATE=${WORK:-${XDG_DATA_HOME:-$HOME/.local/share}/sand-steer}/script_state
mkdir -p "$STATE"
sand-data ${WD[@]+"${WD[@]}"}
case " $METHODS " in *" dim_jlens "*|*" lp_jlens "*|*" lp_jlens_attn_o "*|*" ase_jlp "*) sand-jlens ${WD[@]+"${WD[@]}"} ;; esac
for model in $MODELS; do
  for m in $METHODS; do
    for ph in $PHASES; do
      mark="$STATE/${m}__${model}__${ph}.done"
      if [ -f "$mark" ]; then echo "skip $m $model $ph (done)"; continue; fi
      echo "== $m $model $ph"
      "sand-$ph" --method "$m" --model "$model" ${WD[@]+"${WD[@]}"}
      date > "$mark"
    done
  done
done
if [ "${SAND:-0}" = 1 ]; then
  WORK="$WORK" MODELS="$MODELS" "$(dirname "$0")/run_sand.sh"
fi
