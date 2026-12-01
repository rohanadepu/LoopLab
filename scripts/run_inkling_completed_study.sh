#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  printf 'Usage: bash %s NATIVE_BINARY RESEARCH_GGUF RESULT_DIR LOG_DIR\n' "$0" >&2
  exit 2
fi

binary=$1
model=$2
result_dir=$3
log_dir=$4
python=${PYTHON:-python}
prefix="$result_dir/inkling-completed-depth"

collect() {
  local stage=$1
  shift
  for attempt in 1 2 3 4; do
    if "$python" -u scripts/benchmark_inkling_completed_depth.py \
      --binary "$binary" --model "$model" --output "$prefix-$stage.json" \
      --logs "$log_dir/$stage" "$@"; then
      return 0
    fi
  done
  return 1
}

plan() {
  "$python" -m looplab.completed_depth select --measured "$prefix-pilot.json" \
    --output "$prefix-plan.json" "$@"
  read -r -a families <<< "$("$python" -c \
    'import json,sys; print(*json.load(open(sys.argv[1]))["families"])' "$prefix-plan.json")"
}

count() {
  "$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["counts_per_family"][sys.argv[2]])' \
    "$prefix-plan.json" "$1"
}

collect pilot
plan
if [[ ${#families[@]} -lt 2 ]]; then
  collect pilot-extension --families bitwise short_circuit route_ties
  plan --using "$prefix-pilot-extension.json"
fi
if [[ ${#families[@]} -lt 2 ]]; then
  printf 'The pilot found no qualifying completed-error corrections. See %s.\n' "$prefix-plan.json"
  exit 0
fi

printf 'Selected families: %s\n' "${families[*]}"
collect training --splits train validation --per-family "$(count train)" --families "${families[@]}"
"$python" -m looplab.completed_depth freeze --using "$prefix-plan.json" \
  --measured "$prefix-training.json" --output "$prefix-frozen.json"

collect test --splits test --per-family "$(count test)" --families "${families[@]}"
"$python" -m looplab.completed_depth evaluate --using "$prefix-frozen.json" \
  --measured "$prefix-test.json" --output "$prefix-evaluation.json"
