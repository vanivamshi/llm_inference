#!/usr/bin/env bash
# Full experiment: baseline, a baseline noise-floor run, EAGLE at several k, then reports.
# Requires: access to meta-llama/Llama-3.1-8B-Instruct on the HF Hub (huggingface-cli login).
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${OUT:-results}
PROMPTS=${PROMPTS:-mt_bench}
NUM_PROMPTS=${NUM_PROMPTS:-80}
MAX_TOKENS=${MAX_TOKENS:-256}
BATCH=${BATCH:-1}
METHOD=${METHOD:-eagle}           # eagle | eagle3
KS=${KS:-"1 2 3 4 5"}
PYTHON=${PYTHON:-python}
TARGET=${TARGET:-meta-llama/Llama-3.1-8B-Instruct}   # an ungated copy of the same weights also works
COMMON=(--prompts "$PROMPTS" --num-prompts "$NUM_PROMPTS" --max-tokens "$MAX_TOKENS" --batch-size "$BATCH" --target-model "$TARGET")
mkdir -p "$OUT"

# Each run is its own process so GPU memory is released in between.
"$PYTHON" -m eagle_bench.run_engine --mode baseline "${COMMON[@]}" --seed 0 --out "$OUT/baseline.json"
"$PYTHON" -m eagle_bench.run_engine --mode baseline "${COMMON[@]}" --seed 1 --skip-latency --out "$OUT/baseline_ref.json"

for K in $KS; do
  "$PYTHON" -m eagle_bench.run_engine --mode "$METHOD" --num-spec-tokens "$K" "${COMMON[@]}" \
      --seed $((100 + K)) --out "$OUT/${METHOD}_k${K}.json"
  "$PYTHON" -m eagle_bench.compare --baseline "$OUT/baseline.json" --eagle "$OUT/${METHOD}_k${K}.json" \
      --baseline-ref "$OUT/baseline_ref.json" --report "$OUT/report_${METHOD}_k${K}.json"
done

"$PYTHON" -m eagle_bench.summarize "$OUT"/report_*.json
