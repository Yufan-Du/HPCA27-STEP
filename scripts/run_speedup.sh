#!/usr/bin/env bash
# STEP vs NeuronXCC on the 10 workloads in workloads/.
# Writes results/speedup.csv and results/speedup.md (raw per-workload JSON in results/raw/,
# console log in results/logs/speedup.log).
#   NEURON_RT_VISIBLE_CORES  NeuronCore to use (default: runtime default)
#   TIMEOUT                  per-workload timeout in seconds (default 3600)
set -u
cd "$(dirname "$0")/.."
source scripts/check_env.sh

OUT=results
RAW=$OUT/raw
WORK=output/speedup
mkdir -p "$RAW" "$WORK" "$OUT/logs"
export NEURON_CC_FLAGS="--framework XLA"

{
for w in rope layernorm attention_core gqa mha_qkv_proj norm_qkproj qknorm ffn_block matmul_add_relu mamba; do
    cache=$(mktemp -d)
    echo "== $w"
    rm -f "$RAW/speedup_$w.json"
    NEURON_COMPILE_CACHE_URL="$cache" timeout "${TIMEOUT:-3600}" \
        python step_compile.py --case "$w" --output-dir "$WORK/$w" --json "$RAW/speedup_$w.json" \
        > "$WORK/$w.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] || echo "   $w exited with status $rc (see $WORK/$w.log)"
    grep -E "PASS|FAIL|ERROR" "$WORK/$w.log" | tail -1
    rm -rf "$cache"
done

python scripts/speedup_table.py "$RAW" "$OUT"
} 2>&1 | tee "$OUT/logs/speedup.log"
