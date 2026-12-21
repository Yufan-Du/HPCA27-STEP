#!/usr/bin/env bash
# Estimated vs measured latency of the distinct kernels emitted for SAMPLES random schedule
# configurations per workload (default 24) and of the kernel STEP selects.
# Writes results/accuracy.csv and results/accuracy.md (raw JSON in results/raw/, console log in
# results/logs/accuracy.log).
#   NEURON_RT_VISIBLE_CORES  NeuronCore to use (default: runtime default)
#   SAMPLES, SEED            sampled configurations per workload and sampling seed (default 24, 0)
set -u
cd "$(dirname "$0")/.."
source scripts/check_env.sh

OUT=results
RAW=$OUT/raw
mkdir -p "$RAW" "$OUT/logs"
{
    cache=$(mktemp -d)
    rm -f "$RAW/accuracy.json"
    NEURON_COMPILE_CACHE_URL="$cache" python scripts/accuracy.py --samples "${SAMPLES:-24}" --seed "${SEED:-0}" \
        --workdir output/accuracy --out "$RAW/accuracy.json"
    rm -rf "$cache"
    python scripts/accuracy_table.py "$RAW/accuracy.json" "$OUT" "${SEED:-0}"
} 2>&1 | tee "$OUT/logs/accuracy.log"
