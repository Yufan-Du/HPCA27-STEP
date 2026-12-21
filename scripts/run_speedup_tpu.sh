#!/usr/bin/env bash
# STEP (Pallas) vs XLA on TPU v6e for the 9 workloads in workloads/ with a JAX baseline.
# Writes results/speedup_tpu.csv and results/speedup_tpu.md (raw per-workload JSON in
# results/raw/, console log in results/logs/speedup_tpu.log).
#   TIMEOUT  per-workload timeout in seconds (default 1800)
set -u
cd "$(dirname "$0")/.."
source scripts/check_env_tpu.sh

OUT=results
RAW=$OUT/raw
WORK=output/speedup_tpu
mkdir -p "$RAW" "$WORK" "$OUT/logs"

{
for w in rope layernorm attention_core gqa mha_qkv_proj norm_qkproj qknorm ffn_block matmul_add_relu; do
    echo "== $w"
    rm -f "$RAW/speedup_tpu_$w.json"
    timeout "${TIMEOUT:-1800}" \
        python step_compile.py --target tpu-v6e --case "$w" --output-dir "$WORK/$w" \
        --json "$RAW/speedup_tpu_$w.json" > "$WORK/$w.log" 2>&1
    rc=$?
    [ $rc -eq 0 ] || echo "   $w exited with status $rc (see $WORK/$w.log)"
    grep -E "PASS|FAIL|ERROR" "$WORK/$w.log" | tail -1
done

# libtpu's start-up banner names the machine; keep it out of the log.
python scripts/speedup_table.py "$RAW" "$OUT" tpu-v6e 2>&1 | grep -v -e '^\[libtpu\] init:' -e '^Tip: For better libtpu'
} 2>&1 | tee "$OUT/logs/speedup_tpu.log"
