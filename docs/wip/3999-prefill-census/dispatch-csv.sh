#!/bin/bash
# #3999 witness/gate step 2: per-kernel GPU time for a real prefill, at two real token counts.
#
# GGML_HRX_LOG_DISPATCH_CSV writes one row per kernel dispatch with the GPU interval from the runtime's own queue
# clock (hrx_event), so this is device time rather than wall clock. Graph replay bypasses that path, which is why the
# census runs also set GGML_HRX_DISABLE_GRAPH_REPLAY=1: every dispatch is then waited for, inflating wall clock but not
# the GPU interval. That is the documented trade in command-program-executor.cpp, and it means the pp t/s printed by
# llama-bench describes a DIFFERENT configuration than the CSV does -- so the CSV is used for attribution only, and the
# timeline comes from the clean bench run in ticket 1-000000000330.
set -u
cd /data/dev/cl-loom/i3999/llama-int8 || exit 1
BIN=./build-sdk5f/bin/llama-bench
CLI=./build-sdk5f/bin/llama-cli
M=/data/dev/cl-hf/qwen4/base/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
OUT=/data/dev/cl-loom/i3999/out
export LD_LIBRARY_PATH=$PWD/build-sdk5f/bin:${LD_LIBRARY_PATH:-}

echo "=== artifact identity ==="
sha256sum "$BIN" | cut -c1-32
git rev-parse --short HEAD
$CLI --list-devices 2>&1 | head -3

for N in 512 4096; do
    csv=$OUT/dispatch-pp$N.csv
    log=$OUT/census-pp$N.log
    echo "=== census: pp$N (graph replay disabled) ==="
    GGML_HRX_LOG_DISPATCH_CSV="$csv" GGML_HRX_DISABLE_GRAPH_REPLAY=1 \
        timeout 2400 $BIN -m "$M" -p "$N" -n 0 -r 1 -ngl 99 -ub 512 -b 512 > "$log" 2>&1
    rc=$?
    echo "  llama-bench rc=$rc rows=$(($(wc -l < "$csv" 2>/dev/null || echo 1) - 1))"
    if grep -qE 'Compute error\.|failed to prepare command [0-9]+ kind=|failed to run (prompt|gen)' "$log"; then
        echo '  --- RUN FAILED, not a measurement ---'
        grep -E 'Compute error\.|failed to prepare|failed to run' "$log" | head -5 | cut -c1-200
        exit 3
    fi
    if [ "$rc" != 0 ] || [ ! -s "$csv" ]; then
        echo '  --- no CSV or non-zero rc: refusing to aggregate ---'
        tail -8 "$log"
        exit 3
    fi
    grep -E '^[|] qwen4exp' "$log" | head -2
done

echo "=== aggregation ==="
python3 /data/dev/cl-loom/i3999/agg_csv.py \
    pp512="$OUT/dispatch-pp512.csv" pp4096="$OUT/dispatch-pp4096.csv" 2>&1 | tail -60
