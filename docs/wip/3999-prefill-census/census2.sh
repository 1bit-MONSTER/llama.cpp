#!/bin/bash
# #3999 census round 2: (a) order/drift control, (b) the gap curve, (c) attention at 16k.
#
# Why: round 1 (ticket 1-000000000335) measured per-token DEVICE time as flat from 512 to 4096
# (1.063 -> 1.093 ms, +2.8%) while wall per token grew +26% in the same run, i.e. the whole length
# penalty sat outside kernel execution. Two things could fake that:
#   1. ORDER/DRIFT - the two censuses ran back to back in one ticket, so a busier host during the
#      4096 half would inflate exactly that term. Part (a) runs the bench in REVERSE order with
#      graph replay ON (a configuration that produces tokens, no CSV), so a real length effect
#      survives the reversal and a load artifact does not.
#   2. NOTHING ELSE - if the gap really is per-dispatch/queue cost it should keep growing with N.
#      Part (b) adds pp2048 and pp16384 to the same CSV census, giving a 4-point curve and, as a
#      by-product, flash-attention's share at 16k (round 1 measured 5.3% at 4k, 5.6x per token vs 512).
#
# All numbers are device time from the runtime's own queue clock (hrx_event) via
# GGML_HRX_LOG_DISPATCH_CSV; the CSV arm sets GGML_HRX_DISABLE_GRAPH_REPLAY=1 (the CSV path needs it),
# which inflates wall clock and is why the bench arm and the CSV arm are read separately.
set -u
cd /data/dev/cl-loom/i3999/llama-int8 || exit 1
BIN=./build-sdk5f/bin/llama-bench
CLI=./build-sdk5f/bin/llama-cli
M=/data/dev/cl-hf/qwen4/base/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
OUT=/data/dev/cl-loom/i3999/out
export LD_LIBRARY_PATH=$PWD/build-sdk5f/bin:${LD_LIBRARY_PATH:-}

FAIL='failed to prepare command [0-9]+ kind=[A-Za-z]+|ggml_backend_sched_graph_compute_async failed|failed to compute graph|off = [0-9]+, n_batch = [0-9]+, ret = -[0-9]+|Compute error\.|failed to run (prompt|gen)'

echo "=== artifact identity ==="
sha256sum "$BIN" | cut -c1-32
git rev-parse --short HEAD
$CLI --list-devices 2>&1 | head -3

echo "=== (a) order control: pp4096 FIRST, then pp512, replay ON, 3 reps ==="
timeout 1800 $BIN -m "$M" -p 4096,512 -n 0 -r 3 -ngl 99 -ub 512 -b 512 \
    > "$OUT/bench-rev.log" 2>&1
rc=$?
echo "  llama-bench rc=$rc"
if grep -qE "$FAIL" "$OUT/bench-rev.log"; then
    echo '  --- RUN FAILED, not a measurement ---'
    grep -E "$FAIL" "$OUT/bench-rev.log" | head -5 | cut -c1-200
    exit 3
fi
[ "$rc" = 0 ] || { tail -8 "$OUT/bench-rev.log"; exit 3; }
grep -E '^[|] qwen4exp' "$OUT/bench-rev.log"

for N in 2048 16384; do
    csv=$OUT/dispatch-pp$N.csv
    log=$OUT/census-pp$N.log
    echo "=== (b) census: pp$N (graph replay disabled) ==="
    GGML_HRX_LOG_DISPATCH_CSV="$csv" GGML_HRX_DISABLE_GRAPH_REPLAY=1 \
        timeout 2400 $BIN -m "$M" -p "$N" -n 0 -r 1 -ngl 99 -ub 512 -b 512 > "$log" 2>&1
    rc=$?
    echo "  llama-bench rc=$rc rows=$(($(wc -l < "$csv" 2>/dev/null || echo 1) - 1))"
    if grep -qE "$FAIL" "$log"; then
        echo '  --- RUN FAILED, not a measurement ---'
        grep -E "$FAIL" "$log" | head -5 | cut -c-200
        exit 3
    fi
    if [ "$rc" != 0 ] || [ ! -s "$csv" ]; then
        echo '  --- no CSV or non-zero rc: refusing to aggregate ---'
        tail -8 "$log"
        exit 3
    fi
    grep -E '^[|] qwen4exp' "$log" | head -2
done

echo "=== (c) aggregation: the four-point curve ==="
python3 /data/dev/cl-loom/i3999/agg4.py \
    pp512="$OUT/dispatch-pp512.csv" pp2048="$OUT/dispatch-pp2048.csv" \
    pp4096="$OUT/dispatch-pp4096.csv" pp16384="$OUT/dispatch-pp16384.csv" 2>&1 | tail -80
