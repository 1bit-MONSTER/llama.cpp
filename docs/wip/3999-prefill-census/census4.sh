#!/bin/bash
# #3999 census round 4: is the non-kernel cost per DISPATCH or per LENGTH?
#
# Round 2 established that the length penalty is outside kernel execution and that it is not host drift
# (A-B-A bracket: arm3/arm1 = 1.008). What it did not separate is the mechanism, and the gap curve is not
# smooth: 1.09x from 512->2048, then 1.79x from 2048->4096, then 1.29x to 16384.
#
# Two arms, same prompt tokens, three ub values. Dispatches per token change with ub while the prompt length
# and the model stay fixed, and the per-chunk layer dispatches are roughly constant:
#   ub 256  -> ~22.6 dispatches/token      ub 512 -> ~16.3      ub 1024 -> ~13.2
# If gap/token tracks dispatches/token, the cost is per-dispatch (and the set_rows slice batching is the
# lever). If it tracks the prompt length instead, the lever is elsewhere and this ticket says so.
# pp3072 sits between 2048 and 4096 to see whether the jump is a threshold (n_kv ~ 2051, the QSA selection
# cap) or a smooth curve.
#
# All arms use -b 1024 -ub N so ub can reach 1024; the ub-512 arm is therefore NOT byte-identical to round 1's
# (-b 512), which is why every arm in this ticket is compared only against the others in this ticket.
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

for arm in "pp4096_ub256:4096:256" "pp4096_ub512:4096:512" "pp4096_ub1024:4096:1024" "pp3072_ub512:3072:512"; do
    name=${arm%%:*}; rest=${arm#*:}; N=${rest%%:*}; UB=${rest##*:}
    csv=$OUT/ub-$name.csv
    log=$OUT/ub-$name.log
    echo "=== pp$N at ub $UB (graph replay disabled, -b 1024) ==="
    cut -d' ' -f1-3 /proc/loadavg
    GGML_HRX_LOG_DISPATCH_CSV="$csv" GGML_HRX_DISABLE_GRAPH_REPLAY=1 \
        timeout 2400 $BIN -m "$M" -p "$N" -n 0 -r 1 -ngl 99 -ub "$UB" -b 1024 > "$log" 2>&1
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

echo "=== aggregation (ub sweep at fixed length + the 3072 point) ==="
python3 /data/dev/cl-loom/i3999/agg4.py \
    pp4096=out/ub-pp4096_ub256.csv pp4096=out/ub-pp4096_ub512.csv \
    pp4096=out/ub-pp4096_ub1024.csv pp3072=out/ub-pp3072_ub512.csv 2>&1 | tail -40
