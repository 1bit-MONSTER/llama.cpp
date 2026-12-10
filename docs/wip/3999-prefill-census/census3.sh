#!/bin/bash
# #3999 census round 3: A-B-A bracket, so host drift cannot fake the gap growth.
#
# Round 1 ran pp512 and then pp4096 back to back in one ticket and measured non-kernel time per
# dispatch growing 22.1 -> 43.3 us. If the host simply got busier during the second half, that is
# exactly what it would look like. This ticket brackets: pp512, pp4096, pp512 again. The two 512
# arms run under the same replay-off configuration as the 4096 arm, so
#   * arm1 vs arm3 = drift,
#   * arm1 vs arm2 = the length effect with drift measured and, if present, subtracted by arm3.
# Same binary, same CSV path, same ub/b as round 1.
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
echo "=== host state before (load/Hz evidence, so a busy host is visible rather than assumed) ==="
cut -d' ' -f1-3 /proc/loadavg
grep -m1 'cpu MHz' /proc/cpuinfo

for arm in "pp512:512:arm1" "pp4096:4096:arm2" "pp512b:512:arm3"; do
    name=${arm%%:*}; rest=${arm#*:}; N=${rest%%:*}; tag=${rest##*:}
    csv=$OUT/bracket-$name.csv
    log=$OUT/bracket-$name.log
    echo "=== $tag: pp$N (graph replay disabled) ==="
    cut -d' ' -f1-3 /proc/loadavg
    GGML_HRX_LOG_DISPATCH_CSV="$csv" GGML_HRX_DISABLE_GRAPH_REPLAY=1 \
        timeout 2400 $BIN -m "$M" -p "$N" -n 0 -r 1 -ngl 99 -ub 512 -b 512 > "$log" 2>&1
    rc=$?
    echo "  llama-bench rc=$rc rows=$(($(wc -l < "$csv" 2>/dev/null || echo 1) - 1))"
    cut -d' ' -f1-3 /proc/loadavg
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

echo "=== aggregation (A-B-A) ==="
python3 /data/dev/cl-loom/i3999/agg4.py \
    pp512="$OUT/bracket-pp512.csv" pp4096="$OUT/bracket-pp4096.csv" \
    pp512="$OUT/bracket-pp512b.csv" 2>&1 | tail -40
