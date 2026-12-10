#!/bin/bash
# #3999 census round 5: (a) is ub 1024 a real block or a replay-off artifact, (b) the 2048->4096 threshold.
#
# Round 4 left two questions:
#   1. pp4096 at -ub 1024 died on "unsupported HRX node 2: L2_NORM ... f32[128,16,1024,1]" - the exact
#      symptom ubatch-token-limits.h names for engine #389 - but that arm also ran with
#      GGML_HRX_DISABLE_GRAPH_REPLAY=1. One replay-ON bench decides whether HRX refuses the shape or the CSV
#      path does. ub 768 is probed too, so a failure at 1024 says whether the bound is 512 or just "not 1024".
#   2. The gap curve was 1.09x (512->2048), 1.79x (2048->4096): pp3072 tells a threshold from a smooth curve.
#
# Arms 1-3 are wall-clock only (replay ON, a configuration that produces tokens). Arm 4 is the CSV census.
# Nothing here writes to a previous arm's files, and each arm's rc/FIRST error line is recorded so a failure is
# a result rather than a silence.
set -u
cd /data/dev/cl-loom/i3999/llama-int8 || exit 1
BIN=./build-sdk5f/bin/llama-bench
CLI=./build-sdk5f/bin/llama-cli
M=/data/dev/cl-hf/qwen4/base/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
OUT=/data/dev/cl-loom/i3999/out
export LD_LIBRARY_PATH=$PWD/build-sdk5f/bin:${LD_LIBRARY_PATH:-}

FAIL='failed to prepare command [0-9]+ kind=[A-Za-z]+|ggml_backend_sched_graph_compute_async failed|failed to compute graph|off = [0-9]+, n_batch = [0-9]+, ret = -[0-9]+|Compute error\.|failed to run (prompt|gen)|unsupported HRX node'

echo "=== artifact identity ==="
sha256sum "$BIN" | cut -c1-32
git rev-parse --short HEAD
$CLI --list-devices 2>&1 | head -3

probe() {   # probe <label> <prompt> <ub>
    local label=$1 n=$2 ub=$3 log=$OUT/ubprobe-$1.log
    echo "=== probe $label: -p $n -ub $ub -b 1024, replay ON, 3 reps ==="
    cut -d' ' -f1-3 /proc/loadavg
    timeout 1200 $BIN -m "$M" -p "$n" -n 0 -r 3 -ngl 99 -ub "$ub" -b 1024 > "$log" 2>&1
    local rc=$?
    echo "  rc=$rc"
    if grep -qE "$FAIL" "$log"; then
        echo "  FIRST FAILURE LINE:"
        grep -m1 -E "$FAIL" "$log" | cut -c-220
    fi
    grep -E '^[|] qwen4exp' "$log" | head -2
    echo "  ---"
}

# (a) the ub questions, replay ON
probe ub1024 1024 1024
probe ub768  768  768

# (b) the threshold point, replay OFF + CSV
csv=$OUT/ub-pp3072_ub512.csv
log=$OUT/ub-pp3072_ub512.log
echo "=== census pp3072 at ub 512 (graph replay disabled, -b 1024) ==="
cut -d' ' -f1-3 /proc/loadavg
GGML_HRX_LOG_DISPATCH_CSV="$csv" GGML_HRX_DISABLE_GRAPH_REPLAY=1 \
    timeout 2400 $BIN -m "$M" -p 3072 -n 0 -r 1 -ngl 99 -ub 512 -b 1024 > "$log" 2>&1
rc=$?
echo "  llama-bench rc=$rc rows=$(($(wc -l < "$csv" 2>/dev/null || echo 1) - 1))"
if ! grep -qE '^[|] qwen4exp' "$log"; then
    echo '  --- no result row: not a measurement ---'
    grep -E "$FAIL" "$log" | head -4 | cut -c-200
else
    grep -E '^[|] qwen4exp' "$log" | head -2
fi

echo "=== aggregation (pp3072 against the existing 4-point curve) ==="
python3 /data/dev/cl-loom/i3999/agg4.py \
    pp3072="$csv" pp2048=out/dispatch-pp2048.csv \
    pp4096=out/dispatch-pp4096.csv 2>&1 | tail -30

echo "=== ub probe verdicts ==="
for f in ubprobe-ub1024 ubprobe-ub768; do
    if grep -qE '^[|] qwen4exp' "$OUT/$f.log" 2>/dev/null; then echo "  $f: RAN"; else echo "  $f: FAILED"; fi
    grep -m1 -E 'unsupported HRX node' "$OUT/$f.log" 2>/dev/null | cut -c-160
done
