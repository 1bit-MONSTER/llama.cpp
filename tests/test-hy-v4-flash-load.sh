#!/bin/bash
# Proves hy_v4_flash loads and decodes: the fixture keeps the real tensor names, the real
# 128k llama-bpe tokenizer and every dimension shrunk, so the graph (MLA + k-pool indexer +
# latent MoE + hyper-connection streams) runs on a box that cannot hold the 35B checkpoint.
#
#   tests/test-hy-v4-flash-load.sh [llama-cli] [extra.gguf ...]
#
# Environment:
#   LLAMA_CLI      path to llama-cli (default build/bin/llama-cli)
#   HYV4_MODELS    space-separated extra GGUFs to smoke (a real shard also works)
#
# Skips clean when the binary or every model is absent; never downloads anything.
set -u

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BIN=${1:-${LLAMA_CLI:-$ROOT/build/bin/llama-cli}}
[ $# -gt 0 ] && shift
FIXTURE_DIR=${HYV4_FIXTURE_DIR:-/tmp/hyv4-fixture}
FIXTURE=$FIXTURE_DIR/tiny.gguf

if [ ! -x "$BIN" ]; then
    echo "SKIP: $BIN is not built"
    exit 77
fi

if [ ! -f "$FIXTURE" ]; then
    echo "building the fixture (gguf-py only, no download)"
    python3 "$ROOT/tests/hyv4/make_fixture.py" "$FIXTURE" || {
        echo "SKIP: could not write the fixture"; exit 77; }
fi

MODELS=("$FIXTURE")
for m in ${HYV4_MODELS:-} "$@"; do
    [ -n "$m" ] && MODELS+=("$m")
done

fail=0
ran=0
for model in "${MODELS[@]}"; do
    if [ ! -f "$model" ]; then
        echo "SKIP: $model is absent"
        continue
    fi
    ran=$((ran + 1))
    LOG=$(mktemp)
    "$BIN" -v -m "$model" --no-warmup --ignore-eos -p "The capital of France is" -n 8 -s 1 \
           --temp 0 -c 256 -t 2 -ngl 0 --device none < /dev/null > "$LOG" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        echo "FAIL: $model: llama-cli exited $rc"
        grep -iE "error|assert|unsupported|unknown|missing" "$LOG" | head -5
        fail=1
    elif ! grep -q "general.architecture.*= *hy_v4_flash" "$LOG"; then
        echo "FAIL: $model did not load as hy_v4_flash"
        fail=1
    elif ! grep -qE "Generation: *[1-9][0-9.]* t/s" "$LOG"; then
        echo "FAIL: $model generated no tokens"
        tail -3 "$LOG"
        fail=1
    else
        echo "PASS: $(basename "$model") loaded and generated"
    fi
    rm -f "$LOG"
done

# engine#3849: the k-pool position bias is BF16 in the GLM-5.3 ds4 file. The CPU adds F32 + BF16 natively, so on a
# CPU-only run the BF16 twin keeps its BF16 bias (the loader widens it to F32 only for a device that has no such ADD)
# and must give the same ADD values as the F32 twin. Force `--device none`: on an HRX build `-ngl 0` still leaves HRX0 as
# the preferred first buffer type, so the loader would widen the bias for the device instead of exercising the CPU path.
twin() {  # twin f32|bf16 -> fixture path
    local f="$FIXTURE_DIR/ape-$1.gguf"
    [ -f "$f" ] || HYV4_APE=$1 python3 "$ROOT/tests/hyv4/make_fixture.py" "$f" > /dev/null || return 1
    echo "$f"
}
if A32=$(twin f32) && A16=$(twin bf16); then
    for t in f32 bf16; do
        m=$A32; [ "$t" = bf16 ] && m=$A16
        "$BIN" -v -m "$m" --no-warmup --ignore-eos -p "The capital of France is" -n 8 -s 1 \
               --temp 0 -c 256 -t 2 -ngl 0 --device none < /dev/null > "$FIXTURE_DIR/ape-$t.log" 2>&1
        echo $? > "$FIXTURE_DIR/ape-$t.rc"
    done
    # distinct tensors: create_tensor runs in the memory-fit pass and again in the load, so each one logs twice
    n16=$(grep -c "widened to F32" "$FIXTURE_DIR/ape-bf16.log")
    n32=$(grep -c "widened to F32" "$FIXTURE_DIR/ape-f32.log")
    # the numbers, not the text (an all-zero fixture decodes the same token whatever the bias holds): with zero
    # activations the k-pool ADD node's output IS the bias, so its sums in the two twins must match and be non-zero
    EC=$(dirname "$BIN")/llama-eval-callback
    sums() { "$EC" -m "$1" -p hello -t 2 -ngl 0 --device none 2>&1 | awk '/ADD\(.*indexer_compressor_ape/{f=1} f&&/sum = /{print $3; f=0}'; }
    if [ "$(cat "$FIXTURE_DIR/ape-f32.rc")" != 0 ] || [ "$(cat "$FIXTURE_DIR/ape-bf16.rc")" != 0 ]; then
        echo "FAIL: ape twins: rc f32=$(cat "$FIXTURE_DIR/ape-f32.rc") bf16=$(cat "$FIXTURE_DIR/ape-bf16.rc")"
        grep -iE "error|buffer type" "$FIXTURE_DIR/ape-bf16.log" | head -3
        fail=1
    elif [ "$n16" -ne 0 ] || [ "$n32" -ne 0 ]; then
        echo "FAIL: ape twins: widened lines bf16=$n16 f32=$n32 (want 0 and 0: the CPU adds F32 + BF16)"
        fail=1
    elif ! grep -qE "Generation: *[1-9][0-9.]* t/s" "$FIXTURE_DIR/ape-bf16.log"; then
        echo "FAIL: the BF16 ape twin generated no tokens"
        fail=1
    elif [ ! -x "$EC" ]; then
        echo "PASS (load only): BF16 k-pool bias loaded as BF16 on the CPU; $EC not built, values not compared"
    elif s32=$(sums "$A32") && s16=$(sums "$A16") && [ -n "$s16" ] && [ "$s16" = "$s32" ] && ! grep -qx "0.000000" <<<"$s16"; then
        echo "PASS: BF16 k-pool bias added as BF16 on the CPU (not widened); ADD node sums equal the F32 twin's ($(echo $s16))"
    else
        echo "FAIL: the widened bias differs from the F32 twin: ADD sums f32=[$(echo $s32)] bf16=[$(echo $s16)]"
        fail=1
    fi
    ran=$((ran + 1))
else
    echo "SKIP: could not write the ape twins"
fi

if [ "$ran" -eq 0 ]; then
    echo "SKIP: no model to load"
    exit 0
fi
exit "$fail"
