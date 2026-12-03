#!/bin/bash
# engine#3764: does the clipped drafter (dr-C, codebooks at 200058) now accept?
#
# Source of truth is the speculative impl's own line, e.g.
#   draft acceptance = 0.00000 (    0 accepted /   375 generated), mean len =  1.00
# NOT /metrics: spec_decode_num_draft_tokens_total reads 0 for --spec-type draft-dflash even when
# the impl reports 375 generated (slot.stats.n_draft_tokens is not filled on that path), so a
# metrics-based harness silently reports "no drafts".
set -u
BIN=/data/dev/cl-3709-lattice/build-cpu/bin
TARGET=/data/dev/cl-lb/cards/armB5/parameter/Inkling-2-Mini-UD-Q4_K_XL.gguf
PORT=8791
run_one() {
  local drafter=$1 label=$2 log="/tmp/spec-$2.log"
  "$BIN/llama-server" -m "$TARGET" -md "$drafter" --spec-type draft-dflash \
      --host 127.0.0.1 --port $PORT -c 2048 -t "$(nproc)" --no-webui > "$log" 2>&1 &
  local pid=$!
  for i in $(seq 1 180); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
  if ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "  $label: SERVER FAILED: $(grep -iE 'wrong shape|GGML_ASSERT|error' "$log" | head -1 | cut -c1-130)"
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; return
  fi
  for p in "The capital of France is" "def fibonacci(n):" "In 1789 the French Revolution"; do
    curl -s "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
      -d "{\"prompt\":\"$p\",\"temperature\":0,\"max_tokens\":128}" > /dev/null
  done
  echo "  $label:"
  grep -oE "draft acceptance = [0-9.]+ \([ ]*[0-9]+ accepted / [ ]*[0-9]+ generated\), mean len = [ 0-9.]+" "$log" | sed 's/^/    /'
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 2
}
echo "=== speculative acceptance, CPU, greedy, 3 prompts x 128 tok (from the impl's own line) ==="
run_one /data/dev/cl-ports/dflash2/dr-C-q8.gguf "dr-C-clipped"
run_one /data/dev/cl-ports/dflash2/our-dflash2-q8.gguf "our-padded"
echo "=== done ==="
