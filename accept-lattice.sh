#!/bin/bash
# engine#3764: does the clipped drafter (dr-C, codebooks at 200058) now accept?
# Baseline before the lattice patch: it did not load at all --
#   check_tensor_dims: 'selector_predecessor.weight' wrong shape; expected 256, 201024, got 256, 200058
set -u
BIN=/data/dev/cl-3709-lattice/build-cpu/bin
TARGET=/data/dev/cl-lb/cards/armB5/parameter/Inkling-2-Mini-UD-Q4_K_XL.gguf
PORT=8791
run_one() {
  local drafter=$1 label=$2
  "$BIN/llama-server" -m "$TARGET" -md "$drafter" --spec-type draft-dflash \
      --host 127.0.0.1 --port $PORT -c 2048 -t "$(nproc)" --no-webui > "/tmp/spec-$label.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 180); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 1; done
  if ! curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "  $label: SERVER FAILED: $(grep -iE 'error|wrong shape' "/tmp/spec-$label.log" | head -1 | cut -c1-140)"
    kill $pid 2>/dev/null; wait $pid 2>/dev/null; return
  fi
  for p in "The capital of France is" "def fibonacci(n):" "In 1789 the French Revolution"; do
    curl -s "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
      -d "{\"prompt\":\"$p\",\"temperature\":0,\"max_tokens\":128}" > /dev/null
  done
  local d a
  d=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^spec_decode_num_draft_tokens_total/ {print $2}')
  a=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^spec_decode_num_accepted_tokens_total/ {print $2}')
  printf "  %-22s drafted=%-6s accepted=%-6s" "$label" "${d:-0}" "${a:-0}"
  awk -v a="${a:-0}" -v d="${d:-0}" 'BEGIN{ if (d>0) printf "  acceptance=%.1f%%\n", 100*a/d; else print "  acceptance=n/a (no drafts)" }'
  kill $pid 2>/dev/null; wait $pid 2>/dev/null; sleep 2
}
echo "=== speculative acceptance, CPU, greedy, 3 prompts x 128 tok ==="
run_one /data/dev/cl-ports/dflash2/dr-C-q8.gguf "dr-C (clipped)"
run_one /data/dev/cl-ports/dflash2/our-dflash2-q8.gguf "our (padded codebooks)"
echo "=== done ==="
