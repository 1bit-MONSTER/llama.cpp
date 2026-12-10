#!/usr/bin/env python3
"""#3999 census: per-kernel GPU-time split from GGML_HRX_LOG_DISPATCH_CSV.

Blocks are delimited by ordinal returning to 0. Rather than trusting "the last block" (llama-bench
emits a trailing token-1 / logits graph after the prompt work), this classifies every block by its
dispatch count and reports:
  * whole-file totals per kernel,
  * totals restricted to the blocks big enough to be a real 512-token ubatch graph,
  * the same for the "tail" blocks that are token-1 shaped, so the two are never mixed.
"""
import csv, sys
from collections import defaultdict


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def blocks(rows):
    out, cur = [], []
    for r in rows:
        if r["ordinal"] == "0" and cur:
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def agg(rows):
    per, n, total = defaultdict(float), defaultdict(int), 0.0
    for r in rows:
        ms = float(r["gpu_ms"])
        k = r["kernel"]
        per[k] += ms
        n[k] += 1
        total += ms
    return per, n, total


def show(label, per, n, total, top=14):
    print(f"\n=== {label}: {sum(n.values())} dispatches, gpu_total={total:.2f} ms ===")
    for k, ms in sorted(per.items(), key=lambda kv: -kv[1])[:top]:
        print(f"  {k:56s} {n[k]:7d} {ms:10.2f} {100.0*ms/total:6.2f}%")
    routed = sum(ms for k, ms in per.items() if "mul_mat_id" in k)
    attn = sum(ms for k, ms in per.items() if "attention" in k or "rope" in k or "softmax" in k)
    matmul = sum(ms for k, ms in per.items() if "mul_mat" in k)
    print(f"  -- routed FFN (mul_mat_id*)  {routed:10.2f} ms  {100.0*routed/total:6.2f}%")
    print(f"  -- all matmuls               {matmul:10.2f} ms  {100.0*matmul/total:6.2f}%")
    print(f"  -- attention/rope/softmax    {attn:10.2f} ms  {100.0*attn/total:6.2f}%")
    print(f"  -- non-matmul remainder      {total-matmul:10.2f} ms  {100.0*(total-matmul)/total:6.2f}%")
    return routed / total if total else 0.0


for path in sys.argv[1:]:
    rows = load(path)
    bs = blocks(rows)
    sizes = [len(b) for b in bs]
    print(f"\n######## {path}: rows={len(rows)} blocks={len(bs)}")
    from collections import Counter
    c = Counter(sizes)
    print(f"  block size histogram (size -> count): {dict(sorted(c.items()))}")

    # A 512-token ubatch graph is the large majority; token-1 graphs are small.
    big = [b for b in bs if len(b) >= 300]
    small = [b for b in bs if len(b) < 300]
    print(f"  big blocks (>=300 dispatches): {len(big)}  small: {len(small)}")

    per, n, total = agg(rows)
    show("ALL blocks", per, n, total)

    if big:
        pb = pb_n = tb = 0
        per_b, n_b, t_b = agg([r for b in big for r in b])
        show(f"BIG blocks only ({len(big)} blocks)", per_b, n_b, t_b)
    if small:
        per_s, n_s, t_s = agg([r for b in small for r in b])
        show(f"SMALL blocks only ({len(small)} blocks)", per_s, n_s, t_s)
