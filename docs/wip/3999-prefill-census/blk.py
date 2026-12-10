#!/usr/bin/env python3
"""Structure probe: what is each block (ordinal==0 .. next)? Print size, gpu total, top kernel."""
import csv, sys
from collections import defaultdict

def blocks(rows):
    out, cur = [], []
    for r in rows:
        if r["ordinal"] == "0" and cur:
            out.append(cur); cur = []
        cur.append(r)
    if cur: out.append(cur)
    return out

path = sys.argv[1]
rows = list(csv.DictReader(open(path, newline="")))
bs = blocks(rows)
print(f"{path}: rows={len(rows)} blocks={len(bs)}")
for i, b in enumerate(bs):
    per = defaultdict(float); n = defaultdict(int)
    for r in b:
        per[r["kernel"]] += float(r["gpu_ms"]); n[r["kernel"]] += 1
    tot = sum(per.values())
    top = sorted(per.items(), key=lambda kv: -kv[1])[:3]
    tops = " | ".join(f"{k}x{n[k]}={v:.1f}ms" for k, v in top)
    first_idx = b[0]["index"]
    print(f"  block {i:4d} idx{first_idx:>7s} n={len(b):4d} gpu={tot:8.2f}ms  {tops}")
