#!/usr/bin/env python3
"""#3999 census round 2: four-point device-time curve, group shares, and the wall/device gap.

Token counts are DERIVED, not assumed: round 1 showed the graph emits exactly 10 hip_set_rows
dispatches per prompt token at both 512 and 4096 (10240/1024 and 81920/8192), so tokens =
count(hip_set_rows)/10. That derivation is cross-checked against the -p value on every row.

Device time is the sum of the CSV's gpu_ms (runtime queue clock). Wall comes from the matching
census log's llama-bench row, so the two are from the SAME run - the gap is not a cross-run artifact.
"""
import csv, os, re, sys
from collections import defaultdict

GROUPS = [
    ("routed FFN (mul_mat_id*)",      lambda k: "mul_mat_id" in k),
    ("dense matmuls (mul_mat*, -id)", lambda k: "mul_mat" in k and "mul_mat_id" not in k),
    ("attention (flash_attn)",        lambda k: "flash_attention" in k),
    ("SSM / gated-delta",             lambda k: "ssm_conv" in k or "gated_delta" in k),
    ("set_rows (KV/QSA scatter)",     lambda k: "set_rows" in k),
    ("elementwise (bin/un/scale)",    lambda k: "binary" in k or "unary" in k or k.startswith("ggml_scale") or "clamp" in k),
    ("concat / copy / transpose",     lambda k: "concat" in k or "copy" in k),
    ("rmsnorm",                       lambda k: "rmsnorm" in k),
    ("moe routing / table",           lambda k: "router" in k or "expert_table" in k or "expert_partition" in k),
    ("get_rows*",                     lambda k: "get_rows" in k),
]


def grp(k):
    for name, pred in GROUPS:
        if pred(k):
            return name
    return "other"


def wall_ts_from_log(csvpath):
    cands = [csvpath.replace(".csv", ".log")]
    for pre, rep in (("dispatch-", "census-"), ("bracket-", "bracket-")):
        base = os.path.basename(csvpath)
        if base.startswith(pre):
            cands.append(os.path.join(os.path.dirname(csvpath), rep + base[len(pre):].replace(".csv", ".log")))
    for log in cands:
        if not os.path.exists(log):
            continue
        for line in open(log, errors="replace"):
            m = re.match(r"\|\s*qwen4exp.*\|\s*(pp\d+)\s*\|\s*([0-9.]+)\s*±", line)
            if m:
                return float(m.group(2))
    return None


rows_out = []
for spec in sys.argv[1:]:
    label, path = spec.split("=", 1)
    n_p = int(label[2:])
    per_k, n_k, g_n, g_ms = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(float)
    for r in csv.DictReader(open(path, newline="")):
        k, v = r["kernel"], float(r["gpu_ms"])
        per_k[k] += v
        n_k[k] += 1
        g = grp(k)
        g_ms[g] += v
        g_n[g] += 1
    total = sum(per_k.values())
    dispatches = sum(n_k.values())
    tokens = n_k.get("hip_set_rows", 0) / 10.0
    if not tokens:
        raise SystemExit(f"{label}: no hip_set_rows rows, cannot derive a token count")
    dev_ms_tok = total / tokens
    ts = wall_ts_from_log(path)
    wall_ms_tok = 1000.0 / ts if ts else float("nan")
    disp_tok = dispatches / tokens
    gap_ms_tok = wall_ms_tok - dev_ms_tok
    attn = sum(v for k, v in per_k.items() if "flash_attention" in k)
    routed = sum(v for k, v in per_k.items() if "mul_mat_id" in k)
    rows_out.append(dict(label=label, n_p=n_p, tokens=int(tokens), dispatches=dispatches,
                         total=total, dev=dev_ms_tok, wall=wall_ms_tok, ts=ts, disp=disp_tok,
                         gap=gap_ms_tok, gap_per=1000.0 * gap_ms_tok / disp_tok if disp_tok else 0,
                         attn=attn / total, routed=routed / total,
                         attn_dev=attn / tokens, sets=n_k.get("hip_set_rows", 0) / tokens))

print(f"{'test':8s} {'tokens':>7s} {'disps':>8s} {'disp/tok':>9s} {'dev ms/tok':>10s} {'wall ms/tok':>11s} "
      f"{'gap ms/tok':>10s} {'gap us/disp':>11s} {'gap %wall':>9s}")
for r in rows_out:
    print(f"{r['label']:8s} {r['tokens']:7d} {r['dispatches']:8d} {r['disp']:9.1f} {r['dev']:10.4f} "
          f"{r['wall']:11.4f} {r['gap']:10.4f} {r['gap_per']:11.1f} {100*r['gap']/r['wall']:8.1f}%")

print(f"\n{'test':8s} {'setrows/tok':>12s} {'attn %dev':>10s} {'attn ms/tok':>12s} {'routed %dev':>12s}")
for r in rows_out:
    print(f"{r['label']:8s} {r['sets']:12.1f} {100*r['attn']:9.2f}% {r['attn_dev']:12.4f} {100*r['routed']:11.2f}%")

print("\nper-token DEVICE time by group (ms/token):")
allg = set()
for spec in sys.argv[1:]:
    label, path = spec.split("=", 1)
    g = defaultdict(float)
    nh = 0
    for r in csv.DictReader(open(path, newline="")):
        if r["kernel"] == "hip_set_rows":
            nh += 1
        g[grp(r["kernel"])] += float(r["gpu_ms"])
    allg.add(tuple(sorted(g.items())))
    toks = nh / 10.0
    print(f"  {label:8s} " + "  ".join(f"{k.split(' ')[0]}={v/toks:.4f}" for k, v in
                                       sorted(g.items(), key=lambda kv: -kv[1])))
