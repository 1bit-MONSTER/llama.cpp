# engine#3999 — prefill device-time census (parked 2026-12-10)

WIP branch. Nothing here is a product change: the harness is the measurement, and the findings are what closed the
question the issue asked ("what share of prefill time sits in matmul vs attention/rope/norm, and what would int8 on
the routed FFN be worth").

Host: strixhalo (`gfx1151`, Radeon 8060S, 40 CU), one GPU ticket per arm through `box-hold`, build `946fd51`.
Model: Qwen4-35B-A3B UD-Q4_K_XL. Lengths 512 / 2048 / 4096 / 16384 prompt tokens, `-n 0`, `-ub 512 -b 512` unless
stated. Device time is the runtime's own queue clock (`gpu_ms`), collected with `GGML_HRX_LOG_DISPATCH_CSV`;
`GGML_HRX_DISABLE_GRAPH_REPLAY=1` is required by that path and inflates wall clock, so wall is only ever compared
within one configuration.

## Result 1 — the split (device time, % of prefill)

| group | pp512 | pp4096 | dispatch share @4k |
| --- | ---: | ---: | ---: |
| dense matmuls (`mul_mat*`, non-id) | 32.7 % | 31.8 % | 6.1 % |
| routed FFN (`mul_mat_id*`) | 27.6 % | 25.4 % | 0.96 % |
| elementwise (binary / unary / scale) | 18.3 % | 17.5 % | 19.4 % |
| concat / copy | 6.4 % | 6.1 % | 6.4 % |
| SSM / gated-delta | 6.1 % | 5.9 % | 1.1 % |
| `set_rows` (per-token slices) | 5.4 % | 5.5 % | **62.0 %** |
| attention (flash) | 1.0 % | **5.3 %** (16.8 % at 16k) | 0.14 % |
| rmsnorm | 1.9 % | 1.8 % | 1.4 % |

int8 on the routed FFN, at Phase 2's k = 2.06: `0.254 × (1 − 1/2.06)` = **13.1 %** end to end at 4k, 11.3 % at 16k
(attention inflates the denominator). k was measured against `v_pk_fma_f16`, while prefill runs f16 WMMA tiles, so
13 % is a ceiling on a ceiling.

## Result 2 — the length penalty is not in the kernels

Per-token device time is flat from 512 to 16384 (1.0626 → 1.2577 ms, and the +18 % at 16k is attention alone:
0.0103 → 0.2109 ms/token). Wall per token grows far more (1.4247 → 2.1694 in the census configuration; 1.121 →
1.682 on the replay-on bench). The difference is non-kernel time, and it grows per dispatch:

| test | dev ms/tok | wall ms/tok | gap ms/tok | gap µs/dispatch | dispatches/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| pp512 | 1.0626 | 1.4247 | 0.3621 | 22.1 | 16.4 |
| pp2048 | 1.0559 | 1.4501 | 0.3942 | 24.2 | 16.3 |
| pp4096 | 1.0927 | 1.7974 | 0.7047 | 43.3 | 16.3 |
| pp16384 | 1.2577 | 2.1694 | 0.9117 | 56.0 | 16.3 |

Controls (both passed): reverse-order bench (`-p 4096,512`, replay on, 3 reps) reproduces the 1.5x penalty
(1.511x vs 1.500x); an A-B-A bracket at replay-off (pp512, pp4096, pp512) gives gap 0.3210 / 0.6676 / 0.3235 ms/token,
i.e. drift 0.8 % against a length effect of 2.08x, with load average falling 5.48 → 3.72 across the ticket.

The ub sweep settles the mechanism: at fixed 4096 tokens, ub 256 vs 512 gives 22.3 vs 16.2 dispatches/token and
gap 1.0573 vs 0.6864 ms/token — dispatch ratio 1.377, gap ratio 1.540, per-dispatch cost 47.3 vs 42.3 µs. A
per-dispatch model predicts 0.9449 (measured 1.0573); a per-token model predicts no change (measured +54 %). So the
tax is (dispatches per token) × ~42 µs, not the prompt length. ub 256 also costs +13.5 % device, so shrinking the
ubatch is not a fix.

## Result 3 — where the dispatches are

62 % of all dispatches are `hip_set_rows` slices averaging ~6 µs, because `match_hip_set_rows` emits one dispatch per
`(dim2, dim3)` slice (`ggml/src/ggml-hrx/hip/dispatch-hip-set-rows.cpp`) and the QSA indexer mask
(`src/models/qwen4exp.cpp:1055`) carries one slice per prompt token, 10 per token (one per QSA layer). Collapsing them
into one dispatch per layer per chunk takes 16.2 → 6.2 dispatches/token: gap 0.6864 → 0.2627, wall 1.7774 → 1.3537 =
738.7 t/s in the census configuration (+31.3 %), ~758 t/s (+27.6 %) by the same ratio on the replay-on bench.
**Arithmetic over measured rows — not a measurement of a patched binary.**

## What is open (pick up here)

1. `set_rows` slice batching: kernel (`hip/kernels/hip_set_rows.hip`, 1 thread per (token, packet)) + matcher, with
   `slice_count` and per-slice strides computed in-kernel instead of one dispatch per slice. No precision change; the
   slices write disjoint regions.
2. `-ub 1024` at pp4096 is refused:
   `unsupported HRX node 2: L2_NORM output=f32[128,16,1024,1] … consumers=[GATED_DELTA_NET]` — the exact symptom
   `ggml/src/ggml-hrx/ubatch-token-limits.h` names for engine #389, on the replay-off path. Whether that is a real
   gap or an artifact of the CSV path is **not settled**; one replay-on `-p 1024 -ub 1024` bench decides it.
3. The gap curve is not smooth: 1.09x (512→2048), 1.79x (2048→4096), 1.29x (→16384). pp3072 was queued and never ran
   (the ticket aborted at the ub-1024 arm).

## Harness

- `dispatch-csv.sh` — the census ticket body (csv path + replay off + the #4098 failure predicate).
- `agg_csv2.py` — block-aware split; the CSV's "last block" is a one-token logits graph, so trusting it reports ~60 %
  flash attention.
- `agg4.py` — per-test device/wall/gap table; token counts derived from `hip_set_rows / 10` (measured, not assumed).
- `census2.sh` / `census3.sh` / `census4.sh` / `census5.sh` — the control, bracket, ub-sweep and follow-up tickets.
- `blk.py` — block-structure probe (the graph's 10-block command-buffer shape).

Results were posted on engine#3999: comments 7571445764, 7573356682, 7581844153.
