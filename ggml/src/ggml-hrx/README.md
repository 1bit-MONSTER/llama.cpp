# HRX Backend

## Weight residency diagnostics

HRX materializes imported host weights in the layout requested by the selected kernel and caches each result for the backend's lifetime. If one weight is materialized in two layouts, HRX warns about the duplicate allocations and their memory cost.

To log residency totals, set `GGML_HRX_LOG_WEIGHT_STATS=1` and run `llama-bench -v`. HRX prints a `ggml_hrx: weight_stats` line when the backend is released, with materialization and reuse counts, cached allocations and bytes, and upload totals.

## Compilation diagnostics

Set `GGML_HRX_TRACE_COMPILE=1` before starting an application using the ggml HRX backend to log compilation activity. Each record is a JSON object on stderr prefixed with `hrx compile: `. This output bypasses the application's log-level filter, so it also works with quiet benchmark runs. The setting is read once per process; unset or any value other than `1` disables it.

For example, use an existing benchmark to inspect two prefill/decode cycles in one context:

```sh
GGML_HRX_TRACE_COMPILE=1 ./build/bin/llama-bench \
  --model /path/to/model.gguf --device HRX0 --n-gpu-layers 99 \
  -p 0 -n 0 -pg 64,16 -b 64 -ub 64 -r 2 --no-warmup --progress \
  2>hrx-compile.log
```

Select a supported GPU with `ROCR_VISIBLE_DEVICES` as appropriate for the machine. The workload and repetition count are caller choices. Omitting `--no-warmup` captures the benchmark's warmup too.

Every record carries `pid`, a monotonic `time_ns`, and `cache_id`, `execution_id`, and `compilation_id`. IDs are process-local; zero means the corresponding scope does not apply. Use `(pid, cache_id)` to identify a kernel-cache lifetime and `compilation_id` to join a request to its worker events. Clearing the cache emits `cache_clear` and assigns a new cache ID for future work.

| Event | Information |
| --- | --- |
| `graph_begin` | A backend graph execution and its incoming `graph_uid`. Each invocation gets a new execution ID, even when the graph is reused. |
| `graph_end` | Compilation requests made by that execution, including zero, host duration, and success. |
| `compile_request` | A kernel-cache miss: full cache key, kernel name, exact/dynamic workload specialization, integer parameters, and merged compile parameters. |
| `compile_begin` | The worker or synchronous caller starts compiling that request. |
| `compile_end` | Compiler duration, success, and error text. `compiler_started=false` identifies failure before the compiler ran, such as JIT initialization failure. |
| `compile_wait` | A caller encountered an unresolved compilation: wait duration, success, and `waiting_execution_id`. `execution_id` still identifies the original requester. Already resolved compilations emit no wait event. |
| `cache_clear` | The end of a cache lifetime, after outstanding compiler workers finish. |

Graph executions are backend calls, not authoritative prefill/decode, token, or repetition labels. One application step may execute multiple backend graphs. Correlate the ordered executions and specialization parameters with the workload and the caller's progress output. Direct kernel-cache callers without a graph scope have `execution_id=0`.

To diagnose repeated compilation, group requests by kernel within a cache lifetime and compare their keys and parameters. Changing sequence-length parameters can reveal candidates for dynamic specialization. Repeating an identical key may indicate a retry after compilation or executable-loading failure. The records report observations; they do not decide whether a specialization is necessary. A graph-program change alone does not imply a kernel compilation.

Compiler durations can overlap across workers. Wait durations measure the host's unresolved-compilation wait, including scheduling and diagnostic overhead; they exclude executable loading and GPU execution. Synchronous compilation blocks the caller within the compile event and normally emits no `compile_wait`. Graph durations cover the host backend call, which may return before GPU work finishes. Summed compiler durations therefore do not measure application stall time.

Capture preserves asynchronous compilation and graph replay. When disabled, instrumentation uses cached enable state and cheap checks, with no added clock reads, event formatting, logging locks, or file I/O. When enabled, output and timing add diagnostic overhead; use ordinary runs for throughput measurements.

Extract just the JSON records for analysis:

```sh
sed -n 's/^hrx compile: //p' hrx-compile.log > hrx-compile.jsonl
jq -c 'select(.event == "compile_request") | {cache_id, execution_id, kernel, integer_parameters, compile_parameters}' hrx-compile.jsonl
```

## `hrx-system` backend compatibility

`hrx-minimum-commit.txt` records the minimum required commit in ROCm/hrx-system. It contains one full Git commit SHA. The backend's C++ APIs, Loom syntax, and numerical behavior can all depend on that revision. When `GGML_HRX=ON` and `HRX_SOURCE_DIR` is set, CMake requires the HRX checkout's HEAD to equal or descend from the recorded commit.

For builds using installed packages, check the source revision used to produce both HRX and Loom against this floor before validating a repair. From the staging checkout:

```sh
python3 llama.cpp/ggml/src/ggml-hrx/tools/check_hrx_revision.py hrx-system
```

### Updating the minimum

Raise the minimum in the same llama.cpp commit that introduces a newer HRX dependency. This includes new API calls, new Loom syntax, and removing a numerical workaround after an HRX compiler or runtime fix. Unrelated repairs do not require a bump.

Choose the earliest demonstrated required commit that retains the previous floor in its ancestry. Do not replace the floor with the latest tested revision merely because it is available. Record the dependency and its HRX commit or PR in the change's validation evidence. A minimum is not a promise that every future HRX revision is compatible.

## Backend test suites

The HRX suite targets, executables, and CTest names use `hrx-*-test`: `hrx-buffer-test`, `hrx-backend-test`, `hrx-loom-jit-test`, and `hrx-ops-test`. Build with `GGML_HRX=ON` and `LLAMA_BUILD_TESTS=ON`, then discover only these suites with:

```sh
ctest --test-dir build -L '^hrx$' --show-only=json-v1
```

Before building, the returned test names identify the CMake targets to build. After building, the returned commands include the executable paths and all suite arguments, so package automation can use this metadata without maintaining a separate argument map. CTest owns full case selection, worker counts (buffer 1, backend 4, Loom JIT 2, ops 4), full child output, a 900-second timeout per suite, and failure on missing-device skips. CTest controls suite concurrency; cases within each suite use the configured workers.

Select a supported GPU with `ROCR_VISIBLE_DEVICES` and run:

```sh
ctest --test-dir build -L '^hrx$' --no-tests=error --parallel 2 --verbose
```

Use verbose mode to retain output from passing cases as well as failures. Consumers executing the discovered commands outside CTest must also honor the returned test properties, including timeout and failure regex.

### A missing HRX device fails, it does not skip

Two families of rows cover this backend. Both report a missing device the same way **by design**, and the
`convention` column says how each one makes that report *fail* rather than skip:

| family | rows | a run with no HRX device | convention |
|---|---|---|---|
| `hrx-*-test` | `hrx-buffer-test`, `hrx-backend-test`, `hrx-loom-jit-test` | **Failed.** Each prints `test skipped: no device available for <suite>` and returns **0**: `hrx-buffer-test` and `hrx-loom-jit-test` through the shared suite (`tests/testing_suite.h:255-257`), `hrx-backend-test` from its own device half (`tests/hrx-backend-test.cpp:16266`; it printed `device: skipped, no HRX devices available` until this PR, which the regex did not match, so that row **passed** with no device). The rows are registered with `FAIL_REGULAR_EXPRESSION "test skipped: no device available"` (`tests/CMakeLists.txt:695`), and that registration is what turns the row red | **regex** |
| `test-hrx-*` | `test-hrx-hadamard`, `test-hrx-mxfp4`, `test-hrx-loader-mapped`, … (14 files) | **Failed.** Prints `test skipped: no device available` and returns **1** (14 of 14 files); three of the rows also carry the same `FAIL_REGULAR_EXPRESSION` as belt and braces | **exit code** |
| any of the above, needing a model it does not have | `test-hrx-loader-mapped` without `LLAMACPP_TEST_MODELFILE` | **Skipped** (`77`). Nothing to measure, and the reason is in the message — the one case where a skip is the honest answer |

Either way, **an HRX-enabled build that finds no HRX device fails those rows rather than skipping them**. The rows exist to measure the device; a skipped row is green for a required check, so a skip bought nothing and hid the absence.

**One row used to be the exception and is now fixed rather than recorded**: `test-hrx-external-window-view` returned **77** from its no-device branch (`skipped ? 77 : 0`), so ctest reported it **Skipped / green** and the host cases it had just run were discarded. It now prints the same string and returns **1** like its siblings, and carries the same `FAIL_REGULAR_EXPRESSION`. `hrx-backend-test` was the second: it has its own device half rather than the shared suite, and its no-device line did not contain the registered string, so its row was green with no device; it now prints the family's string. Nothing else in this table has an exception.

Do not "fix" a red row back to `return 77`: on ctest 4.2.3 an exit code of the row's `SKIP_RETURN_CODE` wins over `FAIL_REGULAR_EXPRESSION` and the row is reported `***Skipped` with `100% tests passed` (measured; four shapes in engine#2526's discussion, llama.cpp#400). `77` is correct only for what a runner legitimately cannot judge, such as a row that needs `LLAMACPP_TEST_MODELFILE` and has none.

That precedence is ctest's rule, not this repo's, so it is the side to re-check first if the behaviour ever changes: a `cmake_minimum_required` bump or a ctest upgrade could flip the order, and the failure mode would be silence again -- a green row over a skipped test. The `test-hrx-*` family does not depend on the order (it fails on the exit code alone); the `hrx-*-test` family does.

## Review rows for a PR that adds or widens a route (engine#4641)

A PR that makes HRX take a node it declined before (a new matcher, a wider claim, a new format or shape on an
existing registration) changes every graph that contains such a node, on every model, not only the model it was
written for. "It only adds routes, so no placed graph can move" is not an argument: outside strict mode a declined
node runs on the CPU inside the same graph, so that graph was placed and correct before, and the new route replaces a
known-good CPU node in it. Fork #706 took Inkling-2-Mini's F16 `CONT` and thereby also the selection-mask `CONT` of
glm5-next, qwen4exp and minimax-m3, whose source a `SET_ROWS` writes in place: three architectures went from 1e-7 to
NaN / NMSE ~1 while the identity rows on shipped models, and every op row, stayed green.

Such a PR carries, besides its op rows and device rows:

1. `test-llama-archs` on the device at the parent and at the head, whole (every architecture), on a FIXED seed list:
   `-s 2388717600` (the seed of the CI run that caught #706), `-s 2449043917` and `-s 1`. The test draws a new seed on
   each run when none is given, and the #706 failures of two architectures did not show on the second seed in an
   add-on build: one seed, or one build flavour, is not a row.
2. Both build flavours the engine ships and tests: with the HIP add-on, and without it (a build without the add-on:
   masking `hip.` at run time leaves the add-on's claims in place and is a different configuration).
3. The dispatch counts (`GGML_HRX_REPORT=1`) of parent and head for one architecture per changed registration, so the
   review can see which nodes moved: a count that rises on an architecture the PR does not name is the thing to explain.

The rows go on the PR; a red architecture at the head that is green at the parent blocks the merge, and the test row
is not re-baselined to get a pin through.

## Upstream's experimental HRX backend: integration plan (owner direction, 2026-12-18)

Read at upstream `79513e8fb` (2026-12-19, 46 files; `ggml : add HRX backend (experimental)` #32700 and five follow-ups). Its op list there: FILL, CPY / DUP / CONT, SET_ROWS, MUL_MAT (F32, WMMA, Q4_0), unary / binary / SWIGLU, CONCAT, PAD, RMS_NORM, L2_NORM (F32), ROPE, GET_ROWS (F32, Q4_K), SOFT_MAX; one dispatch per node, no fusion, no command program. Nothing below is built or measured yet.

1. **Coexistence at upstream's own paths is impossible.** It uses our directory (`ggml/src/ggml-hrx/`), five of our file paths (`ggml-hrx.cpp`, `CMakeLists.txt`, `loom-jit.{h,cpp}`, `ggml/include/ggml-hrx.h`), our C symbols (`ggml_backend_hrx_init`, `_reg`, `_buffer_type`), our registry name `"HRX"`, our device names `HRX0` and our CMake backend `ggml-hrx`. One of the two has to move, and it is theirs: 46 files against our 732.
2. **Syncs stop dropping it by remapping it**, not by merging it over ours: from the next sync on, the sync script moves upstream's `ggml/src/ggml-hrx/**` to `ggml/src/ggml-hrx-upstream/**` and `ggml/include/ggml-hrx.h` to `ggml/include/ggml-hrx-upstream.h`, byte-identical, upstream headers kept, no file of ours inside that directory.
3. **Build option `GGML_HRX_UPSTREAM` (default OFF)**, valid only with `GGML_HRX=ON`. Our own glue file (ours, Apache notice) builds the upstream sources as backend library `ggml-hrx-upstream`, with the public symbols and the registry name renamed at compile time (`ggml_backend_hrxu_*`, name `HRXU`, devices `HRXU0`), so no upstream file is edited.
4. **Two backends in one scheduler** (corrected 2026-12-19 by cl-qkern's design review: registration order is not placement). `HRXU` registers after `HRX` and before the CPU in the backend registry, but `src/llama.cpp` adds **every** `GGML_BACKEND_DEVICE_TYPE_GPU` device to the layer device list (dedup by `device_id`, which upstream's devices leave null), so with the option ON and no `-dev` the loader splits whole layers across `HRX0` and `HRXU0` — ops move from ours to theirs and the same GTT is counted twice; with `-dev HRX0` `HRXU` is not in the scheduler at all. Making `HRXU` take only the nodes ours declined needs a mechanism in our glue (wrap its devices as `GGML_BACKEND_DEVICE_TYPE_ACCEL`, or an explicit gap-backend hook in our llama-side setup), first row of the second PR with the placement census and a scheduler copy-path row. Every edge between the two is a host copy (they do not share a buffer type), the same cost as a CPU fallback edge today; the win is the op itself staying on the GPU.
5. **Open risk to settle with a spike before any code is reviewed: two HRX runtimes in one process.** Upstream links HRX v0.2.0 and the Loom compiler statically from source (#34843); ours links the shared `libhrx.so.0` / `libloomc.so.0` it builds itself. Whether both can hold the same GPU from one process (symbol visibility, two device contexts, two streams) is not known. If the spike says no, option 3 falls back to "theirs builds against our runtime", which needs the two SDK versions to agree and is then a larger change.
6. **Merging theirs into ours is not the plan**: their kernels are one-node dispatches written against their own executor; registering them in our dispatch registry would mean rewriting them into our files, which is our code derived from theirs, not theirs in use. It stays available per kernel as an ordinary route PR where a row asks for it.
7. **First PR scope**: the sync remap rule, `ggml-hrx-upstream/` at one upstream commit, the glue + option (OFF), and the spike result of point 5 as a device row (load, run upstream's own TinyStories row and `test-backend-ops -b HRXU0`). No default changes.
8. **Second PR: theirs closes every gap** (owner, 2026-12-18: "we stay default and they close all gaps"). Option ON, first in the CI flavour without the HIP add-on. `HRXU` is offered every node ours refuses and takes each one its own `supports_op` accepts: not L2_NORM alone. The goal is zero "unsupported HRX node" stops and zero CPU fallbacks that theirs could cover. The work list is the inventory's only-theirs list plus the gaps in ours (`~/briefs/UPSTREAM-HRX-INVENTORY.md`); the first rows are the five architectures with an op-fed L2_NORM outside the delta net (zaya1, raon1, limite, inkling2, inkling2_loop).
9. **No op moves from ours to theirs.** Ours must stay the default for every op and type it covers — by the gap mechanism of point 4 (not by registration order, corrected 2026-12-19), not by a list someone maintains; until that mechanism lands, option ON is not for packages or default use (see 'Built beside' below). What theirs newly takes was a CPU node before, so it is a route change and carries "Review rows" above: `test-llama-archs` whole at parent and head on the fixed seed list in both flavours, the placement census (nodes per backend, before and after: CPU count down, HRX count unchanged), `test-backend-ops -b HRXU0` for each op family it takes, and for a node on a shipped model's path a model-level accuracy A/B. A gap theirs closes wrongly is masked per op (`GGML_HRXU_DISABLE_OP`, in our glue) and goes back to the CPU until fixed.
10. **Nothing goes upstream from us**, and upstream's `docs/ops/HRX.csv` and its CI workflow are remapped beside the backend (`HRXU.csv`), not merged with ours.

### Built beside: `GGML_HRX_UPSTREAM` (HRXU)

`-DGGML_HRX=ON -DGGML_HRX_UPSTREAM=ON` builds upstream llama.cpp's experimental HRX backend beside ours
(`ggml/src/ggml-hrx-upstream/` + `ggml/include/ggml-hrx-upstream.h`, copied byte-identical from the commit in
`ggml/src/ggml-hrx-upstream-glue/upstream-pin.txt` by `scripts/sync-hrx-upstream.py`, and
`docs/ops/HRXU.csv`). No file under `ggml-hrx-upstream/` is edited: the glue
(`ggml/src/ggml-hrx-upstream-glue/`) puts its `include/ggml-hrx.h` first on the upstream include path and renames
the public C API there (`ggml_backend_hrxu_*`) and the backend name (`HRXU`, devices `HRXU0..`). Option OFF by
default; requires `GGML_HRX=ON`.

**Registration order is not placement (corrected after cl-qkern's design review, 2026-12-19).** `HRXU` registers
after `HRX` and before the CPU in the backend registry (dynamic builds load it after `"hrx"` by
`ggml_backend_load_best("hrx-upstream", ...)`; shared-library builds link `libggml-hrx-upstream.so` into ggml).
That orders the registry and `ggml_backend_load_all` only. `src/llama.cpp` puts **every**
`GGML_BACKEND_DEVICE_TYPE_GPU` device into the layer device list and dedupes only when both `device_id`s are
non-null; upstream's devices report type GPU and `device_id = nullptr` and free = total memory. So with
`GGML_HRX_UPSTREAM=ON` today and no `-dev`: `HRX0` and `HRXU0` are two GPU devices to the loader, whole layers can
land on `HRXU0` (ops move from ours to theirs — the ruled-out direction) and the same GTT is counted twice in the
fit. With `-dev HRX0` (our serve path, the `test-llama-archs` HRX0 row) `HRXU` is not in the scheduler at all and
closes no gap. Making `HRXU` take only what ours declines is the **second PR** (`#729` §8): a mechanism in our glue
(wrap the `HRXU` registry so its devices report `GGML_BACKEND_DEVICE_TYPE_ACCEL`, or an explicit gap-backend hook in
our llama-side setup), gated by route rows — the placement census (HRX node count unchanged, CPU down) and a
scheduler copy-path row. **Until that mechanism exists the module must not be in any package**: in dynamic builds
`ggml_backend_load_best("hrx-upstream", ...)` loads `libggml-hrx-upstream.so` whenever it sits in the backend
directory.

**Two HRX runtimes in one process: measured.** Upstream links hrx-system v0.2.0 statically
(`GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR`, downloaded from ROCm/hrx-system v0.2.0 if unset); ours links the
shared `libhrx.so.0` / `libloomc.so.0` our build already makes. In the shared-library and dynamic-module shapes
upstream's copy is inside its own shared object with hidden visibility: it defines 178 `hrx_*` symbols
internally and exports/imports none dynamically, while our `libggml-hrx.so` imports its 62 from `libhrx.so.0`.
A fully static binary (`BUILD_SHARED_LIBS=OFF` and `GGML_BACKEND_DL=OFF`) cannot hold both: the two runtimes use
the same `hrx_*` symbol names, and the link binds all of them to whichever comes first (measured: `libhrx.so.0`
first, so upstream's objects resolved against our runtime, its v0.2.0 archive unused). `GGML_HRX_UPSTREAM`
therefore refuses that shape at configure time; use `GGML_BACKEND_DL=ON` (the shipped shape) or
`BUILD_SHARED_LIBS=ON`.

### Path after the two-runtime spike (2026-12-19): options, cost and what each closes

`wu-spike` / `wu-spike2` measured on gfx1151: upstream's static v0.2.0 runtime works alone (`GGML_HRX_DISABLE=1` disables our runtime: `HRXU0` L2_NORM 31/31, SOFT_MAX 91/91, PAD 32/32 OK) but in the same process as our runtime its `hrx_device_group_create` fails `FAILED_PRECONDITION; [gpu.device_create] libamdf ERRNO status 0x00000010` (EBUSY) in both the shared-library and DL-module shapes (`devices: HRX0, CPU`, no `HRXU0`), while our `HRX0` stays healthy (68/68). Options for choice:

1. **Port the gap ops into our ggml-hrx** (L2_NORM f32, general-`lp/rp` PAD, then shape gaps as found): **cost low–medium per op** (matcher + Loom kernel + `test-backend-ops`/`test-llama-archs`/placement rows); **closes** exactly the ops ported; no second runtime, no package change, ours remains the only default.
2. **Build upstream's backend against our hrx-system runtime** (one runtime: port their `ops/*.cpp` + `loom-jit` from v0.2.0 to our pin, drop their static runtime; ACCEL-wrapper gap registration already prototyped): **cost medium–high** now and re-porting on each upstream sync; **closes** everything their `supports_op` covers that ours refuses (their whole 20-op set plus shape gaps).
3. **Theirs as a separate loadable module on its own v0.2.0 runtime**: **dead on gfx1151** — works alone, EBUSY in the same process as ours in both shared-lib and DL-module shapes; cost would have been low–medium (glue in #730) and it would have closed all their `supports_op` gaps in-process.
4. **Theirs in a separate process** (helper process owns the v0.2.0 runtime, IPC tensor bridge): **cost high** (bridge protocol, per-gap-op copies/sync, packaging/lifecycle; whether two processes share the GPU is unverified); **closes** all their `supports_op` gaps at cross-process copy overhead; last resort.
5. **Nothing new** (keep `GGML_HRX_UPSTREAM` OFF, no second runtime): **cost zero**; **closes nothing** — the five ×L2_NORM architectures and general PAD stay unsupported nodes / CPU fallbacks.
