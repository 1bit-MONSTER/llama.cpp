#!/usr/bin/env python3
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Loader regression tests for folding C1_G16 (types 45/46) to Q8_0 at load (engine#3853).

Takes the tiny qwen4exp test model and grows its expert feed-forward width so the down
tensor can be a C1_G16 tensor. Two widths are covered so both new ggml types are exercised:
  * K=512  type 46 (288-byte row): C1 fixture + pre-decoded Q8_0 twin;
  * K=2048 type 45 (1152-byte row): C1 fixture + pre-decoded Q8_0 twin.
The loader must decode each C1 fixture to exactly the same Q8_0 values: greedy tokens and
logprobs over /completion are identical. Refusal fixtures pin the named errors for a missing
c1_rows / c1_table companion, a non-F16 companion, a shape mismatch and K != expected.

Usage (normally via ctest):
  test-qwen4exp-c1-load.py <llama-server> <qwen4exp-moe.gguf> <gguf-py>
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

try:
    import numpy as np
except ImportError:  # handled as a SKIP in main()
    np = None


def die(msg: str, rc: int = 1) -> None:
    print(f"test-qwen4exp-c1-load: {msg}", flush=True)
    raise SystemExit(rc)


def field(r, key: str):
    f = r.fields.get(key)
    return None if f is None else f.contents()


def copy_kv(w, r, overrides: dict) -> None:
    from gguf.gguf_writer import GGUFValueType

    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        ty = f.types[0]
        sub = f.types[1] if len(f.types) > 1 else None
        val = overrides.get(key, f.contents())
        if ty == GGUFValueType.ARRAY and len(val) == 0:
            continue
        w.add_key_value(key, val, ty, sub)


def c1_payload(experts: int = 2, rows: int = 256, k: int = 512):
    row_bytes = k // 2 + k // 16
    codes = np.zeros((experts, rows, row_bytes), dtype=np.uint8)
    codes[..., : k // 2] = 0x21
    codes[..., k // 2 :] = 5
    rows_arr = np.empty((experts, rows), dtype=np.float16)
    for e in range(experts):
        for i in range(rows):
            rows_arr[e, i] = np.float16([0.125, 0.5, 0.25, 2.0][(e * rows + i) % 4])
    table = np.zeros((experts, 256, 2), dtype=np.float16)
    table[:, 5] = (np.float16(2.0), np.float16(0.5))
    return codes, rows_arr, table


def dequant_rows(codes, rows_arr, table, k: int):
    half, groups = k // 2, k // 16
    out = np.empty((codes.shape[0], codes.shape[1], k), dtype=np.float32)
    for e in range(codes.shape[0]):
        for r in range(codes.shape[1]):
            raw = codes[e, r]
            idx = raw[half:]
            d = table[e, idx, 0].astype(np.float32)
            m = table[e, idx, 1].astype(np.float32)
            nib = raw[:half].reshape(groups, 8)
            q = np.empty((groups, 16), dtype=np.float32)
            q[:, 0::2] = nib & 15
            q[:, 1::2] = nib >> 4
            out[e, r] = (np.float32(rows_arr[e, r]) * (d[:, None] * q + m[:, None])).reshape(-1)
    return out


def quantize_q8_0(values) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float32).ravel()
    blocks = flat.reshape(-1, 32)
    d = (np.abs(blocks).max(axis=1) / 127.0).astype("<f2")
    scale = d.astype(np.float32)
    idv = np.where(scale > 0, 1.0 / np.where(scale > 0, scale, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(blocks * idv[:, None]), -128, 127).astype(np.int8)
    out = np.empty((len(blocks), 34), np.uint8)
    out[:, 0:2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out


def write_model(src: pathlib.Path, dst: pathlib.Path, *, mode: str, k: int = 512) -> None:
    from gguf import GGUFReader, GGUFWriter
    from gguf.constants import GGMLQuantizationType

    c1_type = GGMLQuantizationType.C1_G16_K512 if k == 512 else GGMLQuantizationType.C1_G16_K2048
    r = GGUFReader(str(src), "r")
    w = GGUFWriter(str(dst), arch=field(r, "general.architecture"), use_temp_file=False)
    copy_kv(w, r, {"qwen4exp.expert_feed_forward_length": k})
    codes, rows_arr, table = c1_payload(k=k)
    decoded = dequant_rows(codes, rows_arr, table, k)
    q8 = quantize_q8_0(decoded.reshape(-1)).reshape(2, 256, (k // 32) * 34)

    for t in r.tensors:
        name = t.name
        if name.endswith("ffn_down_exps.weight"):
            bid = int(name.split(".")[1])
            if bid == 0:
                if mode == "q8":
                    w.add_tensor(name, q8.copy(), raw_shape=list(q8.shape),
                                 raw_dtype=GGMLQuantizationType.Q8_0)
                elif mode == "k_mismatch":
                    # type 46 (expects K=512) but a K=2048-shaped 1152-byte row.
                    bad = np.zeros((2, 256, 1152), dtype=np.uint8)
                    w.add_tensor(name, bad, raw_shape=list(bad.shape),
                                 raw_dtype=GGMLQuantizationType.C1_G16_K512)
                    add_companions(w, rows_arr, table, "c1")
                elif mode == "rank4":
                    # K=512 type 46 with a spurious 4th dimension (ne[3]=2).
                    bad = np.zeros((2, 1, 256, 288), dtype=np.uint8)
                    w.add_tensor(name, bad, raw_shape=list(bad.shape), raw_dtype=c1_type)
                    add_companions(w, rows_arr, table, "c1")
                elif mode in ("c1", "missing_rows", "missing_table", "bad_type", "bad_shape"):
                    w.add_tensor(name, codes.copy(), raw_shape=list(codes.shape), raw_dtype=c1_type)
                    add_companions(w, rows_arr, table, mode)
                else:
                    raise AssertionError(mode)
            else:
                a = np.zeros((2, 256, k), dtype=np.float32)
                w.add_tensor(name, a, raw_shape=list(a.shape))
        elif name.endswith("ffn_gate_up_exps.weight"):
            a = np.zeros((2, 2 * k, 256), dtype=np.float32)
            w.add_tensor(name, a, raw_shape=list(a.shape))
        else:
            w.add_tensor(name, t.data, raw_shape=list(t.data.shape), raw_dtype=t.tensor_type)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def add_companions(w, rows_arr, table, mode: str) -> None:
    rows_name = "blk.0.ffn_down_exps.c1_rows"
    table_name = "blk.0.ffn_down_exps.c1_table"
    if mode == "missing_rows":
        w.add_tensor(table_name, table, raw_shape=list(table.shape))
        return
    if mode == "missing_table":
        w.add_tensor(rows_name, rows_arr, raw_shape=list(rows_arr.shape))
        return
    if mode == "bad_type":
        w.add_tensor(rows_name, rows_arr.astype(np.float32), raw_shape=list(rows_arr.shape))
        w.add_tensor(table_name, table, raw_shape=list(table.shape))
        return
    if mode == "bad_shape":
        w.add_tensor(rows_name, rows_arr[:, :128].copy(), raw_shape=[2, 128])
        w.add_tensor(table_name, table, raw_shape=list(table.shape))
        return
    w.add_tensor(rows_name, rows_arr, raw_shape=list(rows_arr.shape))
    w.add_tensor(table_name, table, raw_shape=list(table.shape))


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def completion(server: pathlib.Path, model: pathlib.Path, tmp: pathlib.Path) -> dict:
    port = free_port()
    log = tmp / f"{model.stem}.log"
    cmd = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
           "-c", "128", "-np", "1"]
    with open(log, "wb") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            ok = False
            for _ in range(1000):
                if p.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                        if resp.status == 200:
                            ok = True
                            break
                except Exception:
                    pass
                time.sleep(0.05)
            if not ok:
                die(f"{model.name}: server not healthy (rc={p.poll()}):\n{log.read_text(errors='replace')[-2000:]}")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps({"prompt": "hello", "n_predict": 8, "temperature": 0,
                                 "seed": 1, "logprobs": 5}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def expect_refusal(server: pathlib.Path, model: pathlib.Path, needle: str, tmp: pathlib.Path) -> None:
    port = free_port()
    cmd = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "128"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode == 0:
        die(f"{model.name}: loaded successfully, expected refusal ({needle})")
    if needle not in out:
        die(f"{model.name}: refusal message {needle!r} not found:\n{out[-2000:]}")
    (tmp / f"{model.stem}.log").write_text(out)


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: test-qwen4exp-c1-load.py <llama-server> <qwen4exp-moe.gguf> <gguf-py>", file=sys.stderr)
        return 2
    server = pathlib.Path(sys.argv[1])
    model = pathlib.Path(sys.argv[2])
    gguf_py = pathlib.Path(sys.argv[3])
    if not (server.is_file() and os.access(server, os.X_OK) and model.is_file() and gguf_py.is_dir()):
        print("test-qwen4exp-c1-load: llama-server/model/gguf-py missing, SKIP")
        return 77
    if np is None:
        print("test-qwen4exp-c1-load: numpy unavailable, SKIP")
        return 77
    sys.path.insert(0, str(gguf_py))
    try:
        import gguf  # noqa: F401
    except ModuleNotFoundError as e:
        if e.name != "yaml":
            print(f"test-qwen4exp-c1-load: gguf-py unavailable ({e}), SKIP")
            return 77
        # gguf-py's metadata.py imports yaml at package import; the reader/writer used here do not need it
        import types
        sys.modules["yaml"] = types.ModuleType("yaml")
        import gguf  # noqa: F401
    except Exception as exc:
        print(f"test-qwen4exp-c1-load: gguf-py unavailable ({exc}), SKIP")
        return 77

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="qwen4exp-c1-",
                                         dir=os.environ.get("TMPDIR") or str(model.parent)))
    try:
        for k in (512, 2048):
            c1 = tmp / f"c1-k{k}.gguf"
            q8 = tmp / f"q8-k{k}.gguf"
            write_model(model, c1, mode="c1", k=k)
            write_model(model, q8, mode="q8", k=k)
            a = completion(server, c1, tmp)
            b = completion(server, q8, tmp)
            if a.get("tokens") != b.get("tokens"):
                die(f"K{k}: C1 and Q8_0 twins produced different tokens: {a.get('tokens')} vs {b.get('tokens')}")
            pa = [x["logprob"] for x in a.get("completion_probabilities", [])]
            pb = [x["logprob"] for x in b.get("completion_probabilities", [])]
            if not pa or pa != pb:
                die(f"K{k}: C1 and Q8_0 twins produced different logprobs:\n{pa}\n{pb}")

        refusals = [
            ("missing_rows", "requires its c1_rows companion"),
            ("missing_table", "requires its c1_table companion"),
            ("bad_type", "companions must be F16"),
            ("bad_shape", "companion shapes do not match its rows/experts"),
            ("k_mismatch", "has K=2048, expected 512"),
            ("rank4", "has ne[3]=2, expected 1"),
        ]
        for mode, needle in refusals:
            f = tmp / f"{mode}.gguf"
            write_model(model, f, mode=mode, k=512)
            expect_refusal(server, f, needle, tmp)

        print("test-qwen4exp-c1-load: C1==Q8_0 (K512+K2048) logprobs and 6 refusal arms OK", flush=True)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
