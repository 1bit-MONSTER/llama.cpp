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

"""Regression tests for the qwen4exp graph-input allocations (engine#3853).

Two qwen4exp graph inputs are written by set_input() even when no op in the
graph reads them:
  * llm_graph_input_kpool::k_idxs/new_pool_* in an MTP/draft context (the MTP
    layer has compress_ratio 0, so build_layer_attn takes the dense path and
    never reads the QSA inputs);
  * llm_graph_input_ple::rows with --ple-sidecar (the embedding comes from the
    sidecar, so ggml_get_rows never reads rows).
The scheduler only allocates tensors present in the graph, so both crashed
with GGML_ASSERT(buffer) in ggml_backend_tensor_set / buffer_is_host during
the load-time seq_rm probe (common_context_can_seq_rm).

Usage (normally via ctest):
  test-qwen4exp-ple-mtp.py <llama-server> <qwen4exp-moe.gguf> <gguf-py>

The fixtures are generated from the tiny test model: a Q8_0 CIRUPLE1 sidecar
matching its PLE metadata + a copy without per_layer_token_embd.weight, and an
embedded MTP copy (one extra full-attention block with compress_ratio 0). No
network, no GPU, no real checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request


def die(msg: str, rc: int = 1) -> None:
    print(f"test-qwen4exp-ple-mtp: {msg}", flush=True)
    raise SystemExit(rc)


def field(r, key: str):
    f = r.fields.get(key)
    return None if f is None else f.contents()


def copy_kv(w, r, overrides: dict):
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


def write_sidecar(model, out_dir: pathlib.Path) -> pathlib.Path:
    from gguf import GGUFReader

    r = GGUFReader(str(model), "r")
    head_dim = int(field(r, "qwen4exp.embedding_length_per_layer_input"))
    n_gram = int(field(r, "qwen4exp.ple.ngram_size"))
    per_gram = int(field(r, "qwen4exp.ple.heads_per_ngram"))
    offsets = [int(x) for x in field(r, "qwen4exp.ple.head_offsets")]
    vocabs = [int(x) for x in field(r, "qwen4exp.ple.head_vocab_sizes")]
    n_heads = (n_gram - 1) * per_gram
    total_rows = max(offsets[i] + vocabs[i] for i in range(n_heads))

    row_dim = head_dim
    row_bytes = (row_dim // 32) * 34
    rows_per_page = min(total_rows, 29)
    page_count = (total_rows + rows_per_page - 1) // rows_per_page
    final_rows = total_rows - (page_count - 1) * rows_per_page
    row_region = rows_per_page * row_bytes
    trailer = 96
    page_bytes = row_region + trailer

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = bytearray()
    for p in range(page_count):
        rows = final_rows if p + 1 == page_count else rows_per_page
        page = bytearray(page_bytes)
        # Q8_0 rows of zeros (block scale 0): valid and checksummed; the test
        # only exercises the loader / graph-input path, not the values.
        tr = bytearray(trailer)
        struct.pack_into("<8sIIQHHI32s", tr, 0, b"CIRUPLE1", 1, 0, p, rows,
                         row_bytes, rows * row_bytes, hashlib.sha256(page[:row_region]).digest())
        # <8sIIQHHI32s> leaves the 32 reserved bytes zero from bytearray()
        page[row_region:] = tr
        payload += page

    (out_dir / "ple.payload.bin").write_bytes(payload)
    (out_dir / "ple.scale.bf16").write_bytes(struct.pack("<H", 0x3F80))  # bf16 1.0
    manifest = {
        "schema": "ciru.test.ple-sidecar-manifest.v1",
        "format": {
            "name": "CIRUPLE1", "magic_ascii": "CIRUPLE1", "encoding": "Q8_0",
            "version": 1, "flags": 0, "row_dim": row_dim, "row_bytes": row_bytes,
            "rows_per_page": rows_per_page, "row_region_bytes": row_region,
            "trailer_bytes": trailer, "page_size_bytes": page_bytes,
            "final_page_valid_rows": final_rows, "row_straddling": False,
        },
        "counts": {"total_rows": total_rows, "page_count": page_count},
        "outputs": {
            "payload": {"name": "ple.payload.bin", "bytes": len(payload)},
            "scale": {"name": "ple.scale.bf16", "bytes": 2},
        },
    }
    (out_dir / "ple.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out_dir


def write_model(src: pathlib.Path, dst: pathlib.Path, *, mode: str) -> None:
    from gguf import GGUFReader, GGUFWriter

    r = GGUFReader(str(src), "r")
    arch = field(r, "general.architecture")
    w = GGUFWriter(str(dst), arch=arch, use_temp_file=False)
    overrides: dict = {}
    new_block = None
    if mode == "mtp":
        block_count = int(field(r, "qwen4exp.block_count"))
        new_block = block_count
        overrides["qwen4exp.block_count"] = block_count + 1
        overrides["qwen4exp.nextn_predict_layers"] = 1
        overrides["qwen4exp.attention.recurrent_layers"] = list(
            field(r, "qwen4exp.attention.recurrent_layers")) + [0]
        overrides["qwen4exp.attention.compress_ratios"] = list(
            field(r, "qwen4exp.attention.compress_ratios")) + [0]

    copy_kv(w, r, overrides)

    for t in r.tensors:
        if mode == "sidecar" and t.name.startswith("per_layer_token_embd."):
            continue
        w.add_tensor(t.name, t.data, raw_shape=list(t.data.shape), raw_dtype=t.tensor_type)

    if mode == "mtp":
        assert new_block is not None
        old_block = new_block - 1
        prefix = f"blk.{old_block}."
        for t in r.tensors:
            if t.name.startswith(prefix):
                w.add_tensor(f"blk.{new_block}." + t.name[len(prefix):], t.data.copy(),
                             raw_shape=list(t.data.shape), raw_dtype=t.tensor_type)
        n_embd = int(field(r, "qwen4exp.embedding_length"))
        hc = int(field(r, "qwen4exp.hyper_connection.count"))
        hc_lr = int(field(r, "qwen4exp.hyper_connection.low_rank"))
        hc_dim = hc * n_embd
        import numpy as np

        def add_zero(name: str, dims: list[int]) -> None:
            a = np.zeros(tuple(reversed(dims)), dtype=np.float32)
            w.add_tensor(name, a, raw_shape=list(a.shape))

        add_zero(f"blk.{new_block}.nextn.eh_proj.weight", [2 * n_embd, n_embd])
        add_zero(f"blk.{new_block}.nextn.enorm.weight", [n_embd])
        add_zero(f"blk.{new_block}.nextn.hnorm.weight", [hc_dim])
        add_zero(f"blk.{new_block}.nextn.hc_head_norm.weight", [n_embd, hc])
        add_zero(f"blk.{new_block}.nextn.hc_head_down.weight", [hc_dim, hc_lr])
        add_zero(f"blk.{new_block}.nextn.hc_head_up.weight", [hc_lr, hc_dim])

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_loop(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Repeat the last full-attention layer with a separate virtual KV slot."""
    import numpy as np
    from gguf import GGUFReader, GGUFWriter

    model = GGUFReader(str(src), "r")
    layers = int(field(model, "qwen4exp.block_count"))
    width = int(field(model, "qwen4exp.embedding_length"))
    hc = int(field(model, "qwen4exp.hyper_connection.count"))
    last = layers - 1
    w = GGUFWriter(str(dst), arch="qwen4exp")
    w.add_string("adapter.type", "loop")
    w.add_uint32("loop.num_passes", 2)
    w.add_uint32("loop.core_start", last)
    w.add_uint32("loop.core_end", layers)
    w.add_uint32("loop.hc_count", hc)
    w.add_uint32("loop.hidden_size", width)
    w.add_float32("loop.cd_omega", 0.0)
    w.add_array("loop.mixer_layers", [last])
    # All gates are zero except kappa=1. The extra pass starts at the
    # anchor and must produce the same greedy completion as the first.
    for prefix, inputs in [("loop.entry", 2), (f"loop.mixer.{last}", 1)]:
        w.add_tensor(prefix + ".a", np.zeros((128, width * hc * inputs), dtype=np.float32))
        w.add_tensor(prefix + ".b", np.zeros((width * hc, 128), dtype=np.float32))
    for name in ["entry.norm_s", "entry.norm_a", "pass.1.entry.gs", "pass.1.entry.gm",
                 f"mixer.{last}.norm", f"pass.1.mixer.{last}.gamma"]:
        w.add_tensor("loop." + name, np.zeros((hc, width), dtype=np.float32))
    w.add_tensor(f"loop.pass.1.mixer.{last}.kappa", np.ones((hc, width), dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def run_server(name: str, server: str, args: list[str], tmp: pathlib.Path) -> str:
    log = tmp / f"{name}.log"
    port = free_port()
    cmd = [server, *args, "--host", "127.0.0.1", "--port", str(port)]
    with open(log, "wb") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            ok = False
            for _ in range(300):
                if p.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                        if resp.status == 200:
                            ok = True
                            break
                except Exception:
                    pass
                time.sleep(0.1)
            if not ok:
                msg = "exited" if p.poll() is not None else "never became healthy"
                die(f"{name}: server {msg} (rc={p.poll()}); log:\n{log.read_text(errors='replace')[-2000:]}")
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion",
                data=json.dumps({"prompt": "hi", "n_predict": 4, "temperature": 0}).encode(),
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    body = json.loads(resp.read())
                    status = resp.status
            except Exception as e:
                die(f"{name}: completion request failed: {e}; log:\n{log.read_text(errors='replace')[-2000:]}")
            if status != 200 or not body.get("content"):
                die(f"{name}: completion failed: status={status} body={body}; log:\n"
                    f"{log.read_text(errors='replace')[-2000:]}")
            if p.poll() is not None:
                die(f"{name}: server died on the request (rc={p.returncode}); log:\n"
                    f"{log.read_text(errors='replace')[-2000:]}")
            print(f"test-qwen4exp-ple-mtp: {name} OK", flush=True)
            return body["content"]
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: test-qwen4exp-ple-mtp.py <llama-server> <qwen4exp-moe.gguf> <gguf-py>", file=sys.stderr)
        return 2
    server = pathlib.Path(sys.argv[1])
    model = pathlib.Path(sys.argv[2])
    gguf_py = pathlib.Path(sys.argv[3])
    if not (server.is_file() and os.access(server, os.X_OK) and model.is_file() and gguf_py.is_dir()):
        print("test-qwen4exp-ple-mtp: llama-server/model/gguf-py missing, SKIP")
        return 77
    sys.path.insert(0, str(gguf_py))
    try:
        import gguf  # noqa: F401
    except ModuleNotFoundError as e:
        if e.name != "yaml":
            print(f"test-qwen4exp-ple-mtp: gguf-py unavailable ({e}), SKIP")
            return 77
        # gguf-py's metadata.py imports yaml at package import; the reader/writer used here do not need it
        import types
        sys.modules["yaml"] = types.ModuleType("yaml")
        import gguf  # noqa: F401
    except Exception as e:
        print(f"test-qwen4exp-ple-mtp: gguf-py unavailable ({e}), SKIP")
        return 77

    tmp = pathlib.Path(tempfile.mkdtemp(prefix="qwen4exp-inputs-", dir=os.environ.get("TMPDIR") or str(model.parent)))
    try:
        sidecar = write_sidecar(model, tmp / "ple")
        nople = tmp / "qwen4exp-moe-nople.gguf"
        write_model(model, nople, mode="sidecar")
        mtp = tmp / "qwen4exp-moe-mtp.gguf"
        write_model(model, mtp, mode="mtp")

        run_server("ple-sidecar", str(server),
                   ["-m", str(nople), "--ple-sidecar", str(sidecar), "-c", "64", "-ngl", "0", "-t", "1", "-np", "1"], tmp)
        args = ["-m", str(mtp), "--spec-type", "draft-mtp", "-md", str(mtp),
                "-c", "64", "-ngl", "0", "-t", "1", "-np", "1"]
        baseline = run_server("mtp", str(server), args, tmp)
        loop = tmp / "loop.gguf"
        write_loop(model, loop)
        repeated = run_server("mtp-loop", str(server), args + ["--loop-adapter", str(loop)], tmp)
        if repeated != baseline:
            die("zero-gate loop changed the greedy completion")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
