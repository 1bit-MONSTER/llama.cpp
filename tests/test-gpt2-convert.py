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

# engine#4148: GPT2's attention-mask buffers are skipped, not emitted.
#
# `conversion/gpt2.py` says "we don't need these" for `.attn.bias`/`.attn.masked_bias`, but at pin
# 21d201d it delegated them to `super().modify_tensors`, which maps every name it is handed and raises
# `ValueError: Can not map tensor 'h.0.attn.bias'`. The fork fix returns before the delegation. This test
# builds a tiny GPT2 checkpoint with those two buffers, runs the repo's own `convert_hf_to_gguf.py`, and
# asserts success, 16 weight tensors and no mask buffer in the GGUF.
#
#   python3 tests/test-gpt2-convert.py
#
# Needs torch, transformers, safetensors, tokenizers, numpy, PyYAML and the in-tree gguf-py. Exit 0 pass,
# 1 fail, 77 skip (no deps). The tokenizer files under tests/data/gpt2-tokenizer are the published GPT2
# vocab/merges: the converter identifies the BPE pre-tokenizer by hashing them.

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).resolve().parent / "data" / "gpt2-tokenizer"
sys.path.insert(0, str(ROOT / "gguf-py"))

try:
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import GPT2Config, GPT2LMHeadModel
    import gguf
except ImportError as e:  # pragma: no cover - environment check
    print(f"SKIP: {e}")
    sys.exit(77)

fails = []


def check(ok: bool, what: str, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + what + ((": " + detail) if not ok and detail else ""))
    if not ok:
        fails.append(what)


def make_checkpoint(dirpath: Path) -> None:
    config = GPT2Config(vocab_size=50257, n_positions=16, n_ctx=16, n_embd=8, n_layer=1, n_head=2,
                        bos_token_id=50256, eos_token_id=50256)
    GPT2LMHeadModel(config).save_pretrained(dirpath, safe_serialization=True)
    for name in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        shutil.copy(FIXTURE / name, dirpath / name)
    # The real snapshot saves these Conv1D buffers; a freshly constructed model does not persist them.
    # They are exactly the names the skip branch is about, and the reason the pinned converter failed.
    tensors = load_file(str(dirpath / "model.safetensors"))
    tensors["h.0.attn.bias"] = torch.tril(torch.ones(16, 16, dtype=torch.uint8)).view(1, 1, 16, 16)
    tensors["h.0.attn.masked_bias"] = torch.tensor(-1e4, dtype=torch.float32)
    save_file(tensors, str(dirpath / "model.safetensors"))


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="gpt2-convert-") as tmp:
        ckpt, out = Path(tmp) / "tiny-gpt2", Path(tmp) / "tiny-gpt2.gguf"
        ckpt.mkdir()
        make_checkpoint(ckpt)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT / "gguf-py") + ((os.pathsep + env["PYTHONPATH"]) if env.get("PYTHONPATH") else "")
        proc = subprocess.run([sys.executable, str(ROOT / "convert_hf_to_gguf.py"), "--outtype", "f16",
                               "--outfile", str(out), str(ckpt)],
                              capture_output=True, text=True, env=env, timeout=300)
        check(proc.returncode == 0, "the tiny GPT2 checkpoint converts (rc 0)",
              (proc.stderr or proc.stdout)[-1000:])
        if proc.returncode != 0:
            print(f"{len(fails)} failure(s)")
            return 1

        reader = gguf.GGUFReader(str(out))
        names = [t.name for t in reader.tensors]
        check(len(names) == 16, "the GGUF has 16 weight tensors", f"{len(names)}: {names}")
        check(reader.get_field("general.architecture").contents() == "gpt2",
              "general.architecture is gpt2")
        check(not any(n.endswith((".attn.bias", ".attn.masked_bias")) for n in names),
              "no attention-mask buffer reaches the GGUF", str(names))

    print(f"test-gpt2-convert: {'ok' if not fails else str(len(fails)) + ' failure(s)'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
