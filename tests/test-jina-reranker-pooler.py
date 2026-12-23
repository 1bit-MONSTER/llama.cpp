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

# Jina reranker pooler: JinaBertForSequenceClassification applies JinaBertPooler
# (dense [hidden, hidden] + tanh on the CLS token) before the linear classifier.
# `conversion/bert.py` used to drop `bert.pooler.dense.*` for all BERT models and
# the jina-bert-v2 rank graph applied tanh to the classifier output instead of the
# pooler. This builds a tiny synthetic Jina reranker, converts it with the repo's
# own converter, and checks both GGUF halves:
#   * with the pooler: cls.pooler.weight/bias are in the GGUF and /v1/rerank returns
#     classifier(tanh(pooler_dense(CLS) + pooler_bias)) (the authors' order);
#   * without the pooler (old GGUF fallback): the score is tanh(classifier(CLS)),
#     preserving the previous path when the tensor is absent.
#
#   python3 tests/test-jina-reranker-pooler.py <llama-server>
#
# Exit 0 pass, 1 fail, 77 skip (missing deps or binary). The tiny tokenizer is
# synthetic; its whitespace BPE pre-tokenizer hash is patched in-process because it
# is not a published tokenizer. All model weights are deterministic and tiny.

from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "gguf-py"))

try:
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
    import gguf
except ImportError as e:  # pragma: no cover - environment check
    print(f"SKIP: {e}")
    sys.exit(77)

FAILS: list[str] = []


def check(ok: bool, what: str, detail: str = "") -> None:
    print(("ok   " if ok else "FAIL ") + what + ((": " + detail) if not ok and detail else ""))
    if not ok:
        FAILS.append(what)


H = 8
V = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
POOLER_W = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
POOLER_B = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
CLS_W = [4.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0]
CLS_B = 0.25
VOCAB = {
    "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "<mask>": 4,
    "hello": 5, "world": 6, "paris": 7, "berlin": 8, "capital": 9,
    "france": 10, "germany": 11, "the": 12, "is": 13, "of": 14,
    "what": 15, "?": 16, ".": 17, "a": 18, "test": 19,
    "question": 20, "document": 21, "text": 22, "query": 23, "pass": 24,
    "fail": 25, "score": 26, "pooler": 27, "tanh": 28, "classifier": 29,
    "search": 30, "for": 31, "and": 32, "to": 33, "in": 34,
    "on": 35, "with": 36, "this": 37, "that": 38, "h": 39,
    "e": 40, "l": 41, "o": 42, "he": 43,
}


def expected_score(with_pooler: bool) -> float:
    if with_pooler:
        pooled = [math.tanh(POOLER_W[i] * V[i] + POOLER_B[i]) for i in range(H)]
        return sum(CLS_W[i] * pooled[i] for i in range(H)) + CLS_B
    return math.tanh(sum(CLS_W[i] * V[i] for i in range(H)) + CLS_B)


def make_checkpoint(ckpt: Path, include_classifier: bool = True) -> None:
    ckpt.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer(models.BPE(vocab=VOCAB, merges=[("h", "e")]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", pair="<s> $A </s> $B </s>",
        special_tokens=[("<s>", 0), ("</s>", 2)])
    tok.save(str(ckpt / "tokenizer.json"))
    (ckpt / "merges.txt").write_text("#version: 0.2\nh e\n", encoding="utf-8")
    special = {"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
               "sep_token": "</s>", "pad_token": "<pad>", "cls_token": "<s>",
               "mask_token": "<mask>"}
    (ckpt / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "RobertaTokenizer", "model_max_length": 16, **special
    }, indent=1), encoding="utf-8")
    (ckpt / "special_tokens_map.json").write_text(json.dumps(special, indent=1), encoding="utf-8")
    cfg = {
        "architectures": ["JinaBertModel"], "model_type": "bert",
        "hidden_size": H, "num_hidden_layers": 1, "num_attention_heads": 2,
        "intermediate_size": 16, "hidden_act": "gelu",
        "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
        "max_position_embeddings": 16, "type_vocab_size": 2, "initializer_range": 0.02,
        "layer_norm_eps": 1e-12, "pad_token_id": 1,
        "position_embedding_type": "alibi", "use_cache": True,
        "classifier_dropout": None, "feed_forward_type": "geglu",
        "emb_pooler": "mean", "attn_implementation": "torch", "vocab_size": len(VOCAB),
    }
    (ckpt / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    def z(*shape): return torch.zeros(shape, dtype=torch.float32)

    # All transformer layers are zero/identity: CLS hidden stays LayerNorm(v) = v.
    # Only the pooler and classifier carry signal, so the expected score is exact.
    v = torch.tensor(V, dtype=torch.float32)
    tensors = {
        "bert.embeddings.word_embeddings.weight": v.unsqueeze(0).expand(len(VOCAB), H).clone(),
        "bert.embeddings.token_type_embeddings.weight": z(2, H),
        "bert.embeddings.LayerNorm.weight": torch.ones(H),
        "bert.embeddings.LayerNorm.bias": z(H),
        "bert.pooler.dense.weight": torch.diag(torch.tensor(POOLER_W, dtype=torch.float32)),
        "bert.pooler.dense.bias": torch.tensor(POOLER_B, dtype=torch.float32),
    }
    if include_classifier:
        tensors["classifier.weight"] = torch.tensor([CLS_W], dtype=torch.float32)
        tensors["classifier.bias"] = torch.tensor([CLS_B], dtype=torch.float32)
    p = "bert.encoder.layer.0."
    for nm, shape in [
        ("attention.self.query.weight", (H, H)), ("attention.self.query.bias", (H,)),
        ("attention.self.key.weight", (H, H)), ("attention.self.key.bias", (H,)),
        ("attention.self.value.weight", (H, H)), ("attention.self.value.bias", (H,)),
        ("attention.output.dense.weight", (H, H)), ("attention.output.dense.bias", (H,)),
        ("mlp.gated_layers.weight", (2 * 16, H)), ("mlp.wo.weight", (H, 16)),
        ("mlp.wo.bias", (H,)), ("mlp.layernorm.bias", (H,)),
    ]:
        tensors[p + nm] = z(*shape)
    tensors[p + "attention.output.LayerNorm.weight"] = torch.ones(H)
    tensors[p + "attention.output.LayerNorm.bias"] = z(H)
    tensors[p + "mlp.layernorm.weight"] = torch.ones(H)
    save_file(tensors, str(ckpt / "model.safetensors"))


def convert(ckpt: Path, out: Path, keep_pooler: bool | None) -> None:
    import convert_hf_to_gguf as conv
    from conversion.base import TextModel
    from conversion.bert import JinaBertV2Model

    orig_pre = TextModel.get_vocab_base_pre
    orig_keep = getattr(JinaBertV2Model, "keep_pooler", None)
    TextModel.get_vocab_base_pre = lambda self, tok: "jina-v1-en"
    if keep_pooler is not None:
        JinaBertV2Model.keep_pooler = keep_pooler
    argv = sys.argv
    try:
        sys.argv = ["convert_hf_to_gguf.py", "--outtype", "f32", "--outfile", str(out), str(ckpt)]
        conv.main()
    finally:
        sys.argv = argv
        TextModel.get_vocab_base_pre = orig_pre
        if orig_keep is None:
            if hasattr(JinaBertV2Model, "keep_pooler"):
                delattr(JinaBertV2Model, "keep_pooler")
        else:
            JinaBertV2Model.keep_pooler = orig_keep


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def rank_score(binary: Path, model: Path) -> float | None:
    port = free_port()
    env = dict(os.environ, LD_LIBRARY_PATH="")
    proc = subprocess.Popen([str(binary), "-m", str(model), "--reranking", "--host", "127.0.0.1",
                             "--port", str(port), "-t", "4"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        ready = False
        for _ in range(90):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.2)
        if not ready:
            return None
        body = json.dumps({"query": "hello world", "documents": ["test document"]}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode())
        return float(data["results"][0]["relevance_score"])
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def tensor_names(path: Path) -> set[str]:
    reader = gguf.GGUFReader(str(path))
    return {t.name for t in reader.tensors}


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: test-jina-reranker-pooler.py <llama-server>")
        return 2
    binary = Path(sys.argv[1])
    if not binary.is_file():
        print(f"SKIP: llama-server not found at {binary}")
        return 77
    with tempfile.TemporaryDirectory(prefix="jina-reranker-pooler-") as tmp:
        tmp = Path(tmp)
        ckpt = tmp / "tiny-jina"
        make_checkpoint(ckpt)
        fixed = tmp / "with-pooler.gguf"
        old = tmp / "without-pooler.gguf"
        convert(ckpt, fixed, True)
        names = tensor_names(fixed)
        check("cls.weight" in names and "cls.bias" in names, "converter keeps cls.weight/cls.bias", str(sorted(names)))
        check("cls.pooler.weight" in names and "cls.pooler.bias" in names,
              "converter keeps bert.pooler.dense as cls.pooler.weight/bias", str(sorted(names)))
        score = rank_score(binary, fixed)
        want = expected_score(with_pooler=True)
        check(score is not None and abs(score - want) < 1e-3,
              "with pooler: /v1/rerank returns authors' order classifier(tanh(pooler(CLS)))",
              f"got {score!r}, want {want:.6f}")

        convert(ckpt, old, False)
        old_names = tensor_names(old)
        check("cls.pooler.weight" not in old_names and "cls.pooler.bias" not in old_names,
              "fallback GGUF has no pooler tensors", str(sorted(old_names)))
        old_score = rank_score(binary, old)
        want_old = expected_score(with_pooler=False)
        check(old_score is not None and abs(old_score - want_old) < 1e-3,
              "without pooler: old path tanh(classifier(CLS)) is preserved",
              f"got {old_score!r}, want {want_old:.6f}")

        # Embedding-only jina-bert-v2 checkpoints carry pooler.dense but no classifier. Emitting
        # cls.pooler.* there changes their bytes and makes the GGUFs unloadable on older builds.
        emb_ckpt = tmp / "tiny-jina-embed"
        make_checkpoint(emb_ckpt, include_classifier=False)
        emb_gguf = tmp / "embedding-only.gguf"
        convert(emb_ckpt, emb_gguf, None)
        emb_names = tensor_names(emb_gguf)
        check("cls.pooler.weight" not in emb_names and "cls.pooler.bias" not in emb_names,
              "embedding-shaped checkpoint emits no cls.pooler.* tensors", str(sorted(emb_names)))
        check("cls.weight" not in emb_names and "cls.bias" not in emb_names,
              "embedding-shaped checkpoint has no classifier tensors", str(sorted(emb_names)))
    print(f"test-jina-reranker-pooler: {'ok' if not FAILS else str(len(FAILS)) + ' failure(s)'}")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
