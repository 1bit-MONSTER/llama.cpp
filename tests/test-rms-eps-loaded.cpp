// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The RMS epsilon a GGUF declares has to reach every RMS_NORM the graph builds. qwen2vl (Qwen2-VL, Qwen2.5-VL,
// Qwen2.5-Omni) lost it when the per-arch hparams split (ggml-org#22004) dropped the old switch's fall-through into
// LLM_ARCH_QWEN2: its norms were built with eps 0, which the CPU tolerates, but every HRX RMS_NORM matcher requires
// eps > 0, so all 73 norms of Qwen2.5-Omni-3B fell off HRX (and on hrx-b129 the graph failed with
// "unsupported HRX node ... RMS_NORM f32[2048,2] <-GET_ROWS"). CPU only, no weights: the graph is reserved, not run.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void no_tensor_data(struct ggml_tensor *, void *) {}

static bool silent_progress(float, void *) {
    return true;
}

// Builds a 2-layer model of `arch` from metadata alone and returns how many RMS_NORM nodes of a 4-token graph carry an
// epsilon other than `eps` (-1 if the model or context could not be made).
static int count_wrong_eps(llm_arch arch, float eps) {
    gguf_context * meta = gguf_init_empty();
    auto           key  = [arch](llm_kv kv) { return llama_arch_kv_name(arch, kv); };
    gguf_set_val_str(meta, key(LLM_KV_GENERAL_ARCHITECTURE).c_str(), llama_arch_name(arch));
    gguf_set_val_u32(meta, key(LLM_KV_VOCAB_SIZE).c_str(), 128);
    gguf_set_val_u32(meta, key(LLM_KV_CONTEXT_LENGTH).c_str(), 256);
    gguf_set_val_u32(meta, key(LLM_KV_EMBEDDING_LENGTH).c_str(), 256);
    gguf_set_val_u32(meta, key(LLM_KV_FEED_FORWARD_LENGTH).c_str(), 384);
    gguf_set_val_u32(meta, key(LLM_KV_BLOCK_COUNT).c_str(), 2);
    gguf_set_val_u32(meta, key(LLM_KV_ATTENTION_HEAD_COUNT).c_str(), 2);
    gguf_set_val_u32(meta, key(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(), 2);
    gguf_set_val_f32(meta, key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(), eps);
    const uint32_t sections[4] = { 16, 24, 24, 0 };   // Qwen2.5-VL's sections; this model's head is 128 wide too
    gguf_set_arr_data(meta, key(LLM_KV_ROPE_DIMENSION_SECTIONS).c_str(), GGUF_TYPE_UINT32, sections, 4);
    // the dummy tokenizer test-llama-archs uses: the loader wants a vocabulary, the graph does not read it
    std::vector<std::string>  tokens(128);
    std::vector<const char *> token_ptrs(128);
    const std::vector<float>  scores(128, 0.0f);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i]     = "tok_" + std::to_string(i);
        token_ptrs[i] = tokens[i].c_str();
    }
    gguf_set_val_str(meta, key(LLM_KV_TOKENIZER_MODEL).c_str(), "test");
    gguf_set_arr_str(meta, key(LLM_KV_TOKENIZER_LIST).c_str(), token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(meta, key(LLM_KV_TOKENIZER_SCORES).c_str(), GGUF_TYPE_FLOAT32, scores.data(), scores.size());

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback  = silent_progress;
    ggml_backend_dev_t no_devices[] = { nullptr };
    mparams.devices                 = no_devices;   // CPU only
    llama_model * model = llama_model_init_from_user(meta, no_tensor_data, nullptr, mparams);
    gguf_free(meta);
    if (model == nullptr) {
        return -1;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx                = 256;
    cparams.n_ubatch             = 64;
    llama_context * ctx          = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        llama_model_free(model);
        return -1;
    }

    int           wrong = 0, norms = 0;
    ggml_cgraph * graph = llama_graph_reserve(ctx, 4, 1, 4);
    for (int i = 0; graph != nullptr && i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor * node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_RMS_NORM) {
            continue;
        }
        float node_eps = 0.0f;
        std::memcpy(&node_eps, node->op_params, sizeof(float));
        norms++;
        if (node_eps != eps) {
            if (wrong == 0) {
                std::fprintf(stderr, "  %s: %s has eps %g, the GGUF says %g\n", llama_arch_name(arch), node->name,
                             (double) node_eps, (double) eps);
            }
            wrong++;
        }
    }
    std::fprintf(stderr, "%s: %d RMS_NORM node(s), %d with the wrong eps\n", llama_arch_name(arch), norms, wrong);
    llama_free(ctx);
    llama_model_free(model);
    return graph == nullptr || norms == 0 ? -1 : wrong;
}

int main() {
    llama_backend_init();
    if (std::getenv("RMS_EPS_TEST_LOG") == nullptr) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }
    int failed = 0;
    // qwen2 is the control: same norms, and it always read the key
    for (llm_arch arch : { LLM_ARCH_QWEN2, LLM_ARCH_QWEN2VL }) {
        if (count_wrong_eps(arch, 1e-6f) != 0) {
            failed++;
        }
    }
    llama_backend_free();
    std::fprintf(stderr, "%s\n", failed == 0 ? "OK" : "FAIL");
    return failed == 0 ? 0 : 1;
}
