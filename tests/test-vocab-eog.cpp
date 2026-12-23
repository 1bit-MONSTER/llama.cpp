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

// Flint's generation_config.json lists eos [150001, 150003, 150005, 150018] =
// <|end_of_text|>, <|user|>, <|observation|>, <|developer|>, and its SGLang README
// (sglang/README.md:182) says generation stops at all four. The GGUF can carry that
// explicit list in tokenizer.ggml.eog_token_ids (unsloth does; ggml-org omits it), so
// the loader must honour the key when present and keep a FLINT fallback that includes
// <|developer|> for GGUFs without the key. The synthetic vocab uses small ids but the
// same token texts; no weights or model files are needed.

#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void no_tensor_data(struct ggml_tensor *, void *) {}

static bool silent_progress(float, void *) {
    return true;
}

static gguf_context * make_flint_vocab(bool with_eog_key, const std::vector<int32_t> & eog_ids) {
    // ids: 0 bos, 1 end_of_text, 2 user, 3 observation, 4 developer, 5 assistant,
    //      6/7 normal text, 8 metadata-only stop, 9 unlisted control
    const std::vector<std::string> tokens = {
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|user|>",
        "<|observation|>",
        "<|developer|>",
        "<|assistant|>",
        "hello",
        "world",
        "<|metadata_end|>",
        "<|unlisted_end|>",
    };
    // LLAMA_TOKEN_TYPE_CONTROL = 3, LLAMA_TOKEN_TYPE_NORMAL = 1
    const std::vector<int32_t> token_types = { 3, 3, 3, 3, 3, 3, 1, 1, 3, 3 };
    std::vector<const char *> token_ptrs;
    token_ptrs.reserve(tokens.size());
    for (const auto & t : tokens) {
        token_ptrs.push_back(t.c_str());
    }
    const char * merges[] = { "hello world" };

    gguf_context * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", "flint");
    gguf_set_val_str(meta, "general.name", "flint-eog-test");
    gguf_set_val_u32(meta, "general.file_type", 1);
    gguf_set_val_str(meta, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(meta, "tokenizer.ggml.pre", "flint");
    gguf_set_arr_str(meta, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(meta, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_arr_str(meta, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(meta, "tokenizer.ggml.bos_token_id", 0);
    gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", 1);
    gguf_set_val_u32(meta, "tokenizer.ggml.padding_token_id", 1);
    gguf_set_val_bool(meta, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(meta, "tokenizer.ggml.add_eos_token", false);
    if (with_eog_key) {
        gguf_set_arr_data(meta, "tokenizer.ggml.eog_token_ids", GGUF_TYPE_INT32, eog_ids.data(), eog_ids.size());
    }
    return meta;
}

static int check_vocab(const char * label, bool with_eog_key, const std::vector<int32_t> & eog_ids,
                       const std::vector<llama_token> & expected_eog,
                       const std::vector<llama_token> & expected_not_eog) {
    gguf_context * meta = make_flint_vocab(with_eog_key, eog_ids);

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only         = true;
    mparams.progress_callback  = silent_progress;
    ggml_backend_dev_t no_devices[] = { nullptr };
    mparams.devices                 = no_devices;   // CPU only

    llama_model * model = llama_model_init_from_user(meta, no_tensor_data, nullptr, mparams);
    gguf_free(meta);
    if (model == nullptr) {
        std::fprintf(stderr, "FAIL %s: model/vocab did not load\n", label);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    int failed = 0;
    for (llama_token id : expected_eog) {
        if (!llama_vocab_is_eog(vocab, id)) {
            std::fprintf(stderr, "FAIL %s: token %d is not EOG\n", label, id);
            failed++;
        }
    }
    for (llama_token id : expected_not_eog) {
        if (llama_vocab_is_eog(vocab, id)) {
            std::fprintf(stderr, "FAIL %s: token %d should not be EOG\n", label, id);
            failed++;
        }
    }
    llama_model_free(model);
    return failed;
}

int main() {
    llama_backend_init();
    if (std::getenv("VOCAB_EOG_TEST_LOG") == nullptr) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }

    int failed = 0;
    // without the key: FLINT fallback covers <|developer|> (4) as well as user/observation
    failed += check_vocab("flint-no-key", false, {},
                          { 1, 2, 3, 4 },
                          { 0, 5, 6, 7, 8, 9 });
    // with the authors' list: every listed id is EOG; id 8 is only reachable via the key,
    // proving the metadata is honoured independently of the FLINT fallback
    failed += check_vocab("flint-with-key", true, { 1, 2, 3, 4, 8 },
                          { 1, 2, 3, 4, 8 },
                          { 0, 5, 6, 7, 9 });

    llama_backend_free();
    std::fprintf(stderr, "%s\n", failed == 0 ? "OK" : "FAIL");
    return failed == 0 ? 0 : 1;
}
