// Copyright 2026 The 1bit Authors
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

#include "llama-ds4-compat.h"

#include "ggml.h"
#include "gguf.h"
#include "llama-impl.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

struct tmap { const char * from; const char * to; bool neg_exp; };

// glm5-next tensors: KDA projections and gates (per layer), DSA k-pool compressor
const tmap glm5_next_tensors[] = {
    { "kda_q.weight",       "attn_q.weight",       false },
    { "kda_k.weight",       "attn_k.weight",       false },
    { "kda_v.weight",       "attn_v.weight",       false },
    { "kda_output.weight",  "attn_output.weight",  false },
    { "kda_q_conv.weight",  "ssm_conv1d_q.weight", false },
    { "kda_k_conv.weight",  "ssm_conv1d_k.weight", false },
    { "kda_v_conv.weight",  "ssm_conv1d_v.weight", false },
    { "kda_f_a.weight",     "ssm_f_a.weight",      false },
    { "kda_f_b.weight",     "ssm_f_b.weight",      false },
    { "kda_g_a.weight",     "ssm_g_a.weight",      false },
    { "kda_g_b.weight",     "ssm_g_b.weight",      false },
    { "kda_beta.weight",    "ssm_beta.weight",     false },
    { "kda_o_norm.weight",  "ssm_norm.weight",     false },
    { "kda_dt_bias.weight", "ssm_dt.bias",         false },   // glm.py: dt_bias -> dt_proj.bias
    { "kda_a_log.weight",   "ssm_a",               true  },   // glm.py: A_log -> -exp(A_log)
    { "indexer.pool_ape.weight",  "indexer_compressor_ape.weight",  false },
    { "indexer.pool_gate.weight", "indexer_compressor_gate.weight", false },
};

std::string key(const std::string & arch, const char * suffix) {
    return arch + "." + suffix;
}

bool has(const gguf_context * meta, const std::string & k) {
    return gguf_find_key(meta, k.c_str()) >= 0;
}

uint32_t get_u32(const gguf_context * meta, const std::string & k) {
    const int64_t kid = gguf_find_key(meta, k.c_str());
    if (kid < 0) {
        throw std::runtime_error(format("ds4 GGUF: key %s is missing", k.c_str()));
    }
    uint32_t v = 0;
    switch (gguf_get_kv_type(meta, kid)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(meta, kid);
        case GGUF_TYPE_UINT64:
            if (llama_gguf_u64_as_u32(meta, kid, v)) {
                return v;
            }
            break;
        default: break;
    }
    throw std::runtime_error(format("ds4 GGUF: key %s is not a u32", k.c_str()));
}

// one ds4 key copied to its canonical name, when the canonical one is absent
void copy_key(gguf_context * meta, llama_ds4_compat & c, const std::string & from, const std::string & to) {
    const int64_t kid = gguf_find_key(meta, from.c_str());
    if (kid < 0 || has(meta, to)) {
        return;
    }
    switch (gguf_get_kv_type(meta, kid)) {
        case GGUF_TYPE_UINT32:  gguf_set_val_u32(meta, to.c_str(), gguf_get_val_u32(meta, kid)); break;
        case GGUF_TYPE_FLOAT32: gguf_set_val_f32(meta, to.c_str(), gguf_get_val_f32(meta, kid)); break;
        case GGUF_TYPE_BOOL:    gguf_set_val_bool(meta, to.c_str(), gguf_get_val_bool(meta, kid)); break;
        default:
            throw std::runtime_error(format("ds4 GGUF: key %s has an unmapped type", from.c_str()));
    }
    c.keys_set.insert(to);
}

// glm5-next (GLM-5.3-Flash): conversion/glm.py Glm5NextModel is the reference for every canonical value below
void map_glm5_next(gguf_context * meta, const std::string & a, llama_ds4_compat & c) {
    // KDA (linear attention)
    copy_key(meta, c, key(a, "linear_attention.head_dimension"),   key(a, "kda.head_dim"));
    copy_key(meta, c, key(a, "linear_attention.conv_kernel"),      key(a, "ssm.conv_kernel"));
    copy_key(meta, c, key(a, "linear_attention.gate_lower_bound"), key(a, "kda.gate_lower_bound"));
    // DSA indexer k-pool
    copy_key(meta, c, key(a, "attention.indexer.pool_size"), key(a, "attention.indexer.kpool"));
    if (!has(meta, key(a, "attention.indexer.kpool_select_tail"))) {
        // glm.py: hp.get("index_kpool_always_select_tail", True)
        gguf_set_val_bool(meta, key(a, "attention.indexer.kpool_select_tail").c_str(), true);
        c.keys_set.insert(key(a, "attention.indexer.kpool_select_tail"));
    }
    // RoPE width: absent, the loader defaults n_rot to the head width; GLM-5.3 MLA is nope-only (0)
    copy_key(meta, c, key(a, "attention.rope_dimension_count"), key(a, "rope.dimension_count"));
    // MLA (nope only): ds4 stores the per-head lengths in key_length/value_length; the canonical layout keeps
    // them in *_mla and sets key_length/value_length to the latent (kv_lora_rank + rope) width
    if (!has(meta, key(a, "attention.key_length_mla"))) {
        const uint32_t k_head  = get_u32(meta, key(a, "attention.key_length"));
        const uint32_t v_head  = get_u32(meta, key(a, "attention.value_length"));
        const uint32_t lora_kv = get_u32(meta, key(a, "attention.kv_lora_rank"));
        const uint32_t rope    = has(meta, key(a, "rope.dimension_count")) ? get_u32(meta, key(a, "rope.dimension_count")) : 0;
        gguf_set_val_u32(meta, key(a, "attention.key_length_mla").c_str(),   k_head);
        gguf_set_val_u32(meta, key(a, "attention.value_length_mla").c_str(), v_head);
        gguf_set_val_u32(meta, key(a, "attention.key_length").c_str(),       lora_kv + rope);
        gguf_set_val_u32(meta, key(a, "attention.value_length").c_str(),     lora_kv);
        for (const char * s : { "attention.key_length_mla", "attention.value_length_mla", "attention.key_length", "attention.value_length" }) {
            c.keys_set.insert(key(a, s));
        }
    }
    if (!has(meta, key(a, "attention.layer_norm_epsilon"))) {
        gguf_set_val_f32(meta, key(a, "attention.layer_norm_epsilon").c_str(), 1e-6f);   // glm.py add_layer_norm_eps(1e-6)
        c.keys_set.insert(key(a, "attention.layer_norm_epsilon"));
    }
    // per-layer KV head count: 0 marks a KDA layer (glm.py: n_kv_heads = 0 for linear_attention, 1 otherwise)
    if (!has(meta, key(a, "attention.head_count_kv"))) {
        const int64_t kid = gguf_find_key(meta, key(a, "layer_types").c_str());
        if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(meta, kid) != GGUF_TYPE_UINT32) {
            throw std::runtime_error(format("ds4 GGUF: %s.layer_types (u32 array) is missing", a.c_str()));
        }
        const size_t n = gguf_get_arr_n(meta, kid);
        const uint32_t n_layer = get_u32(meta, key(a, "block_count"));
        if (n != n_layer) {
            throw std::runtime_error(format("ds4 GGUF: %s.layer_types has %zu entries, block_count is %u", a.c_str(), n, n_layer));
        }
        const uint32_t * lt = (const uint32_t *) gguf_get_arr_data(meta, kid);
        std::vector<uint32_t> kv(n);
        for (size_t i = 0; i < n; ++i) {
            if (lt[i] > 1) {
                throw std::runtime_error(format("ds4 GGUF: %s.layer_types[%zu] = %u (expected 0 = linear, 1 = full)", a.c_str(), i, lt[i]));
            }
            kv[i] = lt[i] == 0 ? 0 : 1;
        }
        gguf_set_arr_data(meta, key(a, "attention.head_count_kv").c_str(), GGUF_TYPE_UINT32, kv.data(), kv.size());
        c.keys_set.insert(key(a, "attention.head_count_kv"));
    }
    // SwiGLU clamp: glm.py writes swiglu_limit to both the routed and the shared experts
    {
        const int64_t kid = gguf_find_key(meta, key(a, "swiglu_limit").c_str());
        if (kid >= 0 && gguf_get_kv_type(meta, kid) == GGUF_TYPE_FLOAT32) {
            const float lim = gguf_get_val_f32(meta, kid);
            for (const char * s : { "swiglu_clamp_exp", "swiglu_clamp_shexp" }) {
                if (!has(meta, key(a, s))) {
                    gguf_set_val_f32(meta, key(a, s).c_str(), lim);
                    c.keys_set.insert(key(a, s));
                }
            }
        }
    }

}

} // namespace

bool llama_gguf_u64_as_u32(const gguf_context * meta, int64_t kid, uint32_t & out) {
    if (kid < 0 || gguf_get_kv_type(meta, kid) != GGUF_TYPE_UINT64) {
        return false;
    }
    const uint64_t v = gguf_get_val_u64(meta, kid);
    if (v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = (uint32_t) v;
    return true;
}

llama_ds4_compat llama_ds4_compat_apply(gguf_context * meta, const std::string & arch) {
    llama_ds4_compat c;
    if (arch == "glm5-next" && has(meta, key(arch, "linear_attention.head_dimension")) && !has(meta, key(arch, "kda.head_dim"))) {
        c.active = true;
        map_glm5_next(meta, arch, c);
        LLAMA_LOG_INFO("%s: ds4-format %s GGUF: %zu keys and %zu tensor names mapped to the convert_hf_to_gguf layout (engine#3849)\n",
                __func__, arch.c_str(), c.keys_set.size(), c.renames.size());
    }
    return c;
}

bool llama_ds4_compat_rename(llama_ds4_compat & compat, struct ggml_tensor * cur, std::string & name) {
    if (!compat.active) {
        return false;
    }
    int il = -1, pos = 0;
    if (sscanf(name.c_str(), "blk.%d.%n", &il, &pos) != 1 || pos == 0) {
        return false;
    }
    const std::string rest = name.substr(pos);
    for (const auto & t : glm5_next_tensors) {
        if (rest == t.from) {
            const std::string to = format("blk.%d.%s", il, t.to);
            compat.renames[name] = to;
            if (t.neg_exp) {
                compat.neg_exp.insert(to);
            }
            if (cur) {
                ggml_set_name(cur, to.c_str());
            }
            name = to;
            return true;
        }
    }
    return false;
}

void llama_ds4_compat_neg_exp(float * data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        data[i] = -expf(data[i]);
    }
}
