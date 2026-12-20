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
//
// engine#3849: a ds4-format glm5-next GGUF (antirez/glm-5.3-flash-gguf) carries the convert_hf_to_gguf.py weights
// under other key and tensor names. No model file: the fixtures are GGUF headers written here.
//   1. the GLM-5.3-Flash-Q2 header (its glm5-next keys, types and values, and one KDA and one MLA layer of tensor
//      names) is written meta-only, read back as the loader reads it, and mapped: every canonical key, type and
//      value, every tensor rename and the -exp(A_log) mark is checked against conversion/glm.py;
//   2. a canonical (convert_hf_to_gguf) glm5-next header is left untouched;
//   3. a small glm5-next in ds4 spelling, mapped, is built by the glm5-next loader (CPU, no weights): its hparams
//      load, context_length stored as u64 arrives, and layer_types picks KDA vs MLA tensors per layer;
//   4. the u64 -> u32 rule and the -exp transform;
//   5. that small model written as a real ds4 file (its tensors under ds4 names, A_log values known) and loaded from
//      the file, mmap on and off: ssm_a holds -exp(A_log), also when its data had pointed into the read-only mapping.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ds4-compat.h"
#include "../src/llama-ext.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

static int g_fail = 0;

#define CHECK(cond, ...) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
    std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); g_fail++; } } while (0)

static const char * A = "glm5-next";

static std::string k(const char * s) { return std::string(A) + "." + s; }

static void check_u32(const gguf_context * m, const char * key, uint32_t want) {
    const int64_t kid = gguf_find_key(m, k(key).c_str());
    CHECK(kid >= 0, "%s missing", key);
    if (kid < 0) return;
    CHECK(gguf_get_kv_type(m, kid) == GGUF_TYPE_UINT32, "%s is %s, not u32", key, gguf_type_name(gguf_get_kv_type(m, kid)));
    if (gguf_get_kv_type(m, kid) == GGUF_TYPE_UINT32) {
        CHECK(gguf_get_val_u32(m, kid) == want, "%s = %u, want %u", key, gguf_get_val_u32(m, kid), want);
    }
}

static void check_f32(const gguf_context * m, const char * key, float want) {
    const int64_t kid = gguf_find_key(m, k(key).c_str());
    CHECK(kid >= 0 && gguf_get_kv_type(m, kid) == GGUF_TYPE_FLOAT32, "%s missing or not f32", key);
    if (kid >= 0 && gguf_get_kv_type(m, kid) == GGUF_TYPE_FLOAT32) {
        CHECK(gguf_get_val_f32(m, kid) == want, "%s = %g, want %g", key, (double) gguf_get_val_f32(m, kid), (double) want);
    }
}

// the 46 layer_types of GLM-5.3-Flash-Q2.gguf: 0 = KDA (linear), 1 = MLA (full); every 4th layer and the MTP layer are MLA
static std::vector<uint32_t> glm53_layer_types() {
    std::vector<uint32_t> lt(46, 0);
    for (int i = 3; i < 45; i += 4) lt[i] = 1;
    lt[45] = 1;
    return lt;
}

// the glm5-next keys of antirez/glm-5.3-flash-gguf GLM-5.3-Flash-Q2.gguf (header read 12-20, source revision 84c6a6aa)
static void set_glm53_ds4_keys(gguf_context * m) {
    gguf_set_val_str (m, "general.architecture", A);
    gguf_set_val_u32 (m, k("block_count").c_str(), 46);
    gguf_set_val_u32 (m, k("trunk_block_count").c_str(), 45);
    gguf_set_val_u32 (m, k("nextn_predict_layers").c_str(), 1);
    gguf_set_val_u64 (m, k("context_length").c_str(), 1048576);
    gguf_set_val_u32 (m, k("embedding_length").c_str(), 4096);
    gguf_set_val_u32 (m, k("vocab_size").c_str(), 154880);
    gguf_set_val_u32 (m, k("feed_forward_length").c_str(), 12288);
    gguf_set_val_u32 (m, k("expert_feed_forward_length").c_str(), 2048);
    gguf_set_val_u32 (m, k("expert_count").c_str(), 288);
    gguf_set_val_u32 (m, k("expert_used_count").c_str(), 8);
    gguf_set_val_u32 (m, k("expert_shared_count").c_str(), 1);
    gguf_set_val_u32 (m, k("leading_dense_block_count").c_str(), 3);
    gguf_set_val_f32 (m, k("expert_weights_scale").c_str(), 2.5f);
    gguf_set_val_bool(m, k("expert_weights_norm").c_str(), true);
    gguf_set_val_f32 (m, k("swiglu_limit").c_str(), 10.0f);
    gguf_set_val_f32 (m, k("attention.layer_norm_rms_epsilon").c_str(), 9.999999747378752e-06f);
    gguf_set_val_u32 (m, k("attention.head_count").c_str(), 64);
    gguf_set_val_u32 (m, k("attention.key_length").c_str(), 256);
    gguf_set_val_u32 (m, k("attention.value_length").c_str(), 256);
    gguf_set_val_u32 (m, k("attention.q_lora_rank").c_str(), 1536);
    gguf_set_val_u32 (m, k("attention.kv_lora_rank").c_str(), 512);
    gguf_set_val_u32 (m, k("attention.rope_dimension_count").c_str(), 0);
    gguf_set_val_u32 (m, k("attention.indexer.head_count").c_str(), 32);
    gguf_set_val_u32 (m, k("attention.indexer.key_length").c_str(), 128);
    gguf_set_val_u32 (m, k("attention.indexer.top_k").c_str(), 2048);
    gguf_set_val_u32 (m, k("attention.indexer.pool_size").c_str(), 4);
    gguf_set_val_u32 (m, k("linear_attention.head_count").c_str(), 64);
    gguf_set_val_u32 (m, k("linear_attention.head_dimension").c_str(), 128);
    gguf_set_val_u32 (m, k("linear_attention.conv_kernel").c_str(), 4);
    gguf_set_val_f32 (m, k("linear_attention.gate_lower_bound").c_str(), -5.0f);
    const std::vector<uint32_t> lt = glm53_layer_types();
    gguf_set_arr_data(m, k("layer_types").c_str(), GGUF_TYPE_UINT32, lt.data(), lt.size());
    gguf_set_val_u32 (m, k("hyper_connection.count").c_str(), 4);
    gguf_set_val_u32 (m, k("hyper_connection.sinkhorn_iterations").c_str(), 20);
    gguf_set_val_f32 (m, k("hyper_connection.epsilon").c_str(), 9.999999974752427e-07f);
}

struct tinfo { const char * name; std::vector<int64_t> ne; };

// tensor names and shapes of blk.0 (KDA) and blk.3 (MLA) in GLM-5.3-Flash-Q2.gguf, F32 here (the header only)
static const std::vector<tinfo> & glm53_tensors() {
    static const std::vector<tinfo> t = {
        { "blk.0.kda_q.weight",       { 4096, 8192 } }, { "blk.0.kda_k.weight",      { 4096, 8192 } },
        { "blk.0.kda_v.weight",       { 4096, 8192 } }, { "blk.0.kda_q_conv.weight", { 4, 1, 8192 } },
        { "blk.0.kda_k_conv.weight",  { 4, 1, 8192 } }, { "blk.0.kda_v_conv.weight", { 4, 1, 8192 } },
        { "blk.0.kda_f_a.weight",     { 4096, 128 } },  { "blk.0.kda_f_b.weight",    { 128, 8192 } },
        { "blk.0.kda_dt_bias.weight", { 8192 } },       { "blk.0.kda_a_log.weight",  { 64 } },
        { "blk.0.kda_beta.weight",    { 4096, 64 } },   { "blk.0.kda_g_a.weight",    { 4096, 128 } },
        { "blk.0.kda_g_b.weight",     { 128, 8192 } },  { "blk.0.kda_o_norm.weight", { 128 } },
        { "blk.0.kda_output.weight",  { 8192, 4096 } }, { "blk.0.attn_norm.weight",  { 4096 } },
        { "blk.3.attn_q_a.weight",    { 4096, 1536 } }, { "blk.3.attn_kv_a_mqa.weight", { 4096, 512 } },
        { "blk.3.indexer.pool_ape.weight",  { 128, 4 } }, { "blk.3.indexer.pool_gate.weight", { 4096, 128 } },
        { "blk.3.indexer.attn_k.weight", { 4096, 128 } },
    };
    return t;
}

static const std::pair<const char *, const char *> glm53_renames[] = {
    { "blk.0.kda_q.weight",       "blk.0.attn_q.weight" },       { "blk.0.kda_k.weight",      "blk.0.attn_k.weight" },
    { "blk.0.kda_v.weight",       "blk.0.attn_v.weight" },       { "blk.0.kda_output.weight", "blk.0.attn_output.weight" },
    { "blk.0.kda_q_conv.weight",  "blk.0.ssm_conv1d_q.weight" }, { "blk.0.kda_k_conv.weight", "blk.0.ssm_conv1d_k.weight" },
    { "blk.0.kda_v_conv.weight",  "blk.0.ssm_conv1d_v.weight" }, { "blk.0.kda_f_a.weight",    "blk.0.ssm_f_a.weight" },
    { "blk.0.kda_f_b.weight",     "blk.0.ssm_f_b.weight" },      { "blk.0.kda_g_a.weight",    "blk.0.ssm_g_a.weight" },
    { "blk.0.kda_g_b.weight",     "blk.0.ssm_g_b.weight" },      { "blk.0.kda_beta.weight",   "blk.0.ssm_beta.weight" },
    { "blk.0.kda_o_norm.weight",  "blk.0.ssm_norm.weight" },     { "blk.0.kda_dt_bias.weight", "blk.0.ssm_dt.bias" },
    { "blk.0.kda_a_log.weight",   "blk.0.ssm_a" },
    { "blk.3.indexer.pool_ape.weight",  "blk.3.indexer_compressor_ape.weight" },
    { "blk.3.indexer.pool_gate.weight", "blk.3.indexer_compressor_gate.weight" },
};

// writes the header meta-only and reads it back with no_alloc, as llama_model_loader does
static gguf_context * header_roundtrip(gguf_context * src, ggml_context ** ctx_out) {
    const char * path = "test-ds4-compat-fixture.gguf";
    CHECK(gguf_write_to_file(src, path, /*only_meta=*/ true), "cannot write %s", path);
    gguf_init_params p = { /*.no_alloc =*/ true, /*.ctx =*/ ctx_out };
    gguf_context * m = gguf_init_from_file(path, p);
    std::remove(path);
    CHECK(m != nullptr, "cannot read the fixture back");
    return m;
}

static void test_glm53_header() {
    gguf_context * src = gguf_init_empty();
    set_glm53_ds4_keys(src);
    ggml_init_params ip = { /*.mem_size =*/ 64 * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * tctx = ggml_init(ip);
    for (const auto & t : glm53_tensors()) {
        ggml_tensor * x = ggml_new_tensor(tctx, GGML_TYPE_F32, (int) t.ne.size(), t.ne.data());
        ggml_set_name(x, t.name);
        gguf_add_tensor(src, x);
    }
    ggml_context * ctx = nullptr;
    gguf_context * m = header_roundtrip(src, &ctx);
    gguf_free(src);
    ggml_free(tctx);
    if (!m) return;

    llama_ds4_compat c = llama_ds4_compat_apply(m, A);
    CHECK(c.active, "the GLM-5.3 ds4 header was not detected");

    // keys, against conversion/glm.py Glm5NextModel.set_gguf_parameters
    check_u32(m, "kda.head_dim", 128);
    check_u32(m, "ssm.conv_kernel", 4);
    check_f32(m, "kda.gate_lower_bound", -5.0f);
    check_u32(m, "attention.indexer.kpool", 4);
    check_u32(m, "rope.dimension_count", 0);
    check_u32(m, "attention.key_length_mla", 256);     // qk_nope_head_dim + qk_rope_head_dim
    check_u32(m, "attention.value_length_mla", 256);   // v_head_dim
    check_u32(m, "attention.key_length", 512);         // kv_lora_rank + qk_rope_head_dim
    check_u32(m, "attention.value_length", 512);       // kv_lora_rank
    check_f32(m, "attention.layer_norm_epsilon", 1e-6f);
    check_f32(m, "swiglu_clamp_exp", 10.0f);
    check_f32(m, "swiglu_clamp_shexp", 10.0f);
    {
        const int64_t kid = gguf_find_key(m, k("attention.indexer.kpool_select_tail").c_str());
        CHECK(kid >= 0 && gguf_get_kv_type(m, kid) == GGUF_TYPE_BOOL && gguf_get_val_bool(m, kid), "kpool_select_tail != true");
    }
    {
        const int64_t kid = gguf_find_key(m, k("attention.head_count_kv").c_str());
        CHECK(kid >= 0 && gguf_get_kv_type(m, kid) == GGUF_TYPE_ARRAY && gguf_get_arr_type(m, kid) == GGUF_TYPE_UINT32
              && gguf_get_arr_n(m, kid) == 46, "head_count_kv is not a u32[46]");
        if (kid >= 0 && gguf_get_arr_n(m, kid) == 46) {
            const uint32_t * kv = (const uint32_t *) gguf_get_arr_data(m, kid);
            const std::vector<uint32_t> lt = glm53_layer_types();
            for (size_t i = 0; i < 46; ++i) {
                CHECK(kv[i] == (lt[i] == 0 ? 0u : 1u), "head_count_kv[%zu] = %u for layer_type %u", i, kv[i], lt[i]);
            }
        }
    }
    {   // context_length stays u64 in the file; the loader's u32 read accepts it
        uint32_t v = 0;
        CHECK(llama_gguf_u64_as_u32(m, gguf_find_key(m, k("context_length").c_str()), v) && v == 1048576, "context_length u64 not read");
    }

    // tensors: each one renamed as the loader does, by its name in the file
    std::set<std::string> renamed;
    for (const auto & t : glm53_tensors()) {
        std::string name = t.name;
        ggml_tensor * cur = ggml_get_tensor(ctx, t.name);
        const bool r = llama_ds4_compat_rename(c, cur, name);
        bool want = false;
        for (const auto & [from, to] : glm53_renames) {
            if (std::strcmp(t.name, from) == 0) {
                want = true;
                CHECK(name == to, "%s -> %s, want %s", from, name.c_str(), to);
                CHECK(cur && std::strcmp(ggml_get_name(cur), to) == 0, "%s: tensor not renamed", from);
            }
        }
        CHECK(r == want, "%s: renamed=%d, want %d", t.name, (int) r, (int) want);
        if (r) renamed.insert(name);
    }
    CHECK(renamed.size() == sizeof(glm53_renames) / sizeof(glm53_renames[0]), "%zu renames", renamed.size());
    CHECK(c.neg_exp.size() == 1 && c.neg_exp.count("blk.0.ssm_a") == 1, "neg_exp is not {blk.0.ssm_a}");

    gguf_free(m);
    ggml_free(ctx);
}

static void test_canonical_untouched() {
    gguf_context * m = gguf_init_empty();
    gguf_set_val_str(m, "general.architecture", A);
    gguf_set_val_u32(m, k("kda.head_dim").c_str(), 128);
    gguf_set_val_u32(m, k("attention.key_length").c_str(), 512);
    gguf_set_val_u32(m, k("attention.key_length_mla").c_str(), 256);
    const int64_t n_kv = gguf_get_n_kv(m);
    llama_ds4_compat c = llama_ds4_compat_apply(m, A);
    CHECK(!c.active, "a canonical glm5-next header was taken for ds4");
    CHECK(gguf_get_n_kv(m) == n_kv, "a canonical header was changed");
    std::string name = "blk.0.kda_q.weight";
    CHECK(!llama_ds4_compat_rename(c, nullptr, name), "an inactive mapping renamed a tensor");
    // another architecture with the ds4 marker key is not mapped either
    gguf_set_val_u32(m, "deepseek4.linear_attention.head_dimension", 128);
    CHECK(!llama_ds4_compat_apply(m, "deepseek4").active, "deepseek4 was mapped");
    gguf_free(m);
}

struct created { std::string name; ggml_type type; int n_dims; int64_t ne[GGML_MAX_DIMS]; };
static std::vector<created> g_tensors;
static std::vector<std::string> g_created;

static void record_tensor(struct ggml_tensor * t, void *) {
    g_created.emplace_back(ggml_get_name(t));
    created c { ggml_get_name(t), t->type, ggml_n_dims(t), {} };
    for (int i = 0; i < GGML_MAX_DIMS; ++i) c.ne[i] = t->ne[i];
    g_tensors.push_back(c);
}

static bool silent_progress(float, void *) { return true; }

// a small glm5-next in ds4 spelling: layers 0, 2 KDA; 1, 3 MLA; 1 leading dense layer; no MTP
static void set_small_ds4_keys(gguf_context * m) {
    gguf_set_val_str (m, "general.architecture", A);
    gguf_set_val_u32 (m, k("block_count").c_str(), 4);
    gguf_set_val_u64 (m, k("context_length").c_str(), 4096);
    gguf_set_val_u32 (m, k("embedding_length").c_str(), 64);
    gguf_set_val_u32 (m, k("vocab_size").c_str(), 128);
    gguf_set_val_u32 (m, k("feed_forward_length").c_str(), 96);
    gguf_set_val_u32 (m, k("expert_feed_forward_length").c_str(), 32);
    gguf_set_val_u32 (m, k("expert_count").c_str(), 4);
    gguf_set_val_u32 (m, k("expert_used_count").c_str(), 2);
    gguf_set_val_u32 (m, k("expert_shared_count").c_str(), 1);
    gguf_set_val_u32 (m, k("leading_dense_block_count").c_str(), 1);
    gguf_set_val_f32 (m, k("expert_weights_scale").c_str(), 2.5f);
    gguf_set_val_bool(m, k("expert_weights_norm").c_str(), true);
    gguf_set_val_f32 (m, k("swiglu_limit").c_str(), 10.0f);
    gguf_set_val_f32 (m, k("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_u32 (m, k("attention.head_count").c_str(), 2);
    gguf_set_val_u32 (m, k("attention.key_length").c_str(), 32);
    gguf_set_val_u32 (m, k("attention.value_length").c_str(), 32);
    gguf_set_val_u32 (m, k("attention.q_lora_rank").c_str(), 16);
    gguf_set_val_u32 (m, k("attention.kv_lora_rank").c_str(), 16);
    gguf_set_val_u32 (m, k("attention.rope_dimension_count").c_str(), 0);
    gguf_set_val_u32 (m, k("attention.indexer.head_count").c_str(), 2);
    gguf_set_val_u32 (m, k("attention.indexer.key_length").c_str(), 16);
    gguf_set_val_u32 (m, k("attention.indexer.top_k").c_str(), 8);
    gguf_set_val_u32 (m, k("attention.indexer.pool_size").c_str(), 4);
    gguf_set_val_u32 (m, k("linear_attention.head_count").c_str(), 2);
    gguf_set_val_u32 (m, k("linear_attention.head_dimension").c_str(), 16);
    gguf_set_val_u32 (m, k("linear_attention.conv_kernel").c_str(), 4);
    gguf_set_val_f32 (m, k("linear_attention.gate_lower_bound").c_str(), -5.0f);
    const uint32_t lt[4] = { 0, 1, 0, 1 };
    gguf_set_arr_data(m, k("layer_types").c_str(), GGUF_TYPE_UINT32, lt, 4);
    gguf_set_val_u32 (m, k("hyper_connection.count").c_str(), 4);
    gguf_set_val_u32 (m, k("hyper_connection.sinkhorn_iterations").c_str(), 20);
    gguf_set_val_f32 (m, k("hyper_connection.epsilon").c_str(), 1e-6f);
    std::vector<std::string>  tokens(128);
    std::vector<const char *> token_ptrs(128);
    const std::vector<float>  scores(128, 0.0f);
    for (size_t i = 0; i < tokens.size(); ++i) {
        tokens[i]     = "tok_" + std::to_string(i);
        token_ptrs[i] = tokens[i].c_str();
    }
    gguf_set_val_str (m, "tokenizer.ggml.model", "test");
    gguf_set_arr_str (m, "tokenizer.ggml.tokens", token_ptrs.data(), token_ptrs.size());
    gguf_set_arr_data(m, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
}

static void test_small_model_loads() {
    gguf_context * m = gguf_init_empty();
    set_small_ds4_keys(m);

    llama_ds4_compat c = llama_ds4_compat_apply(m, A);
    CHECK(c.active, "small ds4 header not detected");

    llama_model_params mp = llama_model_default_params();
    mp.progress_callback  = silent_progress;
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;   // CPU only
    g_created.clear();
    g_tensors.clear();
    llama_model * model = llama_model_init_from_user(m, record_tensor, nullptr, mp);
    gguf_free(m);
    CHECK(model != nullptr, "the glm5-next loader refused the mapped ds4 keys");
    if (!model) return;
    CHECK(llama_model_n_ctx_train(model) == 4096, "n_ctx_train = %d (context_length stored as u64)", llama_model_n_ctx_train(model));
    auto made = [](const std::string & n) {
        for (const auto & s : g_created) if (s == n) return true;
        return false;
    };
    for (int il : { 0, 2 }) {   // KDA
        CHECK(made("blk." + std::to_string(il) + ".ssm_a"), "layer %d (KDA) has no ssm_a", il);
        CHECK(!made("blk." + std::to_string(il) + ".attn_kv_a_mqa.weight"), "layer %d (KDA) got MLA tensors", il);
    }
    for (int il : { 1, 3 }) {   // MLA
        CHECK(made("blk." + std::to_string(il) + ".attn_kv_a_mqa.weight"), "layer %d (MLA) has no attn_kv_a_mqa", il);
        CHECK(!made("blk." + std::to_string(il) + ".ssm_a"), "layer %d (MLA) got KDA tensors", il);
    }
    llama_model_free(model);
}


// canonical tensor suffix -> ds4 suffix, for the KDA layers of the small model (attn_q/k/v/output are KDA there)
static const std::pair<const char *, const char *> to_ds4_kda[] = {
    { "attn_q.weight", "kda_q.weight" }, { "attn_k.weight", "kda_k.weight" }, { "attn_v.weight", "kda_v.weight" },
    { "attn_output.weight", "kda_output.weight" }, { "ssm_conv1d_q.weight", "kda_q_conv.weight" },
    { "ssm_conv1d_k.weight", "kda_k_conv.weight" }, { "ssm_conv1d_v.weight", "kda_v_conv.weight" },
    { "ssm_f_a.weight", "kda_f_a.weight" }, { "ssm_f_b.weight", "kda_f_b.weight" }, { "ssm_g_a.weight", "kda_g_a.weight" },
    { "ssm_g_b.weight", "kda_g_b.weight" }, { "ssm_beta.weight", "kda_beta.weight" }, { "ssm_norm.weight", "kda_o_norm.weight" },
    { "ssm_dt.bias", "kda_dt_bias.weight" }, { "ssm_a", "kda_a_log.weight" },
};
static const std::pair<const char *, const char *> to_ds4_mla[] = {
    { "indexer_compressor_ape.weight", "indexer.pool_ape.weight" }, { "indexer_compressor_gate.weight", "indexer.pool_gate.weight" },
};

static std::string ds4_name(const std::string & canon) {
    int il = -1, pos = 0;
    if (sscanf(canon.c_str(), "blk.%d.%n", &il, &pos) != 1 || pos == 0) return canon;
    const std::string rest = canon.substr(pos);
    const bool kda = il % 2 == 0;   // layer_types { 0, 1, 0, 1 }
    for (const auto & [c, d] : kda ? std::vector<std::pair<const char *, const char *>>(std::begin(to_ds4_kda), std::end(to_ds4_kda))
                                   : std::vector<std::pair<const char *, const char *>>(std::begin(to_ds4_mla), std::end(to_ds4_mla))) {
        if (rest == c) return "blk." + std::to_string(il) + "." + d;
    }
    return canon;
}

static void test_small_model_file(bool use_mmap) {
    if (g_tensors.empty()) {
        CHECK(false, "no tensor list from the small model");
        return;
    }
    gguf_context * m = gguf_init_empty();
    set_small_ds4_keys(m);
    size_t bytes = 0;
    for (const auto & t : g_tensors) bytes += ggml_row_size(t.type, t.ne[0]) * (size_t) (t.ne[1] * t.ne[2] * t.ne[3]) + 64;
    ggml_init_params ip = { /*.mem_size =*/ bytes + g_tensors.size() * ggml_tensor_overhead() + 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context * dctx = ggml_init(ip);
    // A_log per KDA layer: 2 heads
    const float alog[2][2] = { { 0.5f, 1.25f }, { 2.0f, -0.75f } };
    int n_alog = 0;
    for (const auto & t : g_tensors) {
        ggml_tensor * x = ggml_new_tensor(dctx, t.type, t.n_dims, t.ne);
        std::memset(x->data, 0, ggml_nbytes(x));
        const std::string dn = ds4_name(t.name);
        ggml_set_name(x, dn.c_str());
        if (dn.find("kda_a_log") != std::string::npos) {
            CHECK(t.type == GGML_TYPE_F32 && ggml_nelements(x) == 2, "%s is not F32[2]", t.name.c_str());
            int il = -1; sscanf(dn.c_str(), "blk.%d.", &il);
            std::memcpy(x->data, alog[il / 2], sizeof(alog[0]));
            n_alog++;
        }
        gguf_add_tensor(m, x);
    }
    CHECK(n_alog == 2, "%d A_log tensors written", n_alog);
    const char * path = use_mmap ? "test-ds4-compat-small-mmap.gguf" : "test-ds4-compat-small.gguf";
    CHECK(gguf_write_to_file(m, path, /*only_meta=*/ false), "cannot write %s", path);
    gguf_free(m);
    ggml_free(dctx);

    llama_model_params mp = llama_model_default_params();
    mp.progress_callback  = silent_progress;
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices  = no_devices;   // CPU only
    mp.load_mode = use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(path, mp);
    std::remove(path);
    CHECK(model != nullptr, "the ds4 file did not load (mmap %d)", (int) use_mmap);
    if (!model) return;
    for (int il : { 0, 2 }) {
        const std::string n = "blk." + std::to_string(il) + ".ssm_a";
        const ggml_tensor * a = llama_model_get_tensor_by_name(model, n.c_str());
        CHECK(a != nullptr, "%s not loaded", n.c_str());
        if (!a) continue;
        float v[2] = { 0, 0 };
        ggml_backend_tensor_get(a, v, 0, sizeof(v));
        for (int h = 0; h < 2; ++h) {
            const float want = -std::exp(alog[il / 2][h]);
            CHECK(std::fabs(v[h] - want) < 1e-6f, "mmap %d: %s[%d] = %g, want -exp(%g) = %g", (int) use_mmap, n.c_str(), h,
                  (double) v[h], (double) alog[il / 2][h], (double) want);
        }
    }
    // a renamed tensor that keeps its data: ssm_dt.bias of layer 0 read back as zeros, under its canonical name
    CHECK(llama_model_get_tensor_by_name(model, "blk.0.ssm_dt.bias") != nullptr, "blk.0.ssm_dt.bias not loaded under its canonical name");
    llama_model_free(model);
}

static void test_rules() {
    gguf_context * m = gguf_init_empty();
    gguf_set_val_u64(m, "a.fits", 4294967295ull);
    gguf_set_val_u64(m, "a.big", 4294967296ull);
    gguf_set_val_u32(m, "a.u32", 7);
    uint32_t v = 0;
    CHECK(llama_gguf_u64_as_u32(m, gguf_find_key(m, "a.fits"), v) && v == 4294967295u, "u64 UINT32_MAX not accepted");
    CHECK(!llama_gguf_u64_as_u32(m, gguf_find_key(m, "a.big"), v), "u64 2^32 accepted as u32");
    CHECK(!llama_gguf_u64_as_u32(m, gguf_find_key(m, "a.u32"), v), "u32 key went through the u64 rule");
    CHECK(!llama_gguf_u64_as_u32(m, -1, v), "missing key accepted");
    gguf_free(m);

    // the first A_log values of blk.0.kda_a_log in GLM-5.3-Flash-Q2.gguf
    float x[3] = { 1.5625f, 0.3797f, 0.0f };
    llama_ds4_compat_neg_exp(x, 3);
    CHECK(std::fabs(x[0] + std::exp(1.5625f)) < 1e-5f && std::fabs(x[1] + std::exp(0.3797f)) < 1e-6f && x[2] == -1.0f,
          "-exp(x) wrong: %g %g %g", (double) x[0], (double) x[1], (double) x[2]);
}

int main() {
    llama_backend_init();
    if (std::getenv("DS4_COMPAT_TEST_LOG") == nullptr) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }
    test_glm53_header();
    test_canonical_untouched();
    test_small_model_loads();
    test_small_model_file(/*use_mmap=*/ true);
    test_small_model_file(/*use_mmap=*/ false);
    test_rules();
    llama_backend_free();
    std::fprintf(stderr, "%s (%d failed checks)\n", g_fail == 0 ? "OK" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
