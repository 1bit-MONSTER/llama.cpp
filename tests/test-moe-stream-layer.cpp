// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Host-side test for the CPU streamed expert layer (src/llama-moe-stream.cpp): a tiny crafted
// GGUF with mixed expert types (gate Q4_K, up Q6_K, down Q5_K) is loaded through the streamer's
// ExpertCache and computed with the same custom ops as the graph path, then compared bit for bit
// against the backend's MUL_MAT_ID + SwiGLU + MUL_MAT_ID graph over the same weights.
#include "llama-moe-stream.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

struct Gguf {
    std::string b;
    template <class T> Gguf& put(T v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); return *this; }
    Gguf& str(const std::string& s) { put<uint64_t>(s.size()); b += s; return *this; }
};

std::vector<uint8_t> quantize(ggml_type type, int ne0, int ne1, int n_expert, int seed) {
    const int64_t nrows = int64_t(ne1) * n_expert;
    std::vector<float> src((size_t) (nrows * ne0));
    for (int64_t r = 0; r < nrows; ++r) {
        for (int64_t c = 0; c < ne0; ++c) {
            const float v = 0.35f * std::sin(0.017f * float((r + 1) * (seed + 3) + (c + 1) * 7)) +
                            0.15f * std::cos(0.011f * float((c + 1) * (seed + 5) - r));
            src[(size_t) (r * ne0 + c)] = v;
        }
    }
    std::vector<uint8_t> dst(ggml_row_size(type, ne0) * nrows);
    ggml_quantize_chunk(type, src.data(), dst.data(), 0, nrows, ne0, nullptr);
    return dst;
}

}  // namespace

int main() {
    const fs::path root = fs::current_path() / ("moe_stream_layer_test." + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);

    const int n_embd = 256, n_ff = 512, n_expert = 4, n_used = 2, n_tok = 2;
    const ggml_type t_gate = GGML_TYPE_Q4_K, t_up = GGML_TYPE_Q6_K, t_down = GGML_TYPE_Q5_K;
    const std::vector<uint8_t> gate_data = quantize(t_gate, n_embd, n_ff, n_expert, 1);
    const std::vector<uint8_t> up_data   = quantize(t_up,   n_embd, n_ff, n_expert, 2);
    const std::vector<uint8_t> down_data = quantize(t_down, n_ff, n_embd, n_expert, 3);

    // Crafted GGUF: one layer, gate / up / down expert tensors in mixed types.
    struct T { const char* name; ggml_type type; int ne0, ne1; const std::vector<uint8_t>* data; };
    const T ts[3] = {
        { "blk.0.ffn_gate_exps.weight", t_gate, n_embd, n_ff, &gate_data },
        { "blk.0.ffn_up_exps.weight",   t_up,   n_embd, n_ff, &up_data   },
        { "blk.0.ffn_down_exps.weight", t_down, n_ff, n_embd, &down_data },
    };
    Gguf g;
    g.put<uint32_t>(0x46554747u).put<uint32_t>(3).put<uint64_t>(3).put<uint64_t>(1);
    g.str("general.alignment").put<uint32_t>(4).put<uint32_t>(32);
    uint64_t at = 0;
    for (const auto& t : ts) {
        g.str(t.name).put<uint32_t>(3).put<uint64_t>(t.ne0).put<uint64_t>(t.ne1).put<uint64_t>(n_expert);
        g.put<uint32_t>((uint32_t) t.type).put<uint64_t>(at);
        at += t.data->size();
    }
    while (g.b.size() % 32 != 0) g.b.push_back('\0');
    const size_t data_start = g.b.size();
    g.b.resize(data_start + at, '\0');
    size_t off = data_start;
    for (const auto& t : ts) {
        std::memcpy(&g.b[off], t.data->data(), t.data->size());
        off += t.data->size();
    }
    const fs::path fixture = root / "mixed.gguf";
    std::ofstream(fixture, std::ios::binary) << g.b;

    std::vector<float> cur((size_t) (n_embd * n_tok));
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < n_embd; ++c) {
            cur[(size_t) (t * n_embd + c)] = 0.6f * std::sin(0.013f * float((t + 1) * 11 + (c + 1) * 3));
        }
    }
    const int32_t ids[n_used * n_tok] = { 3, 1, 0, 2 };  // [n_used, n_tok]: t0 -> 3,1; t1 -> 0,2

    // Reference: the backend's own MUL_MAT_ID + SwiGLU + MUL_MAT_ID on the same bytes.
    std::vector<float> ref((size_t) (n_embd * n_used * n_tok), 0.0f);
    std::vector<float> ref_act((size_t) (n_ff * n_used * n_tok), 0.0f);
    bool ref_ok = false;
    {
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, 1);
        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* wg = ggml_new_tensor_3d(ctx, t_gate, n_embd, n_ff, n_expert);
        ggml_tensor* wu = ggml_new_tensor_3d(ctx, t_up,   n_embd, n_ff, n_expert);
        ggml_tensor* wd = ggml_new_tensor_3d(ctx, t_down, n_ff, n_embd, n_expert);
        ggml_tensor* x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, 1, n_tok);
        ggml_tensor* id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor* gate = ggml_mul_mat_id(ctx, wg, x, id);
        ggml_tensor* up   = ggml_mul_mat_id(ctx, wu, x, id);
        ggml_tensor* act  = ggml_swiglu_split(ctx, gate, up);
        ggml_tensor* out  = ggml_mul_mat_id(ctx, wd, act, id);
        ggml_cgraph* gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (buf && ggml_nbytes(out) == ref.size() * sizeof(float)) {
            ggml_backend_tensor_set(wg, gate_data.data(), 0, gate_data.size());
            ggml_backend_tensor_set(wu, up_data.data(), 0, up_data.size());
            ggml_backend_tensor_set(wd, down_data.data(), 0, down_data.size());
            ggml_backend_tensor_set(x, cur.data(), 0, cur.size() * sizeof(float));
            ggml_backend_tensor_set(id, ids, 0, sizeof(ids));
            ref_ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
            if (ref_ok) {
                ggml_backend_tensor_get(act, ref_act.data(), 0, ref_act.size() * sizeof(float));
                ggml_backend_tensor_get(out, ref.data(), 0, ref.size() * sizeof(float));
            }
        }
        if (buf) ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
    }
    check(ref_ok, "reference mul_mat_id graph ran");

    std::vector<float> got(ref.size(), 0.0f);
    std::vector<float> got_act(ref_act.size(), 0.0f);
    const bool ran = llama_moe_stream_test_cpu_layer(fixture.string().c_str(), 16, 0, ids, n_used, n_tok,
                                                     cur.data(), n_embd, got_act.data(), got.data());
    check(ran, "streamed CPU layer ran on the mixed-type fixture");
    if (ran && ref_ok) {
        float max_act = 0.0f, max_diff = 0.0f;
        for (size_t i = 0; i < ref_act.size(); ++i) max_act = std::max(max_act, std::fabs(ref_act[i] - got_act[i]));
        for (size_t i = 0; i < ref.size(); ++i) max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        const bool act_exact = std::memcmp(ref_act.data(), got_act.data(), ref_act.size() * sizeof(float)) == 0;
        const bool exact = std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
        // The gate/up (SwiGLU) output is compared before down re-quantises it: a scalar expf
        // SiLU differs here at ~1e-7 and only sometimes crosses a Q8_K bin in the final output.
        check(act_exact, "streamed SwiGLU activation matches ggml_swiglu_split bit for bit (max diff " +
                         std::to_string(max_act) + ")");
        check(exact && act_exact, "streamed layer matches MUL_MAT_ID + SwiGLU + MUL_MAT_ID bit for bit (max diff " +
                                  std::to_string(max_diff) + ")");
    }

    fs::remove_all(root);
    std::printf("%s\n", failures ? "FAILED" : "all cases ok");
    return failures ? 1 : 0;
}
