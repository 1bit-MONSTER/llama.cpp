// CPU batch invariance: a token must produce the same values whether it is decoded alone or
// inside a small multi-token batch (speculative verification). This used to break two ways:
//   - F32/F16 MUL_MAT took llamafile tinyBLAS once n >= 2 (different accumulation order from vec_dot),
//     so Qwen4exp's F32 router logits differed and amplified through 40 quantised layers.
//   - FLASH_ATTN_EXT took the split-KV path only when n_tokens == 1 (cross-thread partial reduction),
//     and the one-chunk path for multi-token batches, so the same query row got different values.
// This test checks bit-exact equality of the last token across batch widths 1 and 3/56.

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static int failures = 0;

static void check(bool ok, const char * what) {
    printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        ++failures;
    }
}

static void set_threads(ggml_backend_t backend) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto fn = (void (*)(ggml_backend_t, int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_n_threads");
    if (fn) {
        fn(backend, 4);
    }
}

static std::vector<float> run_mul_mat(ggml_backend_t backend, ggml_type wtype, int T,
                                      const std::vector<float> & w, const std::vector<float> & bcol) {
    const int64_t K = 2048, N = 256;
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, wtype, K, N);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * c = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    if (wtype == GGML_TYPE_F32) {
        ggml_backend_tensor_set(a, w.data(), 0, w.size() * sizeof(float));
    } else if (wtype == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> wh(w.size());
        for (size_t i = 0; i < w.size(); ++i) wh[i] = ggml_fp32_to_fp16(w[i]);
        ggml_backend_tensor_set(a, wh.data(), 0, wh.size() * sizeof(ggml_fp16_t));
    } else {
        std::vector<uint8_t> wq(ggml_row_size(wtype, K) * N);
        ggml_quantize_chunk(wtype, w.data(), wq.data(), 0, N, K, nullptr);
        ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    }
    std::vector<float> bbuf((size_t) K * T);
    for (int t = 0; t < T; ++t) {
        for (int64_t k = 0; k < K; ++k) bbuf[(size_t) t * K + k] = bcol[(size_t) k];
    }
    ggml_backend_tensor_set(b, bbuf.data(), 0, bbuf.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);
    std::vector<float> out((size_t) N * T);
    ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}


static std::vector<float> run_mul_mat_id(ggml_backend_t backend, ggml_type wtype, int T,
                                         const std::vector<float> & w, const std::vector<float> & bcol) {
    const int64_t K = 256, N = 128, NE = 2;
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_3d(ctx, wtype, K, N, NE);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, T);
    ggml_tensor * c = ggml_mul_mat_id(ctx, a, b, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    if (wtype == GGML_TYPE_Q4_K) {
        std::vector<uint8_t> wq(ggml_row_size(wtype, K) * N * NE);
        ggml_quantize_chunk(wtype, w.data(), wq.data(), 0, N * NE, K, nullptr);
        ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    } else {
        std::vector<ggml_fp16_t> wh(w.size());
        for (size_t i = 0; i < w.size(); ++i) wh[i] = ggml_fp32_to_fp16(w[i]);
        ggml_backend_tensor_set(a, wh.data(), 0, wh.size() * sizeof(ggml_fp16_t));
    }
    std::vector<float> bbuf((size_t) K * T);
    for (int t = 0; t < T; ++t) {
        for (int64_t k = 0; k < K; ++k) bbuf[(size_t) t * K + k] = bcol[(size_t) k];
    }
    std::vector<int32_t> idbuf(T, 0); // all tokens route to expert 0: per-expert rows == T
    ggml_backend_tensor_set(b, bbuf.data(), 0, bbuf.size() * sizeof(float));
    ggml_backend_tensor_set(ids, idbuf.data(), 0, idbuf.size() * sizeof(int32_t));
    ggml_backend_graph_compute(backend, gf);
    std::vector<float> out((size_t) N * T);
    ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static std::vector<float> run_flash_attn(ggml_backend_t backend, int T, const std::vector<float> & qlast,
                                         const std::vector<uint16_t> & kbuf, const std::vector<uint16_t> & vbuf,
                                         const std::vector<uint16_t> & mlast) {
    const int64_t DK = 256, NH = 16, NKVH = 2, n_kv = 592;
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, T, NH, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_kv, NKVH, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, DK, n_kv, NKVH, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, T, 1, 1);
    ggml_tensor * r = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) DK), 0.0f, 0.0f);
    ggml_prec_set_acc(r, GGML_PREC_F32);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, r);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::mt19937 rng(77);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> qbuf((size_t) DK * T * NH);
    for (auto & x : qbuf) x = dist(rng);
    for (int64_t h = 0; h < NH; ++h) {
        for (int64_t d = 0; d < DK; ++d) {
            qbuf[(size_t) ((h * T + (T - 1)) * DK + d)] = qlast[(size_t) (h * DK + d)];
        }
    }
    std::vector<uint16_t> mbuf((size_t) n_kv * T, ggml_fp32_to_fp16(0.0f));
    for (int64_t i = 0; i < n_kv; ++i) {
        mbuf[(size_t) (i + (T - 1) * n_kv)] = mlast[(size_t) i];
    }
    ggml_backend_tensor_set(q, qbuf.data(), 0, qbuf.size() * sizeof(float));
    ggml_backend_tensor_set(k, kbuf.data(), 0, kbuf.size() * sizeof(uint16_t));
    ggml_backend_tensor_set(v, vbuf.data(), 0, vbuf.size() * sizeof(uint16_t));
    ggml_backend_tensor_set(m, mbuf.data(), 0, mbuf.size() * sizeof(uint16_t));
    ggml_backend_graph_compute(backend, gf);
    std::vector<float> out((size_t) DK * NH * T);
    ggml_backend_tensor_get(r, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!backend) {
        printf("FAIL: no CPU backend\n");
        return 1;
    }
    set_threads(backend);

    const int64_t K = 2048, N = 256;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> w((size_t) K * N), bcol(K);
    for (auto & x : w) x = dist(rng);
    for (auto & x : bcol) x = dist(rng);

    for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        std::vector<float> ref = run_mul_mat(backend, t, 1, w, bcol);
        bool ok = true;
        for (int T : { 3, 56 }) {
            std::vector<float> got = run_mul_mat(backend, t, T, w, bcol);
            for (int i = 0; i < N; ++i) {
                if (got[(size_t) (T - 1) * N + i] != ref[i]) {
                    ok = false;
                }
            }
        }
        char what[128];
        snprintf(what, sizeof(what), "MUL_MAT %s weight, batch T=1 vs T=3,56 exact", ggml_type_name(t));
        check(ok, what);
    }

    {
        std::vector<float> wm((size_t) 256 * 128 * 2), bm(256);
        for (auto & x : wm) x = dist(rng);
        for (auto & x : bm) x = dist(rng);
        std::vector<float> ref = run_mul_mat_id(backend, GGML_TYPE_Q4_K, 1, wm, bm);
        std::vector<float> got = run_mul_mat_id(backend, GGML_TYPE_Q4_K, 56, wm, bm);
        bool ok = true;
        for (int i = 0; i < 128; ++i) {
            if (got[55 * 128 + i] != ref[i]) {
                ok = false;
            }
        }
        check(ok, "MUL_MAT_ID Q4_K expert hot rows=56, batch T=1 vs T=56 exact");
    }

    {
        const int64_t DK = 256, NH = 16, NKVH = 2, n_kv = 592;
        std::vector<uint16_t> kbuf((size_t) DK * n_kv * NKVH), vbuf((size_t) DK * n_kv * NKVH);
        std::vector<float> qlast((size_t) DK * NH);
        for (auto & x : kbuf) x = ggml_fp32_to_fp16(dist(rng));
        for (auto & x : vbuf) x = ggml_fp32_to_fp16(dist(rng));
        for (auto & x : qlast) x = dist(rng);
        std::vector<uint16_t> mlast(n_kv, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n_kv; i += 3) mlast[(size_t) i] = ggml_fp32_to_fp16(0.0f);

        std::vector<float> ref = run_flash_attn(backend, 1, qlast, kbuf, vbuf, mlast);
        std::vector<float> got = run_flash_attn(backend, 3, qlast, kbuf, vbuf, mlast);
        bool ok = true;
        for (int64_t h = 0; h < NH; ++h) {
            for (int64_t d = 0; d < DK; ++d) {
                if (got[(size_t) ((2 * NH + h) * DK + d)] != ref[(size_t) (h * DK + d)]) {
                    ok = false;
                }
            }
        }
        check(ok, "FLASH_ATTN_EXT F16 KV n_kv=592, batch T=1 vs T=3 exact");
    }

    ggml_backend_free(backend);
    printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
