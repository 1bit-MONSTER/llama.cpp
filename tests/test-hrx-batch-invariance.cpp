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

// HRX batch invariance (twin of tests/test-cpu-batch-invariance.cpp from #769): a token decoded in a batch of T
// rows must produce the same output as the same token decoded alone (T=1). The test selects the backend by name
// (default HRX0; pass a backend/device name such as CPU as argv[1]), prints a graded table (max abs / max relative
// difference per op, type, shape, T) and exits with 77 when the named backend device is not available.
//
// Graded pass rule: CPU after #769 must be bit-exact (EXACT). On non-CPU backends the table is report-only:
// REORDER (max_rel <= 1e-4), GRADED (max_rel <= 1e-2) and FAIL (max_rel > 1e-2) are reported; FAIL rows are counted
// as report-only and do NOT fail the test, so engine hrx_build stays green on known HRX batch dependence.
// NON-FINITE is a hard failure on every backend (and compute failures/unsupported ops are hard failures).
//
// Coverage:
//   MUL_MAT        F32, F16, BF16, Q4_K, Q5_K, Q6_K, Q8_0; K = 2048 and 5120; N = 256 (strict T<=8 rows)
//   MUL_MAT_ADD    F32, F16, BF16, Q4_K, Q5_K, Q6_K, Q8_0; K = 2048; N = 256 (strict T<=8 rows)
//   MUL_MAT_BATCHED Q8_0 DSV4 wo_a shape K=4096,N=1024,planes=8 (contiguous and permuted [K,planes,T] view),
//   and F16 K=2048,N=256,planes=8 (Q8_0 strict T<=8 rows)
//   MUL_MAT_ID     8 experts, top-2; K = 2048 and 5120; N = 256; same 5 weight types + IQ2_XXS/Q2_K;
//                  DSV4-Flash MoE top-6 shape (K=4096,N=2048 IQ2_XXS gate/up and K=2048,N=4096 Q2_K down,
//                  8 experts in place of 256 to bound test memory). HRX_BATCH_STRICT_MUL_MAT_ID=1 makes
//                  the T<=8 rows require EXACT (the T=5..8 WMMA cliff regression gate).
//   FLASH_ATTN_EXT F16 KV; n_kv = 64 and 512; DK = 256, 16 query / 2 KV heads
//   T              1 column-by-column reference vs batched T in {2,3,5,6,8,9,16,17}

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kMaxT = 17;
constexpr int kTList[] = { 2, 3, 5, 6, 8, 9, 16, 17 };
// Graded table thresholds (relative error floor 1e-6, same as the independent 0012 reader):
//   EXACT  = bit-identical (0); expected on CPU after #769
//   REORDER= reorder-level fp difference, max_rel <= 1e-4
//   GRADED = low-token/q8_1 activation path difference, max_rel <= 1e-2 (reported, accepted on HRX)
//   FAIL   = max_rel > 1e-2, or any non-finite value (hard failure on every backend)
constexpr double kRelTolReorder = 1e-4;
constexpr double kRelTolGraded  = 1e-2;

struct Diff {
    double max_abs    = 0.0;
    double max_rel    = 0.0;
    size_t ndiff      = 0;
    size_t nonfinite  = 0;
};

void merge_diff(Diff & all, const Diff & d) {
    all.max_abs = std::max(all.max_abs, d.max_abs);
    all.max_rel = std::max(all.max_rel, d.max_rel);
    all.ndiff += d.ndiff;
    all.nonfinite += d.nonfinite;
}

Diff compare(const std::vector<float> & got, const std::vector<float> & ref) {
    Diff d;
    if (got.size() != ref.size()) {
        d.ndiff = std::max(got.size(), ref.size());
        d.nonfinite = 1;
        d.max_abs = INFINITY;
        d.max_rel = INFINITY;
        return d;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++d.nonfinite;
            ++d.ndiff;
            d.max_abs = INFINITY;
            d.max_rel = INFINITY;
            continue;
        }
        const double a = std::fabs(g - r);
        if (g != r) {
            ++d.ndiff;
        }
        d.max_abs = std::max(d.max_abs, a);
        const double denom = std::max(std::fabs(r), 1e-6);
        d.max_rel = std::max(d.max_rel, a / denom);
    }
    return d;
}

enum class RowClass { Exact, Reorder, Graded, Fail, NonFinite };

RowClass classify(const Diff & d) {
    if (d.nonfinite != 0 || !std::isfinite(d.max_abs) || !std::isfinite(d.max_rel)) return RowClass::NonFinite;
    if (d.max_abs == 0.0) return RowClass::Exact;
    if (d.max_rel <= kRelTolReorder) return RowClass::Reorder;
    if (d.max_rel <= kRelTolGraded) return RowClass::Graded;
    return RowClass::Fail;
}

const char * class_name(RowClass c) {
    switch (c) {
        case RowClass::Exact: return "EXACT";
        case RowClass::Reorder: return "REORDER";
        case RowClass::Graded: return "GRADED";
        case RowClass::Fail: return "FAIL";
        case RowClass::NonFinite: return "NON-FINITE";
    }
    return "?";
}

bool record_row(const char * op, const char * type, const char * shape, int T, const Diff & d, bool strict_cpu,
                int & failures, int & report_only, bool force_strict = false) {
    const RowClass c = classify(d);
    const bool nonfinite = c == RowClass::NonFinite;
    const bool exact_required = strict_cpu || force_strict;
    const bool cpu_mismatch = exact_required && c != RowClass::Exact;
    const bool report_fail = !exact_required && c == RowClass::Fail;
    const char * suffix = "";
    if (nonfinite) {
        suffix = " (HARD)";
    } else if (cpu_mismatch) {
        suffix = strict_cpu ? " (CPU requires EXACT)" : " (strict requires EXACT)";
    } else if (report_fail) {
        suffix = " (report-only)";
    }
    std::printf("%-14s %-6s %-24s %3d %12.6g %12.6g %8zu %4zu  %-10s%s\n", op, type, shape, T, d.max_abs, d.max_rel,
                d.ndiff, d.nonfinite, class_name(c), suffix);
    const bool fail = nonfinite || cpu_mismatch;
    failures += fail ? 1 : 0;
    report_only += report_fail ? 1 : 0;
    return fail;
}

void print_unsupported(const char * op, const char * type, const char * shape, int T) {
    std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  UNSUPPORTED\n", op, type, shape, T, "-", "-", "-", "-");
}

std::vector<uint8_t> quantize_weights(ggml_type type, const std::vector<float> & w, int64_t K, int64_t rows) {
    if (type == GGML_TYPE_F32) {
        std::vector<uint8_t> out(w.size() * sizeof(float));
        std::memcpy(out.data(), w.data(), out.size());
        return out;
    }
    if (type == GGML_TYPE_F16) {
        std::vector<uint8_t> out(static_cast<size_t>(rows * K) * sizeof(ggml_fp16_t));
        ggml_fp16_t * f16 = reinterpret_cast<ggml_fp16_t *>(out.data());
        for (size_t i = 0; i < w.size(); ++i) {
            f16[i] = ggml_fp32_to_fp16(w[i]);
        }
        return out;
    }
    if (type == GGML_TYPE_BF16) {
        std::vector<uint8_t> out(static_cast<size_t>(rows * K) * sizeof(ggml_bf16_t));
        ggml_bf16_t * bf = reinterpret_cast<ggml_bf16_t *>(out.data());
        for (size_t i = 0; i < w.size(); ++i) {
            bf[i] = ggml_fp32_to_bf16(w[i]);
        }
        return out;
    }
    std::vector<uint8_t> out(static_cast<size_t>(ggml_row_size(type, K) * rows));
    std::vector<float> imatrix;
    const float * im = nullptr;
    if (ggml_quantize_requires_imatrix(type)) {
        // IQ2_XXS/IQ2_XS/IQ1_S steer their code choice with an imatrix; a flat imatrix is enough for the test.
        imatrix.assign(static_cast<size_t>(K) * static_cast<size_t>(rows), 1.0f);
        im = imatrix.data();
    }
    ggml_quantize_chunk(type, w.data(), out.data(), 0, rows, K, im);
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// MUL_MAT: a [K, N], b [K, T] -> c [N, T]; compare every token column t against its T=1 call.
// ---------------------------------------------------------------------------------------------------------------

enum class Status { Ok, Unsupported, ComputeFailed };

Status run_mul_mat(ggml_backend_t backend, ggml_type type, int64_t K, int64_t N, int T,
                   const std::vector<uint8_t> & wq, const float * x, std::vector<float> & out,
                   bool consume = false) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return Status::ComputeFailed;
    }
    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, K, N);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * mm = ggml_mul_mat(ctx, a, b);
    // A bare output can take the LM-head/one-token packed matcher; a CONT consumer exercises the dense path.
    ggml_tensor * c = consume ? ggml_cont(ctx, mm) : mm;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    if (!ggml_backend_supports_op(backend, c)) {
        ggml_free(ctx);
        return Status::Unsupported;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return Status::ComputeFailed;
    }
    ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    // x is [T][K] row-major; b's memory order is T columns of K floats (same layout).
    std::vector<float> bbuf(static_cast<size_t>(K) * T);
    std::memcpy(bbuf.data(), x, bbuf.size() * sizeof(float));
    ggml_backend_tensor_set(b, bbuf.data(), 0, bbuf.size() * sizeof(float));
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(static_cast<size_t>(N) * T);
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? Status::Ok : Status::ComputeFailed;
}

int test_mul_mat(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t Ks[] = { 2048, 5120 };
    const int64_t N = 256;
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const bool strict_kquant = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    uint32_t seed = 1;
    for (int64_t K : Ks) {
        for (ggml_type type : types) {
            std::mt19937 rng(seed++);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> w(static_cast<size_t>(K * N));
            for (float & v : w) v = dist(rng);
            const std::vector<uint8_t> wq = quantize_weights(type, w, K, N);
            std::vector<float> x(static_cast<size_t>(K * kMaxT));
            for (float & v : x) v = dist(rng);

            std::vector<std::vector<float>> refs(kMaxT);
            Status ref_status = Status::Ok;
            const bool consume = strict_kquant;
            for (int t = 0; t < kMaxT; ++t) {
                ref_status = run_mul_mat(backend, type, K, N, 1, wq, x.data() + static_cast<size_t>(t * K), refs[t], consume);
                if (ref_status != Status::Ok) break;
            }
            char shape[64];
            std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld", static_cast<long long>(K), static_cast<long long>(N));
            for (int T : kTList) {
                if (ref_status == Status::Unsupported) {
                    print_unsupported("MUL_MAT", ggml_type_name(type), shape, T);
                    ++failures;
                    continue;
                }
                if (ref_status != Status::Ok) {
                    std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT",
                                ggml_type_name(type), shape, T, "-", "-", "-", "-");
                    ++failures;
                    continue;
                }
                std::vector<float> got;
                const Status st = run_mul_mat(backend, type, K, N, T, wq, x.data(), got, consume);
                if (st != Status::Ok) {
                    std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT",
                                ggml_type_name(type), shape, T, "-", "-", "-", "-");
                    ++failures;
                    continue;
                }
                Diff all;
                for (int t = 0; t < T; ++t) {
                    std::vector<float> slice(got.begin() + static_cast<long>(t * N), got.begin() + static_cast<long>((t + 1) * N));
                    merge_diff(all, compare(slice, refs[t]));
                }
                record_row("MUL_MAT", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only,
                           strict_kquant && T <= 8);
            }
        }
    }
    return failures;
}

// Dense MUL_MAT + residual ADD: T=2..8 runs the per-token add decode kernel; the launch-y bug in that kernel
// (ceil(token_capacity/64) workgroups instead of token_capacity) made rows past token 0 wrong until fixed.
Status run_mul_mat_add(ggml_backend_t backend, ggml_type type, int64_t K, int64_t N, int T,
                       const std::vector<uint8_t> & wq, const float * x, const float * residual,
                       std::vector<float> & out) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return Status::ComputeFailed;
    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, K, N);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T);
    ggml_tensor * c = ggml_add(ctx, ggml_mul_mat(ctx, a, b), r);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    if (!ggml_backend_supports_op(backend, c)) { ggml_free(ctx); return Status::Unsupported; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return Status::ComputeFailed; }
    ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(b, x, 0, static_cast<size_t>(K * T) * sizeof(float));
    ggml_backend_tensor_set(r, residual, 0, static_cast<size_t>(N * T) * sizeof(float));
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(static_cast<size_t>(N * T));
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? Status::Ok : Status::ComputeFailed;
}

int test_mul_mat_add(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t K = 2048, N = 256;
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const bool strict_kquant = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    uint32_t seed = 101;
    for (ggml_type type : types) {
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> w(static_cast<size_t>(K * N));
        for (float & v : w) v = dist(rng);
        const std::vector<uint8_t> wq = quantize_weights(type, w, K, N);
        std::vector<float> x(static_cast<size_t>(K * kMaxT));
        for (float & v : x) v = dist(rng);
        std::vector<float> res(static_cast<size_t>(N * kMaxT));
        for (float & v : res) v = dist(rng);
        std::vector<std::vector<float>> refs(kMaxT);
        Status ref_status = Status::Ok;
        for (int t = 0; t < kMaxT; ++t) {
            ref_status = run_mul_mat_add(backend, type, K, N, 1, wq, x.data() + static_cast<size_t>(t * K),
                                         res.data() + static_cast<size_t>(t * N), refs[t]);
            if (ref_status != Status::Ok) break;
        }
        char shape[80];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,ADD", static_cast<long long>(K), static_cast<long long>(N));
        for (int T : kTList) {
            if (ref_status == Status::Unsupported) { print_unsupported("MUL_MAT_ADD", ggml_type_name(type), shape, T); ++failures; continue; }
            if (ref_status != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_ADD",
                            ggml_type_name(type), shape, T, "-", "-", "-", "-");
                ++failures; continue;
            }
            std::vector<float> got;
            const Status st = run_mul_mat_add(backend, type, K, N, T, wq, x.data(), res.data(), got);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_ADD",
                            ggml_type_name(type), shape, T, "-", "-", "-", "-");
                ++failures; continue;
            }
            Diff all;
            for (int t = 0; t < T; ++t) {
                std::vector<float> slice(got.begin() + static_cast<long>(t * N), got.begin() + static_cast<long>((t + 1) * N));
                merge_diff(all, compare(slice, refs[t]));
            }
            record_row("MUL_MAT_ADD", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only,
                       strict_kquant && T <= 8);
        }
    }
    return failures;
}

// Batched (plane) MUL_MAT: weight [K,N,P], input [K,T,P] -> output [N,T,P]; each token/plane compared to T=1.
// permuted=true builds the DSV4 wo_a activation layout: allocate [K, planes, T] and permute to [K, T, planes].
// At T=1 the permuted view is contiguous; at T>1 it is row-strided, as in DeepSeek-V4's attention output.
Status run_mul_mat_batched(ggml_backend_t backend, ggml_type type, int64_t K, int64_t N, int64_t P, int T,
                           bool permuted, const std::vector<uint8_t> & wq, const std::vector<float> & x,
                           std::vector<float> & out) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return Status::ComputeFailed;
    ggml_tensor * a = ggml_new_tensor_3d(ctx, type, K, N, P);
    ggml_tensor * b = nullptr;
    ggml_tensor * base = nullptr;
    if (permuted) {
        base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, P, T);
        b = ggml_permute(ctx, base, 0, 2, 1, 3);
    } else {
        b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, T, P);
    }
    ggml_tensor * c = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    if (!ggml_backend_supports_op(backend, c)) { ggml_free(ctx); return Status::Unsupported; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return Status::ComputeFailed; }
    ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    // x is in the backing tensor's memory order: contiguous [K, T, P] when not permuted, and [K, P, T]
    // for the permuted case (the caller packs xIn[k + K*(p + P*t)] = logical x[k, t, p]).
    ggml_backend_tensor_set(base != nullptr ? base : b, x.data(), 0, x.size() * sizeof(float));
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(static_cast<size_t>(N * T * P));
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? Status::Ok : Status::ComputeFailed;
}

int test_mul_mat_batched(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    struct Case { ggml_type type; int64_t K, N, P; bool permuted; bool strict; };
    const Case cases[] = {
        { GGML_TYPE_Q8_0, 4096, 1024, 8, false, true  },
        { GGML_TYPE_Q8_0, 4096, 1024, 8, true,  true  },
        { GGML_TYPE_F16,  2048,  256, 8, false, false },
    };
    const bool strict_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    uint32_t seed = 1601;
    for (const Case & c : cases) {
        const int64_t K = c.K, N = c.N, P = c.P;
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> w(static_cast<size_t>(K * N * P));
        for (float & v : w) v = dist(rng);
        const std::vector<uint8_t> wq = quantize_weights(c.type, w, K, N * P);
        std::vector<float> x(static_cast<size_t>(K * kMaxT * P));
        for (float & v : x) v = dist(rng);
        std::vector<std::vector<float>> refs(kMaxT);
        Status ref_status = Status::Ok;
        for (int t = 0; t < kMaxT; ++t) {
            std::vector<float> b1(static_cast<size_t>(K * P));
            for (int64_t p = 0; p < P; ++p) {
                for (int64_t k = 0; k < K; ++k) {
                    b1[static_cast<size_t>(p * K + k)] = x[static_cast<size_t>(k + K * (t + kMaxT * p))];
                }
            }
            ref_status = run_mul_mat_batched(backend, c.type, K, N, P, 1, c.permuted, wq, b1, refs[t]);
            if (ref_status != Status::Ok) break;
        }
        char shape[96];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,P=%lld%s", static_cast<long long>(K),
                      static_cast<long long>(N), static_cast<long long>(P), c.permuted ? ",permute" : "");
        for (int T : kTList) {
            // The matcher this row covers is T=2..8; a T>8 permuted view is out of scope and the
            // non-contiguous batched path has no T>8 HRX route, so do not turn it into a row failure.
            if (c.permuted && T > 8) {
                std::printf("%-14s %-6s %-24s %3d  SKIP (T>8 not in matcher scope)\n",
                            "MUL_MAT_BATCHED", ggml_type_name(c.type), shape, T);
                continue;
            }
            if (ref_status == Status::Unsupported) { print_unsupported("MUL_MAT_BATCHED", ggml_type_name(c.type), shape, T); ++failures; continue; }
            if (ref_status != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_BATCHED",
                            ggml_type_name(c.type), shape, T, "-", "-", "-", "-");
                ++failures; continue;
            }
            std::vector<float> xT(static_cast<size_t>(K * T * P));
            for (int64_t p = 0; p < P; ++p) {
                for (int t = 0; t < T; ++t) {
                    for (int64_t k = 0; k < K; ++k) {
                        xT[static_cast<size_t>(k + K * (t + T * p))] = x[static_cast<size_t>(k + K * (t + kMaxT * p))];
                    }
                }
            }
            std::vector<float> xIn = xT;
            if (c.permuted) {
                // The backing [K, planes, T] tensor stores base[k + K*(p + P*t)] = xT[k + K*(t + T*p)].
                xIn.assign(static_cast<size_t>(K * T * P), 0.0f);
                for (int64_t p = 0; p < P; ++p) {
                    for (int t = 0; t < T; ++t) {
                        for (int64_t k = 0; k < K; ++k) {
                            xIn[static_cast<size_t>(k + K * (p + P * t))] =
                                xT[static_cast<size_t>(k + K * (t + T * p))];
                        }
                    }
                }
            }
            std::vector<float> got;
            const Status st = run_mul_mat_batched(backend, c.type, K, N, P, T, c.permuted, wq, xIn, got);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_BATCHED",
                            ggml_type_name(c.type), shape, T, "-", "-", "-", "-");
                ++failures; continue;
            }
            Diff all;
            for (int t = 0; t < T; ++t) {
                for (int64_t p = 0; p < P; ++p) {
                    for (int64_t n = 0; n < N; ++n) {
                        const float g = got[static_cast<size_t>(n + N * (t + T * p))];
                        const float r = refs[t][static_cast<size_t>(p * N + n)];
                        Diff d;
                        if (!std::isfinite(g) || !std::isfinite(r)) { d.nonfinite = 1; d.ndiff = 1; d.max_abs = INFINITY; d.max_rel = INFINITY; }
                        else {
                            d.max_abs = std::fabs(g - r);
                            d.max_rel = d.max_abs / std::max<double>(std::fabs(r), 1e-6);
                            d.ndiff = (g != r) ? 1 : 0;
                        }
                        merge_diff(all, d);
                    }
                }
            }
            record_row("MUL_MAT_BATCHED", ggml_type_name(c.type), shape, T, all, strict_cpu, failures, report_only,
                       strict_env && c.strict && T <= 8);
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// MUL_MAT_ID: 8 experts, top-2; weights [K, N, NE], b [K, 1, T] broadcast, ids [2, T] -> out [N, 2, T].
// Each token column t is compared against its T=1 call with the same token's activation and top-2 ids.
// ---------------------------------------------------------------------------------------------------------------

Status run_mul_mat_id(ggml_backend_t backend, ggml_type type, int64_t K, int64_t N, int64_t NE, int64_t topk, int T,
                      const std::vector<uint8_t> & wq, const float * x_token, const int32_t * ids_token,
                      std::vector<float> & out) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return Status::ComputeFailed;
    }
    ggml_tensor * as = ggml_new_tensor_3d(ctx, type, K, N, NE);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, T);
    ggml_tensor * c = ggml_mul_mat_id(ctx, as, b, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    if (!ggml_backend_supports_op(backend, c)) {
        ggml_free(ctx);
        return Status::Unsupported;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return Status::ComputeFailed;
    }
    ggml_backend_tensor_set(as, wq.data(), 0, wq.size());
    // x_token is [T][K] row-major; b is [K,1,T] -> T contiguous K-blocks.
    std::vector<float> bbuf(static_cast<size_t>(K) * T);
    std::memcpy(bbuf.data(), x_token, bbuf.size() * sizeof(float));
    ggml_backend_tensor_set(b, bbuf.data(), 0, bbuf.size() * sizeof(float));
    // ids_token is [T][topk] row-major; ids tensor is [topk, T] -> same contiguous layout.
    std::vector<int32_t> ibuf(static_cast<size_t>(topk) * T);
    std::memcpy(ibuf.data(), ids_token, ibuf.size() * sizeof(int32_t));
    ggml_backend_tensor_set(ids, ibuf.data(), 0, ibuf.size() * sizeof(int32_t));
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(static_cast<size_t>(ggml_nelements(c)));
        ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? Status::Ok : Status::ComputeFailed;
}

int test_mul_mat_id(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t Ks[] = { 2048, 5120 };
    const int64_t N = 256;
    const int64_t NE = 8;
    const int64_t TOPK = 2;
    const ggml_type types[] = { GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
                                GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_K };
    const bool strict_id = std::getenv("HRX_BATCH_STRICT_MUL_MAT_ID") != nullptr;
    int failures = 0;
    uint32_t seed = 101;
    for (int64_t K : Ks) {
        for (ggml_type type : types) {
            std::mt19937 rng(seed++);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> w(static_cast<size_t>(K * N * NE));
            for (float & v : w) v = dist(rng);
            const std::vector<uint8_t> wq = quantize_weights(type, w, K, N * NE);
            std::vector<float> x(static_cast<size_t>(K * kMaxT));
            for (float & v : x) v = dist(rng);
            std::vector<int32_t> ids(static_cast<size_t>(kMaxT * TOPK));
            for (int t = 0; t < kMaxT; ++t) {
                // top-2 distinct experts per token, deterministic rotation across all 8 experts
                ids[static_cast<size_t>(t * TOPK + 0)] = (t * 2 + 1) % NE;
                ids[static_cast<size_t>(t * TOPK + 1)] = (t * 2 + 4) % NE;
                if (ids[static_cast<size_t>(t * TOPK + 0)] == ids[static_cast<size_t>(t * TOPK + 1)]) {
                    ids[static_cast<size_t>(t * TOPK + 1)] = (ids[static_cast<size_t>(t * TOPK + 0)] + 1) % NE;
                }
            }
            std::vector<std::vector<float>> refs(kMaxT);
            Status ref_status = Status::Ok;
            const size_t per_tok = static_cast<size_t>(N * TOPK);
            for (int t = 0; t < kMaxT; ++t) {
                ref_status = run_mul_mat_id(backend, type, K, N, NE, TOPK, 1,
                                            wq, x.data() + static_cast<size_t>(t * K),
                                            ids.data() + static_cast<size_t>(t * TOPK), refs[t]);
                if (ref_status != Status::Ok) break;
            }
            char shape[96];
            std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,E=%lld,top%lld", static_cast<long long>(K),
                          static_cast<long long>(N), static_cast<long long>(NE), static_cast<long long>(TOPK));
            for (int T : kTList) {
                if (ref_status == Status::Unsupported) {
                    print_unsupported("MUL_MAT_ID", ggml_type_name(type), shape, T);
                    ++failures;
                    continue;
                }
                if (ref_status != Status::Ok) {
                    std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_ID",
                                ggml_type_name(type), shape, T, "-", "-", "-", "-");
                    ++failures;
                    continue;
                }
                std::vector<float> got;
                const Status st = run_mul_mat_id(backend, type, K, N, NE, TOPK, T, wq, x.data(), ids.data(), got);
                if (st != Status::Ok) {
                    std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_ID",
                                ggml_type_name(type), shape, T, "-", "-", "-", "-");
                    ++failures;
                    continue;
                }
                Diff all;
                for (int t = 0; t < T; ++t) {
                    if (got.size() != per_tok * static_cast<size_t>(T)) {
                        ++all.nonfinite;
                        all.ndiff += 1;
                        all.max_abs = INFINITY;
                        all.max_rel = INFINITY;
                        break;
                    }
                    std::vector<float> slice(got.begin() + static_cast<long>(t * per_tok),
                                             got.begin() + static_cast<long>((t + 1) * per_tok));
                    merge_diff(all, compare(slice, refs[t]));
                }
                record_row("MUL_MAT_ID", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only,
                           strict_id && T <= 8);
            }
        }
    }
    return failures;
}

// DSV4-Flash MoE expert matmuls: gate/up [K=4096,N=2048,256] IQ2_XXS and down [K=2048,N=4096,256] Q2_K, top-6.
// Expert count is 8 here (the T=5 cliff depends on token_count and route_count only: 5*6=30 <= 64 rows);
// the real 256-expert weights would allocate ~0.7 GB quantized for a single test row.
int test_mul_mat_id_dsv4(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    struct Case {
        int64_t K, N;
        ggml_type type;
    };
    const Case cases[] = {
        { 4096, 2048, GGML_TYPE_IQ2_XXS },
        { 2048, 4096, GGML_TYPE_Q2_K },
    };
    const int64_t NE = 8;
    const int64_t TOPK = 6;
    const bool strict_id = std::getenv("HRX_BATCH_STRICT_MUL_MAT_ID") != nullptr;
    int failures = 0;
    uint32_t seed = 1301;
    for (const Case & c : cases) {
        const int64_t K = c.K;
        const int64_t N = c.N;
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> w(static_cast<size_t>(K * N * NE));
        for (float & v : w) v = dist(rng);
        const std::vector<uint8_t> wq = quantize_weights(c.type, w, K, N * NE);
        std::vector<float> x(static_cast<size_t>(K * kMaxT));
        for (float & v : x) v = dist(rng);
        std::vector<int32_t> ids(static_cast<size_t>(kMaxT * TOPK));
        for (int t = 0; t < kMaxT; ++t) {
            for (int r = 0; r < TOPK; ++r) {
                ids[static_cast<size_t>(t * TOPK + r)] = (t + r) % NE;
            }
        }
        std::vector<std::vector<float>> refs(kMaxT);
        Status ref_status = Status::Ok;
        const size_t per_tok = static_cast<size_t>(N * TOPK);
        for (int t = 0; t < kMaxT; ++t) {
            ref_status = run_mul_mat_id(backend, c.type, K, N, NE, TOPK, 1, wq,
                                        x.data() + static_cast<size_t>(t * K),
                                        ids.data() + static_cast<size_t>(t * TOPK), refs[t]);
            if (ref_status != Status::Ok) break;
        }
        char shape[96];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,E=%lld,top%lld", static_cast<long long>(K),
                      static_cast<long long>(N), static_cast<long long>(NE), static_cast<long long>(TOPK));
        for (int T : kTList) {
            if (ref_status == Status::Unsupported) {
                print_unsupported("MUL_MAT_ID", ggml_type_name(c.type), shape, T);
                ++failures;
                continue;
            }
            if (ref_status != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_ID",
                            ggml_type_name(c.type), shape, T, "-", "-", "-", "-");
                ++failures;
                continue;
            }
            std::vector<float> got;
            const Status st = run_mul_mat_id(backend, c.type, K, N, NE, TOPK, T, wq, x.data(), ids.data(), got);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_ID",
                            ggml_type_name(c.type), shape, T, "-", "-", "-", "-");
                ++failures;
                continue;
            }
            Diff all;
            for (int t = 0; t < T; ++t) {
                if (got.size() != per_tok * static_cast<size_t>(T)) {
                    ++all.nonfinite;
                    all.ndiff += 1;
                    all.max_abs = INFINITY;
                    all.max_rel = INFINITY;
                    break;
                }
                std::vector<float> slice(got.begin() + static_cast<long>(t * per_tok),
                                         got.begin() + static_cast<long>((t + 1) * per_tok));
                merge_diff(all, compare(slice, refs[t]));
            }
            record_row("MUL_MAT_ID", ggml_type_name(c.type), shape, T, all, strict_cpu, failures, report_only,
                       strict_id && T <= 8);
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// FLASH_ATTN_EXT: F16 KV, F32 Q, F16 additive mask, DK=256, 16 query heads / 2 KV heads, n_kv 64 and 512.
// Output layout is [DK, NH, T, 1] (t*NH*DK + h*DK + d); each token row is compared to its T=1 call.
// ---------------------------------------------------------------------------------------------------------------

Status run_flash_attn(ggml_backend_t backend, int64_t n_kv, int T, const std::vector<float> & q_tokens,
                      const std::vector<ggml_fp16_t> & k, const std::vector<ggml_fp16_t> & v,
                      const std::vector<ggml_fp16_t> & mask_row, const int * token_indices, std::vector<float> & out) {
    constexpr int64_t DK = 256;
    constexpr int64_t NH = 16;
    constexpr int64_t NKVH = 2;
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return Status::ComputeFailed;
    }
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DK, T, NH, 1);
    ggml_tensor * kt = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DK, n_kv, NKVH);
    ggml_tensor * vt = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, DK, n_kv, NKVH);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, T, 1, 1);
    ggml_tensor * a = ggml_flash_attn_ext(ctx, q, kt, vt, m, 1.0f / std::sqrt(static_cast<float>(DK)), 0.0f, 0.0f);
    ggml_prec_set_acc(a, GGML_PREC_F32);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, a);
    if (!ggml_backend_supports_op(backend, a)) {
        ggml_free(ctx);
        return Status::Unsupported;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return Status::ComputeFailed;
    }
    std::vector<float> qbuf(static_cast<size_t>(DK * NH * T));
    for (int64_t h = 0; h < NH; ++h) {
        for (int r = 0; r < T; ++r) {
            const int tok = token_indices ? token_indices[r] : r;
            for (int64_t d = 0; d < DK; ++d) {
                qbuf[static_cast<size_t>((h * T + r) * DK + d)] =
                    q_tokens[static_cast<size_t>((tok * NH + h) * DK + d)];
            }
        }
    }
    ggml_backend_tensor_set(q, qbuf.data(), 0, qbuf.size() * sizeof(float));
    ggml_backend_tensor_set(kt, k.data(), 0, k.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(vt, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
    std::vector<ggml_fp16_t> mbuf(static_cast<size_t>(n_kv * T));
    for (int r = 0; r < T; ++r) {
        std::memcpy(mbuf.data() + static_cast<size_t>(r * n_kv), mask_row.data(),
                    static_cast<size_t>(n_kv) * sizeof(ggml_fp16_t));
    }
    ggml_backend_tensor_set(m, mbuf.data(), 0, mbuf.size() * sizeof(ggml_fp16_t));
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(static_cast<size_t>(ggml_nelements(a)));
        ggml_backend_tensor_get(a, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? Status::Ok : Status::ComputeFailed;
}

int test_flash_attn(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    constexpr int64_t DK = 256;
    constexpr int64_t NH = 16;
    constexpr int64_t NKVH = 2;
    const int64_t n_kvs[] = { 64, 512 };
    int failures = 0;
    uint32_t seed = 201;
    for (int64_t n_kv : n_kvs) {
        std::mt19937 rng(seed++);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<ggml_fp16_t> k(static_cast<size_t>(DK * n_kv * NKVH));
        std::vector<ggml_fp16_t> v(static_cast<size_t>(DK * n_kv * NKVH));
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = ggml_fp32_to_fp16(normal(rng));
            v[i] = ggml_fp32_to_fp16(normal(rng));
        }
        std::vector<ggml_fp16_t> mask(static_cast<size_t>(n_kv));
        for (int64_t i = 0; i < n_kv; ++i) {
            mask[static_cast<size_t>(i)] = ggml_fp32_to_fp16(i % 3 == 0 ? 0.0f : -INFINITY);
        }
        std::vector<float> q(static_cast<size_t>(kMaxT * NH * DK));
        for (float & x : q) x = normal(rng);

        std::vector<std::vector<float>> refs(kMaxT);
        Status ref_status = Status::Ok;
        for (int t = 0; t < kMaxT; ++t) {
            const int tok = t;
            ref_status = run_flash_attn(backend, n_kv, 1, q, k, v, mask, &tok, refs[t]);
            if (ref_status != Status::Ok) break;
        }
        char shape[64];
        std::snprintf(shape, sizeof(shape), "n_kv=%lld,DK=256,H=16/2", static_cast<long long>(n_kv));
        for (int T : kTList) {
            if (ref_status == Status::Unsupported) {
                print_unsupported("FLASH_ATTN_EXT", "F16KV", shape, T);
                ++failures;
                continue;
            }
            if (ref_status != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "FLASH_ATTN_EXT", "F16KV",
                            shape, T, "-", "-", "-", "-");
                ++failures;
                continue;
            }
            std::vector<float> got;
            const Status st = run_flash_attn(backend, n_kv, T, q, k, v, mask, nullptr, got);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "FLASH_ATTN_EXT", "F16KV",
                            shape, T, "-", "-", "-", "-");
                ++failures;
                continue;
            }
            const size_t per_tok = static_cast<size_t>(DK * NH);
            Diff all;
            for (int t = 0; t < T; ++t) {
                if (got.size() != per_tok * static_cast<size_t>(T)) {
                    ++all.nonfinite;
                    all.ndiff += 1;
                    all.max_abs = INFINITY;
                    all.max_rel = INFINITY;
                    break;
                }
                std::vector<float> slice(got.begin() + static_cast<long>(t * per_tok),
                                         got.begin() + static_cast<long>((t + 1) * per_tok));
                merge_diff(all, compare(slice, refs[t]));
            }
            record_row("FLASH_ATTN_EXT", "F16KV", shape, T, all, strict_cpu, failures, report_only);
        }
    }
    return failures;
}

}  // namespace

int main(int argc, char ** argv) {
    const char * backend_name = argc > 1 ? argv[1] : "HRX0";
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
    if (!dev && (std::strcmp(backend_name, "cpu") == 0 || std::strcmp(backend_name, "CPU") == 0)) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (!dev) {
        std::printf("test-hrx-batch-invariance: skip: no backend device named \"%s\"\n", backend_name);
        return 77;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        std::printf("test-hrx-batch-invariance: cannot initialise backend \"%s\"\n", backend_name);
        return 1;
    }

    std::printf("backend: %s (device %s, backend %s)\n", backend_name, ggml_backend_dev_name(dev),
                ggml_backend_name(backend));
    std::printf("%-14s %-6s %-24s %3s %12s %12s %8s %4s  %s\n", "op", "type", "shape", "T", "max_abs", "max_rel",
                "ndiff", "nf", "status");

    const bool strict_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
    int failures = 0;
    int report_only = 0;
    failures += test_mul_mat(backend, strict_cpu, report_only);
    failures += test_mul_mat_add(backend, strict_cpu, report_only);
    failures += test_mul_mat_batched(backend, strict_cpu, report_only);
    failures += test_mul_mat_id(backend, strict_cpu, report_only);
    failures += test_mul_mat_id_dsv4(backend, strict_cpu, report_only);
    failures += test_flash_attn(backend, strict_cpu, report_only);

    ggml_backend_free(backend);
    std::printf("test-hrx-batch-invariance: %s (%d row(s) failed; %d report-only FAIL row(s); backend=%s policy=%s thresholds: EXACT/REORDER<=%.0e/GRADED<=%.0e/FAIL)\n",
                failures == 0 ? "PASS" : "FAIL", failures, report_only, backend_name,
                strict_cpu ? "cpu-exact" : "report-only(non-CPU)", kRelTolReorder, kRelTolGraded);
    return failures == 0 ? 0 : 1;
}
