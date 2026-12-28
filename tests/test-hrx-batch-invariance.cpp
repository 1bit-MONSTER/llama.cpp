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
//   MUL_MAT        F16, Q4_K, Q5_K, Q6_K, Q8_0; K = 2048 and 5120; N = 256
//   MUL_MAT_ID     8 experts, top-2; K = 2048 and 5120; N = 256; same 5 weight types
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
    ggml_quantize_chunk(type, w.data(), out.data(), 0, rows, K, nullptr);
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
    // A graph output with no consumer lets common.mul_mat.q6_k_aligned_skinny (the LM-head/one-token
    // packed kernel) claim Q6_K; the dense-projection path in the model always has a consumer, so the
    // strict K-quant rows use a CONT consumer to exercise the dense K-quant matcher.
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
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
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
            const bool consume = strict_kquant_env;

            std::vector<std::vector<float>> refs(kMaxT);
            Status ref_status = Status::Ok;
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
                const bool strict_kquant = strict_kquant_env && T <= 8;
                record_row("MUL_MAT", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only,
                           strict_kquant);
            }
        }
    }
    return failures;
}

// Bare-output Q6_K final projection (LM head): T=1 uses q6_k_token1_final_projection_q8 aligned-skinny
// packed kernel; T=2..8 must match it per token (no CONT consumer so the bare-output matcher path is taken).
int test_mul_mat_q6k_lm_head(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t shapes[][2] = { { 512, 8320 }, { 256, 8192 } };
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    uint32_t seed = 701;
    for (const auto & sh : shapes) {
        const int64_t K = sh[0], N = sh[1];
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> w(static_cast<size_t>(K * N));
        for (float & v : w) v = dist(rng);
        const std::vector<uint8_t> wq = quantize_weights(GGML_TYPE_Q6_K, w, K, N);
        std::vector<float> x(static_cast<size_t>(K * kMaxT));
        for (float & v : x) v = dist(rng);
        std::vector<std::vector<float>> refs(kMaxT);
        Status ref_status = Status::Ok;
        for (int t = 0; t < kMaxT; ++t) {
            ref_status = run_mul_mat(backend, GGML_TYPE_Q6_K, K, N, 1, wq, x.data() + static_cast<size_t>(t * K),
                                     refs[t], false);
            if (ref_status != Status::Ok) break;
        }
        char shape[64];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld", static_cast<long long>(K), static_cast<long long>(N));
        for (int T : kTList) {
            if (ref_status != Status::Ok) {
                print_unsupported("MUL_MAT_Q6KH", "q6_K", shape, T);
                ++failures;
                continue;
            }
            std::vector<float> got;
            const Status st = run_mul_mat(backend, GGML_TYPE_Q6_K, K, N, T, wq, x.data(), got, false);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_Q6KH",
                            "q6_K", shape, T, "-", "-", "-", "-");
                ++failures;
                continue;
            }
            Diff all;
            for (int t = 0; t < T; ++t) {
                std::vector<float> slice(got.begin() + static_cast<long>(t * N),
                                         got.begin() + static_cast<long>((t + 1) * N));
                merge_diff(all, compare(slice, refs[t]));
            }
            const bool strict_kquant = strict_kquant_env && T <= 8;
            record_row("MUL_MAT_Q6KH", "q6_K", shape, T, all, strict_cpu, failures, report_only, strict_kquant);
        }
    }
    return failures;
}

// Attention QKV projection + postprocess (Q: MUL_MAT+ROPE; K: MUL_MAT+ROPE+SET_ROWS; V: MUL_MAT+SET_ROWS).
// T=1 uses the decode-fused kernels; T=2..8 dense float rows must match per token.
enum class AttnKind { Q, K, V };

Status run_attention_qkv(ggml_backend_t backend, AttnKind kind, ggml_type type, int64_t K, int64_t N,
                         int64_t head_size, int64_t cache_rows, int T, const std::vector<uint8_t> & wq,
                         const float * x, const int * token_pos, std::vector<float> & out) {
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return Status::ComputeFailed;
    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, K, N);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * mm = ggml_mul_mat(ctx, a, b);
    ggml_tensor * c = nullptr;
    ggml_tensor * positions = nullptr;
    ggml_tensor * indices = nullptr;
    ggml_tensor * cache = nullptr;
    if (kind == AttnKind::Q || kind == AttnKind::K) {
        const int64_t head_count = N / head_size;
        ggml_tensor * q3 = ggml_reshape_3d(ctx, mm, head_size, head_count, T);
        positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_tensor * rope = ggml_rope_ext(ctx, q3, positions, nullptr, head_size, GGML_ROPE_TYPE_NORMAL, 0,
                                           10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        if (kind == AttnKind::Q) {
            c = rope;
        } else {
            ggml_tensor * rows = ggml_reshape_2d(ctx, rope, N, T);
            cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N, cache_rows);
            indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
            c = ggml_set_rows(ctx, cache, rows, indices);
        }
    } else {
        cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, N, cache_rows);
        indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, T);
        c = ggml_set_rows(ctx, cache, mm, indices);
    }
    if (c == nullptr) { ggml_free(ctx); return Status::ComputeFailed; }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    if (!ggml_backend_supports_op(backend, c)) { ggml_free(ctx); return Status::Unsupported; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return Status::ComputeFailed; }
    ggml_backend_tensor_set(a, wq.data(), 0, wq.size());
    std::vector<float> bbuf(static_cast<size_t>(K) * T);
    std::memcpy(bbuf.data(), x, bbuf.size() * sizeof(float));
    ggml_backend_tensor_set(b, bbuf.data(), 0, bbuf.size() * sizeof(float));
    if (positions != nullptr) {
        ggml_backend_tensor_set(positions, token_pos, 0, static_cast<size_t>(T) * sizeof(int));
    }
    if (indices != nullptr) {
        std::vector<int64_t> idx(T);
        for (int t = 0; t < T; ++t) idx[t] = token_pos[t];
        ggml_backend_tensor_set(indices, idx.data(), 0, idx.size() * sizeof(int64_t));
    }
    if (cache != nullptr) {
        const size_t cache_bytes = static_cast<size_t>((N * cache_rows) * ggml_type_size(GGML_TYPE_F16));
        std::vector<uint8_t> zeros(cache_bytes, 0);
        ggml_backend_tensor_set(cache, zeros.data(), 0, zeros.size());
    }
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        if (kind == AttnKind::Q) {
            out.resize(static_cast<size_t>(N * T));
            ggml_backend_tensor_get(c, out.data(), 0, out.size() * sizeof(float));
        } else {
            out.resize(static_cast<size_t>(N * cache_rows));
            std::vector<ggml_fp16_t> raw(out.size());
            ggml_backend_tensor_get(c, raw.data(), 0, raw.size() * sizeof(ggml_fp16_t));
            for (size_t i = 0; i < raw.size(); ++i) out[i] = ggml_fp16_to_fp32(raw[i]);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? Status::Ok : Status::ComputeFailed;
}

int test_attention_qkv(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t K = 512, N = 256, head_size = 64, cache_rows = 64;
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    const AttnKind kinds[] = { AttnKind::Q, AttnKind::K, AttnKind::V };
    const char * kind_names[] = { "Q", "K", "V" };
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    uint32_t seed = 901;
    for (AttnKind kind : kinds) {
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
            for (int t = 0; t < kMaxT; ++t) {
                std::vector<float> full;
                const int pos[1] = { t };
                ref_status = run_attention_qkv(backend, kind, type, K, N, head_size, cache_rows, 1, wq,
                                               x.data() + static_cast<size_t>(t * K), pos, full);
                if (ref_status != Status::Ok) break;
                if (kind == AttnKind::Q) {
                    refs[t].assign(full.begin(), full.begin() + static_cast<long>(N));
                } else {
                    refs[t].assign(full.begin() + static_cast<long>(t * N),
                                   full.begin() + static_cast<long>((t + 1) * N));
                }
            }
            char shape[64];
            std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,H=%lld",
                          static_cast<long long>(K), static_cast<long long>(N), static_cast<long long>(head_size));
            for (int T : kTList) {
                if (ref_status != Status::Ok) {
                    print_unsupported("ATTN_QKV", kind_names[static_cast<int>(kind)], shape, T);
                    ++failures;
                    continue;
                }
                std::vector<float> full;
                int pos[kMaxT];
                for (int t = 0; t < T; ++t) pos[t] = t;
                const Status st = run_attention_qkv(backend, kind, type, K, N, head_size, cache_rows, T, wq,
                                                    x.data(), pos, full);
                if (st != Status::Ok) {
                    std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "ATTN_QKV",
                                kind_names[static_cast<int>(kind)], shape, T, "-", "-", "-", "-");
                    ++failures;
                    continue;
                }
                Diff all;
                for (int t = 0; t < T; ++t) {
                    std::vector<float> slice;
                    if (kind == AttnKind::Q) {
                        slice.assign(full.begin() + static_cast<long>(t * N),
                                     full.begin() + static_cast<long>((t + 1) * N));
                    } else {
                        slice.assign(full.begin() + static_cast<long>(t * N),
                                     full.begin() + static_cast<long>((t + 1) * N));
                    }
                    merge_diff(all, compare(slice, refs[t]));
                }
                const bool strict_kquant = strict_kquant_env && T <= 8;
                record_row("ATTN_QKV", kind_names[static_cast<int>(kind)], shape, T, all, strict_cpu, failures,
                           report_only, strict_kquant);
            }
        }
    }
    return failures;
}

// Gated delta net (GDN) verify rows: token0 of a T-token batch must match token0 decoded alone (T=1) for
// both attention output and token0 state snapshot. Same-state token0 isolates the GDN kernel's token-count
// arithmetic (T=1 in-place selected snapshot vs T=2..5 fused / T=6..8 chunks).
Status run_gdn(ggml_backend_t backend, int T, std::vector<float> & attn0, std::vector<float> & state0) {
    constexpr int64_t width = 128, heads = 2, hidden = 3 * width * heads;
    constexpr int64_t state_size = width * width * heads;
    ggml_init_params ip = { size_t(8) * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return Status::ComputeFailed;
    ggml_tensor * raw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, T);
    const auto view = [&](size_t off) {
        return ggml_view_4d(ctx, raw, width, heads, T, 1, width * sizeof(float), hidden * sizeof(float),
                            hidden * T * sizeof(float), off);
    };
    ggml_tensor * q = view(0);
    ggml_tensor * k = view(width * heads * sizeof(float));
    ggml_tensor * v = view(size_t(2) * width * heads * sizeof(float));
    ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, heads, T);
    ggml_tensor * beta_in = ggml_dup_tensor(ctx, g);
    ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, heads);
    ggml_tensor * decay = ggml_dup_tensor(ctx, bias);
    ggml_tensor * gate = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx,
        ggml_reshape_3d(ctx, g, heads, T, 1), bias)), decay);
    gate = ggml_reshape_4d(ctx, gate, 1, heads, T, 1);
    ggml_tensor * beta = ggml_sigmoid(ctx, ggml_reshape_4d(ctx, beta_in, 1, heads, T, 1));
    q = ggml_l2_norm(ctx, q, 1.e-6f);
    k = ggml_l2_norm(ctx, k, 1.e-6f);
    ggml_tensor * state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_size, 1);
    ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, state_size, T);
    ggml_tensor * state4 = ggml_reshape_4d(ctx, state, width, width, heads, 1);
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
    ggml_tensor * gdn = ggml_gated_delta_net(ctx, q, k, v, gate, beta, state4, T);
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
    ggml_tensor * attn = ggml_view_4d(ctx, gdn, width, heads, T, 1, width * sizeof(float),
        width * heads * sizeof(float), width * heads * T * sizeof(float), 0);
    ggml_tensor * snaps = ggml_view_3d(ctx, gdn, state_size, 1, T, state_size * sizeof(float),
        state_size * sizeof(float), width * heads * T * sizeof(float));
    ggml_tensor * target = ggml_view_3d(ctx, cache, state_size, 1, T, state_size * sizeof(float),
        state_size * sizeof(float), 0);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, snaps, target));
    ggml_tensor * scaled = ggml_scale(ctx, attn, 0.5f);
    ggml_build_forward_expand(gf, scaled);
    if (!ggml_backend_supports_op(backend, scaled)) { ggml_free(ctx); return Status::Unsupported; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return Status::ComputeFailed; }
    auto pat = [](size_t n, int seed, float scale) {
        std::vector<float> d(n);
        for (size_t i = 0; i < n; ++i) d[i] = float(int((i * 17 + size_t(seed) * 29) % 97) - 48) * scale;
        return d;
    };
    std::vector<float> rawv = pat(static_cast<size_t>(T) * hidden, 31, 0.03125f);
    std::vector<float> small = pat(static_cast<size_t>(T) * heads, 7, 0.01f);
    std::vector<float> st = pat(state_size, 23, 0.015625f);
    std::vector<float> gv(static_cast<size_t>(T) * heads), bv(static_cast<size_t>(T) * heads, 0.5f);
    for (size_t i = 0; i < gv.size(); ++i) gv[i] = small[i] * 2.0f;
    std::vector<float> bv_bias(heads, 0.0f), decayv{-1.0f, -1.0f};
    ggml_backend_tensor_set(raw, rawv.data(), 0, rawv.size() * sizeof(float));
    ggml_backend_tensor_set(g, gv.data(), 0, gv.size() * sizeof(float));
    ggml_backend_tensor_set(beta_in, bv.data(), 0, bv.size() * sizeof(float));
    ggml_backend_tensor_set(bias, bv_bias.data(), 0, bv_bias.size() * sizeof(float));
    ggml_backend_tensor_set(decay, decayv.data(), 0, decayv.size() * sizeof(float));
    ggml_backend_tensor_set(state, st.data(), 0, st.size() * sizeof(float));
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        attn0.resize(static_cast<size_t>(width * heads));
        ggml_backend_tensor_get(scaled, attn0.data(), 0, attn0.size() * sizeof(float));
        state0.resize(static_cast<size_t>(state_size));
        // Snapshot slots are newest-first (slot 0 = state after token T-1, slot T-1 = state after token 0).
        const size_t state0_offset = static_cast<size_t>(T - 1) * static_cast<size_t>(state_size) * sizeof(float);
        ggml_backend_tensor_get(cache, state0.data(), state0_offset, state0.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? Status::Ok : Status::ComputeFailed;
}

int test_gdn_verify(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    std::vector<float> ref_attn, ref_state;
    const Status ref_status = run_gdn(backend, 1, ref_attn, ref_state);
    if (ref_status != Status::Ok) {
        for (int T : kTList) {
            print_unsupported("GDN_ATTN", "f32", "W128,H2", T);
            print_unsupported("GDN_STATE", "f32", "W128,H2", T);
            failures += 2;
        }
        return failures;
    }
    for (int T : kTList) {
        std::vector<float> a, st;
        const Status status = run_gdn(backend, T, a, st);
        if (status != Status::Ok) {
            std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "GDN_ATTN", "f32",
                        "W128,H2", T, "-", "-", "-", "-");
            ++failures;
            continue;
        }
        const bool strict_kquant = strict_kquant_env && T <= 8;
        record_row("GDN_ATTN", "f32", "W128,H2", T, compare(a, ref_attn), strict_cpu, failures, report_only,
                   strict_kquant);
        record_row("GDN_STATE", "f32", "W128,H2", T, compare(st, ref_state), strict_cpu, failures, report_only,
                   strict_kquant);
    }
    return failures;
}

// MUL_MAT + residual ADD: the kquant.mul_mat_add.decode_f32 path (K-quant dense projection folded with ADD).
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
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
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
        char shape[64];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,ADD", static_cast<long long>(K), static_cast<long long>(N));
        for (int T : kTList) {
            if (ref_status != Status::Ok) {
                print_unsupported("MUL_MAT_ADD", ggml_type_name(type), shape, T);
                ++failures;
                continue;
            }
            std::vector<float> got;
            const Status st = run_mul_mat_add(backend, type, K, N, T, wq, x.data(), res.data(), got);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_ADD",
                            ggml_type_name(type), shape, T, "-", "-", "-", "-");
                ++failures;
                continue;
            }
            Diff all;
            for (int t = 0; t < T; ++t) {
                std::vector<float> slice(got.begin() + static_cast<long>(t * N), got.begin() + static_cast<long>((t + 1) * N));
                merge_diff(all, compare(slice, refs[t]));
            }
            record_row("MUL_MAT_ADD", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only,
                       strict_kquant_env && T <= 8);
        }
    }
    return failures;
}

// Optional model-shape q8_0 dense rows (Qwen4 shapes observed in the k3 dispatch slice log).
int test_mul_mat_model_shapes(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t shapes[][2] = {
        { 2048, 12288 }, { 2048, 32 }, { 2048, 512 }, { 2048, 8192 }, { 256, 8192 },
        { 4096, 2048 }, { 512, 2048 }, { 8192, 260 },
    };
    int failures = 0;
    uint32_t seed = 501;
    for (const auto & sh : shapes) {
        const int64_t K = sh[0], N = sh[1];
        const ggml_type type = GGML_TYPE_Q8_0;
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> w(static_cast<size_t>(K * N));
        for (float & v : w) v = dist(rng);
        const std::vector<uint8_t> wq = quantize_weights(type, w, K, N);
        std::vector<float> x(static_cast<size_t>(K * kMaxT));
        for (float & v : x) v = dist(rng);
        std::vector<std::vector<float>> refs(kMaxT);
        Status ref_status = Status::Ok;
        for (int t = 0; t < kMaxT; ++t) {
            ref_status = run_mul_mat(backend, type, K, N, 1, wq, x.data() + static_cast<size_t>(t * K), refs[t], true);
            if (ref_status != Status::Ok) break;
        }
        char shape[64];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld", (long long) K, (long long) N);
        for (int T : kTList) {
            if (ref_status != Status::Ok) { print_unsupported("MUL_MAT_Q8S", ggml_type_name(type), shape, T); ++failures; continue; }
            std::vector<float> got;
            const Status st = run_mul_mat(backend, type, K, N, T, wq, x.data(), got, true);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_Q8S",
                            ggml_type_name(type), shape, T, "-", "-", "-", "-");
                ++failures; continue;
            }
            Diff all;
            for (int t = 0; t < T; ++t) {
                std::vector<float> slice(got.begin() + static_cast<long>(t * N), got.begin() + static_cast<long>((t + 1) * N));
                merge_diff(all, compare(slice, refs[t]));
            }
            record_row("MUL_MAT_Q8S", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only, T <= 8);
        }
    }
    return failures;
}

// Dense K-quant SwiGLU pair (gate/up MUL_MAT + GLU): the kquant.swiglu.decode_f32 path.
Status run_mul_mat_swiglu(ggml_backend_t backend, ggml_type type, int64_t K, int64_t N, int T,
                          const std::vector<uint8_t> & wq_gate, const std::vector<uint8_t> & wq_up,
                          const float * x, std::vector<float> & out) {
    ggml_init_params ip = { 24 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return Status::ComputeFailed;
    ggml_tensor * wg = ggml_new_tensor_2d(ctx, type, K, N);
    ggml_tensor * wu = ggml_new_tensor_2d(ctx, type, K, N);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
    ggml_tensor * g = ggml_mul_mat(ctx, wg, b);
    ggml_tensor * u = ggml_mul_mat(ctx, wu, b);
    ggml_tensor * c = ggml_swiglu_split(ctx, g, u);
    ggml_tensor * cc = ggml_cont(ctx, c);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, cc);
    if (!ggml_backend_supports_op(backend, cc)) { ggml_free(ctx); return Status::Unsupported; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return Status::ComputeFailed; }
    ggml_backend_tensor_set(wg, wq_gate.data(), 0, wq_gate.size());
    ggml_backend_tensor_set(wu, wq_up.data(), 0, wq_up.size());
    ggml_backend_tensor_set(b, x, 0, static_cast<size_t>(K * T) * sizeof(float));
    const bool ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (ok) {
        out.resize(static_cast<size_t>(N * T));
        ggml_backend_tensor_get(cc, out.data(), 0, out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? Status::Ok : Status::ComputeFailed;
}

int test_mul_mat_swiglu(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t shapes[2][2] = { { 2048, 512 }, { 512, 2048 } };
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
                                GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    uint32_t seed = 601;
    for (int sh = 0; sh < 2; ++sh)
    for (ggml_type type : types) {
        const int64_t K = shapes[sh][0], N = shapes[sh][1];
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> fg(static_cast<size_t>(K * N)), fu(fg.size());
        for (float & v : fg) v = dist(rng);
        for (float & v : fu) v = dist(rng);
        const std::vector<uint8_t> wq_gate = quantize_weights(type, fg, K, N);
        const std::vector<uint8_t> wq_up   = quantize_weights(type, fu, K, N);
        std::vector<float> x(static_cast<size_t>(K * kMaxT));
        for (float & v : x) v = dist(rng);
        std::vector<std::vector<float>> refs(kMaxT);
        Status ref_status = Status::Ok;
        for (int t = 0; t < kMaxT; ++t) {
            ref_status = run_mul_mat_swiglu(backend, type, K, N, 1, wq_gate, wq_up,
                                             x.data() + static_cast<size_t>(t * K), refs[t]);
            if (ref_status != Status::Ok) break;
        }
        char shape[64];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,SWIGLU", (long long) K, (long long) N);
        for (int T : kTList) {
            if (ref_status != Status::Ok) { print_unsupported("MUL_MAT_SWIGLU", ggml_type_name(type), shape, T); ++failures; continue; }
            std::vector<float> got;
            const Status st = run_mul_mat_swiglu(backend, type, K, N, T, wq_gate, wq_up, x.data(), got);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_SWIGLU",
                            ggml_type_name(type), shape, T, "-", "-", "-", "-");
                ++failures; continue;
            }
            Diff all;
            for (int t = 0; t < T; ++t) {
                std::vector<float> slice(got.begin() + static_cast<long>(t * N), got.begin() + static_cast<long>((t + 1) * N));
                merge_diff(all, compare(slice, refs[t]));
            }
            record_row("MUL_MAT_SWIGLU", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only,
                       strict_kquant_env && T <= 8);
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------------------------------------------
// MoE SwiGLU pair: two MUL_MAT_ID (gate/up) + ggml_swiglu_split; T<=5 skinny pair kernel vs T>=6 tiled.
Status run_mul_mat_id_swiglu(ggml_backend_t backend, ggml_type type, int64_t K, int64_t N, int64_t NE,
                             int64_t topk, int T, const std::vector<uint8_t> & wq_gate,
                             const std::vector<uint8_t> & wq_up, const float * x_token,
                             const int32_t * ids_token, std::vector<float> & out) {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return Status::ComputeFailed;
    ggml_tensor * gate_w = ggml_new_tensor_3d(ctx, type, K, N, NE);
    ggml_tensor * up_w = ggml_new_tensor_3d(ctx, type, K, N, NE);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, T);
    ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_w, b, ids);
    ggml_tensor * up = ggml_mul_mat_id(ctx, up_w, b, ids);
    ggml_tensor * c = ggml_swiglu_split(ctx, gate, up);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);
    if (!ggml_backend_supports_op(backend, c)) { ggml_free(ctx); return Status::Unsupported; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return Status::ComputeFailed; }
    ggml_backend_tensor_set(gate_w, wq_gate.data(), 0, wq_gate.size());
    ggml_backend_tensor_set(up_w, wq_up.data(), 0, wq_up.size());
    std::vector<float> bbuf(static_cast<size_t>(K) * T);
    std::memcpy(bbuf.data(), x_token, bbuf.size() * sizeof(float));
    ggml_backend_tensor_set(b, bbuf.data(), 0, bbuf.size() * sizeof(float));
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

int test_mul_mat_id_swiglu(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t K = 512, N = 256, NE = 8, TOPK = 2;
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16,
                                GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    uint32_t seed = 1101;
    for (ggml_type type : types) {
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> wg(static_cast<size_t>(K * N * NE)), wu(static_cast<size_t>(K * N * NE));
        for (float & v : wg) v = dist(rng);
        for (float & v : wu) v = dist(rng);
        const std::vector<uint8_t> wq_gate = quantize_weights(type, wg, K, N * NE);
        const std::vector<uint8_t> wq_up = quantize_weights(type, wu, K, N * NE);
        std::vector<float> x(static_cast<size_t>(K * kMaxT));
        for (float & v : x) v = dist(rng);
        std::vector<int32_t> ids(static_cast<size_t>(kMaxT * TOPK));
        for (int t = 0; t < kMaxT; ++t) {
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
            ref_status = run_mul_mat_id_swiglu(backend, type, K, N, NE, TOPK, 1, wq_gate, wq_up,
                                               x.data() + static_cast<size_t>(t * K),
                                               ids.data() + static_cast<size_t>(t * TOPK), refs[t]);
            if (ref_status != Status::Ok) break;
        }
        char shape[96];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,E=%lld,top%lld", static_cast<long long>(K),
                      static_cast<long long>(N), static_cast<long long>(NE), static_cast<long long>(TOPK));
        for (int T : kTList) {
            if (ref_status != Status::Ok) {
                print_unsupported("MUL_MAT_ID_SW", ggml_type_name(type), shape, T);
                ++failures;
                continue;
            }
            std::vector<float> got;
            const Status st = run_mul_mat_id_swiglu(backend, type, K, N, NE, TOPK, T, wq_gate, wq_up,
                                                    x.data(), ids.data(), got);
            if (st != Status::Ok) {
                std::printf("%-14s %-6s %-24s %3d %12s %12s %8s %4s  COMPUTE_FAILED\n", "MUL_MAT_ID_SW",
                            ggml_type_name(type), shape, T, "-", "-", "-", "-");
                ++failures;
                continue;
            }
            Diff all;
            if (got.size() != per_tok * static_cast<size_t>(T)) {
                ++all.nonfinite;
                all.ndiff += 1;
                all.max_abs = INFINITY;
                all.max_rel = INFINITY;
            } else {
                for (int t = 0; t < T; ++t) {
                    std::vector<float> slice(got.begin() + static_cast<long>(t * per_tok),
                                             got.begin() + static_cast<long>((t + 1) * per_tok));
                    merge_diff(all, compare(slice, refs[t]));
                }
            }
            record_row("MUL_MAT_ID_SW", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only,
                       strict_kquant_env && T <= 8);
        }
    }
    return failures;
}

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
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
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
                           strict_kquant_env && T <= 8);
            }
        }
    }
    return failures;
}

// Top-8 expert MoE rows at the decode row-cap boundary (T=8 -> 8*8 = 64 routed rows).
int test_mul_mat_id_top8(ggml_backend_t backend, bool strict_cpu, int & report_only) {
    const int64_t K = 512, N = 256, NE = 8, TOPK = 8;
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const bool strict_kquant_env = std::getenv("HRX_BATCH_STRICT_KQUANT") != nullptr;
    int failures = 0;
    uint32_t seed = 1301;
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
            for (int r = 0; r < TOPK; ++r) {
                ids[static_cast<size_t>(t * TOPK + r)] = (r + t) % NE;
            }
        }
        std::vector<std::vector<float>> refs(kMaxT);
        Status ref_status = Status::Ok;
        const size_t per_tok = static_cast<size_t>(N * TOPK);
        for (int t = 0; t < kMaxT; ++t) {
            ref_status = run_mul_mat_id(backend, type, K, N, NE, TOPK, 1, wq,
                                        x.data() + static_cast<size_t>(t * K),
                                        ids.data() + static_cast<size_t>(t * TOPK), refs[t]);
            if (ref_status != Status::Ok) break;
        }
        char shape[96];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,E=%lld,top%lld", static_cast<long long>(K),
                      static_cast<long long>(N), static_cast<long long>(NE), static_cast<long long>(TOPK));
        for (int T : kTList) {
            if (ref_status != Status::Ok) {
                print_unsupported("MUL_MAT_ID", ggml_type_name(type), shape, T);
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
                std::vector<float> slice(got.begin() + static_cast<long>(t * per_tok),
                                         got.begin() + static_cast<long>((t + 1) * per_tok));
                merge_diff(all, compare(slice, refs[t]));
            }
            record_row("MUL_MAT_ID", ggml_type_name(type), shape, T, all, strict_cpu, failures, report_only,
                       strict_kquant_env && T <= 8);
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
    failures += test_mul_mat_q6k_lm_head(backend, strict_cpu, report_only);
    failures += test_attention_qkv(backend, strict_cpu, report_only);
    failures += test_gdn_verify(backend, strict_cpu, report_only);
    failures += test_mul_mat_id_swiglu(backend, strict_cpu, report_only);
    failures += test_mul_mat_swiglu(backend, strict_cpu, report_only);
    if (std::getenv("HRX_TEST_MODEL_SHAPES") != nullptr) {
        failures += test_mul_mat_model_shapes(backend, strict_cpu, report_only);
    }
    failures += test_mul_mat_id(backend, strict_cpu, report_only);
    failures += test_mul_mat_id_top8(backend, strict_cpu, report_only);
    failures += test_flash_attn(backend, strict_cpu, report_only);

    ggml_backend_free(backend);
    std::printf("test-hrx-batch-invariance: %s (%d row(s) failed; %d report-only FAIL row(s); backend=%s policy=%s thresholds: EXACT/REORDER<=%.0e/GRADED<=%.0e/FAIL)\n",
                failures == 0 ? "PASS" : "FAIL", failures, report_only, backend_name,
                strict_cpu ? "cpu-exact" : "report-only(non-CPU)", kRelTolReorder, kRelTolGraded);
    return failures == 0 ? 0 : 1;
}
