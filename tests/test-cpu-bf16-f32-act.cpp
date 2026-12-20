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
//
// engine#3847 (owner decision 12-20): GGML_CPU_BF16_ACT_F32 -- BF16 MUL_MAT / MUL_MAT_ID on the
// CPU keep F32 activations ("method B": a BF16 GGUF read this way is an F32-activation CPU
// reference without a whole-F32 checkpoint).
//
// The test goes through the public backend API only (ggml_backend_load_all +
// ggml_backend_init_by_type(CPU)): a Windows build may ship the CPU backend as DL variants with no
// linkable ggml-cpu library, so no ggml-cpu symbol is referenced from here.
//
//   * the default CPU path (variable unset, this process): MUL_MAT (k=256 and k=1500, the latter
//     crossing the 1024-element vec_dot chunk) and MUL_MAT_ID equal the reference with the
//     activations rounded to BF16, and differ from the F32-activation reference (~2e-4);
//   * a child with GGML_CPU_BF16_ACT_F32=1: the same three computations equal the F32-activation
//     reference to F32 accumulation precision;
//   * a child with GGML_CPU_BF16_ACT_F32=0: the explicit-off spelling keeps the default path
//     (the variable is off only when unset, empty or "0").

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

int g_fail = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);   // round to nearest, ties to even
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// weight exact in BF16, activation with bits below the BF16 significand
float weight_value(int64_t i) { return 0.5f + float(i % 29) * 0.0625f; }
float act_value(int64_t i)    { return 1.0f + float(i % 13) * 0.000732421875f; }

double max_rel_diff(const std::vector<float> & got, const std::vector<double> & ref) {
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs(double(got[i]) - ref[i]);
        worst = std::max(worst, d / std::max(1e-30, std::fabs(ref[i])));
    }
    return worst;
}

ggml_backend_t cpu_backend() {
    ggml_backend_load_all();
    ggml_backend_t b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    return b;
}

struct MulMat {
    std::vector<float> out;       // [m, n]
    std::vector<double> ref_f32;  // F32 activations
    std::vector<double> ref_bf16; // BF16-rounded activations (the default path)
};

MulMat run_mul_mat(int64_t k, int64_t m, int64_t n) {
    std::vector<uint16_t> w(static_cast<size_t>(m * k));
    for (int64_t r = 0; r < m; ++r)
        for (int64_t i = 0; i < k; ++i) w[size_t(r * k + i)] = bf16_bits(weight_value(r * 31 + i));
    std::vector<float> x(static_cast<size_t>(n * k));
    for (int64_t c = 0; c < n; ++c)
        for (int64_t i = 0; i < k; ++i) x[size_t(c * k + i)] = act_value(c * 17 + i);

    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, k, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * out = ggml_mul_mat(ctx, a, b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_t backend = cpu_backend();
    check(backend != nullptr, "host has a CPU backend");
    if (backend == nullptr) { ggml_free(ctx); return MulMat{}; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(a, w.data(), 0, w.size() * sizeof(uint16_t));
    ggml_backend_tensor_set(b, x.data(), 0, x.size() * sizeof(float));
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    check(st == GGML_STATUS_SUCCESS, "MUL_MAT graph computes on the CPU backend");
    MulMat r;
    r.out.resize(size_t(m * n));
    ggml_backend_tensor_get(out, r.out.data(), 0, r.out.size() * sizeof(float));
    // out data order: element (row, col) at row + m*col (ne0 = m runs fastest)
    for (int64_t col = 0; col < n; ++col) {
        for (int64_t row = 0; row < m; ++row) {
            double s32 = 0.0, s16 = 0.0;
            for (int64_t i = 0; i < k; ++i) {
                const double aw = double(bf16_to_f32(w[size_t(row * k + i)]));
                const float xv = x[size_t(col * k + i)];
                s32 += aw * double(xv);
                s16 += aw * double(bf16_to_f32(bf16_bits(xv)));
            }
            r.ref_f32.push_back(s32);
            r.ref_bf16.push_back(s16);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return r;
}

struct MulMatId {
    std::vector<float> out;       // [rows, n_used=1, n_tokens]
    std::vector<double> ref_f32;
    std::vector<double> ref_bf16;
};

MulMatId run_mul_mat_id() {
    const int64_t k = 64, rows = 4, n_experts = 3, n_tokens = 3;
    const int32_t ids_val[n_tokens] = { 2, 0, 1 };
    std::vector<uint16_t> w(static_cast<size_t>(rows * n_experts * k));
    for (int64_t e = 0; e < n_experts; ++e)
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t i = 0; i < k; ++i)
                w[size_t(i + k * (r + rows * e))] = bf16_bits(weight_value(e * 53 + r * 19 + i));
    std::vector<float> x(static_cast<size_t>(k * n_tokens));
    for (int64_t t = 0; t < n_tokens; ++t)
        for (int64_t i = 0; i < k; ++i) x[size_t(i + k * t)] = act_value(t * 23 + i);

    ggml_init_params ip = { 24 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * as = ggml_new_tensor_3d(ctx, GGML_TYPE_BF16, k, rows, n_experts);
    ggml_tensor * b  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, 1, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, n_tokens);
    ggml_tensor * out = ggml_mul_mat_id(ctx, as, b, ids);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_t backend = cpu_backend();
    check(backend != nullptr, "host has a CPU backend");
    if (backend == nullptr) { ggml_free(ctx); return MulMatId{}; }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(as, w.data(), 0, w.size() * sizeof(uint16_t));
    ggml_backend_tensor_set(b, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(ids, ids_val, 0, sizeof(ids_val));
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    check(st == GGML_STATUS_SUCCESS, "MUL_MAT_ID graph computes on the CPU backend");
    MulMatId r;
    r.out.resize(size_t(rows * n_tokens));
    ggml_backend_tensor_get(out, r.out.data(), 0, r.out.size() * sizeof(float));
    for (int64_t t = 0; t < n_tokens; ++t) {
        const int64_t e = ids_val[t];
        for (int64_t row = 0; row < rows; ++row) {
            double s32 = 0.0, s16 = 0.0;
            for (int64_t i = 0; i < k; ++i) {
                const double aw = double(bf16_to_f32(w[size_t(i + k * (row + rows * e))]));
                const float xv = x[size_t(i + k * t)];
                s32 += aw * double(xv);
                s16 += aw * double(bf16_to_f32(bf16_bits(xv)));
            }
            r.ref_f32.push_back(s32);
            r.ref_bf16.push_back(s16);
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return r;
}

// --- the arms ---------------------------------------------------------------

// GGML_CPU_BF16_ACT_F32=1 child: the three computations match the F32-activation reference
void arm_flag_on() {
    const MulMat mm = run_mul_mat(256, 4, 3);
    std::printf("flag=1: MUL_MAT(k=256)  vs f32 %.3g, vs bf16 %.3g\n", max_rel_diff(mm.out, mm.ref_f32), max_rel_diff(mm.out, mm.ref_bf16));
    check(max_rel_diff(mm.out, mm.ref_f32) <= 1e-5, "flag=1: MUL_MAT(k=256) equals the F32-activation reference");
    const MulMat mk = run_mul_mat(1500, 2, 2);
    std::printf("flag=1: MUL_MAT(k=1500) vs f32 %.3g, vs bf16 %.3g\n", max_rel_diff(mk.out, mk.ref_f32), max_rel_diff(mk.out, mk.ref_bf16));
    check(max_rel_diff(mk.out, mk.ref_f32) <= 1e-4, "flag=1: MUL_MAT(k=1500, across the 1024-chunk) equals the F32-activation reference");
    const MulMatId mi = run_mul_mat_id();
    std::printf("flag=1: MUL_MAT_ID        vs f32 %.3g, vs bf16 %.3g\n", max_rel_diff(mi.out, mi.ref_f32), max_rel_diff(mi.out, mi.ref_bf16));
    check(max_rel_diff(mi.out, mi.ref_f32) <= 1e-5, "flag=1: MUL_MAT_ID equals the F32-activation reference");
}

// default arm (unset, or explicitly "0"): the activations round to BF16
void arm_default(const char * tag) {
    const MulMat mm = run_mul_mat(256, 4, 3);
    std::printf("%s: MUL_MAT(k=256)  vs bf16 %.3g, vs f32 %.3g\n", tag, max_rel_diff(mm.out, mm.ref_bf16), max_rel_diff(mm.out, mm.ref_f32));
    check(max_rel_diff(mm.out, mm.ref_bf16) <= 1e-5, "default: MUL_MAT(k=256) equals the BF16-activation reference");
    check(max_rel_diff(mm.out, mm.ref_f32) > 1e-4, "default: MUL_MAT(k=256) differs from the F32-activation reference");
    const MulMat mk = run_mul_mat(1500, 2, 2);
    std::printf("%s: MUL_MAT(k=1500) vs bf16 %.3g, vs f32 %.3g\n", tag, max_rel_diff(mk.out, mk.ref_bf16), max_rel_diff(mk.out, mk.ref_f32));
    check(max_rel_diff(mk.out, mk.ref_bf16) <= 1e-4, "default: MUL_MAT(k=1500) equals the BF16-activation reference");
    check(max_rel_diff(mk.out, mk.ref_f32) > 1e-4, "default: MUL_MAT(k=1500) differs from the F32-activation reference");
    const MulMatId mi = run_mul_mat_id();
    std::printf("%s: MUL_MAT_ID        vs bf16 %.3g, vs f32 %.3g\n", tag, max_rel_diff(mi.out, mi.ref_bf16), max_rel_diff(mi.out, mi.ref_f32));
    check(max_rel_diff(mi.out, mi.ref_bf16) <= 1e-5, "default: MUL_MAT_ID equals the BF16-activation reference");
    check(max_rel_diff(mi.out, mi.ref_f32) > 1e-4, "default: MUL_MAT_ID differs from the F32-activation reference");
}

} // namespace

int main() {
    fflush(stdout);
#if defined(_WIN32)
    std::printf("test-cpu-bf16-f32-act: the env-child arms are skipped on Windows (needs fork); the default-path arm runs\n");
#else
    // fork first: the variable is read once per process, so a child must not inherit a parent that
    // already initialised the CPU tables. One child with =1 (the F32-activation path) and one with
    // =0 (explicit off, keeps the default path).
    for (const char * val : { "1", "0" }) {
        const pid_t pid = fork();
        if (pid == 0) {
            setenv("GGML_CPU_BF16_ACT_F32", val, 1);
            if (strcmp(val, "1") == 0) {
                arm_flag_on();
            } else {
                arm_default("flag=0");
            }
            fflush(stdout);
            _exit(g_fail == 0 ? 0 : 1);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        check(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              strcmp(val, "1") == 0 ? "flag=1 child passes" : "flag=0 child passes");
    }
#endif
    // default: the variable unset (or empty) keeps the BF16-activation path
#if defined(_WIN32)
    _putenv_s("GGML_CPU_BF16_ACT_F32", "");
#else
    unsetenv("GGML_CPU_BF16_ACT_F32");
#endif
    arm_default("default");

    if (g_fail != 0) {
        std::printf("FAILED: %d\n", g_fail);
        return 1;
    }
    std::printf("test-cpu-bf16-f32-act: ok\n");
    return 0;
}
