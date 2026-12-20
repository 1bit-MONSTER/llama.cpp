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

// Batched F16-weight MUL_MAT with GQA broadcast planes and a permuted (strided) K weight — engine#4644 (nemotron_h,
// Nemotron-Labs-Cascade-3-30B-A3B).  The attention graph of nemotron_h has two 3-D batched F16-weight matmuls:
//   kqv: weight f16 [K=256, M=128, n_head_kv=2]  x  activation f32 [256, 20, n_head=32]  -> f32 [128, 20, 32]
//   kq : weight f16 [K=128, M=256, n_head_kv=2] (the K cache permuted view: [128,2,256] -> permute -> nb1=512, nb2=256)
//        x  activation f32 [128, 20, 32]  -> f32 [256, 20, 32]
// The weight planes (2) divide the activation planes (32): ggml broadcasts by division (i02 = i12 / (ne12/ne02)).
// Both graphs must be planned on HRX (one wmma batched dispatch per plane, the strided weight packed once) and match
// the CPU (normalized MSE, as test-backend-ops).  Controls: a shared single-plane weight and an exactly paired
// two-plane weight keep their routes.

#include "dispatch/dispatch-scheduler.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "graph/graph.h"
#include "kernel-corpus/kernel-corpus.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define REQUIRE(condition)                                                                           \
    do {                                                                                             \
        if (!(condition)) {                                                                          \
            std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (false)

static constexpr double kMaxNmse = 5e-4;

static std::string kernel_name_for_id(uint64_t kernel_id) {
    const ggml::hrx::KernelResolveResult resolved =
        ggml::hrx::resolve_kernel_definition(ggml::hrx::get_qwen_kernel_corpus(), "gfx1151", kernel_id);
    REQUIRE(resolved.found());
    return ggml::hrx::kernel_definition_name(*resolved.definition);
}

// The HRX kernels planned for the graph, or "" when HRX does not take it.
static std::string hrx_plan(ggml_cgraph * graph) {
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler           scheduler;
    ggml::hrx::DispatchScheduleDiagnostics diagnostics;
    if (!scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics) || !scheduler.plan().valid()) {
        return "";
    }
    std::string names;
    for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
        names += (names.empty() ? "" : "+") + kernel_name_for_id(dispatch.kernel.kernel_id);
    }
    return names;
}

struct Case {
    const char * name;
    int64_t      k;              // input size (the weight's ne0)
    int64_t      m;              // output size (the weight's ne1)
    int64_t      tokens;         // activation rows
    int64_t      planes;         // activation planes (n_head)
    int64_t      weight_planes;  // weight planes (n_head_kv)
    bool         strided;        // weight is a permuted view [k, weight_planes, n_kv] -> [k, n_kv, weight_planes]
};

static double nmse(const std::vector<float> & got, const std::vector<float> & expected) {
    double err = 0.0;
    double ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double diff = static_cast<double>(got[i]) - expected[i];
        err += diff * diff;
        ref += static_cast<double>(expected[i]) * expected[i];
    }
    return ref > 0.0 ? err / ref : err;
}

// Runs the case on a backend; with plan != nullptr it must be admitted by HRX, and *plan names the kernels.
static bool run(ggml_backend_t backend, const Case & c, uint32_t seed, std::vector<float> & result, std::string * plan) {
    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);

    const int64_t n_kv = c.m;   // for the strided (K^T) case the second dim is the sequence length
    const size_t  w_elems = static_cast<size_t>(c.k * c.m * c.weight_planes);
    std::vector<uint16_t> w_f16(w_elems);
    for (size_t i = 0; i < w_elems; ++i) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(uniform(rng));
        w_f16[i] = h;
    }
    std::vector<float> x(static_cast<size_t>(c.k * c.tokens * c.planes));
    for (float & v : x) {
        v = uniform(rng);
    }

    ggml_init_params params = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx    = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * weights = nullptr;
    if (c.strided) {
        ggml_tensor * raw = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.k, c.weight_planes, n_kv);
        // [k, head, n_kv] -> [k, n_kv, head]: the cache's permuted view (nb1 = head*nb1, nb2 = nb1)
        weights = ggml_permute(ctx, raw, 0, 2, 1, 3);
    } else {
        weights = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.k, c.m, c.weight_planes);
    }
    ggml_tensor * x_t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.k, c.tokens, c.planes);
    ggml_tensor * out = ggml_mul_mat(ctx, weights, x_t);
    REQUIRE(out->ne[0] == c.m && out->ne[1] == c.tokens && out->ne[2] == c.planes);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    if (plan != nullptr) {
        REQUIRE(ggml_backend_supports_op(backend, out));
        *plan = hrx_plan(graph);
        if (plan->empty()) {
            ggml_free(ctx);
            return false;
        }
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    if (c.strided) {
        ggml_tensor * raw = weights->src[0];
        ggml_backend_tensor_set(raw, w_f16.data(), 0, w_f16.size() * sizeof(uint16_t));
    } else {
        ggml_backend_tensor_set(weights, w_f16.data(), 0, w_f16.size() * sizeof(uint16_t));
    }
    ggml_backend_tensor_set(x_t, x.data(), 0, x.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    result.resize(static_cast<size_t>(ggml_nelements(out)));
    ggml_backend_tensor_get(out, result.data(), 0, result.size() * sizeof(float));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return true;
}

int main() {
    ggml_backend_dev_t device = ggml_backend_dev_by_name("HRX0");
    if (device == nullptr) {
        ggml_backend_load_all();
        device = ggml_backend_dev_by_name("HRX0");
    }
    if (device == nullptr) {
        std::printf("test skipped: no device available\n");
        // ctest 4.2.3: SKIP_RETURN_CODE wins over FAIL_REGULAR_EXPRESSION, and a skipped row is green for a required
        // check, so a missing device is a failure here.
        return 1;
    }
    ggml_backend_t hrx = ggml_backend_dev_init(device, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    REQUIRE(hrx != nullptr && cpu != nullptr);

    const std::vector<Case> cases = {
        // kqv: V [K=256, M=128] over n_head_kv=2 broadcast into n_head=32 query heads, 20 tokens
        { "kqv-broadcast", 256, 128, 20, 32, 2, false },
        // kq: K^T [K=128, M=256] the same broadcast, weight a permuted cache view (nb1 = 512, nb2 = 256)
        { "kq-broadcast-strided", 128, 256, 20, 32, 2, true },
        // control: one weight plane shared by every activation plane (the existing broadcast-by-1 route)
        { "shared-plane", 256, 128, 20, 4, 1, false },
        // control: exactly paired planes (the existing batched route)
        { "paired-planes", 256, 128, 20, 2, 2, false },
        // paired planes on a permuted (strided) weight: the packed transient's plane stride must be used for the
        // plane offset, not the view's nb[2] (test-backend-ops MUL_MAT m_v=5120/16: binding range overflow)
        { "paired-strided", 128, 256, 20, 2, 2, true },
    };

    int      failures = 0;
    uint32_t seed     = 1;
    for (const Case & c : cases) {
        std::string        plan;
        std::vector<float> got;
        std::vector<float> expected;
        if (!run(hrx, c, seed, got, &plan)) {
            std::printf("%-22s k=%lld m=%lld tokens=%lld planes=%lld wplanes=%lld  NOT ADMITTED by HRX\n", c.name,
                        (long long) c.k, (long long) c.m, (long long) c.tokens, (long long) c.planes,
                        (long long) c.weight_planes);
            ++failures;
            ++seed;
            continue;
        }
        REQUIRE(run(cpu, c, seed, expected, nullptr));
        ++seed;
        const double e       = nmse(got, expected);
        const bool   has_wmma = plan.find("ggml_mul_mat_f32_f32_wmma") != std::string::npos;
        const bool   ok      = e <= kMaxNmse && has_wmma;
        std::printf("%-22s k=%lld m=%lld tokens=%lld planes=%lld wplanes=%lld  %-48s nmse=%.3g %s\n", c.name,
                    (long long) c.k, (long long) c.m, (long long) c.tokens, (long long) c.planes,
                    (long long) c.weight_planes, plan.c_str(), e, ok ? "OK" : "FAIL");
        failures += ok ? 0 : 1;
    }
    ggml_backend_free(cpu);
    ggml_backend_free(hrx);
    std::printf("test-hrx-batched-broadcast: %zu cases, %d failures\n", cases.size(), failures);
    REQUIRE(failures == 0);
    return 0;
}
