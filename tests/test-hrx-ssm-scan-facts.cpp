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
// Device-free arms for the in-tree Loom SSM_SCAN admission (ssm-scan-support.h) and the K op-param
// equivalence that keys the command-plan cache. A shape the kernel cannot run must be declined here so
// device_supports_op leaves it on the CPU instead of placing it on HRX with no dispatch.

#include "dispatch/dispatch-scheduler.h"
#include "dispatch_registration/llm/ssm-scan-support.h"
#include "graph/graph.h"
#include "graph/op-params.h"
#include "kernel-corpus/kernel-corpus.h"
#include "ggml.h"

#include <cstdio>
#include <string>
#include <cstdlib>

static int g_failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++g_failures;                                                                         \
        }                                                                                          \
    } while (false)

static ggml::hrx::ssm_scan_facts base_facts() {
    ggml::hrx::ssm_scan_facts f;
    f.all_f32        = true;
    f.s_contiguous   = true;
    f.dt_contiguous  = true;
    f.a_contiguous   = true;
    f.x_inner_ok     = true;
    f.b_inner_ok     = true;
    f.c_inner_ok     = true;
    f.b_c_same_shape = true;
    f.xbc_strides_ok = true;
    f.ids_ok         = true;
    f.shapes_ok      = true;
    f.output_ok      = true;
    f.extents_ok     = true;
    f.d_state        = 128;
    f.head_dim       = 64;
    f.n_head         = 64;
    f.n_group        = 8;
    f.n_tok          = 2;
    f.n_seqs         = 1;
    f.state_slots    = 4;
    f.k_planes       = 4;
    f.a_ne0          = 1;
    f.x_tok          = 6144;
    f.x_seq          = 6144 * 2;
    f.b_tok          = 6144;
    f.b_seq          = 6144 * 2;
    f.c_tok          = 6144;
    f.c_seq          = 6144 * 2;
    return f;
}

int main() {
    using ggml::hrx::ssm_scan_facts_supported;
    CHECK(ssm_scan_facts_supported(base_facts()));

    auto reject = [&](const char * name, void (*mutate)(ggml::hrx::ssm_scan_facts &)) {
        ggml::hrx::ssm_scan_facts f = base_facts();
        mutate(f);
        if (ssm_scan_facts_supported(f)) {
            std::fprintf(stderr, "expected rejection for %s\n", name);
            ++g_failures;
        }
    };

    reject("s not f32", [](ggml::hrx::ssm_scan_facts & f) { f.all_f32 = false; });
    reject("s not contiguous", [](ggml::hrx::ssm_scan_facts & f) { f.s_contiguous = false; });
    reject("dt not contiguous", [](ggml::hrx::ssm_scan_facts & f) { f.dt_contiguous = false; });
    reject("A not contiguous", [](ggml::hrx::ssm_scan_facts & f) { f.a_contiguous = false; });
    reject("x inner", [](ggml::hrx::ssm_scan_facts & f) { f.x_inner_ok = false; });
    reject("B inner", [](ggml::hrx::ssm_scan_facts & f) { f.b_inner_ok = false; });
    reject("C inner", [](ggml::hrx::ssm_scan_facts & f) { f.c_inner_ok = false; });
    reject("B/C shape", [](ggml::hrx::ssm_scan_facts & f) { f.b_c_same_shape = false; });
    reject("xbc strides", [](ggml::hrx::ssm_scan_facts & f) { f.xbc_strides_ok = false; });
    reject("ids", [](ggml::hrx::ssm_scan_facts & f) { f.ids_ok = false; });
    reject("shapes", [](ggml::hrx::ssm_scan_facts & f) { f.shapes_ok = false; });
    reject("output", [](ggml::hrx::ssm_scan_facts & f) { f.output_ok = false; });
    reject("extents", [](ggml::hrx::ssm_scan_facts & f) { f.extents_ok = false; });
    reject("d_state 16", [](ggml::hrx::ssm_scan_facts & f) { f.d_state = 16; });
    reject("d_state 48", [](ggml::hrx::ssm_scan_facts & f) { f.d_state = 48; });
    reject("d_state 288", [](ggml::hrx::ssm_scan_facts & f) { f.d_state = 288; });
    reject("head_dim 0", [](ggml::hrx::ssm_scan_facts & f) { f.head_dim = 0; });
    reject("head_dim too wide", [](ggml::hrx::ssm_scan_facts & f) { f.head_dim = 1024; });
    reject("n_head 0", [](ggml::hrx::ssm_scan_facts & f) { f.n_head = 0; });
    reject("n_group 0", [](ggml::hrx::ssm_scan_facts & f) { f.n_group = 0; });
    reject("n_head not multiple of n_group", [](ggml::hrx::ssm_scan_facts & f) { f.n_group = 7; });
    reject("n_tok 0", [](ggml::hrx::ssm_scan_facts & f) { f.n_tok = 0; });
    reject("n_seqs 0", [](ggml::hrx::ssm_scan_facts & f) { f.n_seqs = 0; });
    reject("state slots 0", [](ggml::hrx::ssm_scan_facts & f) { f.state_slots = 0; });
    reject("k 0", [](ggml::hrx::ssm_scan_facts & f) { f.k_planes = 0; });
    reject("A width neither 1 nor d_state", [](ggml::hrx::ssm_scan_facts & f) { f.a_ne0 = 64; });
    reject("mamba1 K>1", [](ggml::hrx::ssm_scan_facts & f) { f.a_ne0 = 128; f.k_planes = 2; });
    reject("x_tok range", [](ggml::hrx::ssm_scan_facts & f) { f.x_tok = 134217728; });
    reject("output extent", [](ggml::hrx::ssm_scan_facts & f) {
        f.d_state = 128;
        f.head_dim = 1023;
        f.n_head = 64;
        f.n_group = 8;
        f.n_tok = 4096;
        f.n_seqs = 1;
        f.k_planes = 4;
    });

    // mamba1 K=1 is accepted; scalar A with K=1 is accepted; d_state 32/256 are accepted.
    {
        ggml::hrx::ssm_scan_facts f = base_facts();
        f.a_ne0 = 128;
        f.k_planes = 1;
        CHECK(ssm_scan_facts_supported(f));
    }
    {
        ggml::hrx::ssm_scan_facts f = base_facts();
        f.k_planes = 1;
        CHECK(ssm_scan_facts_supported(f));
    }
    for (int64_t ds : { int64_t{32}, int64_t{256} }) {
        ggml::hrx::ssm_scan_facts f = base_facts();
        f.d_state = ds;
        CHECK(ssm_scan_facts_supported(f));
    }

    // The program cache key must distinguish K=1 from K=4 for the same op.
    using namespace ggml::hrx;
    OpParams k1 = SsmScanParams{ 1 };
    OpParams k4 = SsmScanParams{ 4 };
    CHECK(op_params_equivalent(GGML_OP_SSM_SCAN, k1, k1));
    CHECK(!op_params_equivalent(GGML_OP_SSM_SCAN, k1, k4));
    CHECK(!op_params_equivalent(GGML_OP_SSM_SCAN, k1, OpParams{ std::monostate{} }));

    // Host scheduling arm: the MTP conv-state slot order chain (arange -> scale_bias -> cast_i32) must
    // plan the in-tree Loom ARANGE and cast kernels without a device.
    {
        ggml_init_params ip = {};
        ip.mem_size = 4 * 1024 * 1024;
        ip.no_alloc = true;
        ggml_context * ctx = ggml_init(ip);
        CHECK(ctx != nullptr);
        if (ctx != nullptr) {
            ggml_tensor * arange = ggml_arange(ctx, 0.0f, 4.0f, 1.0f);
            ggml_tensor * scaled = ggml_scale_bias(ctx, arange, -1.0f, 3.0f);
            ggml_tensor * cast = ggml_cast(ctx, scaled, GGML_TYPE_I32);
            ggml_cgraph * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, cast);
            ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
            CHECK(imported.valid());
            ggml::hrx::DispatchScheduler scheduler;
            ggml::hrx::DispatchScheduleDiagnostics diagnostics;
            const bool ok = imported.valid() &&
                            scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics);
            if (!ok) {
                for (const std::string & error : scheduler.plan().status.errors()) {
                    std::fprintf(stderr, "schedule error: %s\n", error.c_str());
                }
                std::fprintf(stderr, "unsupported: %s\n", diagnostics.unsupported_message.c_str());
            }
            CHECK(ok);
            if (ok) {
                bool saw_arange = false;
                bool saw_cast = false;
                for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
                    const ggml::hrx::KernelResolveResult resolved = ggml::hrx::resolve_kernel_definition(
                        ggml::hrx::get_qwen_kernel_corpus(), "gfx1151", dispatch.kernel.kernel_id);
                    CHECK(resolved.found());
                    if (resolved.found()) {
                        const std::string name = ggml::hrx::kernel_definition_name(*resolved.definition);
                        saw_arange = saw_arange || name == "loom_libs:ggml_arange_f32";
                        saw_cast = saw_cast || name == "loom_libs:ggml_cast_f32_i32";
                    }
                }
                CHECK(saw_arange);
                CHECK(saw_cast);
            }
            ggml_free(ctx);
        }
    }

    // Host scheduling arm: the 4-D SET_ROWS conv-slot write must plan the in-tree kernel without a device.
    {
        ggml_init_params ip = {};
        ip.mem_size = 8 * 1024 * 1024;
        ip.no_alloc = true;
        ggml_context * ctx = ggml_init(ip);
        CHECK(ctx != nullptr);
        if (ctx != nullptr) {
            constexpr int64_t n_cols = 3, kw = 2, chan = 4, k_pl = 4;
            constexpr int64_t row_size = n_cols * chan * sizeof(float);
            ggml_tensor * conv_x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_cols + kw, chan, 1);
            ggml_tensor * state  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cols * chan, k_pl);
            ggml_tensor * windows = ggml_view_4d(ctx, conv_x, n_cols, kw, chan, 1, sizeof(float), conv_x->nb[1],
                                                 conv_x->nb[2], ggml_row_size(GGML_TYPE_F32, 1));
            ggml_tensor * slots = ggml_view_4d(ctx, state, n_cols, k_pl, chan, 1, row_size,
                                               ggml_row_size(GGML_TYPE_F32, n_cols), row_size, 0);
            ggml_tensor * order = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, kw);
            ggml_tensor * out = ggml_set_rows(ctx, slots, windows, order);
            ggml_cgraph * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, out);
            ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
            CHECK(imported.valid());
            ggml::hrx::DispatchScheduler scheduler;
            ggml::hrx::DispatchScheduleDiagnostics diagnostics;
            const bool ok = imported.valid() && scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics);
            if (!ok) {
                for (const std::string & error : scheduler.plan().status.errors()) {
                    std::fprintf(stderr, "set_rows schedule error: %s\n", error.c_str());
                }
                std::fprintf(stderr, "set_rows unsupported: %s\n", diagnostics.unsupported_message.c_str());
            }
            CHECK(ok);
            if (ok) {
                bool saw_kernel = false;
                for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
                    const ggml::hrx::KernelResolveResult resolved = ggml::hrx::resolve_kernel_definition(
                        ggml::hrx::get_qwen_kernel_corpus(), "gfx1151", dispatch.kernel.kernel_id);
                    if (resolved.found() &&
                        ggml::hrx::kernel_definition_name(*resolved.definition) == "loom_libs:ggml_set_rows_4d_f32") {
                        saw_kernel = true;
                    }
                }
                CHECK(saw_kernel);
            }
            ggml_free(ctx);
        }
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "test-hrx-ssm-scan-facts: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-hrx-ssm-scan-facts: OK\n");
    return 0;
}
