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
#include "ssm-scan-state-copy-claim.h"
#include "kernel-corpus/kernel-corpus.h"
#include "ggml.h"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>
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

    // Matcher-path arms (not only the facts predicate): schedule graphs through the real DispatchScheduler.
    {
        auto schedule = [](ggml_cgraph * graph, std::vector<std::string> & names) -> bool {
            ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
            if (!imported.valid()) {
                return false;
            }
            ggml::hrx::DispatchScheduler scheduler;
            ggml::hrx::DispatchScheduleDiagnostics diagnostics;
            if (!scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics)) {
                return false;
            }
            for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
                const ggml::hrx::KernelResolveResult resolved = ggml::hrx::resolve_kernel_definition(
                    ggml::hrx::get_qwen_kernel_corpus(), "gfx1151", dispatch.kernel.kernel_id);
                if (resolved.found()) {
                    names.push_back(ggml::hrx::kernel_definition_name(*resolved.definition));
                }
            }
            return true;
        };
        auto has = [](const std::vector<std::string> & names, const char * name) {
            for (const std::string & value : names) {
                if (value == name) {
                    return true;
                }
            }
            return false;
        };

        // Valid K=4 SSM_SCAN schedules the Loom kernel; d_state 16 K=4 is outside its grid, so scheduling
        // must fail instead of claiming it.
        auto ssm_schedule = [&](int64_t d_state, int64_t k_planes) {
            ggml_init_params ip = {};
            ip.mem_size = 8 * 1024 * 1024;
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            CHECK(ctx != nullptr);
            std::vector<std::string> names;
            bool ok = false;
            if (ctx != nullptr) {
                constexpr int64_t head_dim = 4, n_head = 2, n_group = 1, n_tok = 2, n_seqs = 1;
                ggml_tensor * s_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_state * head_dim * n_head * 2);
                ggml_tensor * s = ggml_view_4d(ctx, s_all, d_state, head_dim, n_head, 2, d_state * sizeof(float),
                                               d_state * head_dim * sizeof(float),
                                               d_state * head_dim * n_head * sizeof(float), 0);
                ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_tok, n_seqs);
                ggml_tensor * dt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_tok, n_seqs);
                ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
                ggml_tensor * B = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_tok, n_seqs);
                ggml_tensor * C = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_tok, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                ggml_tensor * out = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, k_planes);
                ggml_cgraph * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, out);
                ok = schedule(graph, names);
                ggml_free(ctx);
            }
            return std::make_pair(ok, names);
        };
        {
            auto [ok, names] = ssm_schedule(32, 4);
            CHECK(ok);
            CHECK(has(names, "loom_libs:llm_ssm_scan_f32"));
        }
        {
            auto [ok, names] = ssm_schedule(16, 4);
            (void) names;
            CHECK(!ok);
        }

        // SSM_SCAN state-store CPY into a gap-strided cache view (mem_size > n_seqs, the 4-slot unified-KV
        // route) schedules the strided-destination copy kernel after the Loom SSM_SCAN kernel.
        {
            ggml_init_params ip = {};
            ip.mem_size = 8 * 1024 * 1024;
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            CHECK(ctx != nullptr);
            if (ctx != nullptr) {
                constexpr int64_t d_state = 32, head_dim = 4, n_head = 2, n_group = 1, n_tok = 2, n_seqs = 1,
                                  n_written = 2, k_planes = 4, mem_size = 4;
                constexpr int64_t D = d_state * head_dim * n_head;
                const int64_t y_elems = head_dim * n_head * n_tok * n_seqs;
                ggml_tensor * s_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D * 2);
                ggml_tensor * s = ggml_view_4d(ctx, s_all, d_state, head_dim, n_head, 2, d_state * sizeof(float),
                                               d_state * head_dim * sizeof(float), D * sizeof(float), 0);
                ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_tok, n_seqs);
                ggml_tensor * dt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_tok, n_seqs);
                ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
                ggml_tensor * B = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_tok, n_seqs);
                ggml_tensor * C = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_tok, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                ggml_tensor * y = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, k_planes);
                const size_t row_bytes = D * sizeof(float);
                ggml_tensor * source = ggml_view_3d(ctx, y, D, n_seqs, n_written, row_bytes, row_bytes * n_seqs,
                                                    static_cast<size_t>(y_elems) * sizeof(float));
                ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, mem_size * k_planes);
                ggml_tensor * target = ggml_view_3d(ctx, cache, D, n_seqs, n_written, row_bytes,
                                                    static_cast<size_t>(mem_size) * row_bytes, 0);
                ggml_tensor * out = ggml_cpy(ctx, source, target);
                ggml_set_output(out);
                ggml_cgraph * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, out);
                std::vector<std::string> names;
                CHECK(schedule(graph, names));
                CHECK(has(names, "loom_libs:llm_ssm_scan_f32"));
                CHECK(has(names, "loom_libs:ggml_copy_strided_dest_f32"));
                ggml_free(ctx);
            }
        }

        // The same state-store CPY consumed by a contiguous CPY root (the test-backend-ops row) must schedule both copies.
        {
            ggml_init_params ip = {};
            ip.mem_size = 8 * 1024 * 1024;
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            CHECK(ctx != nullptr);
            if (ctx != nullptr) {
                constexpr int64_t d_state = 32, head_dim = 4, n_head = 2, n_group = 1, n_tok = 2, n_seqs = 1,
                                  n_written = 2, k_planes = 4, mem_size = 4;
                constexpr int64_t D = d_state * head_dim * n_head;
                const int64_t y_elems = head_dim * n_head * n_tok * n_seqs;
                ggml_tensor * s_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D * 2);
                ggml_tensor * s = ggml_view_4d(ctx, s_all, d_state, head_dim, n_head, 2, d_state * sizeof(float),
                                               d_state * head_dim * sizeof(float), D * sizeof(float), 0);
                ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_tok, n_seqs);
                ggml_tensor * dt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_tok, n_seqs);
                ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
                ggml_tensor * B = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_tok, n_seqs);
                ggml_tensor * C = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_tok, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                ggml_tensor * y = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, k_planes);
                const size_t row_bytes = D * sizeof(float);
                ggml_tensor * source = ggml_view_3d(ctx, y, D, n_seqs, n_written, row_bytes, row_bytes * n_seqs,
                                                    static_cast<size_t>(y_elems) * sizeof(float));
                ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, mem_size * k_planes);
                ggml_tensor * target = ggml_view_3d(ctx, cache, D, n_seqs, n_written, row_bytes,
                                                    static_cast<size_t>(mem_size) * row_bytes, row_bytes);
                ggml_tensor * cpy = ggml_cpy(ctx, source, target);
                ggml_tensor * out_cont = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, n_seqs, n_written, 1);
                ggml_tensor * out = ggml_cpy(ctx, cpy, out_cont);
                ggml_cgraph * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, out);
                std::vector<std::string> names;
                const bool ok = schedule(graph, names);
                if (!ok) {
                    std::fprintf(stderr, "state-copy + cont CPY schedule failed\n");
                }
                CHECK(ok);
                CHECK(has(names, "loom_libs:llm_ssm_scan_f32"));
                CHECK(has(names, "loom_libs:ggml_copy_strided_dest_f32"));
                ggml_free(ctx);
            }
        }

        // C3: the state-copy claim must decline when the SSM_SCAN it consumes does not stay on HRX
        // (d_state=16 K=4 is outside the in-tree kernel grid and has no matcher; a K=1 d_state=16 scan in a
        // no-addon build is likewise CPU). The copy must not be claimed for that scan.
        {
            ggml_init_params ip = {};
            ip.mem_size = 8 * 1024 * 1024;
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            CHECK(ctx != nullptr);
            if (ctx != nullptr) {
                constexpr int64_t d_state = 16, head_dim = 4, n_head = 2, n_group = 1, n_tok = 2, n_seqs = 1,
                                  n_written = 2, k_planes = 4, mem_size = 4;
                constexpr int64_t D = d_state * head_dim * n_head;
                const int64_t y_elems = head_dim * n_head * n_tok * n_seqs;
                ggml_tensor * s_all = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, D * 2);
                ggml_tensor * s = ggml_view_4d(ctx, s_all, d_state, head_dim, n_head, 2, d_state * sizeof(float),
                                               d_state * head_dim * sizeof(float), D * sizeof(float), 0);
                ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_dim, n_head, n_tok, n_seqs);
                ggml_tensor * dt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_head, n_tok, n_seqs);
                ggml_tensor * A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, n_head);
                ggml_tensor * B = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_tok, n_seqs);
                ggml_tensor * C = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_state, n_group, n_tok, n_seqs);
                ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs);
                ggml_tensor * y = ggml_ssm_scan(ctx, s, x, dt, A, B, C, ids, k_planes);
                const size_t row_bytes = D * sizeof(float);
                ggml_tensor * source = ggml_view_3d(ctx, y, D, n_seqs, n_written, row_bytes, row_bytes * n_seqs,
                                                    static_cast<size_t>(y_elems) * sizeof(float));
                ggml_tensor * cache = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, mem_size * k_planes);
                ggml_tensor * target = ggml_view_3d(ctx, cache, D, n_seqs, n_written, row_bytes,
                                                    static_cast<size_t>(mem_size) * row_bytes, 0);
                ggml_tensor * copy = ggml_cpy(ctx, source, target);
                // The copy shape is claimable only if its SSM_SCAN is on HRX; with the scan on CPU it must decline.
                CHECK(ggml::hrx::ssm_scan_state_copy_claim_supported(copy, true));
                CHECK(!ggml::hrx::ssm_scan_state_copy_claim_supported(copy, false));
                ggml_cgraph * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, copy);
                std::vector<std::string> names;
                CHECK(!schedule(graph, names));
                ggml_free(ctx);
            }
        }

        // ARANGE(0,4,1) is admitted; a runtime-start/step ARANGE is not.
        auto arange_schedule = [&](float start, float stop, float step) {
            ggml_init_params ip = {};
            ip.mem_size = 2 * 1024 * 1024;
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            CHECK(ctx != nullptr);
            std::vector<std::string> names;
            bool ok = false;
            if (ctx != nullptr) {
                ggml_tensor * out = ggml_arange(ctx, start, stop, step);
                ggml_cgraph * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, out);
                ok = schedule(graph, names);
                ggml_free(ctx);
            }
            return std::make_pair(ok, names);
        };
        {
            auto [ok, names] = arange_schedule(0.0f, 4.0f, 1.0f);
            CHECK(ok);
            CHECK(has(names, "loom_libs:ggml_arange_f32"));
        }
        {
            auto [ok, names] = arange_schedule(-2.0f, 2.0f, 0.5f);
            (void) names;
            CHECK(!ok);
        }

        // Direct cast (not the conv-state chain) is not claimed.
        {
            ggml_init_params ip = {};
            ip.mem_size = 2 * 1024 * 1024;
            ip.no_alloc = true;
            ggml_context * ctx = ggml_init(ip);
            CHECK(ctx != nullptr);
            if (ctx != nullptr) {
                ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
                ggml_tensor * out = ggml_cast(ctx, input, GGML_TYPE_I32);
                ggml_set_output(out);
                ggml_cgraph * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, out);
                std::vector<std::string> names;
                CHECK(!schedule(graph, names));
                ggml_free(ctx);
            }
        }
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "test-hrx-ssm-scan-facts: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test-hrx-ssm-scan-facts: OK\n");
    return 0;
}
