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
// Device-free: the HRX dispatch order must keep ggml's node order between two nodes that share bytes without
// sharing a value. ggml-alloc gives a later node's output the slot of a tensor whose last reader comes earlier in
// ggml's order; GraphTraversalOrder takes ready roots (MUL_MAT) ahead of regular ops (DIV), and when it did that
// across such a pair the MUL_MAT overwrote the DIV's input first (engine #4625, test-fp8 --kv: the callback chunk
// [DIV V, MUL_MAT K], where the K projection's output reused the bytes of Vcur).
//
// The graph below is that chunk: out_v = DIV(v, scale), out_k = MUL_MAT(w, x), no value in common. The tensors get
// addresses by hand (nothing here reads them), once with out_k on v's bytes and once apart.

#include "dispatch/dispatch-scheduler.h"
#include "graph/graph-traversal.h"
#include "graph/graph.h"
#include "kernel-corpus/kernel-corpus.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <string>

static int g_failures = 0;

#define CHECK(condition)                                                                       \
    do {                                                                                       \
        if (!(condition)) {                                                                    \
            std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (false)

struct chunk_order {
    bool     imported   = false;
    size_t   div_at     = 0;
    size_t   mul_mat_at = 0;
    size_t   edges      = 0;
    uint64_t signature  = 0;
    size_t   stalled    = 0;
};

enum class layout { apart, k_on_v, k_inside_v, unallocated };

static chunk_order run(layout how) {
    chunk_order      result;
    ggml_init_params ip = {};
    ip.mem_size         = 16u * 1024u * 1024u;
    ip.no_alloc         = true;
    ggml_context * ctx  = ggml_init(ip);

    ggml_tensor * v     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 4);
    ggml_tensor * scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 64);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_tensor * out_v = ggml_div(ctx, v, scale);
    ggml_tensor * out_k = ggml_mul_mat(ctx, w, x);   // [64, 4]: the size of v
    ggml_set_output(out_v);
    ggml_set_output(out_k);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out_v);
    ggml_build_forward_expand(graph, out_k);

    if (how != layout::unallocated) {
        // never dereferenced: the import and the traversal only compare addresses
        const uintptr_t base = 0x10000000;
        v->data     = reinterpret_cast<void *>(base);
        scale->data = reinterpret_cast<void *>(base + 0x1000);
        w->data     = reinterpret_cast<void *>(base + 0x2000);
        x->data     = reinterpret_cast<void *>(base + 0x4000);
        out_v->data = reinterpret_cast<void *>(base + 0x5000);
        out_k->data = reinterpret_cast<void *>(base + 0x6000);
        if (how == layout::k_on_v) {
            out_k->data = v->data;
        } else if (how == layout::k_inside_v) {
            out_k->data = reinterpret_cast<void *>(base - 512);   // ends 512 bytes into v
        }
    }

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    result.imported                       = imported.valid() && imported.graph.nodes().size() == 2 &&
                      imported.graph.nodes()[0].op == GGML_OP_DIV && imported.graph.nodes()[1].op == GGML_OP_MUL_MAT;
    if (result.imported) {
        const auto tensor_of = [](const ggml::hrx::Value & value) { return value.tensor; };
        result.edges         = ggml::hrx::graph_alias_order_edges(imported.graph, tensor_of).size();
        result.signature     = ggml::hrx::graph_alias_order_signature(imported.graph, tensor_of);
        const ggml::hrx::GraphTraversalOrder order = ggml::hrx::GraphTraversalOrder::build(imported.graph);
        result.stalled                             = order.stalled_count();
        for (size_t i = 0; i < order.nodes().size(); ++i) {
            if (order.nodes()[i]->op == GGML_OP_DIV) {
                result.div_at = i;
            } else if (order.nodes()[i]->op == GGML_OP_MUL_MAT) {
                result.mul_mat_at = i;
            }
        }
    }
    ggml_free(ctx);
    return result;
}

// The second form of the same hazard (test-llama-archs llama4 / granite_swa on HRX0): a fused match covers the later
// node. q = ADD(MUL_MAT(wq, x), bq) is read by a SCALE; k = ADD(MUL_MAT(wk, x), bk) comes after it in ggml's order and
// ggml-alloc has given k the bytes of q. The K MUL_MAT is a ready root and common.mul_mat_postops would cover the K
// ADD with it, writing k over q before the SCALE has read q. Reports how many MUL_MAT + bias kernels the plan holds
// (-1 when the graph does not schedule) and whether another dispatch, the reader, sits between the first and the last.
struct fused_plan {
    int  bias_kernels   = -1;
    bool reader_between = false;
};

static fused_plan fused_bias_kernels(bool k_on_q) {
    ggml_init_params ip = {};
    ip.mem_size         = 32u * 1024u * 1024u;
    ip.no_alloc         = true;
    ggml_context * ctx  = ggml_init(ip);

    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 64);
    ggml_tensor * wq   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 256);
    ggml_tensor * bq   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    ggml_tensor * wk   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 256);
    ggml_tensor * bk   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    ggml_tensor * q_mm = ggml_mul_mat(ctx, wq, x);
    ggml_tensor * q    = ggml_add(ctx, q_mm, bq);
    ggml_tensor * q_rd = ggml_scale(ctx, q, 2.0f);
    ggml_tensor * k_mm = ggml_mul_mat(ctx, wk, x);
    ggml_tensor * k    = ggml_add(ctx, k_mm, bk);
    ggml_set_output(q);
    ggml_set_output(q_rd);
    ggml_set_output(k);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, q_rd);
    ggml_build_forward_expand(graph, k);

    const uintptr_t base = 0x20000000;
    const uintptr_t slot = 0x20000;   // one [256, 64] f32 tensor is 0x10000 bytes
    x->data    = reinterpret_cast<void *>(base);
    wq->data   = reinterpret_cast<void *>(base + 1 * slot);
    bq->data   = reinterpret_cast<void *>(base + 3 * slot);
    wk->data   = reinterpret_cast<void *>(base + 4 * slot);
    bk->data   = reinterpret_cast<void *>(base + 6 * slot);
    q_mm->data = reinterpret_cast<void *>(base + 7 * slot);
    q->data    = q_mm->data;   // ggml-alloc runs the ADD in place
    q_rd->data = reinterpret_cast<void *>(base + 8 * slot);
    k_mm->data = reinterpret_cast<void *>(base + (k_on_q ? 7 : 9) * slot);
    k->data    = k_mm->data;

    fused_plan                   result;
    int                          count    = -1;
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    ggml::hrx::DispatchScheduler scheduler;
    if (imported.valid() && scheduler.schedule_graph(imported.graph, { "gfx1151" })) {
        count = 0;
        size_t position = 0, first = 0, last = 0;
        for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
            ++position;
            const ggml::hrx::KernelResolveResult resolved = ggml::hrx::resolve_kernel_definition(
                ggml::hrx::get_qwen_kernel_corpus(), "gfx1151", dispatch.kernel.kernel_id);
            if (resolved.found() &&
                ggml::hrx::kernel_definition_name(*resolved.definition) == "loom_libs:ggml_mul_mat_bias_f32_f32_wmma") {
                ++count;
                first = first == 0 ? position : first;
                last  = position;
            }
        }
        result.reader_between = count == 2 && last > first + 1;
    } else {
        for (const std::string & error : scheduler.plan().status.errors()) {
            std::fprintf(stderr, "schedule error: %s\n", error.c_str());
        }
    }
    ggml_free(ctx);
    result.bias_kernels = count;
    return result;
}

int main(int argc, char ** argv) {
    // Second ctest row, run with GGML_HRX_DISABLE_DISPATCH=common.mul_mat.,common.mul_mat_small,hip. (read once per process): the plain
    // MUL_MAT registrations are off, so the K MUL_MAT is a root that ONLY a fused registration can take, like the
    // L2_NORM / GATED_DELTA_NET / SSM_CONV / RESHAPE roots of the model patterns. Declining it must not fail the
    // graph: the scheduler orders the root after the reader of q, and the fused kernel then runs after it.
    if (argc > 1 && std::string(argv[1]) == "--fused-only-root") {
        const fused_plan on_q = fused_bias_kernels(true);
        std::printf("fused-only root, k on q: %d MUL_MAT + bias kernel(s), reader between them: %s\n", on_q.bias_kernels,
                    on_q.reader_between ? "yes" : "no");
        CHECK(on_q.bias_kernels == 2);
        CHECK(on_q.reader_between);
        if (g_failures != 0) {
            std::fprintf(stderr, "test-hrx-alias-order --fused-only-root: %d check(s) failed\n", g_failures);
            return 1;
        }
        std::printf("test-hrx-alias-order --fused-only-root: OK\n");
        return 0;
    }

    // apart: no shared bytes, so the root goes first as it always did. This arm is what makes the next one a test:
    // without it "DIV first" could simply be the index order.
    const chunk_order apart = run(layout::apart);
    CHECK(apart.imported);
    CHECK(apart.edges == 0 && apart.signature == 0);
    CHECK(apart.stalled == 0);
    CHECK(apart.mul_mat_at < apart.div_at);

    // the MUL_MAT's output on the DIV's input: the DIV must run first
    const chunk_order on_v = run(layout::k_on_v);
    CHECK(on_v.imported);
    CHECK(on_v.edges == 1 && on_v.signature != 0);
    CHECK(on_v.stalled == 0);
    CHECK(on_v.div_at < on_v.mul_mat_at);

    // a partial overlap that starts before the DIV's input counts too (a freed block split differently)
    const chunk_order inside = run(layout::k_inside_v);
    CHECK(inside.imported);
    CHECK(inside.edges == 1);
    CHECK(inside.div_at < inside.mul_mat_at);

    // no data yet (a reserve, a capability probe): nothing is known, nothing is constrained
    const chunk_order unallocated = run(layout::unallocated);
    CHECK(unallocated.imported);
    CHECK(unallocated.edges == 0 && unallocated.signature == 0);
    CHECK(unallocated.mul_mat_at < unallocated.div_at);

    // a fused match must not cover the later node of a pair whose earlier node has not run: apart, both projections
    // take the fused MUL_MAT + bias kernel; with k on q's bytes only the Q projection may
    const int fused_apart = fused_bias_kernels(false).bias_kernels;
    const int fused_on_q  = fused_bias_kernels(true).bias_kernels;
    std::printf("fused MUL_MAT + bias kernels: apart %d, k on q %d\n", fused_apart, fused_on_q);
    CHECK(fused_apart == 2);
    CHECK(fused_on_q == 1);

    if (g_failures != 0) {
        std::fprintf(stderr, "test-hrx-alias-order: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test-hrx-alias-order: OK\n");
    return 0;
}
