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

#include "graph/graph-traversal.h"
#include "graph/graph.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>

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

int main() {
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

    if (g_failures != 0) {
        std::fprintf(stderr, "test-hrx-alias-order: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("test-hrx-alias-order: OK\n");
    return 0;
}
