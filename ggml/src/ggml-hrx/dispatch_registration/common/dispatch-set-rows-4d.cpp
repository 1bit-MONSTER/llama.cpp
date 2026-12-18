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

// GGML_OP_SET_ROWS for strided 4-D F32 caches with 1-D I32 indices (ops/set_rows_4d_f32.loom):
// the rollback-snapshot conv state store (llama-graph.cpp build_conv_state_store) writes overlapping
// windows [n_cols, Kw, channels, n_seqs] into slots [n_cols, K, channels, n_seqs] at arbitrary
// element strides. The existing set_rows matcher only takes I64 indices and 2-D caches, so this
// matcher handles the I32 4-D form; everything else keeps its existing route.

#include "dispatch-set-rows-4d.h"

#include "dispatch_registration/llm/ssm-scan-support.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <utility>

namespace ggml::hrx {

namespace {

static constexpr KernelCatalogRef kSetRows4DF32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "ggml_set_rows_4d_f32");

bool element_stride(const Value & value, int axis, uint64_t & out) {
    if (value.nb[axis] % sizeof(float) != 0) {
        return false;
    }
    const uint64_t elements = value.nb[axis] / sizeof(float);
    if (elements > static_cast<uint64_t>(kSsmScanMaxElements)) {
        return false;
    }
    out = elements;
    return true;
}

bool same_shape(const Value & lhs, const Value & rhs) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (lhs.ne[i] != rhs.ne[i]) {
            return false;
        }
    }
    return true;
}

bool match_set_rows_4d_i32(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_SET_ROWS || node->inputs.size() != 3) {
        return false;
    }
    const Value * rows    = context.graph.values().find(node->inputs[0]);
    const Value * indices = context.graph.values().find(node->inputs[1]);
    const Value * cache   = context.graph.values().find(node->inputs[2]);
    const Value * output  = context.graph.values().find(node->output);
    if (rows == nullptr || indices == nullptr || cache == nullptr || output == nullptr ||
        rows->type != GGML_TYPE_F32 || cache->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        indices->type != GGML_TYPE_I32 || rows->nb[0] != sizeof(float) || cache->nb[0] != sizeof(float) ||
        // The conv state store's overlapping windows step one element along dim 1; ordinary 2-D/4-D row
        // writes have nb[1] >= row bytes. This is the only form this matcher claims.
        rows->nb[1] != sizeof(float) || output->nb[0] != sizeof(float) || !indices->contiguous ||
        indices->ne[1] != 1 || indices->ne[2] != 1 ||
        indices->ne[3] != 1 || !same_shape(*cache, *output) ||
        !context.graph.values().same_storage(cache->id, output->id) || rows->storage == cache->storage) {
        return false;
    }
    const int64_t nc  = rows->ne[0];
    const int64_t nr  = rows->ne[1];
    const int64_t ne1 = cache->ne[1];
    const int64_t ne2 = rows->ne[2];
    const int64_t ne3 = rows->ne[3];
    if (nc <= 0 || nr <= 0 || ne1 <= 0 || ne2 <= 0 || ne3 <= 0 || cache->ne[0] != nc || cache->ne[2] != ne2 ||
        cache->ne[3] != ne3 || indices->ne[0] != nr) {
        return false;
    }
    uint64_t r1 = 0, r2 = 0, r3 = 0, d1 = 0, d2 = 0, d3 = 0;
    if (!element_stride(*rows, 1, r1) || !element_stride(*rows, 2, r2) || !element_stride(*rows, 3, r3) ||
        !element_stride(*cache, 1, d1) || !element_stride(*cache, 2, d2) || !element_stride(*cache, 3, d3)) {
        return false;
    }
    uint64_t element_count = 1;
    const uint64_t max_elems = static_cast<uint64_t>(kSsmScanMaxElements);
    for (const int64_t factor : { nc, nr, ne2, ne3 }) {
        const uint64_t f = static_cast<uint64_t>(factor);
        if (f == 0 || element_count > max_elems / f) {
            return false;
        }
        element_count *= f;
    }
    const uint64_t max_bytes = max_elems * sizeof(float);
    const auto fits = [max_bytes](const Value & value) {
        return value.byte_count > 0 && value.byte_count % sizeof(float) == 0 && value.byte_count <= max_bytes;
    };
    const size_t idx_bytes = static_cast<size_t>(nr) * sizeof(int32_t);
    if (!fits(*rows) || !fits(*cache) || !fits(*output) || indices->byte_count != idx_bytes || idx_bytes > max_bytes) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kSetRows4DF32Kernel);
    dispatch.kernel.integer_parameters = {
        { "element_count", static_cast<int64_t>(element_count) },
        { "nc", nc },
        { "nr", nr },
        { "ne1", ne1 },
        { "ne2", ne2 },
        { "ne3", ne3 },
        { "rows_nb1", static_cast<int64_t>(r1) },
        { "rows_nb2", static_cast<int64_t>(r2) },
        { "rows_nb3", static_cast<int64_t>(r3) },
        { "cache_nb1", static_cast<int64_t>(d1) },
        { "cache_nb2", static_cast<int64_t>(d2) },
        { "cache_nb3", static_cast<int64_t>(d3) },
    };
    dispatch.bindings.push_back({ rows->storage_root, rows->storage_offset, rows->byte_count });
    dispatch.bindings.push_back({ indices->id, 0, indices->byte_count });
    dispatch.bindings.push_back({ output->storage_root, output->storage_offset, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_set_rows_4d_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.set_rows_4d_f32_i32",
        GGML_OP_SET_ROWS,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_set_rows_4d_i32,
    });
}

}  // namespace ggml::hrx
