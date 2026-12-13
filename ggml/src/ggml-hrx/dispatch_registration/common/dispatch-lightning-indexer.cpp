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

// GGML_OP_LIGHTNING_INDEXER, f16 key, one stream (ops/lightning_indexer_f32.loom). BACKLOG (#3849): DeepSeek-V4's
// sparse-attention indexer scores every compressed key per token (deepseek4.cpp, one per CSA layer) and no HRX matcher
// took it, so strict placement refused the model on it. The kernel reads packed operands; a view qualifies when it is
// packed, and is bound at its storage offset.

#include "dispatch-lightning-indexer.h"

#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <string>
#include <utility>

namespace ggml::hrx {

namespace {

static constexpr KernelCatalogRef kLightningIndexerF32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_lightning_indexer_f32");

// packed row-major: each axis of extent above 1 strides by the axes inside it
bool packed(const Value & value, size_t element_size) {
    size_t expected = element_size;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || (value.ne[i] > 1 && value.nb[i] != expected)) {
            return false;
        }
        expected *= static_cast<size_t>(value.ne[i]);
    }
    return value.byte_count == expected && value.storage_offset + value.byte_count <= value.storage_byte_count;
}

bool match_lightning_indexer_f32(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_LIGHTNING_INDEXER || node->inputs.size() != 4) {
        return false;
    }
    const Value * query   = context.graph.values().find(node->inputs[0]);
    const Value * key     = context.graph.values().find(node->inputs[1]);
    const Value * weights = context.graph.values().find(node->inputs[2]);
    const Value * mask    = context.graph.values().find(node->inputs[3]);
    const Value * output  = context.graph.values().find(node->output);
    if (query == nullptr || key == nullptr || weights == nullptr || mask == nullptr || output == nullptr ||
        query->type != GGML_TYPE_F32 || key->type != GGML_TYPE_F16 || weights->type != GGML_TYPE_F32 ||
        mask->type != GGML_TYPE_F16 || output->type != GGML_TYPE_F32) {
        return false;
    }
    // ggml_lightning_indexer: query [head_size, heads, tokens, streams], key [head_size, 1, keys, streams], weights
    // [heads, tokens, 1, streams], mask [keys, tokens, 1, mask streams], output [keys, tokens, 1, streams]
    const int64_t head_size = query->ne[0];
    const int64_t heads     = query->ne[1];
    const int64_t tokens    = query->ne[2];
    const int64_t keys      = key->ne[2];
    if (query->ne[3] != 1 || key->ne[3] != 1 || weights->ne[3] != 1 || mask->ne[3] != 1 || key->ne[0] != head_size ||
        key->ne[1] != 1 || weights->ne[0] != heads || weights->ne[1] != tokens || mask->ne[0] != keys ||
        mask->ne[1] != tokens || output->ne[0] != keys || output->ne[1] != tokens || head_size < 4 ||
        head_size > 1024 || head_size % 4 != 0 || heads < 1 || heads > 256 || tokens < 1 || tokens > 65536 || keys < 1 ||
        keys > 1048576 || !packed(*query, sizeof(float)) || !packed(*key, sizeof(ggml_fp16_t)) ||
        !packed(*weights, sizeof(float)) || !packed(*mask, sizeof(ggml_fp16_t)) || !output->contiguous ||
        !packed(*output, sizeof(float))) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kLightningIndexerF32Kernel);
    dispatch.kernel.integer_parameters.emplace("tokens", tokens);
    dispatch.kernel.integer_parameters.emplace("keys", keys);
    dispatch.kernel.compile_parameters.emplace("ggml.lightning_indexer.head_count", std::to_string(heads));
    dispatch.kernel.compile_parameters.emplace("ggml.lightning_indexer.head_size", std::to_string(head_size));
    for (const Value * input : { query, key, weights, mask }) {
        dispatch.bindings.push_back({ input->storage_root, input->storage_offset, input->byte_count });
    }
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_lightning_indexer_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.lightning_indexer_f32",
        GGML_OP_LIGHTNING_INDEXER,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_lightning_indexer_f32,
    });
}

}  // namespace ggml::hrx
