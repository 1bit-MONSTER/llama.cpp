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

// GGML_OP_CPY F16 / BF16 -> packed F32 (ggml_cast) with the source read through any whole-element strides
// (ops/copy/cast_strided_16_f32.loom). engine#4959: qwen4exp casts each tap of its 16-bit PLE conv kernel to F32
// (src/models/qwen4exp.cpp); no HRX route took a 16-bit source to F32, so strict placement refused
// Uni-Merge-Qwen4-35B (BF16 kernel) on those casts.

#include "dispatch-cast-16-f32.h"

#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace ggml::hrx {

namespace {

static constexpr uint64_t         kMaximumCastElements = uint64_t{ 1 } << 30;
static constexpr KernelCatalogRef kCastStridedF16F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_cast_strided_f16_f32");
static constexpr KernelCatalogRef kCastStridedBf16F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_cast_strided_bf16_f32");

static bool packed_f32(const Value & value) {
    size_t expected = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] > 1 && value.nb[i] != expected) {
            return false;
        }
        expected *= static_cast<size_t>(value.ne[i]);
    }
    return true;
}

// Element strides of a 2-byte source and the span (in elements) the kernel may read from its offset; an extent-1
// axis gets stride 0. False when an axis is not a whole number of elements or the span leaves the storage.
static bool source_layout(const Value & value, int64_t strides[GGML_MAX_DIMS], uint64_t & span) {
    constexpr size_t kElement = 2;
    uint64_t         max_offset = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] % kElement != 0) {
            return false;
        }
        if (value.ne[i] == 1) {
            strides[i] = 0;
            continue;
        }
        const uint64_t stride = value.nb[i] / kElement;
        if (stride == 0 || stride >= kMaximumCastElements) {
            return false;
        }
        const uint64_t extent = static_cast<uint64_t>(value.ne[i] - 1);
        if (stride > (kMaximumCastElements - 1) / extent || max_offset > (kMaximumCastElements - 1) - extent * stride) {
            return false;
        }
        strides[i] = static_cast<int64_t>(stride);
        max_offset += extent * stride;
    }
    span = max_offset + 1;
    if (span > kMaximumCastElements || value.storage_offset > value.storage_byte_count ||
        span * kElement > value.storage_byte_count - value.storage_offset) {
        return false;
    }
    return true;
}

static bool match_cast_strided_16_f32(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CPY || node->inputs.size() != 2) {
        return false;
    }
    const Value * source = context.graph.values().find(node->inputs[0]);
    const Value * target = context.graph.values().find(node->inputs[1]);
    const Value * output = context.graph.values().find(node->output);
    if (source == nullptr || target == nullptr || output == nullptr ||
        (source->type != GGML_TYPE_F16 && source->type != GGML_TYPE_BF16) || target->type != GGML_TYPE_F32 ||
        output->type != GGML_TYPE_F32 || !target->contiguous || !packed_f32(*target) || !output->contiguous ||
        !packed_f32(*output) || source->element_count <= 0 ||
        static_cast<uint64_t>(source->element_count) > kMaximumCastElements ||
        source->element_count != target->element_count || source->element_count != output->element_count ||
        output->byte_count != static_cast<size_t>(output->element_count) * sizeof(float) ||
        source->storage == output->storage) {
        return false;
    }
    int64_t  strides[GGML_MAX_DIMS];
    uint64_t span = 0;
    if (!source_layout(*source, strides, span)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(source->type == GGML_TYPE_BF16 ? kCastStridedBf16F32Kernel
                                                                                : kCastStridedF16F32Kernel);
    dispatch.kernel.integer_parameters.emplace("element_count", source->element_count);
    dispatch.kernel.integer_parameters.emplace("source_span", static_cast<int64_t>(span));
    // the output is walked in the source's logical order (row-major over ne0..ne2)
    for (int i = 0; i < 3; ++i) {
        dispatch.kernel.compile_parameters.emplace("ggml.cast_strided_16_f32.ne" + std::to_string(i),
                                                   std::to_string(source->ne[i]));
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        dispatch.kernel.compile_parameters.emplace("ggml.cast_strided_16_f32.stride" + std::to_string(i),
                                                   std::to_string(strides[i]));
    }
    dispatch.bindings.push_back({ source->storage_root, source->storage_offset, static_cast<size_t>(span) * 2 });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_cast_16_f32_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.cast_strided_16_f32",
        GGML_OP_CPY,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_cast_strided_16_f32,
    });
}

}  // namespace ggml::hrx
