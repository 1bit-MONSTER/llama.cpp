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
#include "dispatch-l2-norm.h"
#include "dispatch-layout-utils.h"

#include "ggml.h"
#include "graph/graph-matcher.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

namespace ggml::hrx {
namespace {

static constexpr KernelCatalogRef kL2NormF32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "ggml_l2_norm_f32");

// the kernel's index.assume bounds counts to range(1, 2^30), exclusive
static constexpr int64_t kL2NormMaxElements = int64_t{ 1 } << 30;

static bool packed_f32_layout(const Value & value) {
    size_t stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] != stride) {
            return false;
        }
        stride *= static_cast<size_t>(value.ne[i]);
    }
    return true;
}

// The storage span an L2_NORM source reaches. Any whole-element innermost stride is allowed: the kernel indexes every
// axis with its own stride (offset = sum coord_i * stride_i), so a permuted view (non-contiguous rows) is read right.
static bool l2_norm_source_span_bytes(const Value & value, size_t & byte_count) {
    if (value.type != GGML_TYPE_F32) {
        return false;
    }
    size_t max_offset = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] % sizeof(float) != 0 || (value.ne[i] > 1 && value.nb[i] == 0)) {
            return false;
        }
        const size_t extent = static_cast<size_t>(value.ne[i] - 1);
        if (extent != 0 && value.nb[i] > std::numeric_limits<size_t>::max() / extent) {
            return false;
        }
        const size_t dim_offset = extent * value.nb[i];
        if (max_offset > std::numeric_limits<size_t>::max() - dim_offset) {
            return false;
        }
        max_offset += dim_offset;
    }
    if (max_offset > std::numeric_limits<size_t>::max() - sizeof(float)) {
        return false;
    }
    byte_count = max_offset + sizeof(float);
    if (value.storage_offset > std::numeric_limits<size_t>::max() - byte_count) {
        return false;
    }
    return value.storage_offset + byte_count <= value.storage_byte_count;
}

static std::string l2_eps_config_value(float value) {
    std::ostringstream out;
    out.precision(9);
    out << value;
    return out.str();
}

// Standalone f32 L2_NORM (orchestrator 2026-12-19, option 1, gap op 2): ggml_l2_norm_f32 normalises each row (ne0
// elements) of the ne1*ne2*ne3 rows: out = x / max(sqrt(sum x^2), eps). Output is packed contiguous; the source may be
// element-strided on every axis (views, permuted rows). Declines non-f32, non-packed or aliasing output, eps < 0 or
// non-finite, and bounds >= 2^30 (same envelope as the kernel's launch scalars).
static bool match_l2_norm_f32(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_L2_NORM || node->inputs.size() != 1) {
        return false;
    }
    const RmsNormParams * params = op_params_as<RmsNormParams>(node->params);
    const Value *        source = context.graph.values().find(node->inputs[0]);
    const Value *        output = context.graph.values().find(node->output);
    if (params == nullptr || source == nullptr || output == nullptr || source->type != GGML_TYPE_F32 ||
        output->type != GGML_TYPE_F32 || !output->contiguous || !packed_f32_layout(*output) ||
        output->alias_source.value >= 0 || source->storage == output->storage || source->element_count <= 0 ||
        source->element_count >= kL2NormMaxElements ||
        output->element_count != source->element_count || !(params->eps >= 0.0f) || !std::isfinite(params->eps)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (source->ne[i] != output->ne[i] || source->ne[i] <= 0) {
            return false;
        }
    }
    size_t source_span = 0;
    if (!l2_norm_source_span_bytes(*source, source_span) ||
        static_cast<int64_t>(source_span / sizeof(float)) >= kL2NormMaxElements) {
        return false;
    }
    const int64_t rows = source->ne[1] * source->ne[2] * source->ne[3];
    if (rows <= 0 || rows >= kL2NormMaxElements) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kL2NormF32Kernel);
    // one program per eps: the shape, strides and span are launch scalars
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.compile_parameters.emplace("ggml.l2_norm_f32.eps", l2_eps_config_value(params->eps));
    dispatch.kernel.integer_parameters.emplace("rows", rows);
    dispatch.kernel.integer_parameters.emplace("elements", output->element_count);
    dispatch.kernel.integer_parameters.emplace("ne0", source->ne[0]);
    dispatch.kernel.integer_parameters.emplace("ne1", source->ne[1]);
    dispatch.kernel.integer_parameters.emplace("ne2", source->ne[2]);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const int64_t stride = source->ne[i] == 1 ? 1 : static_cast<int64_t>(source->nb[i] / sizeof(float));
        if (stride < 1 || stride >= kL2NormMaxElements) {
            return false;
        }
        dispatch.kernel.integer_parameters.emplace("stride" + std::to_string(i), stride);
    }
    dispatch.kernel.integer_parameters.emplace("source_span", static_cast<int64_t>(source_span / sizeof(float)));
    dispatch.bindings.push_back({ source->storage_root, source->storage_offset, source_span });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_l2_norm_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({ "common.l2_norm_f32", GGML_OP_L2_NORM, DispatchMatchKind::SingleOp, 0, DispatchSource::Common,
                   match_l2_norm_f32 });
}

}  // namespace ggml::hrx
