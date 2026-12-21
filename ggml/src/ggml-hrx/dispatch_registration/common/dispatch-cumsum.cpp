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
#include "dispatch-cumsum.h"

#include "graph/op-params.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace ggml::hrx {
namespace {

static constexpr KernelCatalogRef kCumsumF32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "ggml_cumsum_f32");

// the kernel's index.assume bounds counts to range(1, 2^30), exclusive
static constexpr int64_t kCumsumMaxElements = int64_t{ 1 } << 30;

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

// GGML_OP_CUMSUM F32 packed rows (engine#3824, option 2), gated to the one QSA-selection form that needs it:
// qwen4exp build_qsa_mask() builds `cumsum(fill(live, 1.0f))` for the unfused selection dump rows (the fused
// TOP_K_MASK path is used at ctx <= 262144). Every other CUMSUM (dspark, sampler CDFs) stays on the CPU, so the
// common path and its prefill speed are unchanged. Output and source are contiguous packed F32 with the same
// shape and a non-aliasing output; each row of ne0 elements is scanned in order by one work item. Declines F16,
// strided sources, aliasing, bounds >= 2^30 and any source not produced by FILL(1.0f).
static bool match_cumsum_f32(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CUMSUM || node->inputs.size() != 1) {
        return false;
    }
    const Value * source = context.graph.values().find(node->inputs[0]);
    const Value * output = context.graph.values().find(node->output);
    if (source == nullptr || output == nullptr || source->type != GGML_TYPE_F32 ||
        output->type != GGML_TYPE_F32 || !output->contiguous || !packed_f32_layout(*output) ||
        !source->contiguous || !packed_f32_layout(*source) || output->alias_source.value >= 0 ||
        source->storage == output->storage || source->element_count <= 0 ||
        source->element_count >= kCumsumMaxElements ||
        output->element_count != source->element_count) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (source->ne[i] != output->ne[i] || source->ne[i] <= 0) {
            return false;
        }
    }
    if (!context.graph.has_index()) {
        return false;
    }
    const GraphNode * fill_node = context.graph.index().producer(source->id);
    if (fill_node == nullptr || fill_node->op != GGML_OP_FILL) {
        return false;
    }
    const FillParams * fill_params = op_params_as<FillParams>(fill_node->params);
    if (fill_params == nullptr || fill_params->value != 1.0f) {
        return false;
    }
    const int64_t ne0  = source->ne[0];
    const int64_t rows = source->ne[1] * source->ne[2] * source->ne[3];
    if (ne0 <= 0 || ne0 >= kCumsumMaxElements || rows <= 0 || rows >= kCumsumMaxElements ||
        ne0 > std::numeric_limits<int64_t>::max() / rows || ne0 * rows != source->element_count) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kCumsumF32Kernel);
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.integer_parameters.emplace("rows", rows);
    dispatch.kernel.integer_parameters.emplace("ne0", ne0);
    dispatch.kernel.integer_parameters.emplace("elements", output->element_count);
    dispatch.bindings.push_back({ source->storage_root, source->storage_offset, source->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_cumsum_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({ "common.cumsum_f32", GGML_OP_CUMSUM, DispatchMatchKind::SingleOp, 0, DispatchSource::Common,
                   match_cumsum_f32 });
}

}  // namespace ggml::hrx
