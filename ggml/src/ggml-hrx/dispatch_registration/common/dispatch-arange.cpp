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

// GGML_OP_ARANGE on contiguous F32 (ops/arange_f32.loom): output[i] = start + step*i.
// The rollback-snapshot conv state store builds one ARANGE per recurrent layer when n_rs_seq > 0
// (llama-graph.cpp build_conv_state_store); without this matcher those nodes stay on the CPU and
// split every recurrent layer of an MTP graph.

#include "dispatch-arange.h"

#include "dispatch_registration/llm/ssm-scan-support.h"
#include "graph/op-params.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cmath>
#include <cstdint>
#include <utility>

namespace ggml::hrx {

namespace {

static constexpr KernelCatalogRef kArangeF32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "ggml_arange_f32");

bool match_arange_f32(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_ARANGE || !node->inputs.empty()) {
        return false;
    }
    const ArangeParams * params = op_params_as<ArangeParams>(node->params);
    // Only the conv-snapshot slot row this PR needs: ggml_arange(0, K, 1). Other ARANGE sites (glm5-next's
    // runtime n_kv start, TTS generators) stay on the CPU; a compile-config start/step would JIT and miss the
    // plan cache per value.
    if (params == nullptr || params->start != 0.0f || params->step != 1.0f || !std::isfinite(params->stop) ||
        !(params->stop > 0.0f)) {
        return false;
    }
    const Value * output = context.graph.values().find(node->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous || output->ne[1] != 1 ||
        output->ne[2] != 1 || output->ne[3] != 1 || output->ne[0] <= 0 ||
        output->ne[0] > kSsmScanMaxElements || output->element_count != output->ne[0]) {
        return false;
    }
    // ggml_compute_forward_arange_f32 computes ceilf((stop-start)/step); the output has exactly that many elements.
    const float ratio = (params->stop - params->start) / params->step;
    if (!std::isfinite(ratio)) {
        return false;
    }
    const int64_t steps = static_cast<int64_t>(std::ceil(ratio));
    if (steps != output->ne[0]) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kArangeF32Kernel);
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.integer_parameters.emplace("element_count", output->ne[0]);
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_arange_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.arange_f32",
        GGML_OP_ARANGE,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_arange_f32,
    });
}

}  // namespace ggml::hrx
