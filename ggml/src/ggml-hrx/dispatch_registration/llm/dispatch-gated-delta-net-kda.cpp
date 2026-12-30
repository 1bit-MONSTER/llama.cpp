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
#include "dispatch-gated-delta-net-kda.h"

#include "ggml.h"
#include "graph/graph-matcher.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace ggml::hrx {
namespace {

static constexpr KernelCatalogRef kGatedDeltaNetKdaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "llm_gated_delta_net_kda_f32_head128");
static constexpr KernelCatalogRef kGatedDeltaNetKdaReplayKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "llm_gated_delta_net_kda_replay_f32_head128");

// the kernel's index.assume bounds
static constexpr int64_t kKdaWidth        = 128;
static constexpr int64_t kKdaMaxHeads     = 4096;
static constexpr int64_t kKdaMaxSequences = 4096;
static constexpr int64_t kKdaMaxTokens    = 65536;
static constexpr int64_t kKdaMaxElements  = int64_t{ 1 } << 30;

static bool is_shape(const Value & value, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    return value.ne[0] == ne0 && value.ne[1] == ne1 && value.ne[2] == ne2 && value.ne[3] == ne3;
}

static bool packed_f32(const Value & value) {
    size_t stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] != stride) {
            return false;
        }
        stride *= static_cast<size_t>(value.ne[i]);
    }
    return value.type == GGML_TYPE_F32 && value.contiguous;
}

// q, k and v: rows of 128 packed floats, any whole-element stride on axes 1..3 (the CPU reference asserts contiguous
// rows only). The span is what the kernel may index from the value's first element.
static bool row_strided_f32(const Value & value, size_t & span_bytes) {
    if (value.type != GGML_TYPE_F32 || value.nb[0] != sizeof(float)) {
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
    span_bytes = max_offset + sizeof(float);
    if (value.storage_offset > std::numeric_limits<size_t>::max() - span_bytes ||
        value.storage_offset + span_bytes > value.storage_byte_count) {
        return false;
    }
    return static_cast<int64_t>(span_bytes / sizeof(float)) < kKdaMaxElements;
}

// GATED_DELTA_NET with a per-channel gate (KDA, glm5-next): g = [128, heads, tokens, seqs]. The scalar-gate matchers
// in dispatch-gated-delta-net.cpp require g = [1, heads, tokens, seqs] and never see this node. Served here, with one
// state slot (K = 1), q / k / v of the same shape, packed g, beta, state and output, and inputs that do not share
// storage with the output:
//   - the plain six-source form;
//   - the replay form (ten sources: pend_k, pend_v [128, heads, n_pend, seqs], pend_gb [128, heads, 2 * n_pend, seqs]
//     packed, n_rep I32 [seqs]; op params 1 = n_pend, 2 = keep), which is what glm5-next builds with MTP drafting on.
// Declined (the node then stays off HRX, as before): K > 1, q / k with fewer heads or sequences than v, widths other
// than 128, a pending buffer of another shape.
static bool match_gated_delta_net_kda(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_GATED_DELTA_NET || (node->inputs.size() != 6 && node->inputs.size() != 10)) {
        return false;
    }
    const bool replay = node->inputs.size() == 10;
    const auto &  values = context.graph.values();
    const Value * q      = values.find(node->inputs[0]);
    const Value * k      = values.find(node->inputs[1]);
    const Value * v      = values.find(node->inputs[2]);
    const Value * gate   = values.find(node->inputs[3]);
    const Value * beta   = values.find(node->inputs[4]);
    const Value * state  = values.find(node->inputs[5]);
    const Value * output = values.find(node->output);
    if (q == nullptr || k == nullptr || v == nullptr || gate == nullptr || beta == nullptr || state == nullptr ||
        output == nullptr) {
        return false;
    }
    const int64_t heads  = v->ne[1];
    const int64_t tokens = v->ne[2];
    const int64_t seqs   = v->ne[3];
    if (v->ne[0] != kKdaWidth || heads < 1 || heads > kKdaMaxHeads || tokens < 1 || tokens > kKdaMaxTokens ||
        seqs < 1 || seqs > kKdaMaxSequences) {
        return false;
    }
    if (!is_shape(*q, kKdaWidth, heads, tokens, seqs) || !is_shape(*k, kKdaWidth, heads, tokens, seqs) ||
        !is_shape(*gate, kKdaWidth, heads, tokens, seqs) || !is_shape(*beta, 1, heads, tokens, seqs) ||
        !is_shape(*state, kKdaWidth, kKdaWidth, heads, seqs) || !packed_f32(*gate) || !packed_f32(*beta) ||
        !packed_f32(*state) || !packed_f32(*output)) {
        return false;
    }
    // output = attention rows [128 * heads, tokens * seqs] then ONE state slot [128 * heads, 128 * seqs]
    if (output->ne[0] != kKdaWidth * heads || output->ne[1] != tokens * seqs + kKdaWidth * seqs || output->ne[2] != 1 ||
        output->ne[3] != 1 || output->element_count >= kKdaMaxElements) {
        return false;
    }
    if (state->storage == output->storage || q->storage == output->storage || k->storage == output->storage ||
        v->storage == output->storage || gate->storage == output->storage || beta->storage == output->storage) {
        return false;
    }
    size_t q_span = 0;
    size_t k_span = 0;
    size_t v_span = 0;
    if (!row_strided_f32(*q, q_span) || !row_strided_f32(*k, k_span) || !row_strided_f32(*v, v_span)) {
        return false;
    }

    // K (op param 0) is one state slot here; the output shape above already says so, the op param must agree
    const ggml_tensor * op = output->tensor;
    if (op == nullptr || op->op != GGML_OP_GATED_DELTA_NET) {
        return false;
    }
    int32_t op_params[3] = { 0, 0, 0 };
    std::memcpy(op_params, op->op_params, sizeof(op_params));
    if (op_params[0] != 1) {
        return false;
    }
    const Value * pend_k  = replay ? values.find(node->inputs[6]) : nullptr;
    const Value * pend_v  = replay ? values.find(node->inputs[7]) : nullptr;
    const Value * pend_gb = replay ? values.find(node->inputs[8]) : nullptr;
    const Value * n_rep   = replay ? values.find(node->inputs[9]) : nullptr;
    const int64_t n_pend  = replay ? op_params[1] : 0;
    const int64_t keep    = replay && op_params[2] != 0 ? 1 : 0;
    size_t        pk_span = 0;
    size_t        pv_span = 0;
    if (replay) {
        if (pend_k == nullptr || pend_v == nullptr || pend_gb == nullptr || n_rep == nullptr || n_pend < 1 ||
            n_pend > kKdaMaxTokens || !is_shape(*pend_k, kKdaWidth, heads, n_pend, seqs) ||
            !is_shape(*pend_v, kKdaWidth, heads, n_pend, seqs) ||
            !is_shape(*pend_gb, kKdaWidth, heads, 2 * n_pend, seqs) || !packed_f32(*pend_gb) ||
            n_rep->type != GGML_TYPE_I32 || !n_rep->contiguous || n_rep->element_count != seqs ||
            !row_strided_f32(*pend_k, pk_span) || !row_strided_f32(*pend_v, pv_span) ||
            pend_k->storage == output->storage || pend_v->storage == output->storage ||
            pend_gb->storage == output->storage || n_rep->storage == output->storage) {
            return false;
        }
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(replay ? kGatedDeltaNetKdaReplayKernel : kGatedDeltaNetKdaKernel);
    // one program for every shape: heads, sequences, tokens, strides and spans are launch scalars
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.integer_parameters.emplace("heads", heads);
    dispatch.kernel.integer_parameters.emplace("seqs", seqs);
    dispatch.kernel.integer_parameters.emplace("tokens", tokens);
    if (replay) {
        dispatch.kernel.integer_parameters.emplace("n_pend", n_pend);
        dispatch.kernel.integer_parameters.emplace("keep", keep);
    }
    const auto strides = [&dispatch](const char * name, const Value & value, size_t span) {
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            const int64_t stride = value.ne[i] == 1 ? 1 : static_cast<int64_t>(value.nb[i] / sizeof(float));
            dispatch.kernel.integer_parameters.emplace(std::string(name) + "_stride" + std::to_string(i), stride);
        }
        dispatch.kernel.integer_parameters.emplace(std::string(name) + "_span",
                                                   static_cast<int64_t>(span / sizeof(float)));
    };
    strides("q", *q, q_span);
    strides("k", *k, k_span);
    strides("v", *v, v_span);
    if (replay) {
        strides("pk", *pend_k, pk_span);
        strides("pv", *pend_v, pv_span);
    }
    dispatch.bindings.push_back({ q->storage_root, q->storage_offset, q_span });
    dispatch.bindings.push_back({ k->storage_root, k->storage_offset, k_span });
    dispatch.bindings.push_back({ v->storage_root, v->storage_offset, v_span });
    dispatch.bindings.push_back({ gate->id, 0, gate->byte_count });
    dispatch.bindings.push_back({ beta->id, 0, beta->byte_count });
    dispatch.bindings.push_back({ state->id, 0, state->byte_count });
    if (replay) {
        dispatch.bindings.push_back({ pend_k->storage_root, pend_k->storage_offset, pk_span });
        dispatch.bindings.push_back({ pend_v->storage_root, pend_v->storage_offset, pv_span });
        dispatch.bindings.push_back({ pend_gb->id, 0, pend_gb->byte_count });
        dispatch.bindings.push_back({ n_rep->id, 0, n_rep->byte_count });
    }
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_llm_gated_delta_net_kda_dispatch(DispatchRegistryBuilder & registry) {
    registry.add({ "llm.gated_delta_net.kda_f32_head128", GGML_OP_GATED_DELTA_NET, DispatchMatchKind::SingleOp, 0,
                   DispatchSource::Common, match_gated_delta_net_kda });
}

}  // namespace ggml::hrx
