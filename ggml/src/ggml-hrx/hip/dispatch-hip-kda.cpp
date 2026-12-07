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

// GGML_OP_GATED_DELTA_NET with a per-channel gate (Kimi Delta Attention) -> hip_kda_f32
// (hip/kernels/hip_kda_f32.hip).
//
// GLM-5.3-Flash (glm5-next) runs its linear-attention layers as KDA: g is [128, heads, tokens, seqs], one decay per
// key channel. The fused f32_wmma_head128 dispatches (dispatch-gated-delta-net.cpp) take only the scalar per-head
// gate, so before this matcher the node ran on the CPU backend and every KDA layer split the graph around it. This
// is a SingleOp matcher on the node alone: the inputs are read as given (any producer, strided q/k/v rows) and the
// whole output is written, attention rows and state snapshots, as the CPU op lays it out. The new-state copy into
// the recurrent cache stays its own CPY. The claim is the standalone test (can_execute_standalone_op_as_graph runs
// this matcher on the one-node graph); fused-context-claim.h does not claim per-channel gates.

#include "hip/hip-dispatches.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <limits>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kHipKdaKernel = hip_kernel_ref("hip_kda_f32");
constexpr int64_t          kHead         = 128;  // the kernel's state is 128 x 128 per head
constexpr int64_t          kRowGroups    = 8;    // 16 state rows per workgroup

bool packed_f32(const Value & value) {
    size_t stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || (value.ne[i] > 1 && value.nb[i] != stride)) {
            return false;
        }
        stride *= static_cast<size_t>(value.ne[i]);
    }
    return value.type == GGML_TYPE_F32;
}

// rows of kHead contiguous floats, 16-byte aligned rows, other strides in whole floats that fit the kernel's uint32
bool f32_rows(const Value & value) {
    if (value.type != GGML_TYPE_F32 || value.ne[0] != kHead || value.nb[0] != sizeof(float)) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (value.nb[i] % (4 * sizeof(float)) != 0 ||
            value.nb[i] / sizeof(float) > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
    }
    return value.storage_offset % (4 * sizeof(float)) == 0;
}

int64_t float_stride(const Value & value, int dim) {
    return static_cast<int64_t>(value.nb[dim] / sizeof(float));
}

bool launch_hip_kda(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto heads = parameters.find("head_count");
    const auto seqs  = parameters.find("seq_count");
    if (heads == parameters.end() || seqs == parameters.end() || heads->second <= 0 || seqs->second <= 0 ||
        heads->second > 65535 || seqs->second > 65535) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(kRowGroups), static_cast<uint32_t>(heads->second),
                                 static_cast<uint32_t>(seqs->second) };
    geometry.workgroup_size  = { 32, 1, 1 };
    return true;
}

bool match_hip_kda(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_GATED_DELTA_NET || node->inputs.size() != 6) {
        return false;
    }
    const auto &     values = context.graph.values();
    const Value *    q      = values.find(node->inputs[0]);
    const Value *    k      = values.find(node->inputs[1]);
    const Value *    v      = values.find(node->inputs[2]);
    const Value *    g      = values.find(node->inputs[3]);
    const Value *    beta   = values.find(node->inputs[4]);
    const Value *    state  = values.find(node->inputs[5]);
    const Value *    out    = values.find(node->output);
    if (q == nullptr || k == nullptr || v == nullptr || g == nullptr || beta == nullptr || state == nullptr ||
        out == nullptr || !f32_rows(*q) || !f32_rows(*k) || !f32_rows(*v) || !packed_f32(*g) ||
        !packed_f32(*beta) || !packed_f32(*state) || !packed_f32(*out)) {
        return false;
    }
    const int64_t heads  = v->ne[1];
    const int64_t tokens = v->ne[2];
    const int64_t seqs   = v->ne[3];
    // per-channel gate only: the scalar gate is the fused Loom dispatches' (and the CPU's when they decline)
    if (g->ne[0] != kHead || g->ne[1] != heads || g->ne[2] != tokens || g->ne[3] != seqs || beta->ne[0] != 1 ||
        beta->ne[1] != heads || beta->ne[2] != tokens || beta->ne[3] != seqs || state->ne[0] != kHead ||
        state->ne[1] != kHead || state->ne[2] != heads || state->ne[3] != seqs) {
        return false;
    }
    if (q->ne[1] <= 0 || k->ne[1] <= 0 || heads % q->ne[1] != 0 || heads % k->ne[1] != 0 || q->ne[2] != tokens ||
        k->ne[2] != tokens || q->ne[3] <= 0 || k->ne[3] <= 0 || seqs % q->ne[3] != 0 || seqs % k->ne[3] != 0) {
        return false;
    }
    if (heads > 65535 || seqs > 65535 || tokens > std::numeric_limits<uint32_t>::max() / (heads * seqs * kHead)) {
        return false;
    }
    // output: [kHead * heads, tokens * seqs + K * kHead * seqs]; K snapshot slots, K >= 1
    const int64_t attn_rows = tokens * seqs;
    const int64_t snap_rows = kHead * seqs;
    if (out->ne[0] != kHead * heads || out->ne[2] != 1 || out->ne[3] != 1 || out->ne[1] <= attn_rows ||
        (out->ne[1] - attn_rows) % snap_rows != 0) {
        return false;
    }
    const int64_t snapshots = (out->ne[1] - attn_rows) / snap_rows;
    if (out->element_count > std::numeric_limits<uint32_t>::max() || out->storage == q->storage ||
        out->storage == k->storage || out->storage == v->storage || out->storage == g->storage ||
        out->storage == beta->storage || out->storage == state->storage) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kHipKdaKernel);
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("head_count", heads);
    p.emplace("token_count", tokens);
    p.emplace("seq_count", seqs);
    p.emplace("q_heads", q->ne[1]);
    p.emplace("k_heads", k->ne[1]);
    p.emplace("q_seq_ratio", seqs / q->ne[3]);
    p.emplace("k_seq_ratio", seqs / k->ne[3]);
    p.emplace("q_s1", float_stride(*q, 1));
    p.emplace("q_s2", float_stride(*q, 2));
    p.emplace("q_s3", float_stride(*q, 3));
    p.emplace("k_s1", float_stride(*k, 1));
    p.emplace("k_s2", float_stride(*k, 2));
    p.emplace("k_s3", float_stride(*k, 3));
    p.emplace("v_s1", float_stride(*v, 1));
    p.emplace("v_s2", float_stride(*v, 2));
    p.emplace("v_s3", float_stride(*v, 3));
    p.emplace("state_seq_stride", kHead * kHead * heads);
    p.emplace("snapshot_count", snapshots);
    for (const Value * input : { q, k, v, g, beta, state }) {
        dispatch.bindings.push_back({ input->id, 0, input->byte_count });
    }
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_kda_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hip_kda_f32")) {
        return;
    }
    register_hip_kernel({
        "hip_kda_f32",
        "hip_kda_f32",
        { { "q", ResourceAccess::Read },
          { "k", ResourceAccess::Read },
          { "v", ResourceAccess::Read },
          { "g", ResourceAccess::Read },
          { "beta", ResourceAccess::Read },
          { "state", ResourceAccess::Read },
          { "output", ResourceAccess::Write } },
        { "head_count", "token_count", "seq_count", "q_heads", "k_heads", "q_seq_ratio", "k_seq_ratio", "q_s1", "q_s2",
          "q_s3", "k_s1", "k_s2", "k_s3", "v_s1", "v_s2", "v_s3", "state_seq_stride", "snapshot_count" },
        { "head_count", "seq_count" },  // read by launch_hip_kda to size the grid
        launch_hip_kda,
    });
    registry.add({ "hip.kda_f32_head128", GGML_OP_GATED_DELTA_NET, DispatchMatchKind::SingleOp, 10,
                   DispatchSource::Common, match_hip_kda });
}

}  // namespace ggml::hrx
