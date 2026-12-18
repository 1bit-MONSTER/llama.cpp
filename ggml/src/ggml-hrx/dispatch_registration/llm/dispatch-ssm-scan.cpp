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

// GGML_OP_SSM_SCAN on F32 (ops/ssm_scan_f32.loom). One registration, llm.ssm_scan.f32 (priority 50,
// below the HIP add-on's K=1 hip.ssm_scan_f32 at 100), selects one of two in-tree Loom kernels by A's width:
//   llm_ssm_scan_f32          Mamba-2 scalar-A form, K >= 1 (the rollback snapshots a draft-mtp context asks for)
//   llm_ssm_scan_mamba1_f32   Mamba-1 element-wise-A form, K == 1 (d_state multiple of 32)
// One workgroup per (head, sequence); local admission is ssm_scan_facts_supported() shared with
// device_supports_op, so a shape these kernels cannot execute stays on the CPU.

#include "dispatch-ssm-scan.h"

#include "dispatch_registration/llm/ssm-scan-support.h"
#include "graph/op-params.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>

namespace ggml::hrx {

namespace {

static constexpr KernelCatalogRef kSsmScanF32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "llm_ssm_scan_f32");
static constexpr KernelCatalogRef kSsmScanMamba1F32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "llm_ssm_scan_mamba1_f32");

bool same_shape(const Value & lhs, const Value & rhs) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (lhs.ne[i] != rhs.ne[i]) {
            return false;
        }
    }
    return true;
}

bool stride_elements(const Value & value, int axis, uint64_t & out) {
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

bool match_ssm_scan(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_SSM_SCAN || node->inputs.size() != 7) {
        return false;
    }
    const SsmScanParams * params = op_params_as<SsmScanParams>(node->params);
    if (params == nullptr) {
        return false;
    }
    const Value * s   = context.graph.values().find(node->inputs[0]);
    const Value * x   = context.graph.values().find(node->inputs[1]);
    const Value * dt  = context.graph.values().find(node->inputs[2]);
    const Value * A   = context.graph.values().find(node->inputs[3]);
    const Value * B   = context.graph.values().find(node->inputs[4]);
    const Value * C   = context.graph.values().find(node->inputs[5]);
    const Value * ids = context.graph.values().find(node->inputs[6]);
    const Value * out = context.graph.values().find(node->output);
    if (s == nullptr || x == nullptr || dt == nullptr || A == nullptr || B == nullptr || C == nullptr ||
        ids == nullptr || out == nullptr) {
        return false;
    }

    ssm_scan_facts f;
    f.k_planes = params->k;
    f.all_f32 = s->type == GGML_TYPE_F32 && x->type == GGML_TYPE_F32 && dt->type == GGML_TYPE_F32 &&
                A->type == GGML_TYPE_F32 && B->type == GGML_TYPE_F32 && C->type == GGML_TYPE_F32 &&
                out->type == GGML_TYPE_F32;
    f.s_contiguous  = s->contiguous;
    f.dt_contiguous = dt->contiguous;
    f.a_contiguous  = A->contiguous;
    f.x_inner_ok    = x->nb[0] == sizeof(float) && x->nb[1] == static_cast<size_t>(x->ne[0]) * sizeof(float);
    f.b_inner_ok    = B->nb[0] == sizeof(float) && B->nb[1] == static_cast<size_t>(B->ne[0]) * sizeof(float);
    f.c_inner_ok    = C->nb[0] == sizeof(float) && C->nb[1] == static_cast<size_t>(C->ne[0]) * sizeof(float);
    f.b_c_same_shape = same_shape(*B, *C);
    f.xbc_strides_ok = stride_elements(*x, 2, f.x_tok) && stride_elements(*x, 3, f.x_seq) &&
                       stride_elements(*B, 2, f.b_tok) && stride_elements(*B, 3, f.b_seq) &&
                       stride_elements(*C, 2, f.c_tok) && stride_elements(*C, 3, f.c_seq);
    f.ids_ok = ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) && ids->contiguous &&
               ids->ne[1] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1;

    f.d_state     = s->ne[0];
    f.head_dim    = s->ne[1];
    f.n_head      = s->ne[2];
    f.state_slots = s->ne[3];
    f.n_tok       = x->ne[2];
    f.n_seqs      = x->ne[3];
    f.n_group     = B->ne[1];
    f.a_ne0       = A->ne[0];
    f.shapes_ok   = s->ne[0] > 0 && s->ne[1] > 0 && s->ne[2] > 0 && s->ne[3] > 0 &&
                    x->ne[0] == f.head_dim && x->ne[1] == f.n_head && B->ne[0] == f.d_state &&
                    B->ne[1] == f.n_group && B->ne[2] == f.n_tok && B->ne[3] == f.n_seqs &&
                    C->ne[0] == f.d_state && C->ne[1] == f.n_group && C->ne[2] == f.n_tok &&
                    C->ne[3] == f.n_seqs && dt->ne[0] == f.n_head && dt->ne[1] == f.n_tok &&
                    dt->ne[2] == f.n_seqs && dt->ne[3] == 1 && A->ne[1] == f.n_head &&
                    (A->ne[0] == 1 || A->ne[0] == f.d_state) && A->ne[2] == 1 && A->ne[3] == 1 &&
                    ids->ne[0] == f.n_seqs && out->ne[1] == 1 && out->ne[2] == 1 && out->ne[3] == 1;

    f.output_ok = out->contiguous && f.shapes_ok;
    if (f.output_ok) {
        const uint64_t max_elems = static_cast<uint64_t>(kSsmScanMaxElements);
        auto product = [max_elems](std::initializer_list<int64_t> factors, uint64_t & result) {
            uint64_t acc = 1;
            for (const int64_t factor : factors) {
                if (factor <= 0 || static_cast<uint64_t>(factor) > max_elems || acc > max_elems / static_cast<uint64_t>(factor)) {
                    return false;
                }
                acc *= static_cast<uint64_t>(factor);
            }
            result = acc;
            return true;
        };
        uint64_t y_elems = 0;
        uint64_t state_elems = 0;
        f.output_ok = product({ f.head_dim, f.n_head, f.n_tok, f.n_seqs }, y_elems) &&
                      product({ f.d_state, f.head_dim, f.n_head, f.n_seqs }, state_elems);
        if (f.output_ok) {
            const uint64_t k_planes = f.k_planes >= 1 ? static_cast<uint64_t>(f.k_planes) : 0;
            f.output_ok = f.k_planes >= 1 && out->ne[0] > 0 && k_planes <= max_elems &&
                          y_elems <= max_elems && state_elems <= max_elems &&
                          k_planes <= (max_elems + state_elems) / state_elems &&
                          static_cast<uint64_t>(out->ne[0]) == y_elems + k_planes * state_elems;
        }
    }

    const uint64_t max_bytes = static_cast<uint64_t>(kSsmScanMaxElements) * sizeof(float);
    auto binding_fits = [max_bytes](const Value & value) {
        return value.byte_count % sizeof(float) == 0 && value.byte_count > 0 && value.byte_count <= max_bytes;
    };
    f.extents_ok = binding_fits(*s) && binding_fits(*x) && binding_fits(*dt) && binding_fits(*A) &&
                   binding_fits(*B) && binding_fits(*C) && binding_fits(*out) && ids->byte_count > 0 &&
                   ids->byte_count % sizeof(int32_t) == 0 &&
                   ids->byte_count <= max_bytes;

    if (!ssm_scan_facts_supported(f)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(f.a_ne0 == 1 ? kSsmScanF32Kernel : kSsmScanMamba1F32Kernel);
    dispatch.kernel.integer_parameters = {
        { "n_head", f.n_head },       { "n_seqs", f.n_seqs },     { "n_tok", f.n_tok },
        { "head_dim", f.head_dim },   { "d_state", f.d_state },   { "n_group", f.n_group },
        { "k_planes", f.k_planes },   { "x_tok", static_cast<int64_t>(f.x_tok) },
        { "x_seq", static_cast<int64_t>(f.x_seq) },
        { "b_tok", static_cast<int64_t>(f.b_tok) },
        { "b_seq", static_cast<int64_t>(f.b_seq) },
        { "c_tok", static_cast<int64_t>(f.c_tok) },
        { "c_seq", static_cast<int64_t>(f.c_seq) },
    };
    dispatch.bindings.push_back({ s->id, 0, s->byte_count });
    dispatch.bindings.push_back({ x->id, 0, x->byte_count });
    dispatch.bindings.push_back({ dt->id, 0, dt->byte_count });
    dispatch.bindings.push_back({ A->id, 0, A->byte_count });
    dispatch.bindings.push_back({ B->id, 0, B->byte_count });
    dispatch.bindings.push_back({ C->id, 0, C->byte_count });
    dispatch.bindings.push_back({ ids->id, 0, ids->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_llm_ssm_scan_dispatch(DispatchRegistryBuilder & registry) {
    // Priority 50: below the HIP add-on's hip.ssm_scan_f32 (100), so an add-on build keeps its
    // K=1 route for models that serve today; the Loom kernels take the K>1 rollback form the add-on
    // declines and every K=1 shape when the add-on is disabled or absent.
    registry.add({
        "llm.ssm_scan.f32",
        GGML_OP_SSM_SCAN,
        DispatchMatchKind::SingleOp,
        50,
        DispatchSource::Llm,
        match_ssm_scan,
    });
}

}  // namespace ggml::hrx
