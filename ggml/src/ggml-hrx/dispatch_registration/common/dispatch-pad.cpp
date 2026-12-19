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
#include "dispatch-pad.h"
#include "dispatch-layout-utils.h"

#include "ggml.h"
#include "graph/graph-matcher.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace ggml::hrx {
namespace {

static constexpr KernelCatalogRef kPadTailKernel = GGML_HRX_KERNEL_REF("loom_libs", "ggml_pad_tail_f32");
static constexpr KernelCatalogRef kPadF32Kernel    = GGML_HRX_KERNEL_REF("loom_libs", "ggml_pad_f32");

// the kernel's index.assume bounds both counts to range(1, 2^30), exclusive
static constexpr int64_t kPadTailMaxElements = int64_t{ 1 } << 30;

static bool packed_f32(const Value & value) {
    size_t stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] != stride) {
            return false;
        }
        stride *= static_cast<size_t>(value.ne[i]);
    }
    return true;
}

// engine#3577: an f32 PAD with a packed output is "the source's elements in order, then zeros" exactly when every left
// pad is 0, no pad is circular, the axes below some axis k are unchanged, axis k grows at its end, and every axis above
// k is 1 in both. The no-KV-cache attention path pads K and V that way (along the token axis, k = 2); V is a strided
// view of the fused QKV output there, so the source may have any f32 element strides (read through them by the kernel).
static bool pad_is_tail(const PadParams & p, const Value & source, const Value & output) {
    if (p.circular != 0 || p.lp0 != 0 || p.lp1 != 0 || p.lp2 != 0 || p.lp3 != 0) {
        return false;
    }
    const int32_t right[GGML_MAX_DIMS] = { p.rp0, p.rp1, p.rp2, p.rp3 };
    int k = -1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (right[i] < 0 || output.ne[i] != source.ne[i] + right[i]) {
            return false;
        }
        if (right[i] > 0) {
            if (k >= 0) {
                return false;   // a second padded axis interleaves zeros with the source
            }
            k = i;
        }
    }
    if (k < 0) {
        return true;            // no padding at all: a copy
    }
    for (int i = k + 1; i < GGML_MAX_DIMS; ++i) {
        if (source.ne[i] != 1 || output.ne[i] != 1) {
            return false;
        }
    }
    return true;
}

static bool match_pad_tail_f32(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_PAD || node->inputs.size() != 1) {
        return false;
    }
    const PadParams * params = op_params_as<PadParams>(node->params);
    const Value *     source = context.graph.values().find(node->inputs[0]);
    const Value *     output = context.graph.values().find(node->output);
    if (params == nullptr || source == nullptr || output == nullptr || source->type != GGML_TYPE_F32 ||
        output->type != GGML_TYPE_F32 || !packed_f32(*output) ||
        output->alias_source.value >= 0 || source->storage == output->storage ||
        source->element_count <= 0 || output->element_count < source->element_count ||
        output->element_count >= kPadTailMaxElements || !pad_is_tail(*params, *source, *output)) {
        return false;
    }
    size_t source_span = 0;
    if (!strided_f32_storage_span_bytes(*source, source_span) ||
        static_cast<int64_t>(source_span / sizeof(float)) >= kPadTailMaxElements) {
        return false;
    }
    // the kernel declares every stride as range(1, 2^30): a zero stride (a broadcast view) or a larger one would fail the
    // kernel's compile instead of leaving the node to another route (review cl-flm)
    // (checked on the stride as emitted below: a size-1 axis is emitted as 1, whatever ggml set it to)
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const int64_t stride = source->ne[i] == 1 ? 1 : static_cast<int64_t>(source->nb[i] / sizeof(float));
        if (stride < 1 || stride >= kPadTailMaxElements) {
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kPadTailKernel);
    // Dynamic: element_count, source_count, source_span and source_ne2 all follow the input length; Exact would
    // compile one program per length (PR #523 review)
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.integer_parameters.emplace("element_count", output->element_count);
    dispatch.kernel.integer_parameters.emplace("source_count", source->element_count);
    dispatch.kernel.integer_parameters.emplace("source_span", static_cast<int64_t>(source_span / sizeof(float)));
    // the source token count (ne2 for the encoder's V): a launch argument, so one program serves every input length
    dispatch.kernel.integer_parameters.emplace("source_ne2", source->ne[2]);
    dispatch.kernel.compile_parameters.emplace("ggml.pad_tail_f32.ne0", std::to_string(source->ne[0]));
    dispatch.kernel.compile_parameters.emplace("ggml.pad_tail_f32.ne1", std::to_string(source->ne[1]));
    // An axis of size 1 always has coordinate 0, so its stride is never read; ggml still sets it from the axes below
    // (a 3-D view's nb[3] = nb[2] * ne[2], the token count again), so it is emitted as 1: otherwise every input length
    // would be its own program after all (PR #523 review).
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const int64_t stride = source->ne[i] == 1 ? 1 : static_cast<int64_t>(source->nb[i] / sizeof(float));
        dispatch.kernel.compile_parameters.emplace("ggml.pad_tail_f32.stride" + std::to_string(i),
                                                   std::to_string(stride));
    }
    // the source's whole strided span, from its storage root (a view's own id would bind only its byte_count)
    dispatch.bindings.push_back({ source->storage_root, source->storage_offset, source_span });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}


// The storage span a general PAD source reaches. Any whole-element innermost stride is allowed: the kernel indexes every
// axis with its own stride (offset = sum coord_i * stride_i), so a permuted / strided source is read correctly.
static bool pad_general_source_span_bytes(const Value & value, size_t & byte_count) {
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

// General zero PAD (orchestrator 2026-12-19, option 1: port the gap ops into our ggml-hrx): f32, circular == 0, any
// lp/rp >= 0 on all four axes, packed output, and the source is read through its own whole-element strides. Registered
// after common.pad_tail_f32 at the same priority, so the tail shapes keep that route and its one-program cache, and
// this matcher takes everything the tail matcher declines (left pads, two padded axes, an inner axis under an outer one).
static bool match_pad_general_f32(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_PAD || node->inputs.size() != 1) {
        return false;
    }
    const PadParams * params = op_params_as<PadParams>(node->params);
    const Value *     source = context.graph.values().find(node->inputs[0]);
    const Value *     output = context.graph.values().find(node->output);
    if (params == nullptr || source == nullptr || output == nullptr || source->type != GGML_TYPE_F32 ||
        output->type != GGML_TYPE_F32 || !packed_f32(*output) || output->alias_source.value >= 0 ||
        source->storage == output->storage || source->element_count <= 0 ||
        output->element_count < source->element_count || output->element_count >= kPadTailMaxElements ||
        params->circular != 0) {
        return false;
    }
    const int32_t left[GGML_MAX_DIMS]  = { params->lp0, params->lp1, params->lp2, params->lp3 };
    const int32_t right[GGML_MAX_DIMS] = { params->rp0, params->rp1, params->rp2, params->rp3 };
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (left[i] < 0 || right[i] < 0 ||
            output->ne[i] != source->ne[i] + static_cast<int64_t>(left[i]) + static_cast<int64_t>(right[i])) {
            return false;
        }
    }
    size_t source_span = 0;
    if (!pad_general_source_span_bytes(*source, source_span) ||
        static_cast<int64_t>(source_span / sizeof(float)) >= kPadTailMaxElements) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kPadF32Kernel);
    // one program for every shape: dims, left pads, strides and span are launch scalars
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.integer_parameters.emplace("element_count", output->element_count);
    dispatch.kernel.integer_parameters.emplace("out_ne0", output->ne[0]);
    dispatch.kernel.integer_parameters.emplace("out_ne1", output->ne[1]);
    dispatch.kernel.integer_parameters.emplace("out_ne2", output->ne[2]);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const int64_t stride = source->ne[i] == 1 ? 1 : static_cast<int64_t>(source->nb[i] / sizeof(float));
        if (stride < 1 || stride >= kPadTailMaxElements) {
            return false;
        }
        dispatch.kernel.integer_parameters.emplace("source_ne" + std::to_string(i), source->ne[i]);
        dispatch.kernel.integer_parameters.emplace("left_pad" + std::to_string(i), static_cast<int64_t>(left[i]));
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

void register_pad_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({ "common.pad_tail_f32", GGML_OP_PAD, DispatchMatchKind::SingleOp, 0, DispatchSource::Common,
                   match_pad_tail_f32 });
    // same priority, after pad_tail: tail shapes keep common.pad_tail_f32; everything else f32 non-circular is here
    registry.add({ "common.pad_f32", GGML_OP_PAD, DispatchMatchKind::SingleOp, 0, DispatchSource::Common,
                   match_pad_general_f32 });
}

}  // namespace ggml::hrx
