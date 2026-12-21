#include "ggml-backend.h"
#include "dispatch-copy.h"

#include "dispatch-layout-utils.h"
#include "dispatch_registration/llm/ssm-scan-support.h"
#include "graph/op-params.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

static constexpr uint64_t         kMaximumCopyElements = uint64_t{ 1 } << 30;
static constexpr KernelCatalogRef kCopyF32Kernel       = GGML_HRX_KERNEL_REF("loom_libs", "ggml_copy_f32");
static constexpr KernelCatalogRef kCastF32I32Kernel    = GGML_HRX_KERNEL_REF("loom_libs", "ggml_cast_f32_i32");
static constexpr int64_t kCastF32I32MaxElements = int64_t{ 1 } << 27;
static constexpr KernelCatalogRef kCopyStridedDestF32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_copy_strided_dest_f32");
static constexpr KernelCatalogRef kCopyStridedSourceF32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_copy_strided_source_f32");
static constexpr KernelCatalogRef kCopyStridedSourceF16Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_copy_strided_source_f16");
// a multi-plane concat is two copies per plane; llama.cpp's k_all has one plane per stream
static constexpr int64_t kMaximumConcatPlanes = 64;

static constexpr KernelCatalogRef kConcatDim0F32Kernel = GGML_HRX_KERNEL_REF("loom_libs", "ggml_concat_dim0_f32");
static constexpr KernelCatalogRef kConcatDim0StridedSourceF32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_concat_dim0_strided_source_f32");

static const Value * graph_value(const Graph & graph, ValueId id) {
    return graph.values().find(id);
}

static bool packed_f32_layout(const Value & value) {
    size_t expected_stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        // a dimension of extent 1 has no layout: its stride is never read
        if (value.ne[i] > 1 && value.nb[i] != expected_stride) {
            return false;
        }
        expected_stride *= static_cast<size_t>(value.ne[i]);
    }
    return true;
}

static bool f32_element_strides(const Value & value) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] <= 0 || value.nb[i] % sizeof(float) != 0) {
            return false;
        }
    }
    return value.byte_count % sizeof(float) == 0;
}

static void add_concat_strided_source_parameters(KernelSpecialization & kernel, const Value & lhs, const Value & rhs) {
    static constexpr const char * kPrefix = "ggml.concat_dim0_strided_source_f32.";
    kernel.integer_parameters.emplace("lhs_span", lhs.byte_count / sizeof(float));
    kernel.integer_parameters.emplace("rhs_span", rhs.byte_count / sizeof(float));
    kernel.compile_parameters.emplace(std::string(kPrefix) + "lhs_width", std::to_string(lhs.ne[0]));
    kernel.compile_parameters.emplace(std::string(kPrefix) + "rhs_width", std::to_string(rhs.ne[0]));
    kernel.compile_parameters.emplace(std::string(kPrefix) + "row_count",
                                      std::to_string(lhs.ne[1] * lhs.ne[2] * lhs.ne[3]));
    kernel.compile_parameters.emplace(std::string(kPrefix) + "row_ne1", std::to_string(lhs.ne[1]));
    kernel.compile_parameters.emplace(std::string(kPrefix) + "row_ne2", std::to_string(lhs.ne[2]));
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        kernel.compile_parameters.emplace(std::string(kPrefix) + "lhs_stride" + std::to_string(i),
                                          std::to_string(lhs.nb[i] / sizeof(float)));
        kernel.compile_parameters.emplace(std::string(kPrefix) + "rhs_stride" + std::to_string(i),
                                          std::to_string(rhs.nb[i] / sizeof(float)));
    }
}

// engine#3549: the storage span a strided copy source reaches. Unlike strided_f32_storage_span_bytes (layout-utils),
// any whole-element innermost stride is allowed: copy_strided_source_f32 indexes every axis with its own stride
// (offset = sum coord_i * stride_i), so a source whose innermost axis is strided -- qwen3vl / qwen2vl's spatial merge,
// ggml_cont of ggml_permute(inp, 1, 2, 0, 3) -- copies correctly. The shared helper keeps nb[0] == 4: its other
// callers' kernels assume a unit innermost stride.
static bool copy_source_span_bytes(const Value & value, size_t & byte_count) {
    if (value.type != GGML_TYPE_F32) {
        return false;
    }
    size_t max_offset = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] == 0 || value.nb[i] % sizeof(float) != 0) {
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

// engine#3382: a packed copy takes element_count as a workload argument, so one program serves any count
static bool make_copy_f32_dispatch(const Value & source, const Value & output, Dispatch & dispatch) {
    if (source.type != GGML_TYPE_F32 || output.type != GGML_TYPE_F32 || !output.contiguous ||
        !packed_f32_layout(output) || !f32_element_strides(source) || source.element_count <= 0 ||
        source.element_count != output.element_count ||
        static_cast<uint64_t>(source.element_count) > kMaximumCopyElements || source.storage == output.storage) {
        return false;
    }

    size_t source_span = source.byte_count;
    if (packed_f32_layout(source)) {
        dispatch.kernel = make_kernel_specialization(kCopyF32Kernel);
        dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    } else {
        if (!copy_source_span_bytes(source, source_span)) {
            return false;
        }
        const size_t source_span_elements = source_span / sizeof(float);
        if (source_span_elements > kMaximumCopyElements) {
            return false;
        }
        dispatch.kernel = make_kernel_specialization(kCopyStridedSourceF32Kernel);
        dispatch.kernel.integer_parameters.emplace("source_span", source_span_elements);
        dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f32.ne0", std::to_string(source.ne[0]));
        dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f32.ne1", std::to_string(source.ne[1]));
        dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f32.ne2", std::to_string(source.ne[2]));
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f32.stride" + std::to_string(i),
                                                       std::to_string(source.nb[i] / sizeof(float)));
        }
    }
    dispatch.kernel.integer_parameters.emplace("element_count", source.element_count);
    dispatch.bindings.push_back({ source.storage_root, source.storage_offset, source_span });
    dispatch.bindings.push_back({ output.id, 0, output.byte_count });
    return true;
}

// Inkling-2-Mini's dynamic convolution builds `CONT f16[256,128,8,1]` over a transposed F16 view whose innermost
// stride is not the element size (src/models/inkling2.cpp: `ggml_cont(ggml_transpose(window))`). An F16 tensor is
// copied element by element as F16; the two-byte words are not addressable as F32 pairs when dim0 is strided.
static bool packed_f16_layout(const Value & value) {
    size_t expected_stride = sizeof(ggml_fp16_t);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] > 1 && value.nb[i] != expected_stride) {
            return false;
        }
        expected_stride *= static_cast<size_t>(value.ne[i]);
    }
    return true;
}

static bool copy_source_span_f16(const Value & value, size_t & byte_count) {
    if (value.type != GGML_TYPE_F16) {
        return false;
    }
    size_t max_offset = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] == 0 || value.nb[i] % sizeof(ggml_fp16_t) != 0) {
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
    if (max_offset > std::numeric_limits<size_t>::max() - sizeof(ggml_fp16_t)) {
        return false;
    }
    byte_count = max_offset + sizeof(ggml_fp16_t);
    if (value.storage_offset > std::numeric_limits<size_t>::max() - byte_count) {
        return false;
    }
    return value.storage_offset + byte_count <= value.storage_byte_count;
}

static bool make_copy_f16_dispatch(const Value & source, const Value & output, Dispatch & dispatch) {
    if (source.type != GGML_TYPE_F16 || output.type != GGML_TYPE_F16 || !output.contiguous ||
        !packed_f16_layout(output) || source.element_count <= 0 || source.element_count != output.element_count ||
        static_cast<uint64_t>(source.element_count) > kMaximumCopyElements || source.storage == output.storage) {
        return false;
    }
    size_t source_span = 0;
    if (!copy_source_span_f16(source, source_span)) {
        return false;
    }
    const size_t source_span_elements = source_span / sizeof(ggml_fp16_t);
    if (source_span_elements > kMaximumCopyElements) {
        return false;
    }
    dispatch.kernel = make_kernel_specialization(kCopyStridedSourceF16Kernel);
    dispatch.kernel.integer_parameters.emplace("element_count", source.element_count);
    dispatch.kernel.integer_parameters.emplace("source_span", source_span_elements);
    dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f16.ne0", std::to_string(source.ne[0]));
    dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f16.ne1", std::to_string(source.ne[1]));
    dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f16.ne2", std::to_string(source.ne[2]));
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f16.stride" + std::to_string(i),
                                                   std::to_string(source.nb[i] / sizeof(ggml_fp16_t)));
    }
    dispatch.bindings.push_back({ source.storage_root, source.storage_offset, source_span });
    dispatch.bindings.push_back({ output.id, 0, output.byte_count });
    return true;
}

}  // namespace

// Exported for matchers that need a packed activation: everything a copy needs is in the anonymous namespace above, so this
// definition has to sit outside it -- an internal-linkage definition neither satisfies the declaration in dispatch-copy.h nor
// survives (it is dead in this file, and the linker then keeps an undefined reference to the extern name).
bool append_f16_cont_dispatch(const Value & source, ValueId destination, size_t destination_bytes, Dispatch & dispatch) {
    if (source.type != GGML_TYPE_F16 || source.element_count <= 0 ||
        static_cast<uint64_t>(source.element_count) > kMaximumCopyElements ||
        destination_bytes != static_cast<size_t>(source.element_count) * sizeof(ggml_fp16_t)) {
        return false;
    }
    size_t source_span = 0;
    if (!copy_source_span_f16(source, source_span)) {
        return false;
    }
    const size_t source_span_elements = source_span / sizeof(ggml_fp16_t);
    if (source_span_elements > kMaximumCopyElements || source.element_count > kMaximumCopyElements) {
        return false;
    }
    dispatch.kernel = make_kernel_specialization(kCopyStridedSourceF16Kernel);
    dispatch.kernel.integer_parameters.emplace("element_count", source.element_count);
    dispatch.kernel.integer_parameters.emplace("source_span", source_span_elements);
    dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f16.ne0", std::to_string(source.ne[0]));
    dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f16.ne1", std::to_string(source.ne[1]));
    dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f16.ne2", std::to_string(source.ne[2]));
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f16.stride" + std::to_string(i),
                                                   std::to_string(source.nb[i] / sizeof(ggml_fp16_t)));
    }
    dispatch.bindings.push_back({ source.storage_root, source.storage_offset, source_span });
    dispatch.bindings.push_back({ destination, 0, destination_bytes });
    return true;
}

bool append_f32_densify_dispatch(const Value & source, ValueId destination, size_t destination_bytes, Dispatch & dispatch) {
    const int64_t element_count = source.element_count;
    if (source.type != GGML_TYPE_F32 || !f32_element_strides(source) || element_count <= 0 ||
        static_cast<uint64_t>(element_count) > kMaximumCopyElements ||
        destination_bytes != static_cast<size_t>(element_count) * sizeof(float)) {
        return false;
    }

    size_t source_span = source.byte_count;
    if (packed_f32_layout(source)) {
        dispatch.kernel = make_kernel_specialization(kCopyF32Kernel);
    } else {
        if (!copy_source_span_bytes(source, source_span)) {
            return false;
        }
        const size_t source_span_elements = source_span / sizeof(float);
        if (source_span_elements > kMaximumCopyElements) {
            return false;
        }
        dispatch.kernel = make_kernel_specialization(kCopyStridedSourceF32Kernel);
        dispatch.kernel.integer_parameters.emplace("source_span", source_span_elements);
        dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f32.ne0", std::to_string(source.ne[0]));
        dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f32.ne1", std::to_string(source.ne[1]));
        dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f32.ne2", std::to_string(source.ne[2]));
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            dispatch.kernel.compile_parameters.emplace("ggml.copy_strided_source_f32.stride" + std::to_string(i),
                                                       std::to_string(source.nb[i] / sizeof(float)));
        }
    }
    dispatch.kernel.integer_parameters.emplace("element_count", element_count);
    dispatch.bindings.push_back({ source.storage_root, source.storage_offset, source_span });
    dispatch.bindings.push_back({ destination, 0, destination_bytes });
    return true;
}

namespace {

static bool match_copy_f32_dispatch(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CPY || node->inputs.size() != 2) {
        return false;
    }

    const Value * source = graph_value(context.graph, node->inputs[0]);
    const Value * target = graph_value(context.graph, node->inputs[1]);
    const Value * output = graph_value(context.graph, node->output);
    if (source == nullptr || target == nullptr || output == nullptr || target->type != GGML_TYPE_F32 ||
        !target->contiguous || !packed_f32_layout(*target) || target->element_count != output->element_count ||
        target->byte_count != output->byte_count || source->storage == target->storage) {
        return false;
    }

    Dispatch dispatch;
    if (!make_copy_f32_dispatch(*source, *output, dispatch)) {
        return false;
    }

    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool copy_word_image(const Value & value, Value & words) {
    if (value.type == GGML_TYPE_F32) {
        words = value;
        return true;
    }
    if (value.type != GGML_TYPE_I32) {
        return false;
    }
    words        = value;
    words.type   = GGML_TYPE_F32;
    return true;
}

// engine#4641: the F16 copy binds the source's storage root, as the F32 copy does. When that storage is the result of
// an op that writes in place (SET_ROWS returns a view of its destination: glm5-next and qwen4exp scatter the indexer
// selection into an F16 mask and then take ggml_cont of a view of it; minimax-m3 does the same with its block mask),
// the copy read the mask as it was before the scatter: all -inf, so every key was masked (test-llama-archs: NaN /
// NMSE ~1 where the CPU copy gave 1e-7). Until the binding can name the written value, such a source is left to the
// CPU, which is what happened to every F16 CONT before #706.
// The test is on the source tensor's own producer chain, not on the graph: the claim (device_supports_op) probes this
// matcher with a one-node graph that does not contain the writer, and a matcher that declined only in the full graph
// would turn the node into an unsupported HRX node instead of a CPU node. ggml collapses view_src to the storage
// root, so the writer is found by walking src[0] through the layout ops: the first non-layout producer wrote in place
// exactly when it is itself a view of something.
static bool layout_only_op(ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static bool source_written_in_place(const Value & source) {
    const ggml_tensor * tensor = source.tensor;
    for (int depth = 0; tensor != nullptr && depth < 64 && layout_only_op(tensor->op); ++depth) {
        tensor = tensor->src[0];
    }
    return tensor != nullptr && tensor->op != GGML_OP_NONE && tensor->view_src != nullptr;
}

// Test-only switch: re-enable the #706 F16 CONT/DUP route over a source written in place, so
// test-backend-ops can show the alias regression is RED without the #728 guard. Off by default; read on
// every match, no other route is affected.
static bool test_f16_cont_inplace_route_enabled() {
    const char * value = std::getenv("GGML_HRX_TEST_F16_CONT_INPLACE");
    return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

static bool match_cont_or_dup_f32_dispatch(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr) {
        return false;
    }
    const bool is_cont = node->op == GGML_OP_CONT;
    const bool is_dup = node->op == GGML_OP_DUP;
    const bool is_copy = is_cont || is_dup;
    const bool has_source = node->inputs.size() == 1;
    const bool matches = is_copy && has_source;
    if (!matches) {
        return false;
    }

    const Value * source = graph_value(context.graph, node->inputs[0]);
    const Value * output = graph_value(context.graph, node->output);
    if (source == nullptr || output == nullptr) {
        return false;
    }

    Dispatch dispatch;
    if (source->type == GGML_TYPE_F16 || output->type == GGML_TYPE_F16) {
        // Inkling-2-Mini's F16 CONT over a transposed window: both ends must be F16 and the source may have any
        // whole-element strides; the F16 copy kernel walks its axes element by element.
        if (source->type != GGML_TYPE_F16 || output->type != GGML_TYPE_F16 ||
            (!test_f16_cont_inplace_route_enabled() && source_written_in_place(*source)) ||
            !make_copy_f16_dispatch(*source, *output, dispatch)) {
            return false;
        }
    } else {
        // An I32 tensor is a word image of F32: both are 4-byte elements with the same strides and a byte count of
        // element_count * 4, and the copy moves words without interpreting them. DeepSeek-V4's csa mask index row
        // (CONT i32 [256]) was 21 nodes off HRX for want of this.
        Value source_words;
        Value output_words;
        if (!copy_word_image(*source, source_words) || !copy_word_image(*output, output_words) ||
            !make_copy_f32_dispatch(source_words, output_words, dispatch)) {
            return false;
        }
    }

    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// BACKLOG (#3849): a concat only moves bits, so an F16 concat is the F32 concat of its 32-bit words when no word straddles
// the two inputs: every value's innermost axis is an even number of packed halves and every other stride and offset is
// whole words. DeepSeek-V4 builds two per compressed layer (deepseek4.cpp, k_all on dim 2 and kq_mask on dim 0), and
// strict placement refused the model on them. The copy and concat kernels load and store each word unchanged.
static bool f32_words(const Value & value, Value & words) {
    words = value;
    if (value.type == GGML_TYPE_F32) {
        return true;
    }
    // I32 is a 4-byte word image of F32 (same strides, offsets and byte count): a concat of I32 index
    // tensors only moves words, so it is the F32 concat of its words (qwen4exp qsa selection, #3824).
    if (value.type == GGML_TYPE_I32) {
        words.type = GGML_TYPE_F32;
        return true;
    }
    if (value.type != GGML_TYPE_F16 || value.ne[0] <= 0 || value.ne[0] % 2 != 0 || value.nb[0] != sizeof(ggml_fp16_t) ||
        value.storage_offset % sizeof(float) != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (value.nb[i] % sizeof(float) != 0) {
            return false;
        }
    }
    words.type = GGML_TYPE_F32;
    words.ne[0] /= 2;
    words.nb[0]          = sizeof(float);
    words.element_count /= 2;
    return true;
}

// the concat's inputs and output as F32 values: all F32, I32 word images, or all F16 read as words (f32_words)
static bool concat_operands_as_f32(const Graph & graph, const GraphNode & node, Value & lhs, Value & rhs, Value & output) {
    const Value * lhs_value    = graph_value(graph, node.inputs[0]);
    const Value * rhs_value    = graph_value(graph, node.inputs[1]);
    const Value * output_value = graph_value(graph, node.output);
    if (lhs_value == nullptr || rhs_value == nullptr || output_value == nullptr ||
        lhs_value->type != output_value->type || rhs_value->type != output_value->type) {
        return false;
    }
    return f32_words(*lhs_value, lhs) && f32_words(*rhs_value, rhs) && f32_words(*output_value, output);
}

static bool match_concat_dim0_f32_dispatch(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CONCAT || node->inputs.size() != 2) {
        return false;
    }

    Value lhs_words;
    Value rhs_words;
    Value output_words;
    if (!concat_operands_as_f32(context.graph, *node, lhs_words, rhs_words, output_words)) {
        return false;
    }
    const Value * lhs    = &lhs_words;
    const Value * rhs    = &rhs_words;
    const Value * output = &output_words;
    if (lhs->type != GGML_TYPE_F32 ||
        rhs->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !packed_f32_layout(*output) || !f32_element_strides(*lhs) || !f32_element_strides(*rhs) || lhs->ne[0] <= 0 ||
        lhs->ne[0] > 65536 || rhs->ne[0] <= 0 || rhs->ne[0] > 65536 || output->ne[0] != lhs->ne[0] + rhs->ne[0] ||
        output->element_count <= 0 || static_cast<uint64_t>(output->element_count) > kMaximumCopyElements ||
        lhs->storage == rhs->storage || lhs->storage == output->storage || rhs->storage == output->storage) {
        return false;
    }
    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        if (lhs->ne[dim] != rhs->ne[dim] || lhs->ne[dim] != output->ne[dim]) {
            return false;
        }
    }

    const int64_t row_count = output->element_count / output->ne[0];
    if (row_count < 1 || row_count > 1048576) {
        return false;
    }

    Dispatch dispatch;
    if (packed_f32_layout(*lhs) && packed_f32_layout(*rhs)) {
        dispatch.kernel = make_kernel_specialization(kConcatDim0F32Kernel);
        dispatch.kernel.compile_parameters.emplace("ggml.concat_dim0_f32.lhs_width", std::to_string(lhs->ne[0]));
        dispatch.kernel.compile_parameters.emplace("ggml.concat_dim0_f32.rhs_width", std::to_string(rhs->ne[0]));
        dispatch.kernel.compile_parameters.emplace("ggml.concat_dim0_f32.row_count", std::to_string(row_count));
    } else {
        const size_t lhs_span = lhs->byte_count / sizeof(float);
        const size_t rhs_span = rhs->byte_count / sizeof(float);
        if (lhs_span > kMaximumCopyElements || rhs_span > kMaximumCopyElements) {
            return false;
        }
        dispatch.kernel = make_kernel_specialization(kConcatDim0StridedSourceF32Kernel);
        add_concat_strided_source_parameters(dispatch.kernel, *lhs, *rhs);
    }
    dispatch.bindings.push_back({ lhs->id, 0, lhs->byte_count });
    dispatch.bindings.push_back({ rhs->id, 0, rhs->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });

    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// engine#3660: ZAYA's previous-hidden-state shift is concat(prev_hs [n_embd, 1], cur[:, :T-1] [n_embd, T-1], dim 1) in
// every multi-token graph (zaya.cpp), 40 per graph, and no HRX matcher took a dim-1 concat, so strict placement refused
// every ZAYA file. With the output packed and every axis above the concat's of extent 1, a concat is the two inputs back
// to back: two copies, the second written at the first's byte length. BACKLOG (#3849): any dim from 1 up (DeepSeek-V4's
// k_all is a dim-2 concat of [512, 1, n] F16 key planes), F16 as words (f32_words). BACKLOG (#3849) line 76: several
// outer planes (the axes above the concat's; k_all has one per stream, 4 under llama-perplexity's default -b 2048) are
// the same two copies per plane, each plane's inputs and output bound at that plane's offsets.
static bool match_concat_dim1_f32_dispatch(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CONCAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * output_value = graph_value(context.graph, node->output);
    if (output_value == nullptr || output_value->tensor == nullptr) {
        return false;
    }
    const int dim = ggml_get_op_params_i32(output_value->tensor, 0);
    Value     lhs_words;
    Value     rhs_words;
    Value     output_words;
    if (dim < 1 || dim >= GGML_MAX_DIMS ||
        !concat_operands_as_f32(context.graph, *node, lhs_words, rhs_words, output_words)) {
        return false;
    }
    const Value * lhs    = &lhs_words;
    const Value * rhs    = &rhs_words;
    const Value * output = &output_words;
    if (!output->contiguous || !packed_f32_layout(*output)) {
        return false;
    }
    int64_t plane_count = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (i > dim && (lhs->ne[i] <= 0 || lhs->ne[i] != rhs->ne[i] || lhs->ne[i] != output->ne[i])) {
            return false;
        }
        if (i < dim && (lhs->ne[i] <= 0 || lhs->ne[i] != rhs->ne[i] || lhs->ne[i] != output->ne[i])) {
            return false;
        }
        if (i > dim) {
            plane_count *= output->ne[i];
        }
    }
    if (lhs->ne[dim] <= 0 || rhs->ne[dim] <= 0 || output->ne[dim] != lhs->ne[dim] + rhs->ne[dim] ||
        plane_count > kMaximumConcatPlanes) {
        return false;
    }

    // one outer plane of a value: the axes above the concat's at extent 1, the view moved to that plane's offset
    auto plane_of = [&](const Value & value, const int64_t (&at)[GGML_MAX_DIMS]) {
        Value plane         = value;
        plane.element_count = 1;
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            if (i > dim) {
                plane.storage_offset += static_cast<size_t>(at[i]) * value.nb[i];
                plane.ne[i] = 1;
            }
            plane.element_count *= plane.ne[i];
        }
        plane.byte_count = static_cast<size_t>(plane.element_count) * sizeof(float);
        return plane;
    };
    // the part of an output plane each input fills, as a Value of that input's shape over the output's storage
    auto part_of_output = [&](const Value & output_plane, const Value & input_plane) {
        Value part         = output_plane;
        part.ne[dim]       = input_plane.ne[dim];
        part.element_count = input_plane.element_count;
        part.byte_count    = static_cast<size_t>(part.element_count) * sizeof(float);
        return part;
    };
    std::vector<Dispatch> dispatches;
    for (int64_t plane = 0; plane < plane_count; ++plane) {
        int64_t at[GGML_MAX_DIMS] = { 0, 0, 0, 0 };
        for (int64_t i = dim + 1, rest = plane; i < GGML_MAX_DIMS; ++i) {
            at[i] = rest % output->ne[i];
            rest /= output->ne[i];
        }
        const Value lhs_plane    = plane_of(*lhs, at);
        const Value rhs_plane    = plane_of(*rhs, at);
        const Value output_plane = plane_of(*output, at);
        const Value lhs_rows     = part_of_output(output_plane, lhs_plane);
        const Value rhs_rows     = part_of_output(output_plane, rhs_plane);
        Dispatch    first;
        Dispatch    second;
        if (!make_copy_f32_dispatch(lhs_plane, lhs_rows, first) ||
            !make_copy_f32_dispatch(rhs_plane, rhs_rows, second)) {
            return false;
        }
        // make_copy_f32_dispatch binds its destination at offset 0: the plane starts at its own offset in the output
        // (packed, so storage_offset - output's is that plane's), and the second input's rows after the first's
        first.bindings[1].offset  = output_plane.storage_offset - output->storage_offset;
        second.bindings[1].offset = first.bindings[1].offset + lhs_rows.byte_count;
        if (second.bindings[1].offset + second.bindings[1].length > output->byte_count) {
            return false;
        }
        dispatches.push_back(std::move(first));
        dispatches.push_back(std::move(second));
    }

    match.covered_nodes.push_back(context.root_index);
    for (Dispatch & dispatch : dispatches) {
        match.dispatches.push_back(std::move(dispatch));
    }
    return true;
}

static bool same_shape(const Value & lhs, const Value & rhs) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (lhs.ne[i] != rhs.ne[i]) {
            return false;
        }
    }
    return true;
}

// The SSM_SCAN state-store copy into the recurrent cache when mem_size > n_seqs (the 4-slot unified-KV
// route): source is the packed state tail view of the SSM_SCAN output, destination is a strided 3-D view
// of the state cache (nb[1] == D*4, nb[2] == mem_size*D*4). Only that chain is claimed; every other
// strided-destination CPY keeps its existing route/CPU fallback.
static bool match_copy_strided_dest_f32_dispatch(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CPY || node->inputs.size() != 2 || !context.graph.has_index()) {
        return false;
    }
    const Value * source = graph_value(context.graph, node->inputs[0]);
    const Value * target = graph_value(context.graph, node->inputs[1]);
    const Value * output = graph_value(context.graph, node->output);
    if (source == nullptr || target == nullptr || output == nullptr || source->type != GGML_TYPE_F32 ||
        target->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 || !source->contiguous ||
        !packed_f32_layout(*source) || source->ne[3] != 1 || output->ne[3] != 1 || !same_shape(*source, *target) ||
        !same_shape(*target, *output) || !context.graph.values().same_storage(target->id, output->id) ||
        source->storage == output->storage || target->nb[0] != sizeof(float) || output->nb[0] != sizeof(float) ||
        target->ne[0] <= 0 || target->ne[1] <= 0 || target->ne[2] <= 0) {
        return false;
    }
    // A packed destination is common.copy_f32's route; this matcher is only the gap-stride view.
    if (target->contiguous && packed_f32_layout(*target)) {
        return false;
    }
    if (target->nb[1] != static_cast<size_t>(target->ne[0]) * sizeof(float) || target->nb[1] % sizeof(float) != 0 ||
        target->nb[2] == 0 || target->nb[2] % sizeof(float) != 0 || output->nb[1] != target->nb[1] ||
        output->nb[2] != target->nb[2]) {
        return false;
    }
    // Producer chain: source is a view of the SSM_SCAN output.
    const GraphNode * source_view = context.graph.index().producer(source->id);
    if (source_view == nullptr || source_view->op != GGML_OP_VIEW || source_view->inputs.size() != 1) {
        return false;
    }
    const GraphNode * scan = context.graph.index().producer(source_view->inputs[0]);
    if (scan == nullptr || scan->op != GGML_OP_SSM_SCAN) {
        return false;
    }
    const int64_t row_width = target->ne[0];
    const int64_t n1        = target->ne[1];
    const int64_t n2        = target->ne[2];
    uint64_t element_count = 1;
    // Clamp to max_elems - 1: every extent/stride/offset is an index or count admitted into the kernel's
    // range(..., 134217727) assumes.
    const uint64_t max_elems = static_cast<uint64_t>(kSsmScanMaxElements) - 1;
    for (const int64_t factor : { row_width, n1, n2 }) {
        const uint64_t f = static_cast<uint64_t>(factor);
        if (f == 0 || element_count > max_elems / f) {
            return false;
        }
        element_count *= f;
    }
    const auto stride_elements = [max_elems](uint64_t bytes, uint64_t & out) {
        if (bytes % sizeof(float) != 0) {
            return false;
        }
        out = bytes / sizeof(float);
        return out <= max_elems;
    };
    uint64_t s_nb1 = 0, s_nb2 = 0, d_nb1 = 0, d_nb2 = 0;
    if (!stride_elements(source->nb[1], s_nb1) || !stride_elements(source->nb[2], s_nb2) ||
        !stride_elements(target->nb[1], d_nb1) || !stride_elements(target->nb[2], d_nb2)) {
        return false;
    }
    // With ne2 > 1 the source's dim-2 stride is part of the packed layout; check it explicitly (with
    // ne2 == 1 the kernel's i2 is always 0, and the raw byte stride above is still validated).
    if (source->ne[2] > 1 && source->nb[2] != source->nb[1] * static_cast<size_t>(source->ne[1])) {
        return false;
    }
    const uint64_t max_bytes = max_elems * sizeof(float);
    if (source->byte_count == 0 || source->byte_count > max_bytes || output->byte_count == 0 ||
        output->byte_count > max_bytes) {
        return false;
    }
    const uint64_t max_src = (static_cast<uint64_t>(row_width) - 1) + (static_cast<uint64_t>(n1) - 1) * s_nb1 +
                             (static_cast<uint64_t>(n2) - 1) * s_nb2;
    const uint64_t max_dst = (static_cast<uint64_t>(row_width) - 1) + (static_cast<uint64_t>(n1) - 1) * d_nb1 +
                             (static_cast<uint64_t>(n2) - 1) * d_nb2;
    if (max_src > max_elems || max_dst > max_elems) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kCopyStridedDestF32Kernel);
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.integer_parameters = {
        { "element_count", static_cast<int64_t>(element_count) },
        { "row_width", row_width },
        { "ne1", n1 },
        { "ne2", n2 },
        { "src_nb1", static_cast<int64_t>(s_nb1) },
        { "src_nb2", static_cast<int64_t>(s_nb2) },
        { "dst_nb1", static_cast<int64_t>(d_nb1) },
        { "dst_nb2", static_cast<int64_t>(d_nb2) },
    };
    dispatch.bindings.push_back({ source->storage_root, source->storage_offset, source->byte_count });
    dispatch.bindings.push_back({ output->storage_root, output->storage_offset, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// The same kernel for a strided destination that is pinned to this device: the delta-net replay stores the pending
// gate / beta rows of the new tokens into slots of the pending-input cache that are wider than the row (glm5-next:
// CPY f32[1,16,3,1] into a cache view with nb[1] = 512), and the cache lives in device memory. The node cannot leave
// HRX, common.copy_f32 wants a packed destination, and with no dispatch the graph failed ("unsupported HRX node ...
// CPY ... <-VIEW", test-llama-archs glm5-next, engine #4625).
static bool match_copy_strided_dest_device_f32_dispatch(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CPY || node->inputs.size() != 2 || !context.graph.has_index()) {
        return false;
    }
    const Value * source = graph_value(context.graph, node->inputs[0]);
    const Value * target = graph_value(context.graph, node->inputs[1]);
    const Value * output = graph_value(context.graph, node->output);
    if (source == nullptr || target == nullptr || output == nullptr || source->type != GGML_TYPE_F32 ||
        target->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32 ||
        !packed_f32_layout(*source) || source->ne[3] != 1 || output->ne[3] != 1 || !same_shape(*source, *target) ||
        !same_shape(*target, *output) || !context.graph.values().same_storage(target->id, output->id) ||
        source->storage == output->storage || target->nb[0] != sizeof(float) || output->nb[0] != sizeof(float) ||
        target->ne[0] <= 0 || target->ne[1] <= 0 || target->ne[2] <= 0) {
        return false;
    }
    // A packed destination is common.copy_f32's route; this matcher is only the gap-stride view.
    if (target->contiguous && packed_f32_layout(*target)) {
        return false;
    }
    // Rows and planes may be spaced apart but must not overlap: each destination element is written once.
    if (target->nb[1] % sizeof(float) != 0 || target->nb[1] < static_cast<size_t>(target->ne[0]) * sizeof(float) ||
        target->nb[2] % sizeof(float) != 0 || target->nb[2] < static_cast<size_t>(target->ne[1]) * target->nb[1] ||
        output->nb[1] != target->nb[1] || output->nb[2] != target->nb[2]) {
        return false;
    }
    // Only a destination that already lives in this device's memory: such a node cannot move to another backend
    // (device_supports_op claims it for that reason), so without a dispatch the graph fails. Any other strided
    // copy keeps its placement.
    const ggml_tensor * pinned = target->kind == ValueKind::External ? target->tensor : nullptr;
    while (pinned != nullptr && pinned->view_src != nullptr) {
        pinned = pinned->view_src;
    }
    if (pinned == nullptr || pinned->buffer == nullptr || ggml_backend_buffer_is_host(pinned->buffer)) {
        return false;
    }
    const int64_t row_width = target->ne[0];
    const int64_t n1        = target->ne[1];
    const int64_t n2        = target->ne[2];
    uint64_t element_count = 1;
    // Clamp to max_elems - 1: every extent/stride/offset is an index or count admitted into the kernel's
    // range(..., 134217727) assumes.
    const uint64_t max_elems = static_cast<uint64_t>(kSsmScanMaxElements) - 1;
    for (const int64_t factor : { row_width, n1, n2 }) {
        const uint64_t f = static_cast<uint64_t>(factor);
        if (f == 0 || element_count > max_elems / f) {
            return false;
        }
        element_count *= f;
    }
    const auto stride_elements = [max_elems](uint64_t bytes, uint64_t & out) {
        if (bytes % sizeof(float) != 0) {
            return false;
        }
        out = bytes / sizeof(float);
        return out <= max_elems;
    };
    uint64_t s_nb1 = 0, s_nb2 = 0, d_nb1 = 0, d_nb2 = 0;
    if (!stride_elements(source->nb[1], s_nb1) || !stride_elements(source->nb[2], s_nb2) ||
        !stride_elements(target->nb[1], d_nb1) || !stride_elements(target->nb[2], d_nb2)) {
        return false;
    }
    // With ne2 > 1 the source's dim-2 stride is part of the packed layout; check it explicitly (with
    // ne2 == 1 the kernel's i2 is always 0, and the raw byte stride above is still validated).
    if (source->ne[2] > 1 && source->nb[2] != source->nb[1] * static_cast<size_t>(source->ne[1])) {
        return false;
    }
    const uint64_t max_bytes = max_elems * sizeof(float);
    if (source->byte_count == 0 || source->byte_count > max_bytes || output->byte_count == 0 ||
        output->byte_count > max_bytes) {
        return false;
    }
    const uint64_t max_src = (static_cast<uint64_t>(row_width) - 1) + (static_cast<uint64_t>(n1) - 1) * s_nb1 +
                             (static_cast<uint64_t>(n2) - 1) * s_nb2;
    const uint64_t max_dst = (static_cast<uint64_t>(row_width) - 1) + (static_cast<uint64_t>(n1) - 1) * d_nb1 +
                             (static_cast<uint64_t>(n2) - 1) * d_nb2;
    if (max_src > max_elems || max_dst > max_elems) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kCopyStridedDestF32Kernel);
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.integer_parameters = {
        { "element_count", static_cast<int64_t>(element_count) },
        { "row_width", row_width },
        { "ne1", n1 },
        { "ne2", n2 },
        { "src_nb1", static_cast<int64_t>(s_nb1) },
        { "src_nb2", static_cast<int64_t>(s_nb2) },
        { "dst_nb1", static_cast<int64_t>(d_nb1) },
        { "dst_nb2", static_cast<int64_t>(d_nb2) },
    };
    dispatch.bindings.push_back({ source->storage_root, source->storage_offset, source->byte_count });
    dispatch.bindings.push_back({ output->storage_root, output->storage_offset, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// The conv-state slot-order chain: arange(0, K, 1) -> scale_bias(-1, K-1) -> cast(I32). Values are finite integers in range.
static bool cast_source_is_arange_chain(const DispatchMatchContext & context, const Value & source) {
    if (!context.graph.has_index()) {
        return false;
    }
    const GraphNode * scale_node = context.graph.index().producer(source.id);
    if (scale_node == nullptr || scale_node->op != GGML_OP_SCALE || scale_node->inputs.empty()) {
        return false;
    }
    const ScaleParams * scale_params = op_params_as<ScaleParams>(scale_node->params);
    if (scale_params == nullptr || scale_params->scale != -1.0f ||
        scale_params->bias != static_cast<float>(source.element_count - 1)) {
        return false;
    }
    const GraphNode * arange_node = context.graph.index().producer(scale_node->inputs[0]);
    if (arange_node == nullptr || arange_node->op != GGML_OP_ARANGE) {
        return false;
    }
    const ArangeParams * arange_params = op_params_as<ArangeParams>(arange_node->params);
    return arange_params != nullptr && arange_params->start == 0.0f && arange_params->step == 1.0f &&
           arange_params->stop == static_cast<float>(source.element_count);
}

// The unfused QSA selection scatter index (qwen4exp and glm5-next build_qsa_mask): the cast source is
// add(mul(sub(idx_f, dump), live), dump), i.e. an ADD whose inputs include a MUL over a SUB. Their values are
// finite selection cell indices / dump rows (<= n_kv + n_sel), never NaN or out of range. Other F32->I32
// casts (GroveMoE expert ids, sampler masks, dspark/minimax/granite-switch indices) stay on the CPU.
static bool cast_source_is_qsa_selection(const DispatchMatchContext & context, const Value & source) {
    if (!context.graph.has_index()) {
        return false;
    }
    const GraphNode * add = context.graph.index().producer(source.id);
    if (add == nullptr || add->op != GGML_OP_ADD) {
        return false;
    }
    for (const ValueId input : add->inputs) {
        const GraphNode * mul = context.graph.index().producer(input);
        if (mul == nullptr || mul->op != GGML_OP_MUL) {
            continue;
        }
        for (const ValueId mul_input : mul->inputs) {
            const GraphNode * sub = context.graph.index().producer(mul_input);
            if (sub != nullptr && sub->op == GGML_OP_SUB) {
                return true;
            }
        }
    }
    return false;
}

static bool match_cast_f32_i32_dispatch(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CPY || node->inputs.size() != 2) {
        return false;
    }
    const Value * source = graph_value(context.graph, node->inputs[0]);
    const Value * target = graph_value(context.graph, node->inputs[1]);
    const Value * output = graph_value(context.graph, node->output);
    if (source == nullptr || target == nullptr || output == nullptr || source->type != GGML_TYPE_F32 ||
        target->type != GGML_TYPE_I32 || output->type != GGML_TYPE_I32 || !source->contiguous ||
        !packed_f32_layout(*source) || !target->contiguous || !packed_f32_layout(*target) || !output->contiguous ||
        !packed_f32_layout(*output) || source->element_count <= 0 ||
        source->element_count >= kCastF32I32MaxElements ||
        source->element_count != target->element_count || source->element_count != output->element_count ||
        source->byte_count != static_cast<size_t>(source->element_count) * sizeof(float) ||
        target->byte_count != static_cast<size_t>(source->element_count) * sizeof(int32_t) ||
        output->byte_count != target->byte_count || source->storage == output->storage ||
        !same_shape(*source, *output)) {
        return false;
    }
    if (!cast_source_is_arange_chain(context, *source) && !cast_source_is_qsa_selection(context, *source)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kCastF32I32Kernel);
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.integer_parameters.emplace("element_count", source->element_count);
    dispatch.bindings.push_back({ source->storage_root, source->storage_offset, source->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_copy_dispatch(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.copy_f32",
        GGML_OP_CPY,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_copy_f32_dispatch,
    });
    registry.add({
        "common.copy_strided_dest_f32",
        GGML_OP_CPY,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_copy_strided_dest_f32_dispatch,
    });
    registry.add({
        "common.copy_strided_dest_device_f32",
        GGML_OP_CPY,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_copy_strided_dest_device_f32_dispatch,
    });
    registry.add({
        "common.cast_f32_i32",
        GGML_OP_CPY,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_cast_f32_i32_dispatch,
    });
    registry.add({
        "common.cont_f32",
        GGML_OP_CONT,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_cont_or_dup_f32_dispatch,
    });
    registry.add({
        "common.dup_f32",
        GGML_OP_DUP,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_cont_or_dup_f32_dispatch,
    });
    registry.add({
        "common.concat_dim0_f32",
        GGML_OP_CONCAT,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_concat_dim0_f32_dispatch,
    });
    registry.add({
        "common.concat_dim1_f32",   // engine#3660; dims 2 and 3 and F16 too since BACKLOG (#3849)
        GGML_OP_CONCAT,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_concat_dim1_f32_dispatch,
    });
}

}  // namespace ggml::hrx
