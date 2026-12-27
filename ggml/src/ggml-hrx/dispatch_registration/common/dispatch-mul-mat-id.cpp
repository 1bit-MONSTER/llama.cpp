#include "dispatch-mul-mat-id.h"

#include "dispatch-mul-mat-id-common.h"
#include "ggml.h"
#include "mul-mat-id-admission.h"
#include "graph/graph-matcher.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

static constexpr KernelCatalogRef kMulMatIdRocmFp4FastF32Kernel =
    GGML_HRX_KERNEL_REF("hrx_rocmfp4_fast", "ggml_mul_mat_id_rocmfp4_f32");
static constexpr KernelCatalogRef kMulMatIdRocmFp4F32Kernel =
    GGML_HRX_KERNEL_REF("hrx", "ggml_mul_mat_id_rocmfp4_f32");
static constexpr KernelCatalogRef kMulMatIdF32F32WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_f32_f32_wmma");
static constexpr KernelCatalogRef kMulMatIdPostOpsF32F32WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_postops_f32_f32_wmma");
static constexpr KernelCatalogRef kMulMatIdPostOpsNextRmsNormF32F32WmmaKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_postops_next_rmsnorm_f32_f32_wmma");
static constexpr KernelCatalogRef kMulMatIdTiledScaledF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_tiled_input_f32_scaled_publish_f32");
static constexpr KernelCatalogRef kMulMatIdSkinnyScaledF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_skinny_input_f32_scaled_publish_f32");
// NVFP4 routed experts accumulate in f32: the existing scaled kernels above use f16 fragment
// accumulators (engine f16 accumulator rows), whose partial sums overflow to inf on NVFP4
// (upstream PR 33266). This kernel keeps the same per-expert scale epilogue on the f32 core.
static constexpr KernelCatalogRef kMulMatIdScaledF32AccumPublishKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_scaled_f32_accum_publish_f32");

struct MulMatIdPostOpsMatch {
    CommonMulMatIdMatch            root;
    const Value *                  bias              = nullptr;
    const Value *                  residual_input    = nullptr;
    const Value *                  residual_output   = nullptr;
    const Value *                  norm_weight       = nullptr;
    const Value *                  normalized_output = nullptr;
    std::vector<const GraphNode *> add_nodes;
    const GraphNode *              rms_node     = nullptr;
    const GraphNode *              mul_node     = nullptr;
    KernelCatalogRef               kernel       = {};
    float                          epsilon      = 0.0f;
    bool                           has_bias     = false;
    bool                           has_residual = false;
    bool                           has_rmsnorm  = false;

    bool matched() const {
        return root.matched() && residual_output != nullptr && kernel.id != kUncatalogedKernelId &&
               (has_bias || has_residual);
    }
};

static bool is_bias_shape(const Value & value, int64_t output_size) {
    if (value.type != GGML_TYPE_F32 || !value.contiguous || value.ne[0] != output_size) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] != 1) {
            return false;
        }
    }
    return true;
}

static MulMatIdPostOpsMatch match_mul_mat_id_postops(const DispatchMatchContext & context) {
    MulMatIdPostOpsMatch      match;
    const CommonMulMatIdMatch root = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!root.matched() || !context.graph.has_index()) {
        return match;
    }

    const Value * current = root.output;
    for (int add_index = 0; add_index < 2; ++add_index) {
        const GraphNode * add_node =
            common_mul_mat_id_find_only_consumer_with_op(context.graph, current->id, GGML_OP_ADD);
        if (add_node == nullptr || !common_mul_mat_id_binary_node_is_add(*add_node)) {
            break;
        }

        const bool current_is_lhs = add_node->inputs[0] == current->id;
        const bool current_is_rhs = add_node->inputs[1] == current->id;
        if (!current_is_lhs && !current_is_rhs) {
            return {};
        }

        const ValueId other_id = current_is_lhs ? add_node->inputs[1] : add_node->inputs[0];
        const Value * other    = common_mul_mat_id_graph_value(context.graph, other_id);
        const Value * output   = common_mul_mat_id_graph_value(context.graph, add_node->output);
        if (other == nullptr || output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
            !common_mul_mat_id_same_shape(*root.output, *output)) {
            return {};
        }

        if (!match.has_bias && is_bias_shape(*other, root.output_size)) {
            match.bias = other;
            match.add_nodes.push_back(add_node);
            match.has_bias = true;
            current        = output;
            continue;
        }

        if (!match.has_residual && other->type == GGML_TYPE_F32 && other->contiguous &&
            common_mul_mat_id_same_shape(*root.output, *other)) {
            match.residual_input = other;
            match.add_nodes.push_back(add_node);
            match.has_residual = true;
            current            = output;
            continue;
        }

        break;
    }

    if (!match.has_bias && !match.has_residual) {
        return {};
    }

    match.residual_output = current;

    const bool may_match_next_rmsnorm =
        match.has_residual && common_mul_mat_id_supported_rmsnorm_hidden_size(root.output_size);
    if (may_match_next_rmsnorm) {
        const GraphNode * rms_node =
            common_mul_mat_id_find_single_consumer_with_op(context.graph, current->id, GGML_OP_RMS_NORM);
        if (rms_node != nullptr && rms_node->inputs.size() == 1) {
            const RmsNormParams * rms_params = op_params_as<RmsNormParams>(rms_node->params);
            const Value *         rms_output = common_mul_mat_id_graph_value(context.graph, rms_node->output);
            if (rms_params != nullptr && std::isfinite(rms_params->eps) && rms_params->eps > 0.0f &&
                rms_output != nullptr && rms_output->type == GGML_TYPE_F32 && rms_output->contiguous &&
                common_mul_mat_id_same_shape(*current, *rms_output)) {
                const GraphNode * mul_node =
                    common_mul_mat_id_find_single_consumer_with_op(context.graph, rms_node->output, GGML_OP_MUL);
                if (mul_node != nullptr && common_mul_mat_id_binary_node_is_mul(*mul_node)) {
                    const bool rms_is_lhs = mul_node->inputs[0] == rms_node->output;
                    const bool rms_is_rhs = mul_node->inputs[1] == rms_node->output;
                    if (rms_is_lhs || rms_is_rhs) {
                        const ValueId norm_weight_id = rms_is_lhs ? mul_node->inputs[1] : mul_node->inputs[0];
                        const Value * norm_weight    = common_mul_mat_id_graph_value(context.graph, norm_weight_id);
                        const Value * normalized_output =
                            common_mul_mat_id_graph_value(context.graph, mul_node->output);
                        if (norm_weight != nullptr && normalized_output != nullptr &&
                            norm_weight->type == GGML_TYPE_F32 && normalized_output->type == GGML_TYPE_F32 &&
                            norm_weight->contiguous && normalized_output->contiguous &&
                            common_mul_mat_id_is_weight_shape(*norm_weight, root.output_size) &&
                            common_mul_mat_id_same_shape(*current, *normalized_output)) {
                            match.norm_weight       = norm_weight;
                            match.normalized_output = normalized_output;
                            match.rms_node          = rms_node;
                            match.mul_node          = mul_node;
                            match.epsilon           = rms_params->eps;
                            match.has_rmsnorm       = true;
                        }
                    }
                }
            }
        }
    }

    match.root   = root;
    match.kernel = match.has_rmsnorm ? kMulMatIdPostOpsNextRmsNormF32F32WmmaKernel : kMulMatIdPostOpsF32F32WmmaKernel;
    return match;
}

}  // namespace

static bool match_mul_mat_id_rocmfp4_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const GraphNode * node = context.root_node;
    if (!node || node->op != GGML_OP_MUL_MAT_ID || (node->inputs.size() != 3 && node->inputs.size() != 4)) {
        return false;
    }
    const Value * weight = common_mul_mat_id_graph_value(context.graph, node->inputs[0]);
    const Value * input  = common_mul_mat_id_graph_value(context.graph, node->inputs[1]);
    const Value * ids    = common_mul_mat_id_graph_value(context.graph, node->inputs[2]);
    const Value * scale  = node->inputs.size() == 4 ? common_mul_mat_id_graph_value(context.graph, node->inputs[3]) : nullptr;
    const Value * output = common_mul_mat_id_graph_value(context.graph, node->output);
    // Graph import compacts null slots. A lone src[4] must never be read as a weight scale.
    if ((node->inputs.size() == 4 && !scale) || !rocmfp4_mul_mat_id_supported(weight, input, ids, scale, output) ||
        (output->tensor && output->tensor->src[4])) {
        return false;
    }

    Dispatch dispatch;
    // On gfx1151 the packed decoder helps FAST but slows dual-scale prefill.
    const bool packed_fast = weight->type == GGML_TYPE_Q4_0_ROCMFP4_FAST &&
                             context.target && context.target->architecture == "gfx1151";
    dispatch.kernel = make_kernel_specialization(packed_fast ? kMulMatIdRocmFp4FastF32Kernel :
                                                               kMulMatIdRocmFp4F32Kernel);
    auto & params = dispatch.kernel.integer_parameters;
    params.emplace("input_size", weight->ne[0]);
    params.emplace("output_size", weight->ne[1]);
    params.emplace("token_count", ids->ne[1]);
    params.emplace("route_count", ids->ne[0]);
    params.emplace("input_route_count", input->ne[1]);
    params.emplace("expert_count", weight->ne[2]);
    params.emplace("route_stride", ids->ne[1] == 1 ? ids->ne[0] : int64_t(ids->nb[1] / sizeof(int32_t)));
    params.emplace("block_bytes", int64_t(weight->nb[0]));
    params.emplace("dual_scale", weight->type == GGML_TYPE_Q4_0_ROCMFP4 ? 1 : 0);
    params.emplace("has_scale", scale ? 1 : 0);
    // The unscaled path never reads the scale slot. Bind an existing read-only buffer.
    for (const Value * value : { input, weight, ids, scale ? scale : input, output }) {
        dispatch.bindings.push_back({ value->id, 0, value->byte_count });
    }
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_mul_mat_id_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const CommonMulMatIdMatch match =
        common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan, false,
            context.target && context.target->architecture == "gfx1151");
    if (!match.matched()) {
        return false;
    }

    CommandPlanMoeRoutingBundle routing_bundle;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, match, dispatch_match, routing_bundle)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatIdF32F32WmmaKernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_size",
                                               common_mul_mat_id_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.output_size",
                                               common_mul_mat_id_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.expert_count",
                                               common_mul_mat_id_to_config_value(match.expert_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.route_count",
                                               common_mul_mat_id_to_config_value(match.route_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_route_count",
                                               common_mul_mat_id_to_config_value(match.input_route_count));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id.weight_format",
        common_mul_mat_id_to_config_value(match.config_format()));
    dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    dispatch.bindings.push_back({ routing_bundle.expert_table, 0, routing_bundle.expert_table_byte_count });
    dispatch.bindings.push_back({ routing_bundle.partition_table, 0, routing_bundle.partition_table_byte_count });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool common_mul_mat_id_is_skinny_route(const CommonMulMatIdMatch & match) {
    return match.matched() && match.token_count <= 5;
}

struct MulMatIdExpertScaleMatch {
    CommonMulMatIdMatch root;
    const Value *        scale        = nullptr;
    const Value *        output       = nullptr;
    const GraphNode *    repeat       = nullptr;
    const GraphNode *    gather       = nullptr;
    const GraphNode *    multiply     = nullptr;
    int64_t              route_stride = 0;

    bool matched() const {
        return root.matched() && scale != nullptr && output != nullptr && repeat != nullptr && gather != nullptr &&
               multiply != nullptr;
    }
};

static MulMatIdExpertScaleMatch match_mul_mat_id_expert_scale(const DispatchMatchContext & context) {
    MulMatIdExpertScaleMatch match;
    const CommonMulMatIdMatch root =
        common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!root.matched()) {
        return match;
    }

    const bool has_gemma_experts = root.expert_count == 128;
    const bool has_eight_routes = root.route_count == 8;
    const bool has_gemma_routing = has_gemma_experts && has_eight_routes;
    const bool has_supported_format = root.weight_format == CommonMulMatWeightFormat::Q4K ||
                                      root.weight_format == CommonMulMatWeightFormat::Q6K ||
                                      root.weight_format == CommonMulMatWeightFormat::Q5_1 ||
                                      root.weight_format == CommonMulMatWeightFormat::Q8_0;
    const bool has_transient_matmul_output = root.output->kind == ValueKind::Transient;
    const bool has_eligible_root = has_gemma_routing && has_supported_format && has_transient_matmul_output;
    if (!has_eligible_root) {
        return {};
    }

    const GraphNode * multiply =
        common_mul_mat_id_find_only_consumer_with_op(context.graph, root.output->id, GGML_OP_MUL);
    const bool has_multiply = multiply != nullptr && common_mul_mat_id_binary_node_is_mul(*multiply) &&
                              multiply->inputs[0] == root.output->id;
    if (!has_multiply) {
        return {};
    }

    const Value * selected = common_mul_mat_id_graph_value(context.graph, multiply->inputs[1]);
    const Value * output = common_mul_mat_id_graph_value(context.graph, multiply->output);
    const bool has_values = selected != nullptr && output != nullptr;
    if (!has_values) {
        return {};
    }
    const GraphNode * gather = context.graph.index().producer(selected->id);
    const bool has_gather = gather != nullptr && gather->op == GGML_OP_GET_ROWS && gather->inputs.size() == 2;
    const bool has_selected_shape = selected->type == GGML_TYPE_F32 &&
                                    common_mul_mat_id_is_shape(*selected, 1, 8, root.token_count, 1);
    const bool has_output_shape = output->type == GGML_TYPE_F32 && output->contiguous &&
                                  common_mul_mat_id_same_shape(*output, *root.output);
    const bool has_selected_consumer =
        context.graph.index().consumers(selected->id).size() == 1 &&
        context.graph.index().consumers(selected->id).front() == multiply;
    const bool has_scale_gather = has_gather && has_selected_shape && has_output_shape && has_selected_consumer;
    if (!has_scale_gather) {
        return {};
    }
    const bool uses_same_ids = gather->inputs[1] == root.route_ids->id;
    if (!uses_same_ids) {
        return {};
    }

    const Value * repeated = common_mul_mat_id_graph_value(context.graph, gather->inputs[0]);
    const GraphNode * repeat = repeated == nullptr ? nullptr : context.graph.index().producer(repeated->id);
    const bool has_repeat = repeat != nullptr && repeat->op == GGML_OP_REPEAT && repeat->inputs.size() == 1;
    const bool has_repeat_shape = repeated != nullptr && repeated->type == GGML_TYPE_F32 &&
                                  common_mul_mat_id_is_shape(*repeated, 1, 128, root.token_count, 1) &&
                                  repeated->kind == ValueKind::Transient;
    const bool has_repeat_consumer = repeated != nullptr &&
                                     context.graph.index().consumers(repeated->id).size() == 1 &&
                                     context.graph.index().consumers(repeated->id).front() == gather;
    const bool has_scale_repeat = has_repeat && has_repeat_shape && has_repeat_consumer;
    if (!has_scale_repeat) {
        return {};
    }

    const Value * scale = common_mul_mat_id_graph_value(context.graph, repeat->inputs[0]);
    const bool has_scale_shape = scale != nullptr && scale->type == GGML_TYPE_F32 && scale->contiguous &&
                                 common_mul_mat_id_is_shape(*scale, 1, 128, 1, 1) &&
                                 scale->byte_count == 128 * sizeof(float);
    const bool has_contiguous_repeat = repeated->contiguous;
    const bool has_scale_source = has_scale_shape && has_contiguous_repeat;
    if (!has_scale_source) {
        return {};
    }

    const bool has_id_columns = root.route_ids->nb[0] == sizeof(int32_t) &&
                                root.route_ids->nb[1] % sizeof(int32_t) == 0;
    if (!has_id_columns) {
        return {};
    }
    const int64_t route_stride = static_cast<int64_t>(root.route_ids->nb[1] / sizeof(int32_t));
    const bool has_supported_stride = route_stride >= 8 && route_stride <= 512;
    const size_t expected_id_bytes = (static_cast<size_t>(root.token_count) - 1) * root.route_ids->nb[1] +
                                     8 * sizeof(int32_t);
    const bool has_exact_id_span = root.route_ids->byte_count == expected_id_bytes;
    const bool has_supported_ids = has_supported_stride && has_exact_id_span;
    if (!has_supported_ids) {
        return {};
    }

    match.root = root;
    match.scale = scale;
    match.output = output;
    match.repeat = repeat;
    match.gather = gather;
    match.multiply = multiply;
    match.route_stride = route_stride;
    return match;
}

static bool match_mul_mat_id_expert_scale_dispatch(const DispatchMatchContext & context,
                                                   DispatchMatch & dispatch_match) {
    const MulMatIdExpertScaleMatch match = match_mul_mat_id_expert_scale(context);
    if (!match.matched()) {
        return false;
    }

    CommandPlanMoeRoutingBundle routing_bundle;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, match.root, dispatch_match, routing_bundle)) {
        return false;
    }

    Dispatch dispatch;
    const bool skinny_route = common_mul_mat_id_is_skinny_route(match.root);
    dispatch.kernel = make_kernel_specialization(skinny_route ? kMulMatIdSkinnyScaledF32F32Kernel :
                                                                kMulMatIdTiledScaledF32F32Kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.root.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(match.root.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_size",
                                               common_mul_mat_id_to_config_value(match.root.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.output_size",
                                               common_mul_mat_id_to_config_value(match.root.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.expert_count",
                                               common_mul_mat_id_to_config_value(match.root.expert_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.route_count",
                                               common_mul_mat_id_to_config_value(match.root.route_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_route_count",
                                               common_mul_mat_id_to_config_value(match.root.input_route_count));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id.weight_format",
        common_mul_mat_id_to_config_value(common_mul_mat_format_config_value(match.root.weight_format)));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.scale.route_stride",
                                               common_mul_mat_id_to_config_value(match.route_stride));
    dispatch.bindings.push_back({ match.root.input->id, 0, match.root.input->byte_count });
    dispatch.bindings.push_back({ routing_bundle.expert_table, 0, routing_bundle.expert_table_byte_count });
    dispatch.bindings.push_back({ routing_bundle.partition_table, 0, routing_bundle.partition_table_byte_count });
    dispatch.bindings.push_back({ match.root.weight->id, 0, match.root.weight->byte_count });
    dispatch.bindings.push_back({ match.scale->id, 0, match.scale->byte_count });
    dispatch.bindings.push_back({ match.root.route_ids->id, 0, match.root.route_ids->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });

    for (const GraphNode * covered_node : { context.root_node, match.repeat, match.gather, match.multiply }) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, covered_node,
                                            dispatch_match.covered_nodes)) {
            return false;
        }
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

// 4-input ggml_mul_mat_id_ext with a weight scale in src[3] (NVFP4 or materialized F16 routed experts:
// 128 experts, 8 routes, per-expert f32 scale [128]). The scale is applied as a separate f32 multiply
// after the f32-accumulating core (upstream PR 28898/33266); nodes outside this exact layout are
// refused to the CPU by device_supports_op / mul_mat_id_requires_cpu.
static bool match_mul_mat_id_scaled_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const CommonMulMatIdMatch root =
        common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan, /*allow_scale=*/true,
            context.target && context.target->architecture == "gfx1151");
    if (!root.matched() || root.scale == nullptr) {
        return false;
    }
    // The same Loom core reads F16 via weight_format 16. Its FP32 epilogue indexes
    // the original scale by expert id after accumulating the entire contraction.
    if ((root.weight_format != CommonMulMatWeightFormat::NVFP4 && root.weight_format != CommonMulMatWeightFormat::F16) ||
        root.expert_count != 128 || root.scale->byte_count != 128 * sizeof(float) ||
        !common_mul_mat_id_is_shape(*root.scale, 128, 1, 1, 1) ||
        root.route_ids->nb[0] != sizeof(int32_t) || root.route_ids->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }
    const int64_t route_stride = static_cast<int64_t>(root.route_ids->nb[1] / sizeof(int32_t));
    if (route_stride < 8 || route_stride > 512) {
        return false;
    }
    // The kernel binds route_ids with byte_count and reads route_count entries on every token row through route_stride;
    // require the exact span (as the 3-input expert-scale matcher does) rather than a view whose byte_count is shorter.
    const size_t expected_id_bytes = (static_cast<size_t>(root.token_count) - 1) * root.route_ids->nb[1] +
                                      static_cast<size_t>(root.route_count) * sizeof(int32_t);
    if (root.route_ids->byte_count != expected_id_bytes) {
        return false;
    }

    CommandPlanMoeRoutingBundle routing_bundle;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, root, dispatch_match, routing_bundle)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatIdScaledF32AccumPublishKernel);
    dispatch.kernel.integer_parameters.emplace("token_count", root.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(root.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_size",
                                               common_mul_mat_id_to_config_value(root.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.output_size",
                                               common_mul_mat_id_to_config_value(root.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.expert_count",
                                               common_mul_mat_id_to_config_value(root.expert_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.route_count",
                                               common_mul_mat_id_to_config_value(root.route_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.input_route_count",
                                               common_mul_mat_id_to_config_value(root.input_route_count));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id.weight_format",
        common_mul_mat_id_to_config_value(root.config_format()));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id.scale.route_stride",
                                               common_mul_mat_id_to_config_value(route_stride));
    dispatch.bindings.push_back({ root.input->id, 0, root.input->byte_count });
    dispatch.bindings.push_back({ routing_bundle.expert_table, 0, routing_bundle.expert_table_byte_count });
    dispatch.bindings.push_back({ routing_bundle.partition_table, 0, routing_bundle.partition_table_byte_count });
    dispatch.bindings.push_back({ root.weight->id, 0, root.weight->byte_count });
    dispatch.bindings.push_back({ root.scale->id, 0, root.scale->byte_count });
    dispatch.bindings.push_back({ root.route_ids->id, 0, root.route_ids->byte_count });
    dispatch.bindings.push_back({ root.output->id, 0, root.output->byte_count });

    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_mul_mat_id_postops_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const MulMatIdPostOpsMatch match = match_mul_mat_id_postops(context);
    if (!match.matched()) {
        return false;
    }

    CommandPlanMoeRoutingBundle routing_bundle;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, match.root, dispatch_match, routing_bundle)) {
        return false;
    }

    const int64_t completion_counter_count =
        match.has_rmsnorm ? common_mul_mat_id_partition_descriptor_capacity(
                                match.root.token_count, match.root.route_count, match.root.expert_count) :
                            0;
    const ValueId completion_counters(context.next_plan_value.value +
                                      static_cast<int32_t>(dispatch_match.transients.size()));

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(match.kernel);
    dispatch.kernel.integer_parameters.emplace("token_count", match.root.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(match.root.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.input_size",
                                               common_mul_mat_id_to_config_value(match.root.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.output_size",
                                               common_mul_mat_id_to_config_value(match.root.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.expert_count",
                                               common_mul_mat_id_to_config_value(match.root.expert_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.route_count",
                                               common_mul_mat_id_to_config_value(match.root.route_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.input_route_count",
                                               common_mul_mat_id_to_config_value(match.root.input_route_count));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id_postops.weight_format",
        common_mul_mat_id_to_config_value(common_mul_mat_format_config_value(match.root.weight_format)));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.has_bias", match.has_bias ? "1" : "0");
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.has_residual", match.has_residual ? "1" : "0");
    if (match.has_rmsnorm) {
        dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_postops.rms_epsilon",
                                                   common_mul_mat_id_to_config_value(match.epsilon));
    }

    dispatch.bindings.push_back({ match.root.input->id, 0, match.root.input->byte_count });
    dispatch.bindings.push_back({ routing_bundle.expert_table, 0, routing_bundle.expert_table_byte_count });
    dispatch.bindings.push_back({ routing_bundle.partition_table, 0, routing_bundle.partition_table_byte_count });
    dispatch.bindings.push_back({ match.root.weight->id, 0, match.root.weight->byte_count });
    // The exports declare the bias and residual slots with read access whether or not the kernel uses
    // them; the kernel only loads them when has_bias / has_residual is set, so an absent slot is
    // filled with a read-only value the programme reads anyway. Binding the output transient here
    // instead made the command-program verifier reject the plan ("reads transient value N before
    // write", engine #533): the slot is declared read, and nothing writes the output before this
    // command does.
    const Value & absent_slot = *match.root.weight;
    if (match.has_bias) {
        dispatch.bindings.push_back({ match.bias->id, 0, match.bias->byte_count });
    } else {
        dispatch.bindings.push_back({ absent_slot.id, 0, absent_slot.byte_count });
    }
    if (match.has_residual) {
        dispatch.bindings.push_back({ match.residual_input->id, 0, match.residual_input->byte_count });
    } else {
        dispatch.bindings.push_back({ absent_slot.id, 0, absent_slot.byte_count });
    }
    dispatch.bindings.push_back({ match.residual_output->id, 0, match.residual_output->byte_count });
    if (match.has_rmsnorm) {
        dispatch.bindings.push_back({ match.norm_weight->id, 0, match.norm_weight->byte_count });
        dispatch.bindings.push_back({ match.normalized_output->id, 0, match.normalized_output->byte_count });
        dispatch.bindings.push_back(
            { completion_counters, 0, static_cast<size_t>(completion_counter_count) * sizeof(int32_t) });
    }

    if (!append_covered_node_index_once(context.graph, context.covered_nodes, context.root_node,
                                        dispatch_match.covered_nodes)) {
        return false;
    }
    for (const GraphNode * add_node : match.add_nodes) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, add_node,
                                            dispatch_match.covered_nodes)) {
            return false;
        }
    }
    if (match.has_rmsnorm && (!append_covered_node_index_once(context.graph, context.covered_nodes, match.rms_node,
                                                              dispatch_match.covered_nodes) ||
                              !append_covered_node_index_once(context.graph, context.covered_nodes, match.mul_node,
                                                              dispatch_match.covered_nodes))) {
        return false;
    }

    if (match.has_rmsnorm) {
        dispatch_match.completion_counter_requests.push_back({ completion_counters,
                                                               "common.mul_mat_id_postops.completion_counters",
                                                               static_cast<uint32_t>(completion_counter_count) });
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

void register_mul_mat_id_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.mul_mat_id.rocmfp4.f32",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::SingleOp,
        99,  // Prefer the expanded expert reduction order where packed packet reads are supported.
        DispatchSource::Common,
        match_mul_mat_id_rocmfp4_dispatch,
    });
    registry.add({
        "common.mul_mat_id.scaled.f32_f32_wmma",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::SingleOp,
        195,
        DispatchSource::Common,
        match_mul_mat_id_scaled_dispatch,
    });
    registry.add({
        "common.mul_mat_id.expert_scale.f32_f32_wmma",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::Fused,
        190,
        DispatchSource::Common,
        match_mul_mat_id_expert_scale_dispatch,
    });
    registry.add({
        "common.mul_mat_id_postops.f32_f32_wmma",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::Fused,
        180,
        DispatchSource::Common,
        match_mul_mat_id_postops_dispatch,
    });
    registry.add({
        "common.mul_mat_id.f32_f32_wmma",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::SingleOp,
        100,
        DispatchSource::Common,
        match_mul_mat_id_dispatch,
    });
}

}  // namespace ggml::hrx
