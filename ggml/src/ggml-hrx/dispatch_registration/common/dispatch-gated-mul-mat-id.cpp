#include "dispatch-gated-mul-mat-id.h"

#include "dispatch-mul-mat-id-common.h"
#include "ggml-impl.h"
#include "ggml.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "dispatch_registration/immutable-program-resource.h"
#include "iq-codebook-resource.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <sstream>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {


// AMD's tiled/skinny pair-input SWIGLU refs: their registrations below name them, and the merge kept the uses
// while dropping the declarations from this file's header block.
static std::string gated_f32_config(float value) {
    std::ostringstream out;
    out.precision(9);
    out << value;
    return out.str();
}

static constexpr KernelCatalogRef kMulMatIdTiledSwiGLUF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_tiled_pair_input_f32_swiglu_publish_f32");
static constexpr KernelCatalogRef kMulMatIdSkinnySwiGLUF32F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_skinny_pair_input_f32_swiglu_publish_f32");

// Engine #572 item 4: the IQ3_XXS decode selects its 12-bit grid code out of 256 inlined scalar constants with a
// ~30-deep chain, re-emitted per 4-value packet (4.04x the vector ALU of the IQ4_XS path, compile-report measured).
// This variant fills a 256-entry workgroup table once per workgroup and indexes it (-55% vector ALU, VGPR 153->100,
// IQ4_XS instruction mix bit-identical).
//
// It is the default for the one case it exists for - a gate or up weight in IQ3_XXS - and is never selected for any
// other format pair, so a model without IQ3_XXS routed experts runs exactly the kernel it ran before.
// GGML_HRX_IQ3S_TABLE_DECODE=0 puts IQ3_XXS back on the select chain (the A/B arm, and the way out if a device
// disagrees). The test-backend-ops MUL_MAT_VEC_FUSION cases at the routed prefill shape run both.
static constexpr KernelCatalogRef kMulMatIdSwiGLUF32F32WmmaIq3sTableKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_id_swiglu_f32_f32_wmma_iq3s_table");

static bool iq3s_table_decode_disabled() {
    static const bool disabled = []() {
        const char * env = std::getenv("GGML_HRX_IQ3S_TABLE_DECODE");
        return env != nullptr && std::strcmp(env, "0") == 0;
    }();
    return disabled;
}

static bool iq3s_table_decode_selected(CommonMulMatWeightFormat gate_format, CommonMulMatWeightFormat up_format) {
    const bool selected = !iq3s_table_decode_disabled() && (gate_format == CommonMulMatWeightFormat::IQ3_XXS ||
                                                            up_format == CommonMulMatWeightFormat::IQ3_XXS);
    // A dispatch log names the registration, and both kernels live under one registration, so the choice is stated
    // once here: without it nothing in a log can tell which decode a run used.
    if (gate_format == CommonMulMatWeightFormat::IQ3_XXS || up_format == CommonMulMatWeightFormat::IQ3_XXS) {
        static std::once_flag logged;
        std::call_once(logged, [selected]() {
            GGML_LOG_INFO("ggml_hrx: IQ3_XXS routed gate/up decode: %s\n",
                          selected ? "workgroup table" : "select chain (GGML_HRX_IQ3S_TABLE_DECODE=0)");
        });
    }
    return selected;
}

// engine#679: one token through an IQ3_XXS routed gate/up pair. The WMMA kernels above tile 32 routes per expert and
// launch one partition per expert (512 on Qwen3.8-Flash-Next, 10 of them non-empty at decode), so the decode spends
// ~9.6 of 54 ms per token there. ggml_kquant_moe_swiglu_decode_f32 is the dense kquant SwiGLU decode kernel with the
// expert taken from the router ids: one wave64 per (row, slot), grid in workgroup memory, no routing tables.
//
// The kernel itself is format-generic: it reads every weight through the dense decode's per-format lane functions
// (ops/kquant_decode_f32.loom), so the same routed gate/up + SwiGLU shape serves any MoE whose experts use one of
// them (NVFP4 and MXFP4 included). By default only the measured case takes it - a pair with an IQ3_XXS gate or up
// (engine#679) - so every other MoE keeps the kernel it ran before.
//   GGML_HRX_KQUANT_MOE_DECODE=0    the WMMA kernel for every pair (the A/B arm)
//   GGML_HRX_KQUANT_MOE_DECODE=all  every pair whose two formats are in kquant_moe_decode_format (opt-in until a
//                                   format's own A/B lands; test-backend-ops runs the one-token routed cases with it)
static constexpr KernelCatalogRef kKQuantMoeSwiGLUDecodeKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_kquant_moe_swiglu_decode_f32");

enum class KQuantMoeDecodeMode { Off, IQ3XXS, All };

static KQuantMoeDecodeMode kquant_moe_decode_mode() {
    static const KQuantMoeDecodeMode mode = []() {
        const char * env = std::getenv("GGML_HRX_KQUANT_MOE_DECODE");
        if (env != nullptr && std::strcmp(env, "0") == 0) {
            return KQuantMoeDecodeMode::Off;
        }
        if (env != nullptr && std::strcmp(env, "all") == 0) {
            return KQuantMoeDecodeMode::All;
        }
        return KQuantMoeDecodeMode::IQ3XXS;
    }();
    return mode;
}

// Formats the routed decode is compared against the CPU on (test-backend-ops MUL_MAT_VEC_FUSION, one token, routed).
static bool kquant_moe_decode_format(CommonMulMatWeightFormat format) {
    switch (format) {
        case CommonMulMatWeightFormat::IQ3_XXS:
        // engine#4044 / DSV4-Flash: the routed gate/up pair is IQ2_XXS x86 and down is Q2_K x43 in
        // DeepSeek-V4-Flash-IQ2XXS-w2Q2K (measured 12-15: mul_mat_id = 82% of the 512-token prefill graph, 17% of a
        // decode token). The corpus kquant_decode_f32.loom has these formats' lane functions and codebook staging
        // (IQ2_XXS 24 / IQ2_XS 25 at :3408-3537, :6129), so the fused kernel can take them; opt-in via
        // GGML_HRX_KQUANT_MOE_DECODE=all until the A/B on that file lands.
        case CommonMulMatWeightFormat::IQ2_XXS:
        case CommonMulMatWeightFormat::IQ2_XS:
        case CommonMulMatWeightFormat::Q2K:
        case CommonMulMatWeightFormat::IQ4_XS:
        case CommonMulMatWeightFormat::Q4K:
        case CommonMulMatWeightFormat::Q5K:
        case CommonMulMatWeightFormat::Q6K:
        case CommonMulMatWeightFormat::Q8_0:
        case CommonMulMatWeightFormat::Q1_0:
        case CommonMulMatWeightFormat::Q2_0:
        case CommonMulMatWeightFormat::MXFP4:
        case CommonMulMatWeightFormat::NVFP4:
            return true;
        default:
            return false;
    }
}

struct MulMatIdSwiGLUMatch {
    const Value *               input       = nullptr;
    const Value *               route_ids   = nullptr;
    const Value *               gate_weight = nullptr;
    const Value *               up_weight   = nullptr;
    const Value *               gate_output = nullptr;
    const Value *               up_output   = nullptr;
    const Value *               output      = nullptr;
    const GraphNode *           gate_node   = nullptr;
    const GraphNode *           up_node     = nullptr;
    const GraphNode *           glu_node    = nullptr;
    CommandPlanMoeRoutingBundle routing_bundle;
    bool                        has_routing_bundle = false;
    int64_t                     input_size         = 0;
    int64_t                     output_size        = 0;
    int64_t                     token_count        = 0;
    int64_t                     route_count        = 0;
    int64_t                     route_stride       = 0;
    int64_t                     input_route_count  = 0;
    int64_t                     expert_count       = 0;
    CommonMulMatWeightFormat    gate_format        = CommonMulMatWeightFormat::Q4K;
    CommonMulMatWeightFormat    up_format          = CommonMulMatWeightFormat::Q4K;
    // DeepSeek-V4 clamps gate/up before the SwiGLU (swiglu_clamp_exp), as two CLAMP nodes or one SWIGLU_CLAMP GLU; the
    // one-token kquant decode absorbs either and applies the same limit (gate <= L, |up| <= L). Null / 0 otherwise.
    const GraphNode *           gate_clamp_node    = nullptr;
    const GraphNode *           up_clamp_node      = nullptr;
    float                       swiglu_clamp       = 0.0f;

    bool matched() const {
        return input != nullptr && route_ids != nullptr && gate_weight != nullptr && up_weight != nullptr &&
               gate_output != nullptr && up_output != nullptr && output != nullptr && gate_node != nullptr &&
               up_node != nullptr && glu_node != nullptr;
    }
};

// GGML_GLU_OP_SWIGLU_CLAMP (ggml_swiglu_clamp, DeepSeek-V4): gate <= L and |up| <= L inside the GLU, L in the op params.
// 0 for any other GLU op.
static float fused_swiglu_clamp_limit(const OpParams & params) {
    const GluParams * glu_params = op_params_as<GluParams>(params);
    return glu_params != nullptr && glu_params->op == GGML_GLU_OP_SWIGLU_CLAMP ? glu_params->limit : 0.0f;
}

static MulMatIdSwiGLUMatch match_mul_mat_id_swiglu(const DispatchMatchContext & context) {
    MulMatIdSwiGLUMatch       match;
    const CommonMulMatIdMatch root = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!root.matched() || !context.graph.has_index()) {
        return match;
    }

    // One CLAMP node may sit between a MUL_MAT_ID output and the GLU (DeepSeek-V4's swiglu_clamp_exp: the gate is
    // clamped to [-inf, L] and the up to [-L, L] before ggml_swiglu_split, src/llama-graph.cpp ffn_moe_gate_clamped /
    // ffn_moe_up_clamped). It is absorbed below, so the fused one-token decode applies the limit itself.
    auto clamp_node_between = [&context](const GraphNode * node, ValueId producer_output, const GraphNode *& clamp_out,
                                         float & lo, float & hi) -> bool {
        clamp_out = nullptr;
        if (node == nullptr || node->op != GGML_OP_CLAMP) {
            return true;
        }
        const ClampParams * params = node->inputs.size() == 1 && node->inputs[0] == producer_output
                                         ? op_params_as<ClampParams>(node->params)
                                         : nullptr;
        size_t node_index = 0;
        if (params == nullptr || !context.graph.index().node_index(node, node_index) ||
            node_index >= context.covered_nodes.size() || context.covered_nodes[node_index]) {
            return false;
        }
        lo        = params->min;
        hi        = params->max;
        clamp_out = node;
        return true;
    };

    const std::vector<const GraphNode *> & root_consumers = context.graph.index().consumers(context.root_node->output);
    if (root_consumers.size() != 1 || root_consumers.front() == nullptr) {
        return {};
    }

    const GraphNode * root_clamp = nullptr;
    float             root_clamp_lo = 0.0f;
    float             root_clamp_hi = 0.0f;
    if (!clamp_node_between(root_consumers.front(), context.root_node->output, root_clamp, root_clamp_lo, root_clamp_hi)) {
        return {};
    }
    const GraphNode * glu_node = root_consumers.front();
    if (root_clamp != nullptr) {
        const std::vector<const GraphNode *> & clamp_consumers = context.graph.index().consumers(root_clamp->output);
        if (clamp_consumers.size() != 1 || clamp_consumers.front() == nullptr) {
            return {};
        }
        glu_node = clamp_consumers.front();
    }
    if (glu_node->op != GGML_OP_GLU || glu_node->inputs.size() != 2) {
        return {};
    }
    const float fused_clamp = fused_swiglu_clamp_limit(glu_node->params);
    if (!common_mul_mat_id_is_swiglu_params(glu_node->params) && !(fused_clamp > 0.0f)) {
        return {};
    }

    size_t glu_index = 0;
    if (!context.graph.index().node_index(glu_node, glu_index) || glu_index >= context.covered_nodes.size() ||
        context.covered_nodes[glu_index]) {
        return {};
    }

    const ValueId    root_glu_input = root_clamp != nullptr ? root_clamp->output : context.root_node->output;
    const bool       root_is_gate   = glu_node->inputs[0] == root_glu_input;
    const bool       root_is_up     = glu_node->inputs[1] == root_glu_input;
    if (!root_is_gate && !root_is_up) {
        return {};
    }

    const ValueId     peer_output_id = root_is_gate ? glu_node->inputs[1] : glu_node->inputs[0];
    const GraphNode * peer_top       = context.graph.index().producer(peer_output_id);
    if (peer_top == nullptr) {
        return {};
    }
    const GraphNode * peer_clamp    = nullptr;
    float             peer_clamp_lo = 0.0f;
    float             peer_clamp_hi = 0.0f;
    const GraphNode * peer_node     = peer_top;
    if (peer_top->op == GGML_OP_CLAMP) {
        if (peer_top->inputs.size() != 1) {
            return {};
        }
        const ValueId     peer_clamp_input = peer_top->inputs[0];
        const GraphNode * peer_producer   = context.graph.index().producer(peer_clamp_input);
        if (peer_producer == nullptr ||
            !clamp_node_between(peer_top, peer_clamp_input, peer_clamp, peer_clamp_lo, peer_clamp_hi)) {
            return {};
        }
        peer_node = peer_producer;
    }
    if (peer_node == nullptr || peer_node == context.root_node || peer_node->op != GGML_OP_MUL_MAT_ID) {
        return {};
    }

    size_t peer_index = 0;
    if (!context.graph.index().node_index(peer_node, peer_index) || peer_index >= context.covered_nodes.size() ||
        context.covered_nodes[peer_index]) {
        return {};
    }

    const std::vector<const GraphNode *> & peer_consumers = context.graph.index().consumers(peer_node->output);
    if (peer_consumers.size() != 1 || peer_consumers.front() != (peer_clamp != nullptr ? peer_clamp : glu_node)) {
        return {};
    }
    if (peer_clamp != nullptr) {
        const std::vector<const GraphNode *> & peer_clamp_consumers = context.graph.index().consumers(peer_clamp->output);
        if (peer_clamp_consumers.size() != 1 || peer_clamp_consumers.front() != glu_node) {
            return {};
        }
    }

    const CommonMulMatIdMatch peer = common_match_mul_mat_id_any_format(context.graph, peer_node, context.plan);
    if (!peer.matched() || peer.input->id != root.input->id || peer.route_ids->id != root.route_ids->id ||
        peer.input_size != root.input_size || peer.output_size != root.output_size ||
        peer.token_count != root.token_count || peer.route_count != root.route_count ||
        peer.input_route_count != root.input_route_count || peer.expert_count != root.expert_count ||
        !common_mul_mat_id_same_shape(*root.output, *peer.output)) {
        return {};
    }

    const Value * output = common_mul_mat_id_graph_value(context.graph, glu_node->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_mul_mat_id_same_shape(*output, *root.output)) {
        return {};
    }

    match.input              = root.input;
    match.route_ids          = root.route_ids;
    match.gate_weight        = root_is_gate ? root.weight : peer.weight;
    match.up_weight          = root_is_gate ? peer.weight : root.weight;
    match.gate_output        = root_is_gate ? root.output : peer.output;
    match.up_output          = root_is_gate ? peer.output : root.output;
    match.output             = output;
    match.gate_node          = root_is_gate ? context.root_node : peer_node;
    match.up_node            = root_is_gate ? peer_node : context.root_node;
    match.glu_node           = glu_node;
    match.routing_bundle     = root.routing_bundle;
    match.has_routing_bundle = root.has_routing_bundle;
    match.input_size         = root.input_size;
    match.output_size        = root.output_size;
    match.token_count        = root.token_count;
    match.route_count        = root.route_count;
    match.route_stride       = root.route_stride;
    match.input_route_count  = root.input_route_count;
    match.expert_count       = root.expert_count;
    match.gate_format        = root_is_gate ? root.weight_format : peer.weight_format;
    match.up_format          = root_is_gate ? peer.weight_format : root.weight_format;
    // The fused kernel implements the DeepSeek-V4 pair only: gate clamped to [-inf, L] and up to [-L, L], same L > 0.
    if (root_clamp != nullptr || peer_clamp != nullptr) {
        const float gate_lo = root_is_gate ? root_clamp_lo : peer_clamp_lo;
        const float gate_hi = root_is_gate ? root_clamp_hi : peer_clamp_hi;
        const float up_lo   = root_is_gate ? peer_clamp_lo : root_clamp_lo;
        const float up_hi   = root_is_gate ? peer_clamp_hi : root_clamp_hi;
        if (root_clamp == nullptr || peer_clamp == nullptr || !(up_hi > 0.0f) || gate_lo > -1.0e30f ||
            gate_hi != up_hi || up_lo != -up_hi) {
            return {};
        }
        if (fused_clamp > 0.0f) {
            return {};
        }
        match.gate_clamp_node = root_is_gate ? root_clamp : peer_clamp;
        match.up_clamp_node   = root_is_gate ? peer_clamp : root_clamp;
        match.swiglu_clamp    = up_hi;
    }
    if (fused_clamp > 0.0f) {
        match.swiglu_clamp = fused_clamp;
    }
    return match;
}

static CommonMulMatIdMatch routing_match_for_swiglu(const MulMatIdSwiGLUMatch & match) {
    CommonMulMatIdMatch routed;
    routed.input              = match.input;
    routed.weight             = match.gate_weight;
    routed.output             = match.gate_output;
    routed.route_ids          = match.route_ids;
    routed.routing_bundle     = match.routing_bundle;
    routed.has_routing_bundle = match.has_routing_bundle;
    routed.input_size         = match.input_size;
    routed.output_size        = match.output_size;
    routed.token_count        = match.token_count;
    routed.route_count        = match.route_count;
    routed.route_stride       = match.route_stride;
    routed.input_route_count  = match.input_route_count;
    routed.expert_count       = match.expert_count;
    routed.weight_format      = match.gate_format;
    return routed;
}

static KernelCatalogRef mul_mat_id_swiglu_f32_kernel(const MulMatIdSwiGLUMatch & match) {
    return match.token_count <= 5 ? kMulMatIdSkinnySwiGLUF32F32Kernel : kMulMatIdTiledSwiGLUF32F32Kernel;
}

static bool requires_unsupported_routed_codebook(CommonMulMatWeightFormat format) {
    switch (format) {
        case CommonMulMatWeightFormat::IQ1_S:
        case CommonMulMatWeightFormat::IQ1_M:
        case CommonMulMatWeightFormat::IQ2_XXS:
        case CommonMulMatWeightFormat::IQ2_XS:
            return true;
        default:
            return false;
    }
}

static bool kquant_moe_decode_selected(const MulMatIdSwiGLUMatch & match) {
    const KQuantMoeDecodeMode mode     = kquant_moe_decode_mode();
    const bool                iq3_xxs  = match.gate_format == CommonMulMatWeightFormat::IQ3_XXS ||
                                         match.up_format == CommonMulMatWeightFormat::IQ3_XXS;
    // The IQ2_XXS pair (a whole-file IQ2_XXS gate/up MoE, DeepSeek-V4-Flash) is the second measured case: on the
    // 12-16 trunk module, -n 128 -r 5, 8.654 +-0.093 -> 11.818 +-0.048 tok/s (+36.6%, selection line 1), so it joins
    // IQ3_XXS in the default mode. IQ2_XS and Q2_K stay opt-in under GGML_HRX_KQUANT_MOE_DECODE=all until their own A/B.
    const bool                iq2_xxs  = match.gate_format == CommonMulMatWeightFormat::IQ2_XXS ||
                                         match.up_format == CommonMulMatWeightFormat::IQ2_XXS;
    const bool wanted = mode == KQuantMoeDecodeMode::All ||
                        (mode == KQuantMoeDecodeMode::IQ3XXS && (iq3_xxs || iq2_xxs));
    return wanted && match.token_count == 1 && match.input_route_count == 1 &&
           match.route_count >= 1 && match.route_count <= 64 && match.route_stride >= match.route_count &&
           match.route_stride <= 4096 && match.expert_count >= 1 && match.expert_count <= 4096 &&
           match.input_size % 256 == 0 && match.input_size >= 256 && match.input_size <= 65536 &&
           match.output_size >= 1 && match.output_size <= 65536 && kquant_moe_decode_format(match.gate_format) &&
           kquant_moe_decode_format(match.up_format) && match.gate_weight->contiguous && match.up_weight->contiguous;
}

// expert_rows / up_row_offset: separate gate and up tensors are output_size / 0; one fused [2 * n_ff] gate_up tensor
// bound as both is 2 * n_ff / n_ff. extra_nodes: graph nodes the dispatch also stands for (the fused form's two views).
static bool append_kquant_moe_decode(const DispatchMatchContext & context, const MulMatIdSwiGLUMatch & match,
                                     DispatchMatch & dispatch_match, int64_t expert_rows, int64_t up_row_offset,
                                     std::initializer_list<const GraphNode *> extra_nodes = {}) {
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kKQuantMoeSwiGLUDecodeKernel);
    const std::pair<const char *, int64_t> configs[] = {
        { "ggml.kquant_moe_swiglu_decode.input_size", match.input_size },
        { "ggml.kquant_moe_swiglu_decode.output_size", match.output_size },
        { "ggml.kquant_moe_swiglu_decode.gate_weight_format", common_mul_mat_format_config_value(match.gate_format) },
        { "ggml.kquant_moe_swiglu_decode.up_weight_format", common_mul_mat_format_config_value(match.up_format) },
        { "ggml.kquant_moe_swiglu_decode.route_count", match.route_count },
        { "ggml.kquant_moe_swiglu_decode.route_stride", match.route_stride },
        { "ggml.kquant_moe_swiglu_decode.expert_count", match.expert_count },
        { "ggml.kquant_moe_swiglu_decode.expert_rows", expert_rows },
        { "ggml.kquant_moe_swiglu_decode.up_row_offset", up_row_offset },
    };
    for (const auto & [name, value] : configs) {
        dispatch.kernel.compile_parameters.emplace(name, common_mul_mat_id_to_config_value(value));
    }
    dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    dispatch.bindings.push_back({ match.route_ids->id, 0, match.route_ids->byte_count });
    dispatch.bindings.push_back({ match.gate_weight->id, 0, match.gate_weight->byte_count });
    dispatch.bindings.push_back({ match.up_weight->id, 0, match.up_weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_moe_swiglu_decode.gate_clamp",
                                               gated_f32_config(match.swiglu_clamp));
    dispatch.kernel.compile_parameters.emplace("ggml.kquant_moe_swiglu_decode.up_clamp",
                                               gated_f32_config(match.swiglu_clamp));
    std::vector<const GraphNode *> nodes = { match.gate_node, match.up_node, match.glu_node };
    if (match.gate_clamp_node != nullptr) {
        nodes.push_back(match.gate_clamp_node);
    }
    if (match.up_clamp_node != nullptr) {
        nodes.push_back(match.up_clamp_node);
    }
    nodes.insert(nodes.end(), extra_nodes.begin(), extra_nodes.end());
    for (const GraphNode * node : nodes) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, node, dispatch_match.covered_nodes)) {
            dispatch_match.covered_nodes.clear();
            return false;
        }
    }
    static std::once_flag logged;
    std::call_once(logged, []() { GGML_LOG_INFO("ggml_hrx: routed gate/up one-token decode: kquant routed decode\n"); });
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool match_mul_mat_id_swiglu_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const MulMatIdSwiGLUMatch match = match_mul_mat_id_swiglu(context);
    if (!match.matched()) {
        return false;
    }
    // The routed pair WMMA kernels have no codebook lane for IQ1_S/IQ1_M/IQ2_XXS/IQ2_XS, so those formats stay refused
    // for that path. The one-token kquant decode takes IQ2_XXS in the default mode (measured) and IQ2_XS under
    // GGML_HRX_KQUANT_MOE_DECODE=all; whenever it is not selected the pair match is refused below and the graph keeps the
    // plain mat_id path.
    const bool codebook_refused = requires_unsupported_routed_codebook(match.gate_format) ||
                                  requires_unsupported_routed_codebook(match.up_format);
    const bool kquant_selected  = kquant_moe_decode_selected(match);
    if (codebook_refused && !kquant_selected) {
        return false;
    }

    // A refused append (it clears what it added) falls through to the WMMA kernel for formats the pair kernels serve.
    if (kquant_selected && append_kquant_moe_decode(context, match, dispatch_match, match.output_size, 0)) {
        return true;
    }
    if (codebook_refused) {
        // selected but the append was refused (shape / contiguity): never fall through to a WMMA pair without a codebook lane
        return false;
    }
    // Only the fused one-token decode applies the clamp; the WMMA pair kernels have none. So a clamped match (two
    // CLAMP nodes or a SWIGLU_CLAMP GLU) that did not take the kquant decode (prefill / multi-token) is left to the
    // unfused graph (mat_id -> clamp -> glu, or mat_id -> swiglu_clamp) rather than dropping the clamp.
    if (match.swiglu_clamp > 0.0f) {
        return false;
    }

    const CommonMulMatIdMatch   routed = routing_match_for_swiglu(match);
    CommandPlanMoeRoutingBundle routing_bundle;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, routed, dispatch_match, routing_bundle)) {
        return false;
    }

    Dispatch dispatch;
    // IQ3S table decode is ours (engine #572 item 4); the tiled/skinny choice is AMD's selector, which replaced the
    // single f32_f32 kernel when the corpus was factored into composable kernels (#118).
    const bool iq3s_table = iq3s_table_decode_selected(match.gate_format, match.up_format);
    dispatch.kernel = make_kernel_specialization(iq3s_table ? kMulMatIdSwiGLUF32F32WmmaIq3sTableKernel
                                                            : mul_mat_id_swiglu_f32_kernel(match));
    dispatch.kernel.integer_parameters.emplace("token_count", match.token_count);
    dispatch.kernel.compile_parameters.emplace("ggml.workload.token_capacity",
                                               common_mul_mat_id_to_config_value(match.token_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_swiglu.input_size",
                                               common_mul_mat_id_to_config_value(match.input_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_swiglu.output_size",
                                               common_mul_mat_id_to_config_value(match.output_size));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_swiglu.expert_count",
                                               common_mul_mat_id_to_config_value(match.expert_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_swiglu.route_count",
                                               common_mul_mat_id_to_config_value(match.route_count));
    dispatch.kernel.compile_parameters.emplace("ggml.mul_mat_id_swiglu.input_route_count",
                                               common_mul_mat_id_to_config_value(match.input_route_count));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id_swiglu.gate_weight_format",
        common_mul_mat_id_to_config_value(common_mul_mat_format_config_value(match.gate_format)));
    dispatch.kernel.compile_parameters.emplace(
        "ggml.mul_mat_id_swiglu.up_weight_format",
        common_mul_mat_id_to_config_value(common_mul_mat_format_config_value(match.up_format)));
    dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    dispatch.bindings.push_back({ routing_bundle.expert_table, 0, routing_bundle.expert_table_byte_count });
    dispatch.bindings.push_back({ routing_bundle.partition_table, 0, routing_bundle.partition_table_byte_count });
    dispatch.bindings.push_back({ match.gate_weight->id, 0, match.gate_weight->byte_count });
    dispatch.bindings.push_back({ match.up_weight->id, 0, match.up_weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    const bool gate_uses_iq3_xxs = match.gate_format == CommonMulMatWeightFormat::IQ3_XXS;
    const bool up_uses_iq3_xxs   = match.up_format == CommonMulMatWeightFormat::IQ3_XXS;
    const bool requires_iq3_xxs_grid = gate_uses_iq3_xxs || up_uses_iq3_xxs;
    if (iq3s_table) {
        // The table kernel builds its IQ3_XXS grid in workgroup memory and launches with six buffers
        // (mul_mat_id_swiglu_f32_f32_wmma.loom); a seventh codebook binding fails its ABI check at the first graph
        // ("has 7 bindings but its ABI requires 6"), which took Flash-Next UD-IQ3_XXS off HRX (engine#679).
    } else if (requires_iq3_xxs_grid) {
        const IQCodebookResourceSpec & codebook = iq_codebook_resource_spec(IQCodebookResource::IQ3XXS);
        const ValueId grid = require_immutable_program_resource(
            context, dispatch_match, { codebook.key, codebook.data, codebook.alignment });
        if (grid.value < 0) {
            return false;
        }
        dispatch.bindings.push_back({ grid, 0, codebook.data.size() });
    } else {
        // The format is specialized at compile time; use an existing read-only buffer for the unused slot.
        dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    }

    if (!append_covered_node_index_once(context.graph, context.covered_nodes, match.gate_node,
                                        dispatch_match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, match.up_node,
                                        dispatch_match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, match.glu_node,
                                        dispatch_match.covered_nodes)) {
        return false;
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

static bool uncovered_node(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

// One fused gate_up expert tensor (llama.cpp build_moe_ffn's gate_up_exps path; Inkling 2, Qwen3.5 / Qwen3-Next and
// Flash-Next files that pack it, gemma4, deepseek2, ...): ONE MUL_MAT_ID over [n_embd, 2 * n_ff, n_expert], two views
// of its output (gate = rows [0, n_ff), up = rows [n_ff, 2 * n_ff), the parent's strides) and SwiGLU(gate, up). For
// one token the routed kquant decode runs it with the one weight bound as both gate and up: expert rows 2 * n_ff
// apart, the up rows n_ff further. Same selection rule as the separate-tensor form (kquant_moe_decode_selected).
static bool match_fused_gate_up_swiglu_decode(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    if (!context.graph.has_index()) {
        return false;
    }
    const CommonMulMatIdMatch root = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!root.matched() || root.output_size % 2 != 0 || root.token_count != 1) {
        return false;
    }
    const int64_t n_ff = root.output_size / 2;
    const std::vector<const GraphNode *> & views = context.graph.index().consumers(context.root_node->output);
    if (views.size() != 2) {
        return false;
    }
    const GraphNode * gate_view = nullptr;
    const GraphNode * up_view   = nullptr;
    for (const GraphNode * view : views) {
        const Value * v = view != nullptr ? common_mul_mat_id_graph_value(context.graph, view->output) : nullptr;
        if (view == nullptr || view->op != GGML_OP_VIEW || view->inputs.size() != 1 ||
            view->inputs[0] != context.root_node->output || v == nullptr || v->type != GGML_TYPE_F32 ||
            v->storage_root != root.output->storage_root || v->ne[0] != n_ff || v->ne[1] != root.output->ne[1] ||
            v->ne[2] != root.output->ne[2] || v->ne[3] != root.output->ne[3] || v->nb[0] != sizeof(float) ||
            v->nb[1] != root.output->nb[1] || v->nb[2] != root.output->nb[2] || !uncovered_node(context, view)) {
            return false;
        }
        if (v->storage_offset == root.output->storage_offset) {
            gate_view = view;
        } else if (v->storage_offset == root.output->storage_offset + static_cast<size_t>(n_ff) * sizeof(float)) {
            up_view = view;
        }
    }
    if (gate_view == nullptr || up_view == nullptr) {
        return false;
    }
    const std::vector<const GraphNode *> & gate_consumers = context.graph.index().consumers(gate_view->output);
    const std::vector<const GraphNode *> & up_consumers   = context.graph.index().consumers(up_view->output);
    const GraphNode * glu = gate_consumers.size() == 1 ? gate_consumers.front() : nullptr;
    if (glu == nullptr || up_consumers.size() != 1 || up_consumers.front() != glu || glu->op != GGML_OP_GLU ||
        glu->inputs.size() != 2 || glu->inputs[0] != gate_view->output || glu->inputs[1] != up_view->output ||
        !uncovered_node(context, glu)) {
        return false;
    }
    const float fused_clamp = fused_swiglu_clamp_limit(glu->params);
    if (!common_mul_mat_id_is_swiglu_params(glu->params) && !(fused_clamp > 0.0f)) {
        return false;
    }
    const Value * output = common_mul_mat_id_graph_value(context.graph, glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous || output->ne[0] != n_ff ||
        output->ne[1] != root.output->ne[1] || output->ne[2] != root.output->ne[2]) {
        return false;
    }

    MulMatIdSwiGLUMatch match;
    match.input             = root.input;
    match.route_ids         = root.route_ids;
    match.gate_weight       = root.weight;
    match.up_weight         = root.weight;
    match.gate_output       = root.output;
    match.up_output         = root.output;
    match.output            = output;
    match.gate_node         = context.root_node;
    match.up_node           = context.root_node;
    match.glu_node          = glu;
    match.input_size        = root.input_size;
    match.output_size       = n_ff;
    match.token_count       = root.token_count;
    match.route_count       = root.route_count;
    match.route_stride      = root.route_stride;
    match.input_route_count = root.input_route_count;
    match.expert_count      = root.expert_count;
    match.gate_format       = root.weight_format;
    match.up_format         = root.weight_format;
    match.swiglu_clamp      = fused_clamp;
    if (requires_unsupported_routed_codebook(match.gate_format) || !kquant_moe_decode_selected(match)) {
        return false;
    }
    return append_kquant_moe_decode(context, match, dispatch_match, root.output_size, n_ff, { gate_view, up_view });
}

}  // namespace

void register_gated_mul_mat_id_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.mul_mat_id_swiglu.f32_f32_wmma",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::Fused,
        200,
        DispatchSource::Common,
        match_mul_mat_id_swiglu_dispatch,
    });
    // Above the plain MUL_MAT_ID matchers, which would otherwise take the fused tensor alone and leave the views + GLU.
    registry.add({
        "common.mul_mat_id_swiglu.fused_gate_up_kquant_decode",
        GGML_OP_MUL_MAT_ID,
        DispatchMatchKind::Fused,
        201,
        DispatchSource::Common,
        match_fused_gate_up_swiglu_decode,
    });
}

}  // namespace ggml::hrx
