// Copyright 2026 bong-water-water-bong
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

// Routed-expert admission: the same placeability rule the scheduler applies to a MUL_MAT_ID node
// (`mul_mat_id_requires_cpu`, qwen4exp-hrx-support.h), asked from GGUF metadata so the answer arrives
// BEFORE the weights load.
//
// Why it exists (BACKLOG, pi-catalog 12-13 14:00 and CORRECTED 14:37): a `GSQ-RCO-IQ2_XS` pack (63.35 GB)
// passed the guardrail, loaded (`server_run_i: model loaded`, 438 s), and then died on the first decode with
// `GGML_HRX_STRICT=1: "ffn_moe_gate-47" is MUL_MAT_ID ... and is not placed on HRX` inside
// `ggml_backend_sched_alloc_graph` -> `ggml_abort` -> signal 6. The same file serves at 17-19 tok/s with
// `GGML_HRX_STRICT=0`, so the graph is fine and the strict-placement policy is what refuses it: the refusal was
// correct, the delivery was a process death 438 s and 63 GB too late. This header turns the metadata facts
// (tensor name, type, contraction) into that refusal, so a caller can decide at load and say why in one line.
//
// The rule is duplicated nowhere: `mul_mat_id_weight_type_refused` below is what
// `qwen4exp-hrx-support.h::mul_mat_id_weight_type_requires_cpu` returns, and the contraction clause is
// `mul_mat_id_input_size_supported` -- the per-format width table the matchers apply, in BOTH build types (every
// add-on MUL_MAT_ID matcher builds on common_match_mul_mat_id_any_format, which applies the same table). If one
// moves, both move.
//
// Kept free of HIP headers on purpose: the loader (src/) and a CPU-only test have to be able to ask the question.

#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ggml::hrx {

enum class mul_mat_id_placement {
    placeable,
    weight_type,     // no kernel dequantizes this type for routed experts
    contraction,     // the contraction width is one the HRX MUL_MAT_ID kernels do not take
    scaled_f16,      // an explicit per-expert scale remains after ROCmFP4 conversion
    f16_layout,
    rocmfp4_layout,
    scaled_layout,   // NVFP4 needs the scaled MUL_MAT_ID kernels' 128-expert [128] f32 per-expert layout
};

// The type half of the rule, byte for byte what `mul_mat_id_weight_type_requires_cpu` answers. No format that
// dequantizes on the in-tree Loom path is refused (IQ4_NL and IQ2_S decode there -- #674, #676 -- and the add-on's
// HIP kernels win on priority where they exist). NVFP4 routed experts are executed by the scaled MUL_MAT_ID
// kernel ggml_mul_mat_id_scaled_f32_accum_publish_f32 (f32 accumulation, upstream PR 33266): the model's per-expert [128] f32 weight-
// scale vector is the scales binding those kernels take, so the type is admitted by the width table and the
// metadata scan below checks its 128-expert layout. NVFP4 runs on ggml_mul_mat_id_scaled_f32_accum_publish_f32
// (f32 accumulation, upstream PR 33266). Other scale-carrying weight types (F8_E4M3) have no HRX
// MUL_MAT_ID matcher that binds a scale and stay refused by type.
inline bool mul_mat_id_weight_type_refused(enum ggml_type type) {
    return ggml_needs_scale(type) && type != GGML_TYPE_NVFP4;
}

// HRX has no dense scale epilogue. Only the routed NVFP4, F16 and ROCmFP4 matchers bind explicit weight scales.
inline bool mul_mat_has_scale_input(const ggml_tensor * op) {
    return op != nullptr && (op->src[2] != nullptr || op->src[3] != nullptr);
}

inline bool mul_mat_id_has_scale_input(const ggml_tensor * op) {
    return op != nullptr && (op->src[3] != nullptr || op->src[4] != nullptr);
}

inline bool mul_mat_id_expert_scale_supported(int64_t experts, const ggml_tensor * scale) {
    return experts == 128 && scale != nullptr && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
           scale->ne[0] == 128 && scale->ne[1] == 1 && scale->ne[2] == 1 && scale->ne[3] == 1;
}

inline bool rocmfp4_expert_type(ggml_type type) {
    return type == GGML_TYPE_Q4_0_ROCMFP4 || type == GGML_TYPE_Q4_0_ROCMFP4_FAST;
}

inline bool mul_mat_id_expert_shape(const int64_t * ne) {
    return ne[1] >= 1 && ne[1] <= 262144 && ne[2] >= 1 && ne[2] <= 512 && ne[3] == 1;
}

inline bool rocmfp4_expert_shape(const int64_t * ne) {
    return ne[0] >= 32 && ne[0] <= 32768 && ne[0] % 32 == 0 && mul_mat_id_expert_shape(ne);
}

inline bool rocmfp4_expert_scale(ggml_type type, const int64_t * ne, int64_t experts) {
    return type == GGML_TYPE_F32 && ne[0] == experts && ne[1] == 1 && ne[2] == 1 && ne[3] == 1;
}

// Graph values and scheduler tensors use the same kernel layout.
template <typename Tensor>
inline bool rocmfp4_expert_layout(const Tensor * weight, const Tensor * scale) {
    if (!weight || !rocmfp4_expert_type(weight->type) || !rocmfp4_expert_shape(&weight->ne[0])) {
        return false;
    }
    const size_t block = ggml_type_size(weight->type);
    const size_t row = block * (weight->ne[0] / 32);
    return weight->nb[0] == block && weight->nb[1] == row && weight->nb[2] == row * weight->ne[1] &&
           (!scale || (rocmfp4_expert_scale(scale->type, &scale->ne[0], weight->ne[2]) &&
                       scale->nb[0] == sizeof(float)));
}

inline bool rocmfp4_expert_supported(const ggml_tensor * weight, const ggml_tensor * scale) {
    return rocmfp4_expert_layout(weight, scale);
}

template <typename Tensor>
inline bool rocmfp4_mul_mat_id_supported(const Tensor * weight, const Tensor * input, const Tensor * ids,
                                        const Tensor * scale, const Tensor * output, bool allow_empty = false) {
    if (!rocmfp4_expert_layout(weight, scale) || !input || !ids || !output ||
        ids->type != GGML_TYPE_I32 || ids->ne[2] != 1 || ids->ne[3] != 1 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    const int64_t routes = ids->ne[0];
    const int64_t tokens = ids->ne[1];
    if (routes < 1 || routes > 32 || tokens < (allow_empty ? 0 : 1) || tokens > 4096 ||
        input->ne[1] < 1 || routes % input->ne[1] != 0) {
        return false;
    }
    // Activation rows use index arithmetic before the kernel converts to byte offsets.
    // Keep the last element within signed i32, including for the 4096-token fit graph.
    if (tokens * input->ne[1] * weight->ne[0] > (int64_t(1) << 31)) {
        return false;
    }
    if (tokens > 1 && (ids->nb[1] % sizeof(int32_t) != 0 || ids->nb[1] < size_t(routes) * sizeof(int32_t) ||
                       ids->nb[1] > 512 * sizeof(int32_t))) {
        return false;
    }
    auto dense = [tokens](const Tensor * tensor, int64_t width, int64_t count) {
        const size_t bytes = sizeof(float) * width;
        return tensor->type == GGML_TYPE_F32 && tensor->ne[0] == width && tensor->ne[1] == count &&
               tensor->ne[2] == tokens && tensor->ne[3] == 1 && tensor->nb[0] == sizeof(float) &&
               (count == 1 || tensor->nb[1] == bytes) && (tokens == 1 || tensor->nb[2] == count * bytes);
    };
    return dense(input, weight->ne[0], input->ne[1]) && dense(output, weight->ne[1], routes);
}

inline bool mul_mat_id_scaled_layout_supported(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT_ID || op->src[0] == nullptr || op->src[4] != nullptr) {
        return false;
    }
    const ggml_tensor * weight = op->src[0];
    const ggml_tensor * scale  = op->src[3];
    if (rocmfp4_expert_type(weight->type)) {
        return scale != nullptr && rocmfp4_expert_supported(weight, scale);
    }
    return (weight->type == GGML_TYPE_NVFP4 || weight->type == GGML_TYPE_F16) &&
           mul_mat_id_expert_scale_supported(weight->ne[2], op->src[3]);
}

// The contraction widths the HRX MUL_MAT_ID kernels take for a weight of `type`: the per-format table the matchers
// apply -- common_mul_mat_id_supported_dense_input_size (dispatch-mul-mat-id-common.h), which for the quantized
// formats is common_mul_mat_supported_dense_input_size (dispatch-mul-mat-weight-format.h), with the dense floats at
// % 32 as the MUL_MAT_ID path allows -- over the kernels' declared range 256..32768. Applied in BOTH build types:
// every add-on MUL_MAT_ID matcher builds on common_match_mul_mat_id_any_format, which applies the same table, so the
// add-on can only narrow what the Loom table takes; IQ2_S's % 256 rule is the default branch. The no-addon
// admission used to ask a blanket `ne0 % 256 == 0` of every type and refused 12 catalogue files / 17 rows whose
// experts are Q5_0/Q5_1/Q8_0/MXFP4 (ne0 704..2880, all % 32) or NVFP4 (% 64) even though the in-tree Loom WMMA
// MUL_MAT_ID kernel declares multiple_of(32) and its matcher accepts them (BACKLOG 12-17, st-q4nx item 2).
inline bool mul_mat_id_input_size_supported(enum ggml_type type, int64_t ne0) {
    if (ne0 <= 0) {
        return true;   // unknown width: no contraction refusal, as the rule this replaced did
    }
    if (rocmfp4_expert_type(type)) {
        return ne0 >= 32 && ne0 <= 32768 && ne0 % 32 == 0;
    }
    if (ne0 < 256 || ne0 > 32768) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:
            return ne0 % 128 == 0;
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_NVFP4:
            return ne0 % 64 == 0;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return ne0 % 32 == 0;
        default:
            return ne0 % 256 == 0;
    }
}

inline mul_mat_id_placement mul_mat_id_placement_of(enum ggml_type type, int64_t ne0) {
    if (mul_mat_id_weight_type_refused(type)) {
        return mul_mat_id_placement::weight_type;
    }
    // The per-format table in both builds (B1, fork #673 review 13:13: the add-on's MUL_MAT_ID matchers apply the
    // same 256..32768 + per-format modulus, so the add-on admits no width the table does not).
    if (!mul_mat_id_input_size_supported(type, ne0)) {
        return mul_mat_id_placement::contraction;
    }
    return mul_mat_id_placement::placeable;
}

// A routed-expert weight tensor: llama.cpp's naming is `<arch tensor>_exps.weight` (ffn_gate_exps.weight,
// ffn_up_exps.weight, ffn_down_exps.weight). Dense FFN weights share the prefix but not the suffix, so this
// deliberately asks for the whole suffix rather than `_exps`.
inline bool tensor_is_routed_expert(const char * name) {
    static const char suffix[] = "_exps.weight";
    if (name == nullptr) {
        return false;
    }
    const size_t n = std::strlen(name);
    const size_t m = sizeof(suffix) - 1;
    return n >= m && std::memcmp(name + (n - m), suffix, m) == 0;
}

// The one line a caller prints. `n_refused` / `n_experts` give the count; the first tensor names the shape of the
// problem. It says what a reader needs next: the tensor, the type, the contraction, which clause refused it, and
// the escape that works (measured: GGML_HRX_STRICT=0 serves this pack at 17-19 tok/s).
inline std::string mul_mat_id_refusal_message(const std::string & name, enum ggml_type type, int64_t ne0,
                                             size_t n_refused, size_t n_experts,
                                             mul_mat_id_placement placement = mul_mat_id_placement::placeable) {
    if (placement == mul_mat_id_placement::placeable) {
        placement = mul_mat_id_placement_of(type, ne0);
    }
    const char * rule = nullptr;
    switch (placement) {
        case mul_mat_id_placement::weight_type:
            rule = "no HRX MUL_MAT_ID matcher takes this weight type for routed experts (a type that needs a scale "
                   "tensor, ggml_needs_scale, is a 4-input node)";
            break;
        case mul_mat_id_placement::contraction:
            rule = "the contraction is not a width the HRX MUL_MAT_ID kernels take for this weight type "
                   "(range 256..32768: Q1_0/PQ2_0/PTQ1_0 %128, Q2_0 %64, Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/MXFP4/"
                   "Q8_0/Q8_1/F16/BF16/F32 %32, IQ2_S and every other type %256; NVFP4 %64; ROCmFP4 32..32768 %32)";
            break;
        case mul_mat_id_placement::rocmfp4_layout:
            rule = "packed ROCmFP4 routed experts need contiguous [K,M,E] weights, M <= 262144, E <= 512 and an optional F32 [E] scale";
            break;
        case mul_mat_id_placement::f16_layout:
            rule = "F16 routed experts need [K,M,E] with M <= 262144 and E <= 512";
            break;
        case mul_mat_id_placement::scaled_f16:
            rule = "F16 routed experts with an explicit scale need 128 experts, a [128] F32 weight scale and no input scale";
            break;
        case mul_mat_id_placement::scaled_layout:
            rule = "NVFP4 routed experts need the 128-expert layout and a per-expert [128] F32 scale tensor "
                   "(the scaled HRX MUL_MAT_ID kernels bind exactly that scales vector)";
            break;
        case mul_mat_id_placement::placeable:
            return {};
    }
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "HRX strict placement refused before the weights load: \"%s\" is %s ne0=%" PRId64
                  " and cannot be placed (%s). %zu of %zu routed-expert tensors cannot be placed. "
                  "GGML_HRX_STRICT=0 runs those expert GEMMs on the CPU, which is what this pack needs.",
                  name.c_str(), ggml_type_name(type), ne0, rule, n_refused, n_experts);
    return buf;
}

// Scan a GGUF's metadata (no tensor data is read: `gguf_get_tensor_ne` / `gguf_get_tensor_type` come from the
// header) and answer with the first refusal, or "" when every routed-expert tensor can be placed.
inline std::string mul_mat_id_metadata_refusal(const struct gguf_context * meta) {
    if (meta == nullptr) {
        return {};
    }
    const int64_t n = gguf_get_n_tensors(meta);

    size_t n_experts = 0;
    size_t n_refused = 0;
    std::string first_name;
    enum ggml_type first_type = GGML_TYPE_COUNT;
    int64_t first_ne0 = 0;
    mul_mat_id_placement first_placement = mul_mat_id_placement::placeable;

    for (int64_t i = 0; i < n; ++i) {
        const char * name = gguf_get_tensor_name(meta, i);
        if (!tensor_is_routed_expert(name)) {
            continue;
        }
        ++n_experts;
        const enum ggml_type type = gguf_get_tensor_type(meta, i);
        const int64_t * ne = gguf_get_tensor_ne(meta, i);
        const int64_t ne0 = ne[0];
        mul_mat_id_placement placement = mul_mat_id_placement_of(type, ne0);
        if (placement == mul_mat_id_placement::placeable && rocmfp4_expert_type(type)) {
            const std::string base(name, std::strlen(name) - (sizeof(".weight") - 1));
            const int64_t sid = gguf_find_tensor(meta, (base + ".scale").c_str());
            if (!rocmfp4_expert_shape(ne) ||
                (sid >= 0 && !rocmfp4_expert_scale(gguf_get_tensor_type(meta, sid), gguf_get_tensor_ne(meta, sid), ne[2])) ||
                gguf_find_tensor(meta, (base + ".input_scale").c_str()) >= 0) {
                placement = mul_mat_id_placement::rocmfp4_layout;
            }
        }
        if (placement == mul_mat_id_placement::placeable && type == GGML_TYPE_F16) {
            const std::string base(name, std::strlen(name) - (sizeof(".weight") - 1));
            const int64_t sid = gguf_find_tensor(meta, (base + ".scale").c_str());
            if (!mul_mat_id_expert_shape(ne)) {
                placement = mul_mat_id_placement::f16_layout;
            } else if (gguf_find_tensor(meta, (base + ".input_scale").c_str()) >= 0 ||
                       (sid >= 0 && (ne[2] != 128 || !rocmfp4_expert_scale(gguf_get_tensor_type(meta, sid),
                                                                         gguf_get_tensor_ne(meta, sid), 128)))) {
                placement = mul_mat_id_placement::scaled_f16;
            }
        }
        if (placement == mul_mat_id_placement::placeable && type == GGML_TYPE_NVFP4) {
            // The scaled MUL_MAT_ID kernels hard-code the per-expert scales vector as 128 f32 values
            // and the model's scale tensor is `<tensor>.scale` beside `<tensor>.weight`.
            const size_t name_len = std::strlen(name);
            std::string  scale_name;
            if (name_len >= 7 && std::strcmp(name + name_len - 7, ".weight") == 0 && ne[2] == 128) {
                scale_name.assign(name, name_len - 7);
                scale_name += ".scale";
                const int64_t sid = gguf_find_tensor(meta, scale_name.c_str());
                if (sid >= 0) {
                    const int64_t * sne = gguf_get_tensor_ne(meta, sid);
                    if (gguf_get_tensor_type(meta, sid) == GGML_TYPE_F32 && sne[0] == 128 && sne[1] == 1 &&
                        sne[2] == 1 && sne[3] == 1) {
                        placement = mul_mat_id_placement::placeable;
                    } else {
                        placement = mul_mat_id_placement::scaled_layout;
                    }
                } else {
                    placement = mul_mat_id_placement::scaled_layout;
                }
            } else {
                placement = mul_mat_id_placement::scaled_layout;
            }
        }
        if (placement == mul_mat_id_placement::placeable) {
            continue;
        }
        if (n_refused == 0) {
            first_name      = name;
            first_type      = type;
            first_ne0       = ne0;
            first_placement = placement;
        }
        ++n_refused;
    }

    if (n_refused == 0) {
        return {};
    }
    return mul_mat_id_refusal_message(first_name, first_type, first_ne0, n_refused, n_experts, first_placement);
}

}  // namespace ggml::hrx
