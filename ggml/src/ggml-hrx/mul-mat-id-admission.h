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
// `qwen4exp-hrx-support.h::mul_mat_id_weight_type_requires_cpu` returns, and the contraction clause is the same
// `not a multiple of 256` constraint that header applies when no HIP add-on is built. If one moves, both move.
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
};

// The type half of the rule, byte for byte what `mul_mat_id_weight_type_requires_cpu` answers. No routed-expert
// weight type is refused any more: the in-tree Loom WMMA path dequantizes IQ4_NL and IQ2_S through dequant.loom's
// shared f16 dequantizer (#674, #676), and the add-on's HIP kernels win on priority where they exist. IQ2_S with the
// add-on is admitted by type too -- its width rule is in mul_mat_id_placement_of and the run-time gate stays
// `mul_mat_id_iq2s_on_hip` (qwen4exp-hrx-support.h), which sends a batch below GGML_HRX_HIP_IQ2S_MIN_TOKENS or
// without the kernels to the same in-tree fallback.
inline bool mul_mat_id_weight_type_refused(enum ggml_type type) {
    (void) type;
    return false;
}

// The contraction widths the HRX MUL_MAT_ID kernels take for a weight of `type`: the per-format table the matchers
// apply -- common_mul_mat_id_supported_dense_input_size (dispatch-mul-mat-id-common.h), which for the quantized
// formats is common_mul_mat_supported_dense_input_size (dispatch-mul-mat-weight-format.h), with the dense floats at
// % 32 as the MUL_MAT_ID path allows -- over the kernels' declared range 256..32768. The no-addon admission asked a
// blanket `ne0 % 256 == 0` of every type and refused 12 catalogue files / 17 rows whose experts are Q5_0/Q5_1/Q8_0/
// MXFP4 (ne0 704..2880, all % 32) or NVFP4 (% 64) even though the in-tree Loom WMMA MUL_MAT_ID kernel declares
// multiple_of(32) and its matcher accepts them (BACKLOG 12-17, st-q4nx item 2).
inline bool mul_mat_id_input_size_supported(enum ggml_type type, int64_t ne0) {
    if (ne0 <= 0) {
        return true;   // unknown width: no contraction refusal, as the rule this replaced did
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
#ifdef GGML_HRX_HIP_ADDON
    // The add-on mmid takes input_size % 32 (and % 256 for the K-quant / IQ3_S formats) for the other formats; its
    // IQ2_S routed-expert kernels need the contraction a multiple of 256 (mul_mat_id_iq2s_on_hip, qwen4exp-hrx-
    // support.h), and the in-tree Loom WMMA fallback behind them dequantizes IQ2_S at the same 256-value block.
    if (type == GGML_TYPE_IQ2_S && ne0 > 0 && ne0 % 256 != 0) {
        return mul_mat_id_placement::contraction;
    }
#else
    // The contraction width is the per-format table the matcher applies (mul_mat_id_input_size_supported), not the
    // blanket `ne0 % 256 == 0` that refused the 17 rows above.
    if (!mul_mat_id_input_size_supported(type, ne0)) {
        return mul_mat_id_placement::contraction;
    }
#endif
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
                                             size_t n_refused, size_t n_experts) {
    const char * rule = nullptr;
    switch (mul_mat_id_placement_of(type, ne0)) {
        case mul_mat_id_placement::weight_type:
            rule = "no HRX MUL_MAT_ID kernel dequantizes this type for routed experts";
            break;
        case mul_mat_id_placement::contraction:
#ifdef GGML_HRX_HIP_ADDON
            if (type == GGML_TYPE_IQ2_S) {
                rule = "the add-on's IQ2_S routed-expert kernels (mul_mat_id_iq2s_on_hip) need the contraction a "
                       "multiple of 256";
                break;
            }
#endif
            rule = "the contraction is not a width the HRX MUL_MAT_ID kernels take for this weight type "
                   "(range 256..32768: Q1_0/PQ2_0/PTQ1_0 %128, Q2_0/NVFP4 %64, Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/MXFP4/"
                   "Q8_0/Q8_1/F16/BF16/F32 %32, every other type %256)";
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

    for (int64_t i = 0; i < n; ++i) {
        const char * name = gguf_get_tensor_name(meta, i);
        if (!tensor_is_routed_expert(name)) {
            continue;
        }
        ++n_experts;
        const enum ggml_type type = gguf_get_tensor_type(meta, i);
        const int64_t ne0 = gguf_get_tensor_ne(meta, i)[0];
        if (mul_mat_id_placement_of(type, ne0) == mul_mat_id_placement::placeable) {
            continue;
        }
        if (n_refused == 0) {
            first_name = name;
            first_type = type;
            first_ne0  = ne0;
        }
        ++n_refused;
    }

    if (n_refused == 0) {
        return {};
    }
    return mul_mat_id_refusal_message(first_name, first_type, first_ne0, n_refused, n_experts);
}

}  // namespace ggml::hrx
