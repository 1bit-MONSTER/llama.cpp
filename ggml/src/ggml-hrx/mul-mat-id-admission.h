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
    contraction,     // ne0 is not a multiple of 256 and this build has no HIP add-on to lift that
};

// The type half of the rule, byte for byte what `mul_mat_id_weight_type_requires_cpu` answers.
inline bool mul_mat_id_weight_type_refused(enum ggml_type type) {
#ifdef GGML_HRX_HIP_ADDON
    // The add-on carries the real code books for IQ4_NL / IQ3_S / Q5_1 / Q8_0 / Q4_K / Q5_K / Q6_K / MXFP4 /
    // NVFP4 / Q2_0; IQ2_S rides the add-on prefill GEMM only when the code object has it, else the CPU.
    return type == GGML_TYPE_IQ2_S;
#else
    // No add-on: the Loom WMMA MUL_MAT_ID path dequantizes every format its matcher accepts through the shared f16
    // dequantizer in dequant.loom, IQ4_NL (the codebook lookup, the XOR-12 nibble remap removed) and IQ2_S (the
    // ggml_iq2s_f32_vector4 body the dense path uses) included -- so no type is refused here. The contraction rule
    // below still applies: the kernel's input_size must be a multiple of 256 (IQ2_S is a 256-value block).
    return false;
#endif
}

inline mul_mat_id_placement mul_mat_id_placement_of(enum ggml_type type, int64_t ne0) {
    if (mul_mat_id_weight_type_refused(type)) {
        return mul_mat_id_placement::weight_type;
    }
#ifndef GGML_HRX_HIP_ADDON
    // The Loom WMMA MUL_MAT_ID requires input_size % 256 == 0 ("value 640 violates constraint 'mul'"). The add-on
    // mmid handles input_size % 32, so this clause is the no-addon build's alone -- the same #ifndef the scheduler
    // uses, which is why a 640-wide expert FFN is unplaceable here and placeable there.
    if (ne0 > 0 && ne0 % 256 != 0) {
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
#ifdef GGML_HRX_HIP_ADDON
            // IQ2_S alone reaches here with the add-on, and the add-on does carry an IQ2_S prefill GEMM when its code
            // object has it (hip_addon_has_iq2s_prefill). Saying "no kernel at all" would be true for decode and too
            // strong for a prefill-only run, and the user is the one who knows which one they are doing.
            rule = "no HRX MUL_MAT_ID kernel dequantizes this type for routed-expert decode; a prefill-only workload may "
                   "place it when the add-on's code object carries that GEMM";
#else
            rule = "no HRX MUL_MAT_ID kernel dequantizes this type for routed experts";
#endif
            break;
        case mul_mat_id_placement::contraction:
            rule = "the contraction is not a multiple of 256 and this build has no HIP add-on to lift that";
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
