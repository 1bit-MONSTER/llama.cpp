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
//
// HRX support predicates for the Qwen3.8-Flash-Next (llama.cpp arch qwen4exp)
// decode path:
//   * Interleaved multi-section RoPE (GGML_ROPE_TYPE_IMROPE) collapse to NEOX.
//   * Routed-expert MUL_MAT_ID weight types that have no correct HRX kernel.
// All logic here is ours; AMD corpus/matcher files only call these predicates.

#pragma once

#include "ggml.h"

#include "graph/op-params.h"

#include "mul-mat-id-admission.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef GGML_HRX_HIP_ADDON
#    include "hip/hip-code-objects.h"
#endif

namespace ggml::hrx {

// Qwen3.8-Flash-Next drives Q/K RoPE with GGML_ROPE_TYPE_IMROPE and a 4-section
// position layout (p_t, p_h, p_w, p_e). For text decoding llama.cpp sets
// p_t == p_h == p_w == the token position and p_e == 0
// (llm_graph_input_pos::set_input). ggml_mrope_cache_init selects, per rotated
// dimension pair, one of {p_t, p_h, p_w, p_e} from the section layout. When no
// pair ever selects the 4th component (p_e), every selected component carries the
// shared token position, so the interleaved rotation is numerically identical to
// a plain NEOX rotation driven by that position -- which the generic rope_f32
// kernel already computes bit-exactly. This mirrors ggml_mrope_cache_init's
// interleaved selection and reports whether that collapse holds, decided purely
// from the compile-time section configuration.
inline bool imrope_collapses_to_neox(const RopeParams & params, int64_t n_dims) {
    const int sections[4] = { params.sections[0], params.sections[1], params.sections[2], params.sections[3] };
    const int sect_dims   = sections[0] + sections[1] + sections[2] + sections[3];
    if (sect_dims <= 0 || static_cast<int64_t>(sect_dims) > n_dims / 2) {
        return false;
    }
    for (int64_t i0 = 0; i0 < n_dims; i0 += 2) {
        const int sector = static_cast<int>((i0 / 2) % sect_dims);
        const bool selects_t_h_w = (sector % 3 == 1 && sector < 3 * sections[1]) ||
                                   (sector % 3 == 2 && sector < 3 * sections[2]) ||
                                   (sector % 3 == 0 && sector < 3 * sections[0]);
        if (!selects_t_h_w) {
            return false;  // this pair would read p_e, breaking the NEOX equivalence
        }
    }
    return true;
}

// True when a ROPE node is a Qwen3.8-Flash-Next IMROPE that collapses to NEOX and
// may therefore be executed by the generic NEOX rope_f32 kernel.
inline bool rope_mode_is_collapsible_imrope(const RopeParams & params) {
    return params.mode == GGML_ROPE_TYPE_IMROPE && imrope_collapses_to_neox(params, params.n_dims);
}

// Non-interleaved M-RoPE (GGML_ROPE_TYPE_MROPE, ggml_rope_multi) whose every rotated pair reads p_t: in
// ggml_mrope_cache_init a pair takes theta_t when (pair % sect_dims) < sections[0], and the rotation pairs i with
// i + n_dims/2 like NEOX. So it is a NEOX rotation driven by p_t, the first token_count entries of the positions
// buffer, whatever p_h/p_w/p_e hold. DFlash drafts for M-RoPE targets get this mode (llama-model.cpp, "drafts
// for M-RoPE targets carry rope sections"): Qwen3.8-27B's DFlash2 has sections {64,0,0,0} at n_dims 128.
inline bool rope_mode_is_collapsible_mrope(const RopeParams & params) {
    if (params.mode != GGML_ROPE_TYPE_MROPE || params.n_dims < 2) {
        return false;
    }
    const int64_t sect_dims = static_cast<int64_t>(params.sections[0]) + params.sections[1] + params.sections[2] +
                              params.sections[3];
    if (params.sections[0] <= 0 || params.sections[1] < 0 || params.sections[2] < 0 || params.sections[3] < 0 ||
        sect_dims > params.n_dims) {
        return false;
    }
    for (int64_t pair = 0; pair < params.n_dims / 2; ++pair) {
        if (pair % sect_dims >= params.sections[0]) {
            return false;  // this pair reads p_h, p_w or p_e
        }
    }
    return true;
}

// Expected positions ne0 for a supported ROPE node. IMROPE and MROPE carry four position
// sections of token_count each; the collapse path reads only the first (p_t).
inline int64_t rope_expected_positions_ne0(const RopeParams & params, int64_t token_count) {
    return params.mode == GGML_ROPE_TYPE_IMROPE || params.mode == GGML_ROPE_TYPE_MROPE ? token_count * 4 : token_count;
}

// Mode value handed to the rope_f32 / rope_set_rows_f32 kernels. A collapsible
// IMROPE or MROPE runs the kernel's NEOX path.
inline int rope_kernel_mode(const RopeParams & params) {
    return params.mode == GGML_ROPE_TYPE_IMROPE || params.mode == GGML_ROPE_TYPE_MROPE ? GGML_ROPE_TYPE_NEOX
                                                                                         : params.mode;
}

// Mode 3 of the generic rope_f32 / rope_set_rows_f32 kernels: an IMROPE whose sections leave some pairs on the fourth
// position component (Qwen3-VL), so it does not collapse to NEOX. Each rotated pair reads the position section its index
// selects; the pairing is NEOX's (engine #1467).
constexpr int kRopeKernelModeSectioned = 3;

inline bool rope_mode_is_sectioned_imrope(const RopeParams & params) {
    if (params.mode != GGML_ROPE_TYPE_IMROPE || rope_mode_is_collapsible_imrope(params)) {
        return false;
    }
    const int64_t sect_dims = static_cast<int64_t>(params.sections[0]) + params.sections[1] + params.sections[2] + params.sections[3];
    // Claimed only where it is measured: section sums from one per rotated pair (Qwen3-VL: 24 + 20 + 20 = 64 pairs of
    // n_dims 128) up to n_dims (test-backend-ops: 3 x n_dims / 3). A sum below the pair count makes the sector wrap; the
    // kernel takes the same remainder ggml does, but no case here runs that shape, so it stays on the CPU.
    return params.sections[0] >= 0 && params.sections[1] >= 0 && params.sections[2] >= 0 && params.sections[3] >= 0 &&
           sect_dims >= 1 && sect_dims <= 1024 && sect_dims >= params.n_dims / 2 && sect_dims <= params.n_dims;
}

// Mode 4 of the same two kernels: a non-interleaved M-RoPE (GGML_ROPE_TYPE_MROPE, Qwen2-VL / Qwen2.5-Omni text layers,
// sections {16, 24, 24, 0} at n_dims 128) that does not collapse to NEOX. ggml_mrope_cache_init gives each pair the
// section of the block its sector falls in: [0, s0) t, [s0, s0 + s1) h, [s0 + s1, s0 + s1 + s2) w, then e. The kernels
// read those three block ends from section_t3 / section_h3 / section_w3. Claimed over the same section sums as mode 3.
constexpr int kRopeKernelModeSectionedBlocks = 4;

inline bool rope_mode_is_sectioned_mrope(const RopeParams & params) {
    if (params.mode != GGML_ROPE_TYPE_MROPE || rope_mode_is_collapsible_mrope(params)) {
        return false;
    }
    const int64_t sect_dims = static_cast<int64_t>(params.sections[0]) + params.sections[1] + params.sections[2] + params.sections[3];
    return params.sections[0] >= 0 && params.sections[1] >= 0 && params.sections[2] >= 0 && params.sections[3] >= 0 &&
           sect_dims >= 1 && sect_dims <= 1024 && sect_dims >= params.n_dims / 2 && sect_dims <= params.n_dims;
}

inline bool rope_kernel_mode_is_sectioned(int64_t mode) {
    return mode == kRopeKernelModeSectioned || mode == kRopeKernelModeSectionedBlocks;
}

// The mode for the two generic kernels, which have the sectioned paths; the fused kernels keep rope_kernel_mode().
inline int rope_generic_kernel_mode(const RopeParams & params) {
    if (rope_mode_is_sectioned_imrope(params)) {
        return kRopeKernelModeSectioned;
    }
    return rope_mode_is_sectioned_mrope(params) ? kRopeKernelModeSectionedBlocks : rope_kernel_mode(params);
}

// Routed-expert weight types that the HRX MUL_MAT_ID kernels cannot execute
// correctly, so the scheduler must keep the expert GEMM on CPU: none in a
// no-addon build -- the Loom WMMA path dequantizes IQ4_NL (the codebook lookup,
// the XOR-12 nibble remap removed) and IQ2_S (ggml_iq2s_f32_vector4) through the
// shared f16 dequantizer in dequant.loom, and the contraction rule (input_size
// % 256) is the other half of this function. With the HIP add-on IQ2_S is
// refused by type here and allowed at run time only through mul_mat_id_iq2s_on_hip.
inline bool mul_mat_id_weight_type_requires_cpu(ggml_type type) {
    // One body, two callers: the scheduler asks this per node, and the loader asks it from GGUF metadata before the
    // weights load -- `ggml::hrx::mul_mat_id_weight_type_refused`, in mul-mat-id-admission.h, carries the table and its
    // two `#ifdef GGML_HRX_HIP_ADDON` forms. The table used to exist twice; a type added to one copy and not the other
    // would have made the loader say "placeable" and sent the same pack to ggml_abort 438 s later, which is the bug the
    // admission header exists to prevent. The include at the top of this file is what makes that a shared body.
    return ggml::hrx::mul_mat_id_weight_type_refused(type);
}

#ifdef GGML_HRX_HIP_ADDON
// True when the add-on prefill GEMM code object carries the IQ2_S routed-expert kernels (plain and gate/up
// SwiGLU). Looked up by export name in the embedded code object (translated through hip_addon_kernel_symbol),
// so the answer does not depend on when the dispatch registry is built.
inline bool hip_addon_has_iq2s_prefill() {
    static const bool present = [] {
        for (const char * target : { "gfx1151", "gfx1100" }) {
            size_t       size = 0;
            const void * data = hip_code_object_data("hrx_prefill_gemm", target, &size);
            if (data == nullptr || size == 0) {
                continue;
            }
            const char * bytes = static_cast<const char *>(data);
            bool         all   = true;
            for (const char * kernel : { "hrx_prefill_mmid_iq2_s_m64_w4", "hrx_prefill_mmid_swiglu_iq2_s_m64_w4" }) {
                // the add-on may compile it under another symbol (hip-code-objects.h)
                const char * name  = hip_addon_kernel_symbol(kernel);
                const size_t n     = std::strlen(name) + 1;  // with the terminator: an exact symbol-table entry
                bool         found = false;
                for (size_t i = 0; !found && i + n <= size; ++i) {
                    found = bytes[i] == name[0] && std::memcmp(bytes + i, name, n) == 0;
                }
                all = all && found;
            }
            if (all) {
                return true;
            }
        }
        return false;
    }();
    return present;
}

// IQ2_S routed experts (Qwen3.8-Flash-Next UD-IQ3_XXS gate / up) run on the add-on IQ2_S prefill GEMM when the
// code object has it, at every batch size: the loader probes support with a 512-token MUL_MAT_ID and then places
// the expert weights in HRX memory, where a CPU decode is far slower (UD-IQ3_XXS tg128 12.82 -> 0.64 tok/s with
// one-token batches left on the CPU). GGML_HRX_HIP_IQ2S_MIN_TOKENS (default 1) raises the floor; the add-on
// matcher reads the same variable.
inline int64_t iq2s_min_tokens() {
    static const int64_t value = [] {
        const char * env = std::getenv("GGML_HRX_HIP_IQ2S_MIN_TOKENS");
        const int64_t v  = env == nullptr || *env == '\0' ? 1 : std::atoll(env);
        return v < 1 ? int64_t{ 1 } : v;
    }();
    return value;
}

inline bool mul_mat_id_iq2s_on_hip(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[2];
    return op->src[0]->ne[0] % 256 == 0 && ids != nullptr && ids->ne[1] >= iq2s_min_tokens() &&
           hip_addon_has_iq2s_prefill();
}
#endif

// Whole-node decision for whether a MUL_MAT_ID must stay on CPU. In addition to
// the correctness-broken weight types above, the HRX WMMA MUL_MAT_ID kernels
// require the per-expert contraction dimension (src0->ne[0]) to be a multiple of
// 256 (the ggml.mul_mat_id.input_size 'mul' constraint). Qwen3.8-Flash-Next routes
// its Q8_0 expert down-projection with a 640-wide contraction, which no HRX
// MUL_MAT_ID kernel can compile, so it must run on CPU.
inline bool mul_mat_id_requires_cpu(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT_ID || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * weight = op->src[0];
#ifdef GGML_HRX_HIP_ADDON
    if (weight->type == GGML_TYPE_IQ2_S && mul_mat_id_iq2s_on_hip(op)) {
        return false;
    }
#endif
    if (mul_mat_id_weight_type_requires_cpu(weight->type)) {
        return true;
    }
#ifndef GGML_HRX_HIP_ADDON
    // The Loom WMMA MUL_MAT_ID requires input_size % 256 == 0 ("value 640 violates constraint 'mul'"),
    // so a 640-wide contraction cannot compile there and must stay on CPU. The HIP add-on's mmid handles
    // input_size % 32 (and % 256 for the K-quant / IQ3_S formats), so this restriction lifts when it is built.
    if (weight->ne[0] % 256 != 0) {
        return true;
    }
#endif
    return false;
}

}  // namespace ggml::hrx
