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
// correctly, so the scheduler must keep the expert GEMM on CPU: none -- the Loom
// WMMA path dequantizes IQ4_NL (the codebook lookup, the XOR-12 nibble remap
// removed) and IQ2_S (ggml_iq2s_f32_vector4) through the shared f16 dequantizer
// in dequant.loom (#674, #676), and the add-on's HIP kernels win on priority
// where they exist. The contraction width is the other half of the rule
// (mul_mat_id_requires_cpu below / mul_mat_id_input_size_supported).
inline bool mul_mat_id_weight_type_requires_cpu(ggml_type type) {
    // One body, two callers: the scheduler asks this per node, and the loader asks it from GGUF metadata before the
    // weights load -- `ggml::hrx::mul_mat_id_weight_type_refused`, in mul-mat-id-admission.h, carries the table and its
    // two `#ifdef GGML_HRX_HIP_ADDON` forms. The table used to exist twice; a type added to one copy and not the other
    // would have made the loader say "placeable" and sent the same pack to ggml_abort 438 s later, which is the bug the
    // admission header exists to prevent. The include at the top of this file is what makes that a shared body.
    return ggml::hrx::mul_mat_id_weight_type_refused(type);
}


// Whole-node decision for whether a MUL_MAT_ID must stay on CPU. F8_E4M3 is still refused by type
// (mul_mat_id_weight_type_requires_cpu -> mul_mat_id_weight_type_refused); NVFP4 routed experts are executed by
// the f32-accumulating scaled MUL_MAT_ID kernel (upstream PR 33266) and are only accepted in their 4-input
// ggml_mul_mat_id_ext form with a per-expert [128] F32 scale and 128 experts (checked below). The contraction width is the per-format table the matcher takes
// (mul_mat_id_input_size_supported), in BOTH build types -- the add-on MUL_MAT_ID matchers apply the same
// 256..32768 + per-format modulus; the old blanket % 256 kept 17 catalogue rows / 12 files off HRX without the
// add-on (BACKLOG 12-17, st-q4nx item 2), and B1 of the fork #673 review (13:13) closed the add-on half: the
// admission and the scheduler no longer admit a width no matcher runs.
inline bool mul_mat_id_requires_cpu(const ggml_tensor * op) {
    if (op == nullptr || op->op != GGML_OP_MUL_MAT_ID || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * weight = op->src[0];
    if (rocmfp4_expert_type(weight->type)) {
        // A prompt chunk can request no logits. Let the scheduler elide its empty final layer.
        return op->src[4] != nullptr ||
               !rocmfp4_mul_mat_id_supported(weight, op->src[1], op->src[2], op->src[3], op, /*allow_empty=*/true);
    }
    if (weight->type == GGML_TYPE_F16 && !mul_mat_id_expert_shape(weight->ne)) {
        return true;
    }
    if (mul_mat_id_weight_type_requires_cpu(weight->type)) {
        return true;
    }
    if (!mul_mat_id_input_size_supported(weight->type, weight->ne[0])) {
        return true;
    }
    // Upstream PR 28898/33266: a scaled node that HRX does not execute exactly stays on the CPU.
    if (weight->type == GGML_TYPE_NVFP4 || mul_mat_id_has_scale_input(op)) {
        return !mul_mat_id_scaled_layout_supported(op);
    }
    return false;
}

}  // namespace ggml::hrx
