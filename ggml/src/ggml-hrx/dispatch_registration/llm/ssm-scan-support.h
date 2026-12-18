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
//
// Shared admission of the in-tree Loom SSM_SCAN kernels (ops/ssm_scan_f32.loom). Both the dispatch
// matcher (dispatch-ssm-scan.cpp) and the placement predicate (ggml-hrx.cpp, device_supports_op)
// build these facts and call ssm_scan_facts_supported(), so a shape the kernel does not execute
// keeps its CPU fallback instead of being placed on HRX with no dispatch.
//
// The facts are ggml-free on purpose: the adapters map ggml_tensor / Value fields into them, and the
// predicate is testable as plain data.

#pragma once

#include <cstdint>
#include <initializer_list>

namespace ggml::hrx {

// The kernel views every binding with three arguments fixed by the op contract:
//   s0: [d_state, head_dim, n_head, state_slots] contiguous f32
//   x:  [head_dim, n_head, n_tok, n_seqs] f32, nb[0] == 4, nb[1] == head_dim*4
//   dt: [n_head, n_tok, n_seqs] contiguous f32
//   A:  [1, n_head] (Mamba-2 scalar decay, any K >= 1) or [d_state, n_head] (Mamba-1, K == 1), contiguous f32
//   B/C:[d_state, n_group, n_tok, n_seqs] f32, nb[0] == 4, nb[1] == d_state*4, same shape
//   ids:[n_seqs] contiguous i32 vector
//   dst: flat contiguous f32, y followed by K state planes
//
// d_state is a multiple of 32 up to 256 because each of eight lanes in a dim cohort owns one fixed
// 32-element state chunk; the kernel's launch parameters and flat views are bounded by
// kSsmScanMaxElements, so every stride/shape is checked here against that bound.
struct ssm_scan_facts {
    bool all_f32        = false;  // s, x, dt, A, B, C, dst are F32
    bool s_contiguous   = false;
    bool dt_contiguous  = false;
    bool a_contiguous   = false;
    bool x_inner_ok     = false;  // x nb[0] == 4 and nb[1] == ne[0]*4
    bool b_inner_ok     = false;  // B nb[0] == 4 and nb[1] == ne[0]*4
    bool c_inner_ok     = false;  // C nb[0] == 4 and nb[1] == ne[0]*4
    bool b_c_same_shape = false;
    bool xbc_strides_ok = false;  // token/sequence byte strides divisible by 4 and element strides in range
    bool ids_ok         = false;  // I32, nb[0] == 4, contiguous vector of length n_seqs
    bool shapes_ok      = false;  // all op-contract shape relations
    bool output_ok      = false;  // flat contiguous F32 with exactly y + K*state_elems*n_seqs elements
    bool extents_ok     = false;  // every binding's element span fits the kernel's view bound

    int64_t d_state     = 0;
    int64_t head_dim    = 0;
    int64_t n_head      = 0;
    int64_t n_group     = 0;
    int64_t n_tok       = 0;
    int64_t n_seqs      = 0;
    int64_t state_slots = 0;
    int64_t k_planes    = 0;
    int64_t a_ne0       = 0;

    uint64_t x_tok = 0, x_seq = 0;
    uint64_t b_tok = 0, b_seq = 0;
    uint64_t c_tok = 0, c_seq = 0;
};

// Launch parameters are packed as uint32 by the runtime and the Loom kernel assumes every index is
// inside a 134217728-element flat view.
inline constexpr int64_t kSsmScanMaxElements = 134217728;

inline bool ssm_scan_facts_supported(const ssm_scan_facts & f) {
    if (!f.all_f32 || !f.s_contiguous || !f.dt_contiguous || !f.a_contiguous) {
        return false;
    }
    if (!f.x_inner_ok || !f.b_inner_ok || !f.c_inner_ok || !f.b_c_same_shape || !f.xbc_strides_ok) {
        return false;
    }
    if (!f.ids_ok || !f.shapes_ok || !f.output_ok || !f.extents_ok) {
        return false;
    }
    if (f.d_state < 32 || f.d_state > 256 || f.d_state % 32 != 0) {
        return false;
    }
    if (f.head_dim < 1 || f.head_dim > 1023 || f.n_head < 1 || f.n_head > 4095 || f.n_group < 1 ||
        f.n_group > 4095 || f.n_head % f.n_group != 0) {
        return false;
    }
    if (f.n_tok < 1 || f.n_seqs < 1 || f.state_slots < 1 || f.n_tok > 134217727 || f.n_seqs > 4095) {
        return false;
    }
    if (f.k_planes < 1 || f.k_planes > 2147483647) {
        return false;
    }
    if (f.a_ne0 == 1) {
        // Mamba-2 scalar decay: the rollback form needs the scalar A, and any K >= 1 is supported.
    } else if (f.a_ne0 == f.d_state) {
        if (f.k_planes != 1) {
            return false;
        }
    } else {
        return false;
    }
    if (f.x_tok > 134217727 || f.x_seq > 134217727 || f.b_tok > 134217727 || f.b_seq > 134217727 ||
        f.c_tok > 134217727 || f.c_seq > 134217727) {
        return false;
    }

    // Output extent (y followed by K state planes) must fit the flat view bound. Multiply with explicit
    // bounds so an absurd shape cannot wrap uint64 into a small number and pass.
    const uint64_t max_elems = static_cast<uint64_t>(kSsmScanMaxElements);
    uint64_t y_elems = 1;
    for (const int64_t factor : { f.head_dim, f.n_head, f.n_tok, f.n_seqs }) {
        const uint64_t value = static_cast<uint64_t>(factor);
        if (value != 0 && y_elems > max_elems / value) {
            return false;
        }
        y_elems *= value;
    }
    uint64_t state_elems = 1;
    for (const int64_t factor : { f.d_state, f.head_dim, f.n_head }) {
        const uint64_t value = static_cast<uint64_t>(factor);
        if (value != 0 && state_elems > max_elems / value) {
            return false;
        }
        state_elems *= value;
    }
    const uint64_t seq_state = state_elems > max_elems / static_cast<uint64_t>(f.n_seqs) ?
                                   max_elems + 1 :
                                   state_elems * static_cast<uint64_t>(f.n_seqs);
    if (seq_state > max_elems) {
        return false;
    }
    const uint64_t k_planes = static_cast<uint64_t>(f.k_planes);
    if (k_planes > (max_elems - y_elems) / seq_state) {
        return false;
    }
    return true;
}

}  // namespace ggml::hrx
