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
// GET_ROWS general F32 form (common.get_rows_general_f32, kernel ggml_get_rows_general_f32 in
// ops/get_rows_general_f32.loom). Upstream's general get_rows_f32 accepts arbitrary launch strides for
// the F32 source and a 4-D batched gather; the existing fork forms only take packed sources
// (common.get_rows.f32 / common.get_rows_small_f32) or a 2-D/3-D row-strided source with ne3 == 1
// and non-overlapping rows (common.get_rows_strided_f32), so a 4-D batched gather, overlapping rows,
// or arbitrary row/batch/depth strides fell to the CPU. This is the lowest-priority form; the packed
// and row-strided routes keep their registrations. The CPU GET_ROWS contract asserts nb0 == 4 and
// this form stays inside it.
//
// Header-only and free of ggml/graph types so tests/test-hrx-get-rows-general.cpp pins the
// boundary without a device.

#pragma once

#include <cstdint>
#include <initializer_list>

namespace ggml::hrx {

struct get_rows_general_facts {
    // ggml types, as int32 so this header needs no ggml include (GGML_TYPE_F32 = 0, GGML_TYPE_I32 = 26)
    int32_t src_type = -1, ids_type = -1, out_type = -1;
    int64_t src_ne[4] = {}, src_nb[4] = {};   // nb in bytes
    int64_t ids_ne[4] = {}, ids_nb[4] = {};
    int64_t out_ne[4] = {}, out_nb[4] = {};
    int64_t src_bytes   = 0;                  // the source's byte span from its first element (ggml_nbytes)
    int64_t ids_bytes   = 0;                  // the ids' byte span (ggml_nbytes)
    bool    out_is_view = false;              // the output aliases another tensor's storage
};

struct get_rows_general_plan {
    int64_t width = 0, id_count = 0, batch_count = 0, depth_count = 0, source_rows = 0;
    int64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0, source_extent = 0;
    int64_t ids_s0 = 0, ids_s1 = 0, ids_s2 = 0, ids_extent = 0;
};

inline constexpr int32_t kGetRowsGeneralF32 = 0;   // GGML_TYPE_F32
inline constexpr int32_t kGetRowsGeneralI32 = 26;  // GGML_TYPE_I32

// The kernel's index.assume ranges are exclusive of their upper limit (engine #1259):
// element_count < 134217728, dims < 16777216, strides < 134217727, extents < 134217728.
inline bool get_rows_general_f32_plan(const get_rows_general_facts & f, get_rows_general_plan & p) {
    constexpr int64_t f32 = 4, i32 = 4;
    constexpr int64_t kMaxElements = 134217728;
    constexpr int64_t kMaxDims     = 16777216;
    constexpr int64_t kMaxStride   = 134217727;
    if (f.src_type != kGetRowsGeneralF32 || f.ids_type != kGetRowsGeneralI32 ||
        f.out_type != kGetRowsGeneralF32 || f.out_is_view) {
        return false;
    }
    // ggml's CPU GET_ROWS contract asserts nb0 == sizeof(float); the general form stays inside that
    // contract and adds the 4-D batched / overlapping-row / general-stride gather beside it.
    if (f.src_nb[0] != f32) {
        return false;
    }
    if (f.ids_ne[3] != 1 || f.out_ne[0] != f.src_ne[0] || f.out_ne[1] != f.ids_ne[0] ||
        f.out_ne[2] != f.ids_ne[1] || f.out_ne[3] != f.ids_ne[2] ||
        f.src_ne[2] != f.ids_ne[1] || f.src_ne[3] != f.ids_ne[2]) {
        return false;
    }
    const int64_t w = f.src_ne[0], r = f.ids_ne[0], b = f.ids_ne[1], d = f.ids_ne[2];
    const int64_t source_rows = f.src_ne[1];
    if (w < 1 || r < 1 || b < 1 || d < 1 || w >= kMaxDims || r >= kMaxDims || b >= kMaxDims ||
        d >= kMaxDims || source_rows < 1 || source_rows >= kMaxDims) {
        return false;
    }
    int64_t elements = w;
    for (const int64_t factor : { r, b, d }) {
        if (elements > (kMaxElements - 1) / factor) {
            return false;
        }
        elements *= factor;
    }
    // Output [W, R, B, D] must be packed F32.
    if (f.out_nb[0] != f32 || f.out_nb[1] != w * f32 || f.out_nb[2] != w * r * f32 ||
        f.out_nb[3] != w * r * b * f32) {
        return false;
    }
    int64_t src_s[4];
    for (int i = 0; i < 4; ++i) {
        if (f.src_nb[i] < 0 || f.src_nb[i] % f32 != 0) {
            return false;
        }
        const int64_t stride = (i == 0) ? (f.src_ne[0] == 1 ? 0 : 1)
                                       : (f.src_ne[i] == 1 ? 0 : f.src_nb[i] / f32);
        if (stride >= kMaxStride) {
            return false;
        }
        src_s[i] = stride;
    }
    if (f.src_bytes <= 0 || f.src_bytes % f32 != 0) {
        return false;
    }
    const int64_t src_extent = f.src_bytes / f32;
    if (src_extent < 1 || src_extent >= kMaxElements) {
        return false;
    }
    int64_t ids_s[3];
    for (int i = 0; i < 3; ++i) {
        if (f.ids_nb[i] < 0 || f.ids_nb[i] % i32 != 0) {
            return false;
        }
        const int64_t stride = f.ids_ne[i] == 1 ? 0 : f.ids_nb[i] / i32;
        if (stride >= kMaxStride) {
            return false;
        }
        ids_s[i] = stride;
    }
    if (f.ids_bytes <= 0 || f.ids_bytes % i32 != 0) {
        return false;
    }
    const int64_t ids_extent = f.ids_bytes / i32;
    if (ids_extent < 1 || ids_extent >= kMaxElements) {
        return false;
    }
    p = { w, r, b, d, source_rows, src_s[0], src_s[1], src_s[2], src_s[3], src_extent,
          ids_s[0], ids_s[1], ids_s[2], ids_extent };
    return true;
}

}  // namespace ggml::hrx
