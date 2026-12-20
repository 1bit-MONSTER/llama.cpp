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
// Upstream-gap rule for common.get_rows_general_f32 (get-rows-general.h), without a device. Builds
// the gathers with ggml itself (CPU backend), takes the facts the way device_supports_op does, and
// checks:
//   1. which shapes the general form claims (element-strided dim 0, 4-D batched source, strided ids)
//      and which it declines (F16, I64 ids, output view, non-packed output, overflow bounds);
//   2. that the kernel's index formula (i0*s0 + id*s1 + i2*s2 + i3*s3 with ids i1*is0 + i2*is1 +
//      i3*is2, ggml_get_rows_general_f32 in ops/get_rows_general_f32.loom) reads exactly what the CPU
//      GET_ROWS returns, element for element.

#include "get-rows-general.h"
#include "get-rows-strided.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

static ggml::hrx::get_rows_general_facts facts_of(const ggml_tensor * op) {
    ggml::hrx::get_rows_general_facts f;
    f.src_type    = op->src[0]->type;
    f.ids_type    = op->src[1]->type;
    f.out_type    = op->type;
    f.src_bytes   = static_cast<int64_t>(ggml_nbytes(op->src[0]));
    f.ids_bytes   = static_cast<int64_t>(ggml_nbytes(op->src[1]));
    f.out_is_view = op->view_src != nullptr;
    for (int i = 0; i < 4; ++i) {
        f.src_ne[i] = op->src[0]->ne[i];
        f.src_nb[i] = static_cast<int64_t>(op->src[0]->nb[i]);
        f.ids_ne[i] = op->src[1]->ne[i];
        f.ids_nb[i] = static_cast<int64_t>(op->src[1]->nb[i]);
        f.out_ne[i] = op->ne[i];
        f.out_nb[i] = static_cast<int64_t>(op->nb[i]);
    }
    return f;
}

static ggml::hrx::get_rows_strided_facts strided_facts_of(const ggml_tensor * op) {
    ggml::hrx::get_rows_strided_facts f;
    f.src_type    = op->src[0]->type;
    f.ids_type    = op->src[1]->type;
    f.out_type    = op->type;
    f.src_bytes   = static_cast<int64_t>(ggml_nbytes(op->src[0]));
    f.out_is_view = op->view_src != nullptr;
    for (int i = 0; i < 4; ++i) {
        f.src_ne[i] = op->src[0]->ne[i];
        f.src_nb[i] = static_cast<int64_t>(op->src[0]->nb[i]);
        f.ids_ne[i] = op->src[1]->ne[i];
        f.ids_nb[i] = static_cast<int64_t>(op->src[1]->nb[i]);
        f.out_ne[i] = op->ne[i];
        f.out_nb[i] = static_cast<int64_t>(op->nb[i]);
    }
    return f;
}

static ggml_context * new_context() {
    ggml_init_params params = { 64 * 1024 * 1024, nullptr, false };
    return ggml_init(params);
}

static std::vector<float> kernel_formula(const ggml::hrx::get_rows_general_plan & p, const float * src_span,
                                         const int32_t * ids_span) {
    const int64_t n = p.width * p.id_count * p.batch_count * p.depth_count;
    std::vector<float> out(static_cast<size_t>(n), -12345.0f);
    for (int64_t linear = 0; linear < n; ++linear) {
        const int64_t i0 = linear % p.width;
        const int64_t t0 = linear / p.width;
        const int64_t i1 = t0 % p.id_count;
        const int64_t t1 = t0 / p.id_count;
        const int64_t i2 = t1 % p.batch_count;
        const int64_t i3 = t1 / p.batch_count;
        const int64_t ids_off = i1 * p.ids_s0 + i2 * p.ids_s1 + i3 * p.ids_s2;
        if (ids_off >= p.ids_extent) {
            continue;
        }
        const int32_t id = ids_span[ids_off];
        if (id < 0 || id >= p.source_rows) {
            continue;
        }
        const int64_t src_off = i0 * p.s0 + id * p.s1 + i2 * p.s2 + i3 * p.s3;
        if (src_off >= p.source_extent) {
            continue;
        }
        out[static_cast<size_t>(linear)] = src_span[src_off];
    }
    return out;
}

// 4-D batched source [w, s, b, d] cut from a wider [w + pad_w, s, b, d] tensor (row stride > width,
// general batch/depth strides) and row-strided I32 ids [r, b, d]. Output [w, r, b, d] (depth 2:
// the row-strided form only takes a 2-D ids / 3-D output).
static void general_4d_case() {
    ggml_context * ctx = new_context();
    const int64_t w = 4, pad_w = 3, s = 5, b = 3, d = 2, r = 3;
    ggml_tensor * wide = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, w + pad_w, s, b, d);
    for (int64_t i = 0; i < ggml_nelements(wide); ++i) {
        static_cast<float *>(wide->data)[i] = 0.25f * static_cast<float>(i) - 2.0f;
    }
    ggml_tensor * src = ggml_view_4d(ctx, wide, w, s, b, d, wide->nb[1], wide->nb[2], wide->nb[3], 0);
    ggml_tensor * ids_backing = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, r + 1, b, d);
    std::vector<int32_t> id_values(static_cast<size_t>((r + 1) * b * d), 0);
    int32_t v = 0;
    for (int64_t i3 = 0; i3 < d; ++i3) {
        for (int64_t i2 = 0; i2 < b; ++i2) {
            for (int64_t i1 = 0; i1 < r; ++i1) {
                const int64_t off = (i3 * b + i2) * (r + 1) + i1;
                id_values[static_cast<size_t>(off)] = (v * 7 + 3) % s;
                ++v;
            }
        }
    }
    std::memcpy(ids_backing->data, id_values.data(), id_values.size() * sizeof(int32_t));
    ggml_tensor * ids = ggml_view_3d(ctx, ids_backing, r, b, d, ids_backing->nb[1], ids_backing->nb[2], 0);
    ggml_tensor * rows = ggml_get_rows(ctx, src, ids);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, rows);
    check(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "general_4d: cpu compute");

    ggml::hrx::get_rows_general_plan plan;
    const bool claimed = ggml::hrx::get_rows_general_f32_plan(facts_of(rows), plan);
    check(claimed, "general_4d: claimed by general form");
    if (claimed) {
        check(plan.width == w && plan.id_count == r && plan.batch_count == b && plan.depth_count == d &&
                  plan.source_rows == s && plan.s0 == 1 && plan.s1 == w + pad_w &&
                  plan.s2 == (w + pad_w) * s && plan.s3 == (w + pad_w) * s * b &&
                  plan.ids_s0 == 1 && plan.ids_s1 == r + 1 && plan.ids_s2 == (r + 1) * b,
              "general_4d: plan parameters");
        ggml::hrx::get_rows_strided_plan strided_plan;
        check(!ggml::hrx::get_rows_strided_f32_plan(strided_facts_of(rows), strided_plan),
              "general_4d: 4-D output is not the row-strided form");
        const std::vector<float> want(static_cast<const float *>(rows->data),
                                      static_cast<const float *>(rows->data) + ggml_nelements(rows));
        const std::vector<float> got = kernel_formula(plan, static_cast<const float *>(wide->data), id_values.data());
        check(got == want, "general_4d: kernel formula == CPU GET_ROWS (bit-exact)");
    }
    ggml_free(ctx);
}

// Overlapping rows: row stride < width (a sliding window view). The row-strided form declines overlapping
// rows (rs < w); the general form reads through the row stride and matches CPU.
static void overlapping_rows_case() {
    ggml_context * ctx = new_context();
    const int64_t w = 4, s = 8;
    ggml_tensor * wide = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    for (int64_t i = 0; i < ggml_nelements(wide); ++i) {
        static_cast<float *>(wide->data)[i] = 0.5f * static_cast<float>(i) + 1.0f;
    }
    ggml_tensor * src = ggml_view_2d(ctx, wide, w, s, 2 * sizeof(float), 0);
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    const std::vector<int32_t> idv = { 5, 0, 3, 1 };
    std::memcpy(ids->data, idv.data(), idv.size() * sizeof(int32_t));
    ggml_tensor * rows = ggml_get_rows(ctx, src, ids);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, rows);
    check(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "overlap: cpu compute");

    ggml::hrx::get_rows_general_plan plan;
    const bool claimed = ggml::hrx::get_rows_general_f32_plan(facts_of(rows), plan);
    check(claimed, "overlap: claimed by general form");
    if (claimed) {
        check(plan.width == w && plan.id_count == 4 && plan.source_rows == s && plan.s0 == 1 &&
                  plan.s1 == 2 && plan.source_extent == 18,
              "overlap: plan parameters");
        ggml::hrx::get_rows_strided_plan strided_plan;
        check(!ggml::hrx::get_rows_strided_f32_plan(strided_facts_of(rows), strided_plan),
              "overlap: overlapping rows are not the row-strided form");
        const std::vector<float> want(static_cast<const float *>(rows->data),
                                      static_cast<const float *>(rows->data) + ggml_nelements(rows));
        const std::vector<float> got = kernel_formula(plan, static_cast<const float *>(wide->data), idv.data());
        check(got == want, "overlap: kernel formula == CPU GET_ROWS (bit-exact)");
    }
    ggml_free(ctx);
}

static void decline_cases() {
    ggml_context * ctx = new_context();
    ggml::hrx::get_rows_general_plan plan;
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor * wide16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 12, 8);
    ggml_tensor * view16 = ggml_view_2d(ctx, wide16, 4, 8, wide16->nb[1], 0);
    check(!ggml::hrx::get_rows_general_f32_plan(facts_of(ggml_get_rows(ctx, view16, ids)), plan), "f16 source declined");

    // synthetic facts for conditions ggml_get_rows itself cannot build
    ggml_tensor * wide = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_tensor * src  = ggml_view_2d(ctx, wide, 4, 4, wide->nb[1], 0);
    ggml_tensor * base = ggml_get_rows(ctx, src, ids);
    ggml::hrx::get_rows_general_facts good = facts_of(base);
    check(ggml::hrx::get_rows_general_f32_plan(good, plan), "synthetic good accepted");
    auto bad = good;
    bad.out_is_view = true;
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "output view declined");
    bad = good;
    bad.src_nb[0] = 2 * 4;  // CPU GET_ROWS contract asserts nb0 == sizeof(float)
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "non-unit src nb0 declined");
    bad = good;
    bad.ids_type = 25;  // I64 is not the ids type of this form
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "i64 ids declined");
    bad = good;
    bad.src_type = 1;  // F16
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "f16 type field declined");
    bad = good;
    bad.src_nb[1] = 134217727LL * 4;  // stride >= 134217727 elements
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "oversized source stride declined");
    bad = good;
    bad.ids_bytes = 0;
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "empty ids span declined");
    bad = good;
    bad.src_bytes = 3;
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "non-multiple-of-four source bytes declined");
    bad = good;
    bad.out_nb[2] += 4;
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "non-packed output declined");
    bad = good;
    bad.src_ne[0] = 16777216;  // exclusive kernel bound
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "width at bound declined");
    bad = good;
    bad.src_ne[0] = 134217727;
    bad.out_ne[0]  = 134217727;
    bad.out_nb[1]  = 134217727LL * 4;
    bad.src_ne[1]  = 2;
    bad.ids_ne[0]  = 2;
    bad.out_ne[1]  = 2;
    bad.out_nb[2]  = 2 * 134217727LL * 4;
    bad.ids_ne[1]  = 1;
    bad.ids_ne[2]  = 1;
    bad.out_ne[2]  = 1;
    bad.out_ne[3]  = 1;
    bad.out_nb[3]  = 2 * 134217727LL * 4;
    bad.src_ne[2]  = 1;
    bad.src_ne[3]  = 1;
    // product 2*134217727 > 134217727 element bound
    check(!ggml::hrx::get_rows_general_f32_plan(bad, plan), "element count over bound declined");
    ggml_free(ctx);
}

int main() {
    general_4d_case();
    overlapping_rows_case();
    decline_cases();
    if (failures != 0) {
        std::printf("test-hrx-get-rows-general: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-hrx-get-rows-general: OK\n");
    return 0;
}
