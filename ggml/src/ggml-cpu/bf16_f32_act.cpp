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
// engine#3847 (owner decision 12-20): the BF16 GGUF + F32-activation CPU reference switch
// ("method B"). Own file so the fork's diff against upstream stays one new pair of files plus
// three lines in ggml-cpu.c / CMakeLists.

#include "bf16_f32_act.h"

#include <cassert>
#include <cstdlib>
#include <cstring>

// vec.cpp (C linkage, as vec.h declares it); declared here so this file does not pull in vec.h's
// SIMD machinery
extern "C" void ggml_vec_dot_f32(int n, float * GGML_RESTRICT s, size_t bs, const float * GGML_RESTRICT x, size_t bx,
                                 const float * GGML_RESTRICT y, size_t by, int nrc);

extern "C" bool ggml_cpu_bf16_f32_activations(void) {
    static int cached = -1;
    if (cached < 0) {
        const char * env = std::getenv("GGML_CPU_BF16_ACT_F32");
        cached = (env != nullptr && *env != '\0' && std::strcmp(env, "0") != 0) ? 1 : 0;
    }
    return cached == 1;
}

// BF16 weight x F32 activation, F32 accumulation (the ggml_vec_dot_t shape). The BF16 weight is
// widened exactly to F32 (bits << 16, no rounding) into a stack chunk and dotted by
// ggml_vec_dot_f32: the products and the accumulation are F32 like the F32-weight kernel. Only the
// chunk boundary (1024 elements summed per call) changes the accumulation order, which is what the
// validation row states.
extern "C" void ggml_vec_dot_bf16_f32(int n, float * GGML_RESTRICT s, size_t bs,
                                      const ggml_bf16_t * GGML_RESTRICT x, size_t bx,
                                      const float * GGML_RESTRICT y, size_t by, int nrc) {
    assert(nrc == 1);
    (void) nrc; (void) bx; (void) by; (void) bs;
    const int chunk = 1024;
    float tx[1024];
    float sumf = 0.0f;
    int i = 0;
    for (; i + chunk <= n; i += chunk) {
        ggml_bf16_to_fp32_row(x + i, tx, chunk);
        float v = 0.0f;
        ggml_vec_dot_f32(chunk, &v, 0, tx, 0, y + i, 0, 1);
        sumf += v;
    }
    if (i < n) {
        const int nr = n - i;
        ggml_bf16_to_fp32_row(x + i, tx, nr);
        float v = 0.0f;
        ggml_vec_dot_f32(nr, &v, 0, tx, 0, y + i, 0, 1);
        sumf += v;
    }
    *s = sumf;
}

extern "C" void ggml_cpu_bf16_f32_activations_apply(struct ggml_type_traits_cpu * traits) {
    if (!ggml_cpu_bf16_f32_activations()) {
        return;
    }
    traits[GGML_TYPE_BF16].vec_dot      = (ggml_vec_dot_t) ggml_vec_dot_bf16_f32;
    traits[GGML_TYPE_BF16].vec_dot_type = GGML_TYPE_F32;
}
