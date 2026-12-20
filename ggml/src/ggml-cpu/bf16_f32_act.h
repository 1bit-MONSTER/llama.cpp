// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
#pragma once

#include <stdbool.h>

#include "ggml.h"
#include "ggml-cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

// GGML_CPU_BF16_ACT_F32=1: MUL_MAT / MUL_MAT_ID with BF16 weights on the CPU keep the activations
// (src1) in F32 and dot them against the widened BF16 weight in F32 -- the F32-activation reference
// switch of engine#3847 (owner decision 12-20): a BF16 GGUF read this way is an F32-activation CPU
// reference without a whole-F32 checkpoint ("method B"). Without the variable (or with 0) BF16
// weights keep their default path, where the activations are rounded to BF16 and dotted with the
// AVX512-BF16 kernel when the build has one (vec_dot_type = GGML_TYPE_BF16).
// Read once from the environment: set it before the first graph is computed.
bool ggml_cpu_bf16_f32_activations(void);

// Applies the override to the CPU type-trait table (traits[GGML_TYPE_BF16]) when the variable is
// set: vec_dot = ggml_vec_dot_bf16_f32, vec_dot_type = GGML_TYPE_F32. Called once from
// ggml_cpu_init() with the table.
void ggml_cpu_bf16_f32_activations_apply(struct ggml_type_traits_cpu * traits);

// dot of n BF16 weights x and n F32 activations y, accumulated in F32 (the ggml_vec_dot_t shape)
void ggml_vec_dot_bf16_f32(int n, float * GGML_RESTRICT s, size_t bs,
                           const ggml_bf16_t * GGML_RESTRICT x, size_t bx,
                           const float * GGML_RESTRICT y, size_t by, int nrc);

#ifdef __cplusplus
}
#endif
