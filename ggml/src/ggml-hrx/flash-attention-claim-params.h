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

#pragma once

// Which head counts can the F32 x F16 flash-attention matchers accept?
//
// The matchers must not accept shapes the kernels' `config.decl` refuses: a compile parameter past
// its declared `range` fails kernel instantiation ("violates constraint 'range'"), and the graph is
// refused at dispatch build instead of falling back to another backend. The head-count ranges live
// in the kernel sources (ops/flash_attention_f32_f16_wmma.loom, ops/flash_attention/
// prefill_f32_f16_wmma.loom, prefill_f32_f16_wmma_publish_f16.loom, ops/flash_attention/
// decode_split_f32_f16_wmma_next_q8.loom, ops/flash_attention_decode_split_f32_f16_wmma.loom:
// `ggml.flash_attention.query_head_count` / `key_value_head_count`, range 1..256; same bound as the
// attention-sink kernels' `ggml.attention_sink.*_head_count`).
//
// The cap used to be 64, which left a 96-query-head MoE (GLM-4.5-Air: glm4moe, 96 q / 8 kv heads,
// d 128) below the add-on prompt kernel (Hq <= 256, n_q >= 32) but off every in-tree fast kernel for
// decode: the wmma and decode-split matchers declined it and attention fell to the strided/rows
// fallback. Raising the range to 256 needs no change to the kernel bodies: the prefill kernel
// indexes query heads with `lt(query_head, query_head_count)` and the reduce's head id is bounded by
// the workgroup grid, so the only hard-coded 0..63 were the `index.assume` bounds that mirror the
// declared range.

#include <cstdint>

namespace ggml::hrx {

// ggml.flash_attention.query_head_count / key_value_head_count declared range upper bound.
inline constexpr int64_t kFlashAttentionMaxHeadCount = 256;

// Decode-split partials carry one row per query head of each KV head (kernel view dimension 16 and
// `range(query_heads_per_key_value_head0, 1, 16)`): a GQA ratio above 16 fails kernel instantiation,
// so the decode-split matcher declines it instead of claiming a graph that cannot build its dispatch.
inline constexpr int64_t kDecodeSplitMaxQueryHeadsPerKeyValueHead = 16;

inline bool flash_attention_head_count_supported(int64_t head_count) {
    return head_count >= 1 && head_count <= kFlashAttentionMaxHeadCount;
}

// The wmma single-op and streams matchers accept any query/kv head count pair the kernel's config
// takes (the prefill kernel divides query_head_count by key_value_head_count without an upper bound
// on the ratio, and the matcher requires the division to be exact).
inline bool flash_attention_head_counts_supported(int64_t query_head_count, int64_t key_value_head_count) {
    return flash_attention_head_count_supported(query_head_count) &&
           flash_attention_head_count_supported(key_value_head_count) &&
           key_value_head_count >= 1 && query_head_count % key_value_head_count == 0;
}

// The decode-split matcher's pair rule: the common head-count rule plus the kernel's 16-row GQA pack.
inline bool decode_split_head_counts_supported(int64_t query_head_count, int64_t key_value_head_count) {
    return flash_attention_head_counts_supported(query_head_count, key_value_head_count) &&
           query_head_count / key_value_head_count <= kDecodeSplitMaxQueryHeadsPerKeyValueHead;
}

}  // namespace ggml::hrx
