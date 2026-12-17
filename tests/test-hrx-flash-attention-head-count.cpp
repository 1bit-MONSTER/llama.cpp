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

// Host test for flash-attention-claim-params.h: the head-count bounds the F32 x F16 flash-attention
// matchers accept must equal the kernels' declared `config.decl` ranges, and the decode-split
// matcher must also respect the kernel's 16-row GQA pack. No device and no model - predicates are pure.
//
// The case this exists for is engine #3741: GLM-4.5-Air (glm4moe) has 96 query heads and 8 KV heads at
// head size 128 - its CPU-exported graph builds FLASH_ATTN_EXT with 96 heads 46 times per graph. The
// matcher cap was 64 (mirroring the kernels' `range(query_head_count, 1, 64)`), so at prefill with the
// add-on prompt kernel disabled, and at decode in every build, the node was declined by the wmma and
// decode-split matchers and ran on the strided/rows fallback instead of a fast kernel. The kernels
// were raised to 1..256 (same bound the attention-sink kernels already declare), together with the
// hard-coded 0..63 head-index assumes, and the matchers now share these predicates.

#include "flash-attention-claim-params.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define REQUIRE(condition)                                                                           \
    do {                                                                                             \
        if (!(condition)) {                                                                          \
            std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (false)

using ggml::hrx::decode_split_head_counts_supported;
using ggml::hrx::flash_attention_head_count_supported;
using ggml::hrx::flash_attention_head_counts_supported;

int main() {
    // Single head count boundary: the declared range is 1..256 (inclusive), exactly the config.decl on
    // ggml.flash_attention.query_head_count / key_value_head_count.
    REQUIRE(!flash_attention_head_count_supported(0));
    REQUIRE(!flash_attention_head_count_supported(-1));
    REQUIRE(flash_attention_head_count_supported(1));
    REQUIRE(flash_attention_head_count_supported(8));
    REQUIRE(flash_attention_head_count_supported(16));
    REQUIRE(flash_attention_head_count_supported(40));   // llama4 (Scout / Cogito)
    REQUIRE(flash_attention_head_count_supported(64));   // the old cap stays inside the new range
    REQUIRE(flash_attention_head_count_supported(65));   // pre-fix the first refused count
    REQUIRE(flash_attention_head_count_supported(96));   // GLM-4.5-Air query heads
    REQUIRE(flash_attention_head_count_supported(128));
    REQUIRE(flash_attention_head_count_supported(256));  // declared range upper bound
    REQUIRE(!flash_attention_head_count_supported(257)); // one past the declared range: JIT would refuse

    // Pairs: head count bounds plus the exact GQA division the prefill/wmma kernel performs
    // (`index.div query_head_count, key_value_head_count`), no upper bound on the ratio.
    REQUIRE(flash_attention_head_counts_supported(96, 8));    // GLM-4.5-Air: ratio 12
    REQUIRE(flash_attention_head_counts_supported(40, 8));    // llama4: ratio 5
    REQUIRE(flash_attention_head_counts_supported(16, 8));    // gemma4 SWA: ratio 2
    REQUIRE(flash_attention_head_counts_supported(16, 1));    // gemma4 global: MQA, ratio 16
    REQUIRE(flash_attention_head_counts_supported(96, 96));   // no GQA
    REQUIRE(flash_attention_head_counts_supported(256, 1));   // wmma kernel has no ratio bound
    REQUIRE(!flash_attention_head_counts_supported(96, 5));   // not divisible
    REQUIRE(!flash_attention_head_counts_supported(96, 0));   // divide by zero guard
    REQUIRE(!flash_attention_head_counts_supported(0, 8));
    REQUIRE(!flash_attention_head_counts_supported(257, 8));  // query count past 256
    REQUIRE(!flash_attention_head_counts_supported(96, 257)); // kv count past 256

    // Decode-split: the partials carry 16 query rows per KV head (kernel view dimension 16 and
    // `range(query_heads_per_key_value_head0, 1, 16)`). A pair that fits the head-count rule but not
    // the 16-row pack must be declined by the matcher, not claimed and then failed at dispatch build.
    REQUIRE(decode_split_head_counts_supported(96, 8));    // GLM-4.5-Air decode, ratio 12 <= 16
    REQUIRE(decode_split_head_counts_supported(16, 8));    // gemma4 SWA, ratio 2
    REQUIRE(decode_split_head_counts_supported(16, 1));    // gemma4 global, ratio 16 (exact cap)
    REQUIRE(decode_split_head_counts_supported(64, 4));    // ratio 16 at the old head cap
    REQUIRE(decode_split_head_counts_supported(256, 16));  // ratio 16 at the new head cap
    REQUIRE(decode_split_head_counts_supported(96, 96));   // no GQA
    REQUIRE(!decode_split_head_counts_supported(64, 1));   // ratio 64: head cap alone would claim it
    REQUIRE(!decode_split_head_counts_supported(256, 8));  // ratio 32: new head cap needs the ratio rule
    REQUIRE(!decode_split_head_counts_supported(96, 5));   // not divisible, even though the head counts fit
    REQUIRE(!decode_split_head_counts_supported(96, 0));   // divide by zero guard
    REQUIRE(!decode_split_head_counts_supported(257, 8));  // query count past 256

    std::printf("test-hrx-flash-attention-head-count: all requirements met\n");
    return 0;
}
