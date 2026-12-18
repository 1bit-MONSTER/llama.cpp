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

// Host test for rope-claim-params.h: which rotations the fused registrations accept, and therefore what
// the claim in fused-context-claim.h may assert. No device and no model - the predicates are pure.
//
// The case this exists for is engine #1467: a vision projector's ROPE carries mode
// GGML_ROPE_TYPE_VISION and n_dims 32 against a 64-wide head, which BOTH matchers reject. The claim used
// to accept it on shape alone, so the node was claimed and then refused when the dispatch was built, and
// the whole CLIP graph failed instead of that node running on the CPU.

#include "fused-context-claim.h"
#include "rope-claim-params.h"

#include "ggml.h"

#include <cstdio>
#include <cstdlib>

#define REQUIRE(condition)                                                                           \
    do {                                                                                             \
        if (!(condition)) {                                                                          \
            std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (0)

namespace {

using ggml::hrx::RopeParams;

RopeParams text_rotation(int n_dims, int head_size) {
    RopeParams params;
    params.n_dims      = n_dims;
    params.mode        = GGML_ROPE_TYPE_NORMAL;
    params.freq_base   = 1000000.0f;
    params.freq_scale  = 1.0f;
    params.ext_factor  = 0.0f;
    params.attn_factor = 1.0f;
    (void) head_size;
    return params;
}

// The projector rotation: two-dimensional vision rotary, per ggml.h "GGML_ROPE_TYPE_VISION n_dims = 4 -->
// [yyyyxxxx]". The node #1467 fails on is n_dims 32 against head_size 64 with this mode.
RopeParams vision_rotation() {
    RopeParams params;
    params.n_dims      = 32;
    params.mode        = GGML_ROPE_TYPE_VISION;
    params.freq_base   = 10000.0f;
    params.freq_scale  = 1.0f;
    params.ext_factor  = 0.0f;
    params.attn_factor = 1.0f;
    return params;
}

// The claim itself, on a graph shaped like the one engine #1467 fails on: a ROPE whose source is a VIEW
// (so the head-row and fed-by-an-op rules both hold) over a 64-wide head. Pre-fix the claim accepted the
// vision rotation on shape alone and the node was then refused at dispatch build, which failed the whole
// CLIP graph instead of running that node on the CPU.
static void check_claim_for(bool vision, bool want_claimed, int64_t head_count = 16, int64_t token_count = 784) {
    ggml_init_params params = { /*mem_size*/ 24 * 1024 * 1024, /*mem_buffer*/ nullptr, /*no_alloc*/ false };
    ggml_context *  ctx     = ggml_init(params);
    REQUIRE(ctx != nullptr);

    // 3-D, as the claim's fused_context_is_3d requires - the real node in #1467 is [64, 16, 784, 1], i.e. ne[3] == 1.
    ggml_tensor * base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, head_count, token_count);
    // fed-by-an-op is resolved through the view chain to its ROOT (fused_context_producer_op), so the view has
    // to sit on top of a tensor an op produced - a view of a leaf is GGML_OP_NONE and would make the claim false
    // for the wrong reason, which is what an earlier version of this test did.
    ggml_tensor * ones = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, head_count, token_count);
    ggml_tensor * mul  = ggml_mul(ctx, base, ones);
    ggml_tensor * view = ggml_view_3d(ctx, mul, 64, head_count, token_count, mul->nb[1], mul->nb[2], 0);
    ggml_tensor * pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, vision ? token_count * 4 : token_count);
    ggml_tensor * rope = ggml_rope_ext(ctx, view, pos, nullptr, vision ? 32 : 64,
                                       vision ? GGML_ROPE_TYPE_VISION : GGML_ROPE_TYPE_NORMAL, 0, 1000000.0f, 1.0f,
                                       0.0f, 1.0f, 0.0f, 0.0f);

    // the backend the claim asks about: "is the producer supported" - here, yes for everything, so the
    // only thing under test is the ROPE rule itself.
    const auto supported = [](const ggml_tensor * t) { return t != nullptr; };
    const bool claimed   = ggml::hrx::fused_context_claim(rope, supported);
    if (claimed != want_claimed) {
        std::fprintf(stderr, "claim for %s rotation: got %d, wanted %d (engine #1467)\n",
                     vision ? "vision" : "text", (int) claimed, (int) want_claimed);
        std::abort();
    }
    ggml_free(ctx);
}

}  // namespace

int main() {
    using namespace ggml::hrx;

    {
        // A text attention rotation: n_dims equals the head width, mode NORMAL. The attention fusion takes
        // it, and it is the case that broke twice when the claim was narrowed with the SET_ROWS predicate
        // alone (text rotations do not satisfy that one).
        const RopeParams params = text_rotation(64, 64);
        REQUIRE(rope_params_supported_by_attention_fusion(params, 64));
        REQUIRE(rope_params_supported_by_any_fusion(params, 64));
    }
    {
        // A head-width NEOX rotation with fewer dims than the head: the attention fusion declines (mode and
        // n_dims), the ROPE+SET_ROWS registration takes it, so the claim may still assert it.
        RopeParams params = text_rotation(32, 64);
        params.mode       = GGML_ROPE_TYPE_NEOX;
        REQUIRE(!rope_params_supported_by_attention_fusion(params, 64));
        REQUIRE(rope_params_supported_by_rope_set_rows(params, 64));
        REQUIRE(rope_params_supported_by_any_fusion(params, 64));
    }
    {
        // THE REGRESSION: the vision rotation. Neither matcher accepts it, so the claim must not either -
        // this is the assertion that would have caught engine #1467 before an image request crashed.
        const RopeParams params = vision_rotation();
        REQUIRE(!rope_params_supported_by_attention_fusion(params, 64));
        REQUIRE(!rope_params_supported_by_rope_set_rows(params, 64));
        REQUIRE(!rope_params_supported_by_any_fusion(params, 64));
    }
    {
        // The rejection is on the MODE as well as on n_dims: a vision rotation at head width is still not a
        // rotation any fused registration executes.
        RopeParams params = vision_rotation();
        params.n_dims     = 64;
        REQUIRE(!rope_params_supported_by_attention_fusion(params, 64));
        REQUIRE(!rope_params_supported_by_rope_set_rows(params, 64));
        REQUIRE(!rope_params_supported_by_any_fusion(params, 64));
    }
    {
        // n_dims wider than the head is nobody's case.
        RopeParams params = text_rotation(128, 64);
        REQUIRE(!rope_params_supported_by_any_fusion(params, 64));
    }
    {
        // A degenerate freq_base is declined by both, so it cannot be claimed.
        RopeParams params = text_rotation(64, 64);
        params.freq_base  = 0.0f;
        REQUIRE(!rope_params_supported_by_any_fusion(params, 64));
        params.freq_base = 1000000.0f;
        REQUIRE(rope_params_supported_by_any_fusion(params, 64));
    }
    {
        // ext_factor is only the attention fusion's condition: the SET_ROWS path builds its own theta table
        // and takes it. This is the case where the two matchers genuinely differ, so the union is what the
        // claim has to use.
        RopeParams params = text_rotation(32, 64);
        params.mode       = GGML_ROPE_TYPE_NEOX;
        params.ext_factor = 1.0f;
        REQUIRE(!rope_params_supported_by_attention_fusion(params, 64));
        REQUIRE(rope_params_supported_by_rope_set_rows(params, 64));
        REQUIRE(rope_params_supported_by_any_fusion(params, 64));
    }

    {
        // A DFlash draft for an M-RoPE target (Qwen3.8-27B DFlash2): mode MROPE, sections {64,0,0,0} at n_dims
        // 128. Every rotated pair reads p_t, so it is NEOX on the first token_count positions and the generic
        // rope kernel may run it; before, the claim refused all MROPE and strict placement aborted the load.
        RopeParams params  = text_rotation(128, 128);
        params.mode        = GGML_ROPE_TYPE_MROPE;
        params.freq_base   = 10000000.0f;
        params.sections[0] = 64;
        REQUIRE(rope_mode_is_collapsible_mrope(params));
        REQUIRE(rope_params_supported_by_rope_set_rows(params, 128));
        REQUIRE(rope_params_supported_by_any_fusion(params, 128));
        REQUIRE(rope_expected_positions_ne0(params, 2) == 8);
        REQUIRE(rope_kernel_mode(params) == GGML_ROPE_TYPE_NEOX);
        REQUIRE(rope_generic_kernel_mode(params) == GGML_ROPE_TYPE_NEOX);
    }
    {
        // An MROPE whose sections send pairs to p_h/p_w (test-backend-ops' {n/3, n/3, n/3, 0}, or {32,32,0,0}:
        // pairs 32..63 read p_h) is not a NEOX rotation -- it is the block-sectioned M-ROPE of fork #655 (kernel mode 4),
        // which rope_set_rows DOES serve. Before #655 these were "unclaimed"; the shapes stayed, the expectation moved.
        RopeParams params  = text_rotation(128, 128);
        params.mode        = GGML_ROPE_TYPE_MROPE;
        params.sections[0] = 42;
        params.sections[1] = 42;
        params.sections[2] = 42;
        REQUIRE(!rope_mode_is_collapsible_mrope(params));
        REQUIRE(rope_mode_is_sectioned_mrope(params));
        REQUIRE(rope_params_supported_by_rope_set_rows(params, 128));
        REQUIRE(rope_generic_kernel_mode(params) == kRopeKernelModeSectionedBlocks);
        params.sections[0] = 32;
        params.sections[1] = 32;
        params.sections[2] = 0;
        REQUIRE(!rope_mode_is_collapsible_mrope(params));
        REQUIRE(rope_mode_is_sectioned_mrope(params));
        REQUIRE(rope_params_supported_by_rope_set_rows(params, 128));
        REQUIRE(rope_generic_kernel_mode(params) == kRopeKernelModeSectionedBlocks);
        // ... and a section sum that neither collapses nor fits the block kernel's range (n_dims/2 .. n_dims) is
        // still refused: the positive above must not have become a blanket "any MROPE is fine".
        {
            RopeParams wide   = text_rotation(128, 128);
            wide.mode         = GGML_ROPE_TYPE_MROPE;
            wide.sections[0]  = 64;
            wide.sections[1]  = 64;
            wide.sections[2]  = 64;
            REQUIRE(!rope_mode_is_collapsible_mrope(wide));
            REQUIRE(!rope_mode_is_sectioned_mrope(wide));
            REQUIRE(!rope_params_supported_by_rope_set_rows(wide, 128));
        }
        // the vision rotation carries the MROPE bit (24 & 8) but is its own mode: still refused
        params.mode        = GGML_ROPE_TYPE_VISION;
        params.sections[0] = 64;
        params.sections[1] = 0;
        REQUIRE(!rope_mode_is_collapsible_mrope(params));
        REQUIRE(!rope_params_supported_by_rope_set_rows(params, 128));
    }

    // ROPE head-count bound shared by rope-claim-params.h, the matchers and the kernel configs:
    // engine #3741: GLM-4.5-Air (glm4moe) rotates 96 query heads at head size 128; the old cap was 64.
    {
        REQUIRE(!rope_head_count_supported(-1));
        REQUIRE(!rope_head_count_supported(0));
        REQUIRE(rope_head_count_supported(1));
        REQUIRE(rope_head_count_supported(8));
        REQUIRE(rope_head_count_supported(64));   // the old cap stays inside the raised range
        REQUIRE(rope_head_count_supported(65));   // pre-fix the first refused count
        REQUIRE(rope_head_count_supported(96));   // GLM-4.5-Air query heads
        REQUIRE(rope_head_count_supported(256));  // declared range upper bound
        REQUIRE(!rope_head_count_supported(257)); // one past the declared range: JIT would refuse
    }

    // The regression proper: the claim must refuse the vision rotation and keep the text one.
    check_claim_for(/*vision*/ true, /*want_claimed*/ false);
    check_claim_for(/*vision*/ false, /*want_claimed*/ true);
    // engine #3741: the claim must take the 96-head GLM-4.5-Air query rotation and refuse a head count
    // the raised kernel range cannot execute (falling back to the CPU instead of failing graph compute).
    check_claim_for(/*vision*/ false, /*want_claimed*/ true, 96, 2);
    check_claim_for(/*vision*/ false, /*want_claimed*/ false, 257, 2);

    std::printf("test-hrx-rope-claim-params: all requirements met\n");
    return 0;
}
