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

// Host test for the GATED_DELTA_NET claim in fused-context-claim.h. No device and no model: the claim is a pure
// predicate over the node and its producers.
//
// GLM-5.3-Flash (glm5-next) builds its linear layers as Kimi Delta Attention: q, k and v come from three
// separate convs, q/k are normalised as RMS_NORM -> SCALE, and the decay gate is per channel
// ([head_dim, heads, tokens, seqs]). The claim used to take any GATED_DELTA_NET whose q/k came from an op, no
// fused matcher accepts the per-channel gate, and every -ngl 99 graph failed with "unsupported HRX node".
// The qwen35 shape (scalar gate, 128-wide heads) must stay claimed, or its fused dispatches lose the node.

#include "fused-context-claim.h"

#include "ggml.h"

#include <cmath>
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

struct Shape {
    int64_t head_size;
    int64_t q_heads;
    int64_t v_heads;
    int64_t tokens;
    int64_t seqs;
    bool    per_channel_gate;  // KDA
    bool    rms_scale_norm;    // q/k as SCALE(RMS_NORM(x)) instead of L2_NORM(x)
};

// builds q, k, v from ops (a SCALE of a leaf stands for the conv), as a model graph does, and returns the claim
bool claimed(const Shape & s) {
    ggml_init_params params = { /*mem_size*/ 1024 * 1024, /*mem_buffer*/ nullptr, /*no_alloc*/ true };
    ggml_context *   ctx    = ggml_init(params);
    REQUIRE(ctx != nullptr);

    auto conv = [&](int64_t heads) {
        ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.head_size, heads, s.tokens, s.seqs);
        return ggml_scale(ctx, x, 1.0f);
    };
    auto norm = [&](ggml_tensor * x) {
        if (s.rms_scale_norm) {
            const float n = static_cast<float>(x->ne[0]);
            return ggml_scale(ctx, ggml_rms_norm(ctx, x, 1e-6f / n), 1.0f / std::sqrt(n));
        }
        return ggml_l2_norm(ctx, x, 1e-6f);
    };
    ggml_tensor * q     = norm(conv(s.q_heads));
    ggml_tensor * k     = norm(conv(s.q_heads));
    ggml_tensor * v     = conv(s.v_heads);
    ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.per_channel_gate ? s.head_size : 1, s.v_heads,
                                             s.tokens, s.seqs);
    ggml_tensor * beta  = ggml_sigmoid(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, s.v_heads, s.tokens, s.seqs));
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.head_size, s.head_size, s.v_heads, s.seqs);
    ggml_tensor * gdn   = ggml_gated_delta_net(ctx, q, k, v, g, beta, state, 1);
    const bool    claim = ggml::hrx::fused_context_claim(gdn);
    ggml_free(ctx);
    return claim;
}

}  // namespace

int main() {
    // qwen35 / Qwen3.8: 16 q/k heads, 32 v heads, scalar gate - the fused dispatches take these, keep the claim
    REQUIRE(claimed({ 128, 16, 32, 1, 1, false, false }));
    REQUIRE(claimed({ 128, 16, 32, 512, 1, false, false }));
    REQUIRE(claimed({ 128, 16, 32, 1, 1, false, true }));
    // GLM-5.3-Flash KDA: 64 heads of 128, per-channel gate, RMS_NORM -> SCALE q/k; decode, prefill, 2 sequences
    REQUIRE(!claimed({ 128, 64, 64, 1, 1, true, true }));
    REQUIRE(!claimed({ 128, 64, 64, 129, 1, true, true }));
    REQUIRE(!claimed({ 128, 64, 64, 512, 2, true, true }));
    // shapes no f32_wmma_head128 dispatch takes, even with a scalar gate
    REQUIRE(!claimed({ 64, 16, 16, 1, 1, false, false }));
    REQUIRE(!claimed({ 128, 16, 32, 1, 9, false, false }));
    std::printf("test-hrx-gdn-claim: ok\n");
    return 0;
}
