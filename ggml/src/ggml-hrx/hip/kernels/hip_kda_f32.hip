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

// GGML_OP_GATED_DELTA_NET with a per-channel decay gate (Kimi Delta Attention, the linear layers of
// GLM-5.3-Flash / glm5-next and Kimi-Linear), head size 128, f32. Matcher: hip/dispatch-hip-kda.cpp.
//
// Same recurrence as the CPU op (ggml-cpu ops.cpp, ggml_compute_forward_gated_delta_net_one_chunk, kda branch).
// The state is stored transposed, M[j][i] = S[i][j] (row j = value channel, column i = key channel). Per token:
//   M[j][i] *= exp(g[i]);   d[j] = (v[j] - M[j].k) * beta;   M[j][i] += d[j] * k[i];   o[j] = M[j].q / sqrt(128)
// Output: [o for every (seq, token, head) | the state snapshots of the last min(T, K) tokens, slot 0 = newest].
//
// Layout: one wave32 workgroup per (16 state rows, head, sequence); grid { 8, heads, seqs }. Lane l keeps columns
// 4l..4l+3 of its 16 rows in registers for the whole token loop, so the state is read once and written once.
// The two row dot products of a token are reduced across the wave with a reduce-scatter (16 shuffles for 16 rows):
// afterwards lane l holds the full sum of row rs(l), and the rows' d values go back to every lane by readlane.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

constexpr uint32_t kHead = 128;  // state is kHead x kHead per head
constexpr uint32_t kRows = 16;   // state rows per workgroup

// the row whose full sum lane `lane` holds after reduce_scatter (lane bit 0 is the duplicate)
__device__ __forceinline__ uint32_t scatter_row(uint32_t lane) {
    return ((lane >> 4) & 1u) * 8u + ((lane >> 3) & 1u) * 4u + ((lane >> 2) & 1u) * 2u + ((lane >> 1) & 1u);
}

// the (even) lane that holds row r after reduce_scatter
constexpr uint32_t row_lane(uint32_t r) {
    return (((r >> 3) & 1u) << 4) | (((r >> 2) & 1u) << 3) | (((r >> 1) & 1u) << 2) | ((r & 1u) << 1);
}

// p[0..15] are per-lane partial sums of 16 rows; returns the full 32-lane sum of row scatter_row(lane)
__device__ __forceinline__ float reduce_scatter(float (&p)[kRows], uint32_t lane) {
    const bool b4 = (lane & 16u) != 0;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        const float send = b4 ? p[i] : p[i + 8];
        const float keep = b4 ? p[i + 8] : p[i];
        p[i]             = keep + __shfl_xor(send, 16, 32);
    }
    const bool b3 = (lane & 8u) != 0;
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const float send = b3 ? p[i] : p[i + 4];
        const float keep = b3 ? p[i + 4] : p[i];
        p[i]             = keep + __shfl_xor(send, 8, 32);
    }
    const bool b2 = (lane & 4u) != 0;
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const float send = b2 ? p[i] : p[i + 2];
        const float keep = b2 ? p[i + 2] : p[i];
        p[i]             = keep + __shfl_xor(send, 4, 32);
    }
    const bool  b1   = (lane & 2u) != 0;
    const float send = b1 ? p[0] : p[1];
    const float keep = b1 ? p[1] : p[0];
    float       sum  = keep + __shfl_xor(send, 2, 32);
    return sum + __shfl_xor(sum, 1, 32);
}

__device__ __forceinline__ float dot4(const float4 a, const float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

}  // namespace

// Strides are in floats. q/k heads repeat over the value heads (h % q_heads) and q/k sequences over the value
// sequences (s / q_seq_ratio), as in the CPU op.
extern "C" __global__ void __launch_bounds__(32)
hip_kda_f32(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
            const float * __restrict__ g, const float * __restrict__ beta, const float * __restrict__ state,
            float * __restrict__ dst, uint32_t head_count, uint32_t token_count, uint32_t seq_count,
            uint32_t q_heads, uint32_t k_heads, uint32_t q_seq_ratio, uint32_t k_seq_ratio, uint32_t q_s1,
            uint32_t q_s2, uint32_t q_s3, uint32_t k_s1, uint32_t k_s2, uint32_t k_s3, uint32_t v_s1, uint32_t v_s2,
            uint32_t v_s3, uint32_t state_seq_stride, uint32_t snapshot_count) {
    const uint32_t lane = threadIdx.x;
    const uint32_t row0 = blockIdx.x * kRows;
    const uint32_t h    = blockIdx.y;
    const uint32_t s    = blockIdx.z;
    const uint32_t H    = head_count;
    const uint32_t T    = token_count;

    const float * q_base = q + (size_t) (s / q_seq_ratio) * q_s3 + (size_t) (h % q_heads) * q_s1 + lane * 4;
    const float * k_base = k + (size_t) (s / k_seq_ratio) * k_s3 + (size_t) (h % k_heads) * k_s1 + lane * 4;
    const float * v_base = v + (size_t) s * v_s3 + (size_t) h * v_s1 + row0 + scatter_row(lane);
    const float * g_base = g + ((size_t) s * T * H + h) * kHead + lane * 4;
    const float * b_base = beta + (size_t) s * T * H + h;

    float4 m[kRows];
    {
        const float * in = state + (size_t) s * state_seq_stride + ((size_t) h * kHead + row0) * kHead + lane * 4;
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
            m[r] = *reinterpret_cast<const float4 *>(in + (size_t) r * kHead);
        }
    }

    const size_t attn_elems = (size_t) kHead * H * T * seq_count;
    const size_t snap_plane = (size_t) kHead * kHead * H * seq_count;
    float *      attn       = dst + ((size_t) s * T * H + h) * kHead + row0 + scatter_row(lane);
    float *      snap       = dst + attn_elems + ((size_t) s * H + h) * kHead * kHead + (size_t) row0 * kHead + lane * 4;
    const float  scale      = 0.08838834764831845f;  // 1 / sqrt(128)

    // operands of token t, loaded one token ahead so the loads overlap the previous token's math
    float4 kk = *reinterpret_cast<const float4 *>(k_base);
    float4 qq = *reinterpret_cast<const float4 *>(q_base);
    float4 gg = *reinterpret_cast<const float4 *>(g_base);
    float  bb = b_base[0];
    float  vv = v_base[0];

    for (uint32_t t = 0; t < T; ++t) {
        const float4 kt = kk, qt = qq, gt = gg;
        const float  bt = bb, vt = vv;
        if (t + 1 < T) {
            const uint32_t n = t + 1;
            kk = *reinterpret_cast<const float4 *>(k_base + (size_t) n * k_s2);
            qq = *reinterpret_cast<const float4 *>(q_base + (size_t) n * q_s2);
            gg = *reinterpret_cast<const float4 *>(g_base + (size_t) n * H * kHead);
            bb = b_base[(size_t) n * H];
            vv = v_base[(size_t) n * v_s2];
        }

        const float4 eg = make_float4(__expf(gt.x), __expf(gt.y), __expf(gt.z), __expf(gt.w));
        float        p[kRows];
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
            m[r].x *= eg.x;
            m[r].y *= eg.y;
            m[r].z *= eg.z;
            m[r].w *= eg.w;
            p[r] = dot4(m[r], kt);
        }
        const float d_mine = (vt - reduce_scatter(p, lane)) * bt;
#pragma unroll
        for (uint32_t r = 0; r < kRows; ++r) {
            const float d = __builtin_bit_cast(
                float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, d_mine), (int) row_lane(r)));
            m[r].x += d * kt.x;
            m[r].y += d * kt.y;
            m[r].z += d * kt.z;
            m[r].w += d * kt.w;
            p[r] = dot4(m[r], qt);
        }
        const float o = reduce_scatter(p, lane) * scale;
        if ((lane & 1u) == 0) {
            attn[(size_t) t * H * kHead] = o;
        }

        const uint32_t slot = T - 1 - t;  // slot 0 = state after the last token
        if (slot < snapshot_count) {
            float * out = snap + (size_t) slot * snap_plane;
#pragma unroll
            for (uint32_t r = 0; r < kRows; ++r) {
                *reinterpret_cast<float4 *>(out + (size_t) r * kHead) = m[r];
            }
        }
    }
}
