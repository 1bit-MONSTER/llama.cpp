// Copyright 2026 The 1bit Authors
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
// Device-free: the copy registrations are typed, so a CPY whose destination is pinned in HRX device memory is
// claimed by the registry question and not by the bare eager capability (device_supports_op, ggml-hrx.cpp). Review
// on fork #690: the device-memory placement rule claimed any CPY, while the new strided-destination matcher only
// takes F32 -- a non-F32 strided destination in device memory was claimed, matched nothing and failed the graph as
// "unsupported HRX node".
//
// The arms below are the answers the registry question gives (can_execute_standalone_op_as_graph, which is what the
// tail of device_supports_op asks): f32->f32 and f32->packed-f16 are taken, and a strided f16 destination is now
// taken by common.copy_f32_f16_general (the upstream-gap route); a non-F32 source is not. The device half of the
// same rule (supports_op on a pinned buffer) is an arm in hrx-backend-test.cpp ("copy_device_memory_claim")
// because it needs an HRX backend.

#include "runtime/graph-program-cache.h"
#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdio>

static int failures = 0;

static void check(bool got, bool want, const char * what) {
    if (got != want) {
        std::printf("FAIL %s: claimed=%d, want %d\n", what, got ? 1 : 0, want ? 1 : 0);
        ++failures;
    } else {
        std::printf("ok   %s: claimed=%d\n", what, got ? 1 : 0);
    }
}

static bool claimed_copy(ggml_type source_type, ggml_type destination_type, bool strided_destination,
                         int64_t ne0 = 8, int64_t ne1 = 4) {
    ggml_init_params ip = {};
    ip.mem_size         = 4u * 1024u * 1024u;
    ip.no_alloc         = true;
    ggml_context * ctx  = ggml_init(ip);

    ggml_tensor * source = ggml_new_tensor_2d(ctx, source_type, ne0, ne1);
    ggml_tensor * target = nullptr;
    if (strided_destination) {
        // the backing is twice the row width, so the destination view has a gap stride (not packed)
        ggml_tensor * backing = ggml_new_tensor_2d(ctx, destination_type, 2 * ne0, ne1);
        target                = ggml_view_2d(ctx, backing, ne0, ne1,
                             2 * ne0 * ggml_type_size(destination_type), 0);
    } else {
        target = ggml_new_tensor_2d(ctx, destination_type, ne0, ne1);
    }
    ggml_tensor * cpy = ggml_cpy(ctx, source, target);
    const bool    got = ggml::hrx::can_execute_standalone_op_as_graph(cpy, "gfx1151");
    ggml_free(ctx);
    return got;
}

// A buffer type that reports itself as device memory (not host), so the copy registrations that key on a pinned
// destination (common.copy_strided_dest_device_f32, fork #690) are exercised without an HRX device. The registry
// question only reads the tensor's buffer type; nothing is launched.
static ggml_backend_buffer_type_t fake_device_buft() {
    static ggml_backend_buffer_type buft = {};
    buft.iface.get_name      = [](ggml_backend_buffer_type_t) { return "test-non-host"; };
    buft.iface.get_alignment = [](ggml_backend_buffer_type_t) -> size_t { return 64; };
    buft.iface.is_host       = [](ggml_backend_buffer_type_t) { return false; };
    return &buft;
}

static void * fake_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static bool claimed_pinned_copy(ggml_type destination_type, bool strided_destination) {
    alignas(64) static unsigned char storage[64 * 1024];
    ggml_init_params ip = {};
    ip.mem_size         = 4u * 1024u * 1024u;
    ip.no_alloc         = true;
    ggml_context * ctx  = ggml_init(ip);

    ggml_tensor * source  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8, 4);
    ggml_tensor * backing = ggml_new_tensor_2d(ctx, destination_type, 16, 4);
    const size_t  backing_bytes = ggml_nbytes(backing) + 64;
    if (backing_bytes > sizeof(storage)) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_i iface = {};
    iface.get_base              = fake_buffer_get_base;
    ggml_backend_buffer_t buffer = ggml_backend_buffer_init(fake_device_buft(), iface, storage, backing_bytes);
    ggml_backend_tensor_alloc(buffer, backing, storage);

    ggml_tensor * target = strided_destination
                               ? ggml_view_2d(ctx, backing, 8, 4, 16 * ggml_type_size(destination_type), 0)
                               : backing;
    ggml_tensor * cpy = ggml_cpy(ctx, source, target);
    const bool    got = ggml::hrx::can_execute_standalone_op_as_graph(cpy, "gfx1151");
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return got;
}

int main() {
    // 1. the packed F32 destination: common.copy_f32
    check(claimed_copy(GGML_TYPE_F32, GGML_TYPE_F32, false), true, "f32 -> packed f32 (common.copy_f32)");
    // 2. the packed F16 destination: common.copy_strided_f32_f16
    check(claimed_copy(GGML_TYPE_F32, GGML_TYPE_F16, false), true, "f32 -> packed f16 (common.copy_strided_f32_f16)");
    // 3. a strided F16 destination was declined as "no registration" before the upstream-gap route; it is now taken
    //    by common.copy_f32_f16_general.
    check(claimed_copy(GGML_TYPE_F32, GGML_TYPE_F16, true), true, "f32 -> strided f16 (common.copy_f32_f16_general)");
    // 4. a non-F32 source matches no copy registration either (no f16 -> f32 cast dispatch)
    check(claimed_copy(GGML_TYPE_F16, GGML_TYPE_F32, false), false, "f16 -> packed f32 (no registration)");
    // 5. a strided F32 destination with no pinned buffer and no SSM_SCAN producer stays with the CPU
    check(claimed_copy(GGML_TYPE_F32, GGML_TYPE_F32, true), false, "f32 -> strided f32, not device memory");
    // 6. a flat f32 -> i32 cast is NOT taken standalone: common.cast_f32_i32 only takes the
    //    arange -> scale_bias -> cast(I32) chain, which needs its producers. On HRX the device-memory claim for that
    //    chain stays in conv_slot_order_cast_supported, before the rule narrowed here.
    check(claimed_copy(GGML_TYPE_F32, GGML_TYPE_I32, false, 32, 1), false,
          "f32 -> packed i32, flat, no chain (not a standalone cast)");
    // 7. THE #690 REGISTRATION: a strided F32 destination pinned in device memory (the glm5-next pending-cache store)
    //    is claimed by common.copy_strided_dest_device_f32. This is the arm the rebase onto #690 exists for: without
    //    that registration the same copy is declined (arm 5 without the pinned buffer).
    check(claimed_pinned_copy(GGML_TYPE_F32, true), true,
          "f32 -> strided f32, pinned non-host buffer (common.copy_strided_dest_device_f32)");
    // 8. the same pinned buffer with a strided F16 destination is claimed by common.copy_f32_f16_general too.
    check(claimed_pinned_copy(GGML_TYPE_F16, true), true,
          "f32 -> strided f16, pinned non-host buffer (common.copy_f32_f16_general)");

    if (failures != 0) {
        std::printf("%d failure(s)\n", failures);
        return 1;
    }
    std::printf("all %d host copy-claim arms passed\n", 8);
    return 0;
}
