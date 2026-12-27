// SPDX-License-Identifier: Apache-2.0
// Exercise real scheduler priorities, including the decode/prefill boundary, without allocating device memory.
#include "dispatch/dispatch-scheduler.h"
#include "ggml.h"
#include "kernel-corpus/kernel-corpus.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace ggml::hrx;

static void check(enum ggml_type type, bool scaled, int tokens, const char * arch, int width, int stride, bool packed_core) {
    ggml_context * ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
    ggml_tensor * w = ggml_new_tensor_3d(ctx, type, width, scaled ? 2816 : 1408, 128);
    ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, scaled ? 8 : 1, tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, tokens);
    ids->nb[1] = stride * sizeof(int32_t);
    ggml_tensor * scale = scaled ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128) : nullptr;
    ggml_tensor * y = ggml_mul_mat_id_ext(ctx, w, x, ids, scale, nullptr);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    GraphImportResult imported = import_ggml_graph(*graph);
    DispatchScheduler scheduler;
    if (!imported.valid() || !scheduler.schedule_graph(imported.graph, { arch }) ||
        !scheduler.plan().valid() || scheduler.plan().dispatches.empty()) {
        std::fprintf(stderr, "scheduling failed on %s, type %d, scaled %d, tokens %d, K %d, stride %d\n",
                     arch, int(type), scaled, tokens, width, stride);
        std::abort();
    }

    const auto & kernel = scheduler.plan().dispatches.back().kernel;
    const bool decode = !scaled && tokens <= 4;
    const bool fast = type == GGML_TYPE_Q4_0_ROCMFP4_FAST;
    const char * op = scaled ? "ggml_mul_mat_id_scaled_f32_accum_publish_f32" :
                      decode ? "ggml_mul_mat_id_decode_f32_wave64" : "ggml_mul_mat_id_f32_f32_wmma";
    const char * key = decode ? "ggml.mul_mat_id_decode.weight_format" : "ggml.mul_mat_id.weight_format";
    const char * family = fast && std::string(arch) == "gfx1151" ? "hrx_rocmfp4_fast" : "hrx";
    bool correct = packed_core ?
        kernel.kernel_id == kernel_catalog_id("loom_libs", op) && kernel.compile_parameters.at(key) == (fast ? "101" : "100") :
        kernel.kernel_id == kernel_catalog_id(family, "ggml_mul_mat_id_rocmfp4_f32") &&
        kernel.integer_parameters.at("block_bytes") == (fast ? 17 : 18);
    if (!correct) {
        std::fprintf(stderr, "wrong dispatch on %s, type %d, scaled %d, tokens %d, K %d, stride %d\n",
                     arch, int(type), scaled, tokens, width, stride);
        std::abort();
    }
    ggml_free(ctx);
}

int main() {
    for (auto type : { GGML_TYPE_Q4_0_ROCMFP4, GGML_TYPE_Q4_0_ROCMFP4_FAST }) {
        for (bool scaled : { false, true }) {
            const int width = scaled ? 704 : 2816;
            for (int tokens : { 1, 4, 5, 256, 512, 2048 }) {
                check(type, scaled, tokens, "gfx1151", width, 128, true);
            }
            // Admission for the direct packed kernel is wider than for the F16 reduction cores.
            check(type, scaled, 2049, "gfx1151", width, 128, false);
            check(type, scaled, 5, "gfx1151", 224, 128, false);
            check(type, scaled, 5, "gfx1151", width, 512, false);
            check(type, scaled, 5, "gfx1100", width, 128, false);
        }
    }
}
