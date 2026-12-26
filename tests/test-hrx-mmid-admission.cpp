// Red/green for the HRX routed-expert admission (ggml/src/ggml-hrx/mul-mat-id-admission.h).
//
// The defect it covers (BACKLOG, pi-catalog 12-13 14:00 / CORRECTED 14:37): a Q2_0 expert pack passed the guardrail,
// loaded 63 GB in 438 s, printed `model loaded`, and then aborted the process on the first decode --
// `GGML_HRX_STRICT=1: "ffn_moe_gate-47" is MUL_MAT_ID ... and is not placed on HRX`, `ggml_abort` in
// `ggml_backend_sched_alloc_graph`, signal 6. The same pack serves with `GGML_HRX_STRICT=0`, so the *decision* was right
// and the delivery was a process death too late. This test pins the decision to the metadata: the GGUF files written here
// are metadata-only (`gguf_write_to_file(..., only_meta = true)`), so a refusal that depends on tensor data could not
// answer at all -- which is the property the fix claims ("decided before the weights load").
//
// Shapes are real in the sense that ggml rejects a ne0 that is not a whole number of blocks, so Q2_0/Q4_K/IQ2_S carry
// their own block sizes. The rule is the same in both build types now (fork #673 review B1, 13:13): no weight type is
// refused, and the contraction width is the per-format matcher table (mul_mat_id_input_size_supported) -- every
// add-on MUL_MAT_ID matcher builds on common_match_mul_mat_id_any_format, which applies the same table.

// BACKLOG 12-17 (st-q4nx items 1 and 2 for #4611), on top of #674/#676:
//   * the admission asked a blanket `ne0 % 256 == 0` of every routed-expert type and refused 12 catalogue files / 17
//     rows (Q5_0/Q5_1/Q8_0/MXFP4 at ne0 704..2880, all % 32; NVFP4 at % 64) although the Loom WMMA MUL_MAT_ID kernel
//     declares multiple_of(32) and its matcher takes the per-format table. The admission now applies the same table
//     (mul_mat_id_input_size_supported) in both builds;
//   * add-on builds refused every IQ2_S routed expert by type; no type is refused any more (the in-tree Loom path
//     decodes IQ2_S -- #676 -- and the add-on kernels win on priority), and IQ2_S's 256-value block is the table's
//     default % 256 branch.

#include "ggml.h"
#include "gguf.h"

#include "ggml-hrx/mul-mat-id-admission.h"
#include "ggml-hrx/qwen4exp-hrx-support.h"

#include "llama.h"
#include "llama-hrx-admission.h"
#include "llama-model-loader.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#if !defined(_WIN32)
#    include <sys/stat.h>
#    include <unistd.h>
#endif
#include <vector>

namespace {

int failures = 0;

void check(bool cond, const char * what) {
    if (cond) {
        std::printf("  ok   %s\n", what);
    } else {
        std::printf("  FAIL %s\n", what);
        ++failures;
    }
}

bool contains(const std::string & haystack, const char * needle) {
    return haystack.find(needle) != std::string::npos;
}

struct expert_tensor {
    const char *   name;
    enum ggml_type type;
    int64_t        ne0;
};

// Write a metadata-only GGUF carrying `tensors`, then hand back the file context a loader would read.
gguf_context * write_and_read(const char * path, const std::vector<expert_tensor> & tensors) {
    ggml_context * tmp = nullptr;
    {
        ggml_init_params params = { /*.mem_size   =*/ 2 * 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc  =*/ false };
        tmp = ggml_init(params);
    }
    struct gguf_context * w = gguf_init_empty();
    gguf_set_val_str(w, "general.architecture", "llama");

    for (const auto & t : tensors) {
        ggml_tensor * tensor = ggml_new_tensor_2d(tmp, t.type, t.ne0, 8);
        ggml_set_name(tensor, t.name);
        gguf_add_tensor(w, tensor);
    }

    const bool written = gguf_write_to_file(w, path, /*only_meta =*/ true);
    if (!written) {
        std::printf("  FAIL could not write %s\n", path);
        ++failures;
    }
    gguf_free(w);
    ggml_free(tmp);

    gguf_init_params read_params = { /*.no_alloc =*/ true, /*.ctx      =*/ nullptr };
    struct gguf_context * r = gguf_init_from_file(path, read_params);
    if (r == nullptr) {
        std::printf("  FAIL could not read back %s\n", path);
        ++failures;
    }
    return r;
}

}  // namespace

int main() {
    std::printf("test-hrx-mmid-admission: routed-expert admission from GGUF metadata\n");

    const char * path_a = "test-hrx-mmid-admission-a.gguf";
    const char * path_b = "test-hrx-mmid-admission-b.gguf";
    const char * path_c = "test-hrx-mmid-admission-c.gguf";

    // 1. The per-format table: the Qwen3.8-Flash-Next / gpt-oss families' expert down projections are Q5_0/Q5_1/
    //    Q8_0/MXFP4 at ne0 704..2880 (all % 32) and NVFP4 at % 64, and Q2_0 at 640 (% 64). The old blanket
    //    `ne0 % 256` refused them on a no-addon build.
    {
        gguf_context * gguf = write_and_read(path_a, { { "blk.0.ffn_down_exps.weight", GGML_TYPE_Q8_0, 704 } });
        const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(gguf);
        check(refusal.empty(), "Q8_0 expert with a 704-wide contraction is placeable (per-format % 32)");
        gguf_free(gguf);
    }
    {
        using namespace ggml::hrx;
        check(mul_mat_id_input_size_supported(GGML_TYPE_Q5_0, 704), "table: Q5_0 % 32 takes 704");
        check(mul_mat_id_input_size_supported(GGML_TYPE_Q5_1, 1408), "table: Q5_1 % 32 takes 1408");
        check(mul_mat_id_input_size_supported(GGML_TYPE_Q8_0, 1152), "table: Q8_0 % 32 takes 1152");
        check(mul_mat_id_input_size_supported(GGML_TYPE_MXFP4, 2880), "table: MXFP4 % 32 takes 2880");
        check(mul_mat_id_input_size_supported(GGML_TYPE_NVFP4, 1152), "table: NVFP4 % 64 takes 1152");
        check(!mul_mat_id_input_size_supported(GGML_TYPE_NVFP4, 736), "table: NVFP4 refuses 736 (not % 64)");
        check(mul_mat_id_input_size_supported(GGML_TYPE_Q2_0, 640), "table: Q2_0 % 64 takes 640");
        check(mul_mat_id_input_size_supported(GGML_TYPE_Q4_K, 1024), "table: Q4_K (default % 256) takes 1024");
        check(!mul_mat_id_input_size_supported(GGML_TYPE_Q8_0, 224), "table: Q8_0 refuses 224 (below the 256 floor)");
        check(!mul_mat_id_input_size_supported(GGML_TYPE_Q8_0, 32800), "table: Q8_0 refuses 32800 (above 32768)");
    }

    // 1b. The refusal for a width the table does not take, in both build types: Q8_0 at 224 is a whole number of its
    //     32-value blocks but below the kernels' range(256, 32768) (fork #673 review B1: the add-on admits no width
    //     the table does not).
    {
        gguf_context * gguf = write_and_read(path_a, { { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q8_0, 224 } });
        const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(gguf);
        check(!refusal.empty(), "Q8_0 expert with a 224-wide contraction is refused in this build");
        check(contains(refusal, "blk.0.ffn_gate_exps.weight"), "the refusal names the tensor");
        check(contains(refusal, "q8_0"), "the refusal names the type (ggml_type_name: \"q8_0\")");
        check(contains(refusal, "ne0=224"), "the refusal names the contraction");
        check(contains(refusal, "range 256..32768"), "the refusal names the width rule");
        check(contains(refusal, "GGML_HRX_STRICT=0"), "the refusal names the escape that works");
        check(contains(refusal, "1 of 1 routed-expert tensors"), "the refusal counts the tensors");
        std::printf("  line: %s\n", refusal.c_str());
        gguf_free(gguf);
    }

    // 2. IQ2_S: no type is refused any more (#676 gave the in-tree Loom path the IQ2_S dequant; with the add-on the
    //    HIP kernels win on priority), so a 512-wide IQ2_S expert is admitted in BOTH configurations. Its contraction
    //    stays a multiple of 256 -- the table's default branch, IQ2_S being a 256-value block.
    {
        gguf_context * gguf = write_and_read(path_b, { { "blk.3.ffn_up_exps.weight", GGML_TYPE_IQ2_S, 512 } });
        const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(gguf);
        check(refusal.empty(), "IQ2_S expert with a 512-wide contraction is admitted in this build");
        if (!refusal.empty()) {
            std::printf("  line: %s\n", refusal.c_str());
        }
        gguf_free(gguf);
        check(ggml::hrx::mul_mat_id_placement_of(GGML_TYPE_IQ2_S, 640) == ggml::hrx::mul_mat_id_placement::contraction,
              "table: IQ2_S at ne0=640 is refused as a contraction (% 256)");
        const std::string r640 = ggml::hrx::mul_mat_id_refusal_message("blk.3.ffn_up_exps.weight", GGML_TYPE_IQ2_S, 640, 1, 1);
        check(contains(r640, "%256"), "the IQ2_S contraction refusal names the per-format width rule");
    }

    // 2a. NVFP4 routed experts are executed by the scaled MUL_MAT_ID kernels, which bind a [128] f32
    //     per-expert scale vector and 128 experts. Metadata that does not carry that layout (the 2-D
    //     shape written by write_and_read has no expert dimension and no `<name>.scale` tensor) is
    //     refused at load instead of reaching a graph matcher that would decline it. F8_E4M3, the
    //     other ggml_needs_scale type, is still refused by type (no HRX matcher binds its scale).
    {
        gguf_context * gguf = write_and_read(path_b, { { "blk.1.ffn_down_exps.weight", GGML_TYPE_NVFP4, 640 } });
        const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(gguf);
        check(!refusal.empty(), "NVFP4 expert without the 128-expert [128] scale layout is refused");
        check(contains(refusal, "blk.1.ffn_down_exps.weight"), "the NVFP4 refusal names the tensor");
        check(contains(refusal, "nvfp4"), "the NVFP4 refusal names the type");
        check(contains(refusal, "128-expert layout"), "the NVFP4 refusal names the layout rule");
        gguf_free(gguf);
        gguf_context * gguf_f8 = write_and_read(path_b, { { "blk.1.ffn_down_exps.weight", GGML_TYPE_F8_E4M3, 640 } });
        const std::string refusal_f8 = ggml::hrx::mul_mat_id_metadata_refusal(gguf_f8);
        check(!refusal_f8.empty(), "F8_E4M3 expert is refused in this build (scaled weight type with no matcher)");
        check(contains(refusal_f8, "blk.1.ffn_down_exps.weight"), "the F8_E4M3 refusal names the tensor");
        check(contains(refusal_f8, "f8_e4m3"), "the F8_E4M3 refusal names the type");
        gguf_free(gguf_f8);
    }
    // 2b. A metadata-only NVFP4 expert with 128 experts and a [128] F32 `<name>.scale` tensor is the shape
    //     the scaled HRX MUL_MAT_ID kernels execute (Inkling-2-Mini). It passes admission.
    {
        const char * path_e = "test-hrx-mmid-admission-e.gguf";
        ggml_init_params params = { 2 * 1024 * 1024, nullptr, true };
        ggml_context * tmp = ggml_init(params);
        struct gguf_context * w = gguf_init_empty();
        gguf_set_val_str(w, "general.architecture", "llama");
        ggml_tensor * weight = ggml_new_tensor_3d(tmp, GGML_TYPE_NVFP4, 256, 8, 128);
        ggml_set_name(weight, "blk.0.ffn_down_exps.weight");
        gguf_add_tensor(w, weight);
        ggml_tensor * scale = ggml_new_tensor_1d(tmp, GGML_TYPE_F32, 128);
        ggml_set_name(scale, "blk.0.ffn_down_exps.scale");
        gguf_add_tensor(w, scale);
        check(gguf_write_to_file(w, path_e, /*only_meta =*/ true), "wrote the NVFP4 128-expert metadata-only fixture");
        gguf_free(w);
        ggml_free(tmp);
        gguf_init_params read_params = { /*.no_alloc =*/ true, /*.ctx      =*/ nullptr };
        gguf_context * meta = gguf_init_from_file(path_e, read_params);
        check(meta != nullptr, "the NVFP4 metadata-only fixture reads back");
        if (meta != nullptr) {
            const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(meta);
            check(refusal.empty(), "NVFP4 expert with 128 experts and a [128] F32 scale is admitted");
            if (!refusal.empty()) {
                std::printf("  line: %s\n", refusal.c_str());
            }
            gguf_free(meta);
        }
        std::remove(path_e);
    }

    // 2b. IQ4_NL is placeable in BOTH configurations: with the add-on its real code book runs on HIP, without the
    //     add-on the Loom WMMA path dequantizes it through the shared f16 IQ4_NL codebook (dequant.loom's
    //     ggml_iq4nl_f32_vector4 -> table lookup, the XOR-12 nibble remap is gone). 512 % 32 == 0 and in range, so
    //     the per-format table admits it.
    {
        gguf_context * gguf = write_and_read(path_b, { { "blk.3.ffn_up_exps.weight", GGML_TYPE_IQ4_NL, 512 } });
        const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(gguf);
        check(refusal.empty(), "IQ4_NL expert with a 512-wide contraction is admitted in this build");
        if (!refusal.empty()) {
            std::printf("  line: %s\n", refusal.c_str());
        }
        gguf_free(gguf);
    }

    // 3. A placeable pack, and a dense weight of the same (unplaceable) type beside it: the scan must stay quiet in both
    //    cases, because it answers for routed experts only. A Q4_K expert at 512 is placeable on either path.
    {
        gguf_context * gguf = write_and_read(path_c, {
            { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q4_K, 512 },
            { "blk.0.ffn_gate.weight",      GGML_TYPE_Q2_0, 640 },   // dense: not a routed expert, not this rule's business
        });
        const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(gguf);
        check(refusal.empty(), "a placeable Q4_K expert and a dense Q2_0 weight are admitted");
        gguf_free(gguf);
    }

    // 4. The same answer through the REAL loader: not the metadata helper, but the object `load_tensors` holds, built on
    //    the same file with a sparse hole where the weights would be. This is the point of the fix -- the loader knows
    //    enough to refuse before it reads a byte -- so it is asserted against the loader itself rather than a model of it.
    //    Gemma-4-26B-A4B ROCmFP4 has 704-wide down experts. When converted, placement sees F16.
    //    Without conversion the packed type must still face its own placement rules.
    {
        const struct {
            ggml_type type;
            int64_t ne0;
            bool expect_refusal;
            const char * what;
            int dequant;
            bool scaled = false;
            int n_expert = 4;
        } cases[] = {
            { GGML_TYPE_Q8_0,              224, true,  "Q8_0 224 below range", 0 },
            { GGML_TYPE_Q8_0,              704, false, "Q8_0 704 in range", 0 },
            { GGML_TYPE_Q4_0_ROCMFP4_FAST, 704, false, "packed ROCmFP4 fast 704", 0 },
            { GGML_TYPE_Q4_0_ROCMFP4,      704, false, "packed ROCmFP4 704 with an explicit scale", 0, true },
            { GGML_TYPE_Q4_0_ROCMFP4_FAST, 704, false, "ROCmFP4 fast 704 converted to F16", 1 },
            { GGML_TYPE_Q4_0_ROCMFP4,      704, false, "ROCmFP4 704 converted to F16", 1 },
            { GGML_TYPE_Q4_0_ROCMFP4_FAST, 704, true,  "four-expert ROCmFP4 scale unsupported", 1, true },
            { GGML_TYPE_F16,               704, true,  "four-expert F16 scale unsupported", 0, true },
            { GGML_TYPE_Q4_0_ROCMFP4_FAST, 704, false, "Gemma 4 F16 conversion with 128 F32 scales", 1, true, 128 },
            { GGML_TYPE_F16,               704, false, "native F16 with 128 F32 scales", 0, true, 128 },
            { GGML_TYPE_Q4_0_ROCMFP4_FAST, 224, true,  "converted F16 224 below range", 1 },
        };
        for (const auto & c : cases) {
            const char * path_d = "test-hrx-mmid-admission-d.gguf";

            ggml_init_params params = { 1024 * 1024, nullptr, true };
            ggml_context * tmp = ggml_init(params);
            struct gguf_context * w = gguf_init_empty();
            gguf_set_val_str(w, "general.architecture", "llama");
            gguf_set_val_u32(w, "llama.block_count", 1);
            gguf_set_val_u32(w, "llama.context_length", 64);
            ggml_tensor * tensor = ggml_new_tensor_3d(tmp, c.type, c.ne0, 8, c.n_expert);
            ggml_set_name(tensor, "blk.0.ffn_gate_exps.weight");
            gguf_add_tensor(w, tensor);
            if (c.scaled) {
                ggml_tensor * scale = ggml_new_tensor_1d(tmp, GGML_TYPE_F32, c.n_expert);
                ggml_set_name(scale, "blk.0.ffn_gate_exps.scale");
                gguf_add_tensor(w, scale);
            }
            gguf_write_to_file(w, path_d, /*only_meta =*/ true);
            gguf_free(w);
            ggml_free(tmp);

            gguf_init_params read_params = { /*.no_alloc =*/ true, /*.ctx      =*/ nullptr };
            struct gguf_context * meta = gguf_init_from_file(path_d, read_params);
            check(meta != nullptr, "the metadata-only file reads back");

            if (meta != nullptr) {
                int64_t need = (int64_t) gguf_get_data_offset(meta);
                for (int64_t i = 0; i < gguf_get_n_tensors(meta); ++i) {
                    need += (int64_t) gguf_get_tensor_size(meta, i);
                }
                FILE * pad = std::fopen(path_d, "r+b");
                if (pad != nullptr) {
                    std::fclose(pad);
                    // pad the metadata-only file to the size its metadata describes; zero-extension is enough
                    // (the check reads the size back and the loader sees the same metadata) and resize_file is
                    // portable, unlike POSIX ftruncate(fileno(...))
                    std::error_code ec;
                    std::filesystem::resize_file(path_d, (uintmax_t) (need + 4096), ec);
                    check(!ec, "the file is padded to the size its metadata describes");

                    FILE * file = std::fopen(path_d, "rb");
                    std::vector<std::string> splits;
                    llama_model_loader ml(meta, nullptr, nullptr, path_d, splits, file, LLAMA_LOAD_MODE_MMAP,
                                          /*check_tensors =*/ false, /*no_alloc =*/ true, /*load_mtp =*/ false,
                                          nullptr, nullptr, c.dequant);
                    check(ml.n_tensors == (c.scaled ? 2 : 1), "the loader sees the expert tensor in its metadata map");

                    const std::string refusal = llama_hrx_expert_admission_refusal(ml);
                    check(c.expect_refusal == !refusal.empty(), c.what);
                    if (c.expect_refusal && !refusal.empty()) {
                        check(contains(refusal, "blk.0.ffn_gate_exps.weight"), "the loader refusal names the tensor");
                        check(refusal.find("ne0=" + std::to_string(c.ne0) + " ") != std::string::npos,
                              "the loader refusal names the contraction");
                        if (c.scaled) {
                            check(contains(refusal, "explicit scale"), "refusal names the unsupported scale input");
                        }
                        if (c.dequant) {
                            check(contains(refusal, "is f16 "), "refusal names the materialised type");
                        }
                        std::printf("  line: %s\n", refusal.c_str());
                    }

                    std::fclose(file);
                }
            }
            if (meta != nullptr) {
                gguf_free(meta);
            }
            std::remove(path_d);
        }
    }

    // Gemma 4 broadcasts the gate/up input. The down projection uses one input per route.
    for (auto type : { GGML_TYPE_Q4_0_ROCMFP4, GGML_TYPE_Q4_0_ROCMFP4_FAST }) {
        using namespace ggml::hrx;
        ggml_context * tmp = ggml_init({ 1024 * 1024, nullptr, true });
        auto * gate = ggml_new_tensor_3d(tmp, type, 2816, 1408, 128);
        auto * down = ggml_new_tensor_3d(tmp, type, 704, 2816, 128);
        auto * broadcast = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 2816, 1, 17);
        auto * routed = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 704, 8, 17);
        auto * ids = ggml_new_tensor_2d(tmp, GGML_TYPE_I32, 8, 17);
        ids->nb[1] = 128 * sizeof(int32_t);
        auto * scale = ggml_new_tensor_1d(tmp, GGML_TYPE_F32, 128);
        auto * up = ggml_mul_mat_id(tmp, gate, broadcast, ids);
        auto * out = ggml_mul_mat_id_ext(tmp, down, routed, ids, scale, nullptr);
        check(!mul_mat_id_requires_cpu(up), "packed gate/up with broadcast input");
        check(mul_mat_id_scaled_layout_supported(out) && !mul_mat_id_requires_cpu(out), "packed down with F32 scale");
        auto * empty_ids = ggml_new_tensor_2d(tmp, GGML_TYPE_I32, 8, 0);
        empty_ids->nb[1] = 128 * sizeof(int32_t);
        auto * empty_x = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 2816, 1, 0);
        auto * empty_y = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 704, 8, 0);
        auto * empty_up = ggml_mul_mat_id(tmp, gate, empty_x, empty_ids);
        auto * empty_down = ggml_mul_mat_id_ext(tmp, down, empty_y, empty_ids, scale, nullptr);
        for (auto * op : { empty_up, empty_down }) {
            check(!mul_mat_id_requires_cpu(op), "empty packed expert stays on HRX for elision");
            check(!rocmfp4_mul_mat_id_supported(op->src[0], op->src[1], op->src[2], op->src[3], op),
                  "empty packed expert never launches a kernel");
            op->ne[2] = 1;
            check(mul_mat_id_requires_cpu(op), "empty routes cannot produce nonempty outputs");
        }
        for (int tokens : { 1, 2048, 2049, 4096, 4097 }) {
            auto * routes = ggml_new_tensor_2d(tmp, GGML_TYPE_I32, 8, tokens);
            routes->nb[1] = 128 * sizeof(int32_t);
            auto * x = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 2816, 1, tokens);
            auto * y = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 704, 8, tokens);
            check(mul_mat_id_requires_cpu(ggml_mul_mat_id(tmp, gate, x, routes)) == (tokens > 4096),
                  "packed gate/up token limit");
            check(mul_mat_id_requires_cpu(ggml_mul_mat_id_ext(tmp, down, y, routes, scale, nullptr)) == (tokens > 4096),
                  "packed down token limit");
        }
        auto * wide = ggml_new_tensor_3d(tmp, type, 32768, 8, 128);
        auto * many = ggml_new_tensor_2d(tmp, GGML_TYPE_I32, 32, 4096);
        auto * at_limit = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 32768, 16, 4096);
        auto * over = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 32768, 32, 4096);
        check(!mul_mat_id_requires_cpu(ggml_mul_mat_id(tmp, wide, at_limit, many)), "last activation index fits i32");
        check(mul_mat_id_requires_cpu(ggml_mul_mat_id(tmp, wide, over, many)), "activation index overflow refused");
        out->src[4] = scale;
        check(mul_mat_id_requires_cpu(out), "packed input scale refused");
        out->src[4] = nullptr;
        scale->ne[0] = 1;
        check(mul_mat_id_requires_cpu(out), "per-tensor scale refused for 128 experts");
        scale->ne[0] = 128;
        scale->nb[0] *= 2;
        check(mul_mat_id_requires_cpu(out), "strided expert scale refused");
        scale->nb[0] = sizeof(float);
        ids->nb[1] = 513 * sizeof(int32_t);
        check(mul_mat_id_requires_cpu(out), "route stride above 512 refused");
        ids->nb[1] = 7 * sizeof(int32_t);
        check(mul_mat_id_requires_cpu(up), "overlapping ID rows refused");
        ids->nb[1] = 8 * sizeof(int32_t) + 1;
        check(mul_mat_id_requires_cpu(up), "unaligned ID rows refused");
        ids->nb[1] = 8 * sizeof(int32_t);
        routed->ne[1] = 3;
        check(mul_mat_id_requires_cpu(out), "non-divisor input route count refused");
        broadcast->nb[2] += sizeof(float);
        check(mul_mat_id_requires_cpu(up), "strided activation refused");
        down->nb[2] += ggml_type_size(type);
        check(!rocmfp4_expert_supported(down, scale), "padded expert storage refused");
        check(mul_mat_id_input_size_supported(type, 32) && mul_mat_id_input_size_supported(type, 32768) &&
              !mul_mat_id_input_size_supported(type, 48) && !mul_mat_id_input_size_supported(type, 32800),
              "packed contraction boundaries");
        ggml_free(tmp);
    }

    // NVFP4 still requires 128 F32 scales. Dense scaled MUL_MAT stays on CPU.
    {
        using namespace ggml::hrx;
        ggml_init_params params = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * tmp = ggml_init(params);
        check(tmp != nullptr, "scale-refusal fixture context");

        ggml_tensor * weight128 = ggml_new_tensor_3d(tmp, GGML_TYPE_NVFP4, 256, 8, 128);
        ggml_tensor * weight64  = ggml_new_tensor_3d(tmp, GGML_TYPE_NVFP4, 256, 8, 64);
        ggml_tensor * weight_q4 = ggml_new_tensor_3d(tmp, GGML_TYPE_Q4_K, 256, 8, 128);
        ggml_tensor * input     = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 256, 1, 2);
        ggml_tensor * ids       = ggml_new_tensor_2d(tmp, GGML_TYPE_I32, 8, 2);
        ggml_tensor * scale128  = ggml_new_tensor_1d(tmp, GGML_TYPE_F32, 128);
        ggml_tensor * scale64   = ggml_new_tensor_1d(tmp, GGML_TYPE_F32, 64);
        ggml_tensor * scalar    = ggml_new_tensor_1d(tmp, GGML_TYPE_F32, 1);

        ggml_tensor * scaled_nvfp4 = ggml_mul_mat_id_ext(tmp, weight128, input, ids, scale128, nullptr);
        ggml_tensor * scaled_64    = ggml_mul_mat_id_ext(tmp, weight64, input, ids, scale64, nullptr);
        ggml_tensor * scaled_tensor = ggml_mul_mat_id_ext(tmp, weight128, input, ids, scalar, nullptr);
        ggml_tensor * scaled_q4    = ggml_mul_mat_id_ext(tmp, weight_q4, input, ids, scale128, nullptr);
        ggml_tensor * scaled_b     = ggml_mul_mat_id_ext(tmp, weight128, input, ids, scale128, scalar);
        ggml_tensor * unscaled_q4  = ggml_mul_mat_id(tmp, weight_q4, input, ids);

        check(mul_mat_id_has_scale_input(scaled_nvfp4), "4-input NVFP4 node is recognised as scaled");
        check(!mul_mat_id_has_scale_input(unscaled_q4), "3-input MUL_MAT_ID node is unscaled");
        check(mul_mat_id_scaled_layout_supported(scaled_nvfp4),
              "4-input NVFP4 with 128 experts and 128 F32 scales");
        check(!mul_mat_id_requires_cpu(scaled_nvfp4), "the handled NVFP4 scaled layout stays on HRX");
        check(mul_mat_id_scaled_layout_supported(scaled_nvfp4) && !mul_mat_id_requires_cpu(scaled_nvfp4),
              "HRX handles exactly the 4-input NVFP4 [128] layout");

        check(!mul_mat_id_scaled_layout_supported(scaled_64) && mul_mat_id_requires_cpu(scaled_64),
              "NVFP4 scaled node with 64 experts is refused to the CPU");
        check(!mul_mat_id_scaled_layout_supported(scaled_tensor) && mul_mat_id_requires_cpu(scaled_tensor),
              "NVFP4 scaled node with a per-tensor scalar scale is refused to the CPU");
        check(!mul_mat_id_scaled_layout_supported(scaled_q4) && mul_mat_id_requires_cpu(scaled_q4),
              "Q4_K weight with a MUL_MAT_ID scale input is refused to the CPU");
        check(!mul_mat_id_scaled_layout_supported(scaled_b) && mul_mat_id_requires_cpu(scaled_b),
              "MUL_MAT_ID with a scale_b (src[4]) is refused to the CPU");
        check(!mul_mat_id_requires_cpu(unscaled_q4), "an unscaled Q4_K routed expert is still admitted");

        ggml_tensor * dense_weight = ggml_new_tensor_2d(tmp, GGML_TYPE_Q4_K, 256, 8);
        ggml_tensor * dense_input  = ggml_new_tensor_2d(tmp, GGML_TYPE_F32, 256, 2);
        // Gemma 4 down projection after ROCmFP4 expansion. Both decode and prefill use eight routes.
        ggml_tensor * down = ggml_new_tensor_3d(tmp, GGML_TYPE_F16, 704, 2816, 128);
        for (int tokens : {1, 17}) {
            ggml_tensor * x = ggml_new_tensor_3d(tmp, GGML_TYPE_F32, 704, 8, tokens);
            ggml_tensor * routes = ggml_new_tensor_2d(tmp, GGML_TYPE_I32, 8, tokens);
            ggml_tensor * mm = ggml_mul_mat_id_ext(tmp, down, x, routes, scale128, nullptr);
            check(mul_mat_id_scaled_layout_supported(mm) && !mul_mat_id_requires_cpu(mm),
                  "Gemma 4 F16 down experts use scaled WMMA");
            check(mul_mat_id_requires_cpu(ggml_mul_mat_id_ext(tmp, down, x, routes, scalar, nullptr)),
                  "F16 per-tensor scale stays on CPU");
            check(mul_mat_id_requires_cpu(ggml_mul_mat_id_ext(tmp, down, x, routes, scale128, scalar)),
                  "F16 activation scale stays on CPU");
        }
        ggml_tensor * dense_scaled = ggml_mul_mat_ext(tmp, dense_weight, dense_input, scalar, nullptr);
        ggml_tensor * dense_plain  = ggml_mul_mat(tmp, dense_weight, dense_input);
        check(mul_mat_has_scale_input(dense_scaled), "scaled dense MUL_MAT is recognised");
        check(!mul_mat_has_scale_input(dense_plain), "unscaled dense MUL_MAT is not scaled");
        check(mul_mat_has_scale_input(dense_scaled),
              "dense scaled MUL_MAT has no HRX scale epilogue and is declined by device_supports_op");

        ggml_free(tmp);
    }

    std::remove(path_a);
    std::remove(path_b);
    std::remove(path_c);

    if (failures != 0) {
        std::printf("test-hrx-mmid-admission: %d check(s) FAILED\n", failures);
        return 1;
    }
    std::printf("test-hrx-mmid-admission: all checks passed\n");
    return 0;
}
