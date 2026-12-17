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
// their own block sizes. The two arms that differ by build configuration say so out loud: with the HIP add-on the Q2_0
// expert GEMM is placeable (the add-on mmid carries its code book) and the Loom WMMA 256-multiple constraint does not
// exist, so the arm that expects a refusal there is compiled out.

#include "ggml.h"
#include "gguf.h"

#include "ggml-hrx/mul-mat-id-admission.h"

#include "llama.h"
#include "llama-hrx-admission.h"
#include "llama-model-loader.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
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

    // 1. The shape pi-catalog measured: a 640-wide routed-expert weight, which is what makes the expert MUL_MAT_ID
    //    unplaceable on the Loom WMMA path (input_size % 256) and placeable on the add-on path (input_size % 32).
    {
        gguf_context * gguf = write_and_read(path_a, { { "blk.0.ffn_gate_exps.weight", GGML_TYPE_Q2_0, 640 } });
        const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(gguf);
#ifdef GGML_HRX_HIP_ADDON
        check(refusal.empty(), "Q2_0 expert with a 640-wide contraction is placeable with the HIP add-on");
#else
        check(!refusal.empty(), "Q2_0 expert with a 640-wide contraction is refused without the HIP add-on");
        check(contains(refusal, "blk.0.ffn_gate_exps.weight"), "the refusal names the tensor");
        check(contains(refusal, "q2_0"), "the refusal names the type (ggml_type_name: \"q2_0\")");
        check(contains(refusal, "ne0=640"), "the refusal names the contraction");
        check(contains(refusal, "multiple of 256"), "the refusal names the rule that refused it");
        check(contains(refusal, "GGML_HRX_STRICT=0"), "the refusal names the escape that works");
        check(contains(refusal, "1 of 1 routed-expert tensors"), "the refusal counts the tensors");
        std::printf("  line: %s\n", refusal.c_str());
#endif
        gguf_free(gguf);
    }

    // 2. IQ2_S: with the HIP add-on it is refused by type here (the add-on carries it only on the prefill GEMM, and
    //    only when the code object has it: mul_mat_id_iq2s_on_hip); without the add-on the Loom WMMA MUL_MAT_ID path
    //    dequantizes it through the shared f16 dequantizer (ggml_iq2s_f32_vector4), so a 512-wide expert is admitted.
    {
        gguf_context * gguf = write_and_read(path_b, { { "blk.3.ffn_up_exps.weight", GGML_TYPE_IQ2_S, 512 } });
        const std::string refusal = ggml::hrx::mul_mat_id_metadata_refusal(gguf);
#ifdef GGML_HRX_HIP_ADDON
        check(!refusal.empty(), "IQ2_S expert is refused by type in this build (with the HIP add-on)");
        check(contains(refusal, "no HRX MUL_MAT_ID kernel"), "the refusal names the type rule");
        check(contains(refusal, "blk.3.ffn_up_exps.weight"), "the refusal names the IQ2_S tensor");
#else
        check(refusal.empty(), "IQ2_S expert with a 512-wide contraction is admitted in this build");
        if (!refusal.empty()) {
            std::printf("  line: %s\n", refusal.c_str());
        }
#endif
        gguf_free(gguf);
    }

    // 2b. IQ4_NL is placeable in BOTH configurations: with the add-on its real code book runs on HIP, without the
    //     add-on the Loom WMMA path dequantizes it through the shared f16 IQ4_NL codebook (dequant.loom's
    //     ggml_iq4nl_f32_vector4 -> table lookup, the XOR-12 nibble remap is gone). A 512-wide contraction passes the
    //     no-addon 256-multiple clause, so the weight type is the only clause this asks.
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
    //    A dense Q2_0 expert here, because the claim is about the loader path, not about one shape.
    {
        const char * path_d = "test-hrx-mmid-admission-d.gguf";

        ggml_init_params params = { 1024 * 1024, nullptr, false };
        ggml_context * tmp = ggml_init(params);
        struct gguf_context * w = gguf_init_empty();
        gguf_set_val_str(w, "general.architecture", "llama");
        gguf_set_val_u32(w, "llama.block_count", 1);
        gguf_set_val_u32(w, "llama.context_length", 64);
        ggml_tensor * tensor = ggml_new_tensor_2d(tmp, GGML_TYPE_Q2_0, 640, 8);
        ggml_set_name(tensor, "blk.0.ffn_gate_exps.weight");
        gguf_add_tensor(w, tensor);
        gguf_write_to_file(w, path_d, /*only_meta =*/ true);
        gguf_free(w);
        ggml_free(tmp);

        gguf_init_params read_params = { /*.no_alloc =*/ true, /*.ctx      =*/ nullptr };
        struct gguf_context * meta = gguf_init_from_file(path_d, read_params);
        check(meta != nullptr, "the metadata-only file reads back");

        // The loader validates that each tensor's data lies inside the file, so give it the file the metadata describes:
        // a sparse hole, no bytes written, no space charged.
        if (meta != nullptr) {
            int64_t need = (int64_t) gguf_get_data_offset(meta);
            for (int64_t i = 0; i < gguf_get_n_tensors(meta); ++i) {
                need += (int64_t) gguf_get_tensor_size(meta, i);
            }
            FILE * pad = std::fopen(path_d, "r+b");
            if (pad != nullptr) {
                const int truncated = ftruncate(fileno(pad), (off_t) need + 4096);
                std::fclose(pad);
                check(truncated == 0, "the file is padded to the size its metadata describes (sparse)");

                FILE * file = std::fopen(path_d, "rb");
                std::vector<std::string> splits;
                llama_model_loader ml(meta, nullptr, nullptr, path_d, splits, file, LLAMA_LOAD_MODE_MMAP,
                                      /*check_tensors =*/ false, /*no_alloc =*/ true, /*load_mtp =*/ false,
                                      nullptr, nullptr, 0);
                check(ml.n_tensors == 1, "the loader sees the expert tensor in its metadata map");

                const std::string refusal = llama_hrx_expert_admission_refusal(ml);
                check(!refusal.empty(), "the loader path refuses the pack");
                check(contains(refusal, "blk.0.ffn_gate_exps.weight"), "the loader refusal names the tensor");
                check(contains(refusal, "ne0=640"), "the loader refusal names the contraction");
                std::printf("  line: %s\n", refusal.c_str());
                std::fclose(file);
            }
        }
        if (meta != nullptr) {
            gguf_free(meta);
        }
        std::remove(path_d);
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
