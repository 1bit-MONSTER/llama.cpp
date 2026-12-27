// Loader-level checks for raw, all-F16 and opt-in mixed ROCmFP4 storage.
#include "llama-model-loader.h"
#include "llama-hrx-admission.h"
#include "ggml-hrx/mul-mat-id-admission.h"
#include "gguf.h"

#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

static void flag(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

static const char * gate = "blk.0.ffn_gate_up_exps.weight";
static const char * down = "blk.0.ffn_down_exps.weight";
static const char * dense = "blk.0.attn_q.weight";

static void fixture(const std::string & path, bool input_scale) {
    ggml_context * ctx = ggml_init({4096 * ggml_tensor_overhead(), nullptr, false});
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 1);
    auto add = [&](const char * name, ggml_tensor * t) {
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    add(gate, ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0_ROCMFP4, 256, 4, 2));
    add(down, ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0_ROCMFP4_FAST, 704, 4, 2));
    add("blk.0.ffn_down_exps.scale", ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2));
    add(dense, ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0_ROCMFP4_FAST, 32, 4));
    if (input_scale) {
        add("blk.0.ffn_down_exps.input_scale", ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2));
    }
    check(gguf_write_to_file(g, path.c_str(), false), "write fixture");
    gguf_free(g);
    ggml_free(ctx);
}

// Compare the fit pass and the regular loader using the same index. No weights are read.
static void check_expert_plan(const std::string & path, bool mixed, ggml_type src, int experts,
                              int scales, ggml_type scale_type, bool input, bool keep, bool refused) {
    ggml_context * ctx = ggml_init({4 * 1024 * 1024, nullptr, false});
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 1);
    auto add = [&](const char * name, ggml_tensor * t) {
        ggml_set_name(t, name);
        gguf_add_tensor(g, t);
    };
    add(gate, ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0_ROCMFP4, 256, 4, 128));
    add(down, ggml_new_tensor_3d(ctx, src, 704, 1, experts));
    if (scales) {
        add("blk.0.ffn_down_exps.scale", ggml_new_tensor_1d(ctx, scale_type, scales));
    }
    if (input) {
        add("blk.0.ffn_down_exps.input_scale", ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1));
    }
    check(gguf_write_to_file(g, path.c_str(), false), "write mixed fixture");
    gguf_free(g);
    ggml_free(ctx);
    flag("LLAMA_HRX_PACKED_EXPERTS", mixed ? "1" : "0");
    flag("GGML_HRX_STRICT", "1");
    std::vector<std::string> splits;
    for (bool fit : { true, false }) {
        llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr,
                              fit ? LLAMA_LOAD_MODE_NONE : LLAMA_LOAD_MODE_MMAP,
                              false, fit, false, nullptr, nullptr, 1);
        check(ml.no_alloc == fit && !ml.use_mmap, "fit flags");
        check(ml.rocmfp4_packed_experts.count(gate) == size_t(mixed), "gate plan");
        check(ml.rocmfp4_packed_experts.count(down) == size_t(keep), "down plan");
        const size_t resident = (mixed ? 256 * 4 * 128 / 32 * 18 : 256 * 4 * 128 * 2)
                              + (keep ? ggml_row_size(src, 704) : 704 * 2) * experts
                              + scales * ggml_type_size(scale_type) + (input ? sizeof(float) : 0);
        check(ml.rocmfp4_resident_bytes() == resident, "mixed plan bytes");
        if (src == GGML_TYPE_F16) {
            check(!ggml::hrx::mul_mat_id_metadata_refusal(ml.metadata).empty() == refused, "raw F16 metadata placement");
        }
        const std::string reason = llama_hrx_expert_admission_refusal(ml);
        if (refused != !reason.empty()) {
            std::fprintf(stderr, "unexpected placement mixed=%d type=%d experts=%d scales=%d input=%d fit=%d reason=%s\n",
                         mixed, src, experts, scales, input, fit, reason.c_str());
            throw std::runtime_error("expert placement");
        }
    }
}

static void check_scale_plans(const std::string & path) {
    for (auto type : { GGML_TYPE_Q4_0_ROCMFP4, GGML_TYPE_Q4_0_ROCMFP4_FAST }) {
        check_expert_plan(path, true,  type, 128, 128, GGML_TYPE_F32, false, true,  false);
        check_expert_plan(path, false, type, 128, 128, GGML_TYPE_F32, false, false, false);
        check_expert_plan(path, true,  type, 128, 127, GGML_TYPE_F32, false, false, true);
        check_expert_plan(path, true,  type, 128, 128, GGML_TYPE_F16, false, false, true);
        check_expert_plan(path, true,  type, 512, 512, GGML_TYPE_F32, false, true,  false);
        check_expert_plan(path, true,  type, 513,   0, GGML_TYPE_F32, false, false, true);
        check_expert_plan(path, false, type, 128, 128, GGML_TYPE_F32, true,  false, true);
    }
    check_expert_plan(path, true,  GGML_TYPE_Q4_0_ROCMFP4_FAST, 2, 2, GGML_TYPE_F32, false, true,  false);
    check_expert_plan(path, false, GGML_TYPE_Q4_0_ROCMFP4_FAST, 2, 2, GGML_TYPE_F32, false, false, true);
    check_expert_plan(path, true, GGML_TYPE_F16, 128, 128, GGML_TYPE_F32, false, false, false);
    check_expert_plan(path, true, GGML_TYPE_F16, 128, 128, GGML_TYPE_F32, true,  false, true);
    check_expert_plan(path, true, GGML_TYPE_F16, 128,   0, GGML_TYPE_F32, true,  false, true);
}

// The scale may be in a different file from its expert. Test the final merged
// index, including a name that looks similar but is not an expert weight.
static void check_split_plan() {
    const char * scale = "blk.0.ffn_down_exps.scale";
    const char * alias = "blk.0.ffn_down_exps.weight.copy";
    std::vector<std::string> paths = {"test-rocmfp4-split-a.gguf", "test-rocmfp4-split-b.gguf"};
    enum variant { valid, short_scale, input_scale, duplicate };
    const char * options[] = { nullptr, "", "true", "01", "1" };
    for (auto shape : { valid, short_scale, input_scale, duplicate }) {
        for (int part = 0; part < 2; ++part) {
            ggml_context * ctx = ggml_init({1024 * 1024, nullptr, false});
            gguf_context * g = gguf_init_empty();
            gguf_set_val_str(g, "general.architecture", "llama");
            gguf_set_val_u32(g, "llama.block_count", 1);
            gguf_set_val_u16(g, "split.no", part);
            gguf_set_val_u16(g, "split.count", 2);
            gguf_set_val_i32(g, "split.tensors.count", 4);
            auto add = [&](const char * name, ggml_tensor * t, int pattern) {
                ggml_set_name(t, name);
                std::memset(t->data, pattern, ggml_nbytes(t));
                gguf_add_tensor(g, t);
            };
            if (!part) {
                add(down, ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0_ROCMFP4_FAST, 704, 4, 128), 0x38);
                add(alias, ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0_ROCMFP4, 256, 4, 2), 0x30);
            } else {
                add(shape == duplicate ? down : gate, ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0_ROCMFP4, 256, 4, 2), 0x34);
                add(shape == input_scale ? "blk.0.ffn_down_exps.input_scale" : scale,
                    ggml_new_tensor_1d(ctx, GGML_TYPE_F32, shape == short_scale ? 127 : 128), 0);
            }
            check(gguf_write_to_file(g, paths[part].c_str(), false), "split fixture");
            gguf_free(g);
            ggml_free(ctx);
        }
        for (const char * opt : options) {
            if (opt) {
                flag("LLAMA_HRX_PACKED_EXPERTS", opt);
            } else {
#ifdef _WIN32
                flag("LLAMA_HRX_PACKED_EXPERTS", "");
#else
                unsetenv("LLAMA_HRX_PACKED_EXPERTS");
#endif
            }
            const bool mixed = opt && std::string(opt) == "1";
            flag("GGML_HRX_STRICT", mixed ? "1" : "0");
            const bool reject = shape == duplicate || (mixed && shape == input_scale);
            try {
                llama_model_loader ml(nullptr, nullptr, nullptr, paths[0], paths, nullptr, LLAMA_LOAD_MODE_MMAP,
                                      false, false, false, nullptr, nullptr, 1);
                check(!reject && !ml.use_mmap, "unexpected split acceptance");
                check(ml.weights_map.at(gate).idx == 1 && ml.weights_map.at(down).idx == 0, "split routing");
                check(ml.rocmfp4_packed_experts.count(gate) == size_t(mixed), "split gate");
                check(ml.rocmfp4_packed_experts.count(down) == size_t(mixed && shape == valid), "split scale");
                check(ml.materialize_rocmfp4_as_f16(GGML_TYPE_Q4_0_ROCMFP4, alias), "suffix collision");
                check(ml.packed_expert_device_ok(true, false, 0, 0, 1) == !mixed, "missing device");
                check(llama_hrx_expert_admission_refusal(ml).empty() == (shape == valid), "merged scale admission");
                if (!mixed && shape == valid) {
                    // Exercise the actual file reads and conversion on CPU. Populate
                    // the same conversion map as create_tensor, without a model graph.
                    ml.init_mappings(false);
                    ggml_context * ctx = ggml_init({1024 * 1024, nullptr, true});
                    for (auto name : { gate, down, alias }) {
                        auto * t = ml.weights_map.at(name).tensor;
                        check(ml.materialize_rocmfp4_as_f16(t->type, name), "default conversion");
                        ml.rocmfp4_src[name] = t->type;
                        ggml_set_name(ggml_new_tensor(ctx, GGML_TYPE_F16, 3, t->ne), name);
                    }
                    auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
                    check(buf != nullptr, "host buffer");
                    std::vector<ggml_backend_buffer_t> bufs;
                    check(ml.load_all_data(ctx, bufs, nullptr, nullptr, nullptr), "split load");
                    for (auto name : { gate, down, alias }) {
                        auto * t = ml.weights_map.at(name).tensor;
                        std::vector<uint8_t> raw(ggml_nbytes(t), name == gate ? 0x34 : name == down ? 0x38 : 0x30);
                        std::vector<ggml_fp16_t> expected(ggml_nelements(t));
                        ggml_rocmfp4_dequant_f16(raw.data(), expected.data(), ggml_nrows(t), t->ne[0], t->type);
                        auto * dst = ggml_get_tensor(ctx, name);
                        check(dst && std::memcmp(dst->data, expected.data(), ggml_nbytes(dst)) == 0, "split F16 payload");
                    }
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            } catch (const std::runtime_error & e) {
                if (!reject || std::string(e.what()).find(shape == duplicate ? "duplicated" : "input scale") == std::string::npos) {
                    throw;
                }
            }
        }
    }
    for (const auto & path : paths) {
        std::remove(path.c_str());
    }
}

int main() {
    check_split_plan();
    const std::string path = "test-rocmfp4-load.gguf";
    fixture(path, false);
    std::vector<std::string> splits;
    constexpr size_t experts = 64 * 18 + 176 * 17;
    constexpr size_t other = 2 * sizeof(float);
    constexpr size_t full = (256 * 4 * 2 + 704 * 4 * 2 + 32 * 4) * sizeof(ggml_fp16_t);
    for (const char * opt : { "0", "1" }) {
        flag("LLAMA_HRX_PACKED_EXPERTS", opt);
        flag("GGML_HRX_STRICT", "1");
        for (auto mode : { LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_NONE }) {
            for (int convert : { 0, 1 }) {
                llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, mode,
                                      false, false, false, nullptr, nullptr, convert);
                const bool mixed = convert && opt[0] == '1';
                check(ml.use_mmap == (!convert && mode == LLAMA_LOAD_MODE_MMAP), "mmap");
                check(ml.n_bytes == experts + other + 4 * 17, "source bytes");
                check(ml.rocmfp4_packed_experts.size() == (mixed ? 2u : 0u), "packed count");
                check(ml.rocmfp4_packed_bytes == (mixed ? experts : 0), "packed bytes");
                check(ml.rocmfp4_resident_bytes() == (!convert ? ml.n_bytes : other +
                      (mixed ? experts + 32 * 4 * sizeof(ggml_fp16_t) : full)), "resident bytes");
                check(ml.materialize_rocmfp4_as_f16(GGML_TYPE_Q4_0_ROCMFP4, gate) == (convert && !mixed), "gate");
                check(ml.materialize_rocmfp4_as_f16(GGML_TYPE_Q4_0_ROCMFP4_FAST, down) == (convert && !mixed), "down");
                check(ml.materialize_rocmfp4_as_f16(GGML_TYPE_Q4_0_ROCMFP4_FAST, dense) == bool(convert), "dense");
                if (mixed) {
                    check(llama_hrx_expert_admission_refusal(ml).empty(), "expert admission");
                    check(ml.packed_expert_device_ok(true, true, 1, 2, 2), "strict HRX");
                    check(!ml.packed_expert_device_ok(false, true, 1, 2, 2), "strict required");
                    check(!ml.packed_expert_device_ok(true, false, 1, 2, 2), "no CPU");
                    check(!ml.packed_expert_device_ok(true, true, 2, 2, 2), "no multi-device");
                    check(!ml.packed_expert_device_ok(true, true, 1, 1, 2), "no partial offload");
                }
            }
        }
    }
    for (bool input : {false, true}) {
        if (input) {
            fixture(path, true);
        }
        flag("GGML_HRX_STRICT", input ? "1" : "0");
        bool refused = false;
        try {
            llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_MMAP,
                                  false, false, false, nullptr, nullptr, 1);
        } catch (const std::runtime_error & error) {
            refused = std::string(error.what()).find(input ? "input scale" : "GGML_HRX_STRICT") != std::string::npos;
        }
        check(refused, "missing named refusal");
    }
    check_scale_plans(path);
    std::remove(path.c_str());
    std::puts("raw, F16, mixed, memory accounting and device checks passed");
}
