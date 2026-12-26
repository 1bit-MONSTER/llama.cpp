#include "llama-hrx-admission.h"

#include "llama-model-loader.h"

#include "ggml-hrx/mul-mat-id-admission.h"

#include <cstdlib>

bool llama_hrx_strict_requested() {
    // Same parse the backend uses for GGML_HRX_STRICT: set, non-empty, and not '0'. Keeping the rule identical matters
    // more than the code being shared -- the backend parses it in a HIP translation unit that a CPU build never compiles.
    const char * value = std::getenv("GGML_HRX_STRICT");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

std::string llama_hrx_expert_admission_refusal(const llama_model_loader & ml) {
    size_t n_experts = 0;
    size_t n_refused = 0;

    const char * first_name = nullptr;
    enum ggml_type first_type = GGML_TYPE_COUNT;
    int64_t first_ne0 = 0;
    auto first_placement = ggml::hrx::mul_mat_id_placement::placeable;

    // `weights_map` is built from the GGUF tensor infos in the loader's constructor; the tensors it holds carry the
    // type and shape and no data (the data is read later, in load_arch_tensors). That is what makes this a decision
    // "before the weights load" rather than a guess about one.
    for (const auto & entry : ml.weights_map) {
        const ggml_tensor * t = entry.second.tensor;
        if (t == nullptr || !ggml::hrx::tensor_is_routed_expert(entry.first.c_str())) {
            continue;
        }
        ++n_experts;
        const ggml_type type = ml.materialize_rocmfp4_as_f16(t->type, entry.first) ? GGML_TYPE_F16 : t->type;
        auto placement = ggml::hrx::mul_mat_id_placement_of(type, t->ne[0]);
        if (placement == ggml::hrx::mul_mat_id_placement::placeable && ggml::hrx::rocmfp4_expert_type(type)) {
            const std::string base = entry.first.substr(0, entry.first.size() - (sizeof(".weight") - 1));
            const auto scale = ml.weights_map.find(base + ".scale");
            if (ml.weights_map.count(base + ".input_scale") ||
                !ggml::hrx::rocmfp4_expert_supported(t, scale == ml.weights_map.end() ? nullptr : scale->second.tensor)) {
                placement = ggml::hrx::mul_mat_id_placement::rocmfp4_layout;
            }
        }
        // Conversion expands block scales. Gemma 4 also has a separate per-expert
        // down scale, bound by the FP32 epilogue of the scaled Loom kernel.
        if (placement == ggml::hrx::mul_mat_id_placement::placeable && type == GGML_TYPE_F16) {
            const std::string base = entry.first.substr(0, entry.first.size() - (sizeof(".weight") - 1));
            const auto scale = ml.weights_map.find(base + ".scale");
            if (!ggml::hrx::mul_mat_id_expert_shape(t->ne)) {
                placement = ggml::hrx::mul_mat_id_placement::f16_layout;
            } else if (ml.weights_map.count(base + ".input_scale") ||
                       (scale != ml.weights_map.end() &&
                        !ggml::hrx::mul_mat_id_expert_scale_supported(t->ne[2], scale->second.tensor))) {
                placement = ggml::hrx::mul_mat_id_placement::scaled_f16;
            }
        }
        if (placement == ggml::hrx::mul_mat_id_placement::placeable) {
            continue;
        }
        if (n_refused == 0) {
            first_placement = placement;
            first_name = entry.first.c_str();
            first_type = type;
            first_ne0  = t->ne[0];
        }
        ++n_refused;
    }

    if (n_refused == 0) {
        return {};
    }
    return ggml::hrx::mul_mat_id_refusal_message(first_name, first_type, first_ne0, n_refused, n_experts, first_placement);
}
