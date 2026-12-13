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

    // `weights_map` is built from the GGUF tensor infos in the loader's constructor; the tensors it holds carry the
    // type and shape and no data (the data is read later, in load_arch_tensors). That is what makes this a decision
    // "before the weights load" rather than a guess about one.
    for (const auto & entry : ml.weights_map) {
        const ggml_tensor * t = entry.second.tensor;
        if (t == nullptr || !ggml::hrx::tensor_is_routed_expert(entry.first.c_str())) {
            continue;
        }
        ++n_experts;
        if (ggml::hrx::mul_mat_id_placement_of(t->type, t->ne[0]) == ggml::hrx::mul_mat_id_placement::placeable) {
            continue;
        }
        if (n_refused == 0) {
            first_name = entry.first.c_str();
            first_type = t->type;
            first_ne0  = t->ne[0];
        }
        ++n_refused;
    }

    if (n_refused == 0) {
        return {};
    }
    return ggml::hrx::mul_mat_id_refusal_message(first_name, first_type, first_ne0, n_refused, n_experts);
}
