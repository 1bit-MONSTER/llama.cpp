#pragma once

#include "../dispatch-registry.h"
#include "dispatch-mul-mat-weight-format.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <utility>

namespace ggml::hrx {

namespace detail {

inline constexpr KernelCatalogRef kMulMatF32F32WmmaAmaxKernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_mul_mat_f32_f32_wmma_amax");

}  // namespace

// Fork #758 picks the dense BF16/F32 activation prescale from the maximum over a 32-token tile. The pre-kernel
// computes that maximum once per token tile so the GEMM workgroups along the output-channel dimension do not each
// re-read the 32xK tile. Low-token dot kernels and the fixed-window quantized/F16 paths do not read it.
inline bool common_mul_mat_amax_precomputed(CommonMulMatWeightFormat format, int64_t token_count, int64_t input_size) {
    const bool weight_prescaled = format == CommonMulMatWeightFormat::BF16 || format == CommonMulMatWeightFormat::F32;
    const bool lowtoken = token_count <= 5 && (input_size % 256 == 0);
    return weight_prescaled && !lowtoken;
}

// Returns the binding for the dense core's trailing `amax` buffer argument. When the pre-kernel is needed it appends
// that dispatch to dispatch_match.dispatches (before the caller appends the GEMM dispatch) and returns the transient
// buffer written by it. Otherwise it returns the activation binding as a harmless read-only dummy: the kernel does not
// read `amax` on the low-token or fixed-window routes.
inline DispatchBinding common_mul_mat_amax_prepare(const DispatchMatchContext & context,
                                                   CommonMulMatWeightFormat     format,
                                                   int64_t                      token_count,
                                                   int64_t                      input_size,
                                                   const DispatchBinding &      activation,
                                                   DispatchMatch &              dispatch_match) {
    if (!common_mul_mat_amax_precomputed(format, token_count, input_size)) {
        return activation;
    }
    const int64_t token_tiles = (token_count + 31) / 32;
    const size_t  amax_bytes  = static_cast<size_t>(token_tiles) * sizeof(float);
    const ValueId amax_value(context.next_plan_value.value +
                             static_cast<int32_t>(dispatch_match.transients.size()) +
                             static_cast<int32_t>(dispatch_match.completion_counter_requests.size()));
    dispatch_match.transients.push_back({ amax_value, "common.mul_mat.amax_tiles", amax_bytes, 256 });
    Dispatch pre;
    pre.kernel = make_kernel_specialization(detail::kMulMatF32F32WmmaAmaxKernel);
    pre.kernel.integer_parameters.emplace("token_count", token_count);
    pre.kernel.integer_parameters.emplace("input_size", input_size);
    pre.bindings.push_back(activation);
    pre.bindings.push_back({ amax_value, 0, amax_bytes });
    dispatch_match.dispatches.push_back(std::move(pre));
    return DispatchBinding{ amax_value, 0, amax_bytes };
}

}  // namespace ggml::hrx
