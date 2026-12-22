llama_add_compile_flags()

#
# libraries
#

# llama

file(GLOB LLAMA_MODELS_SOURCES "models/*.cpp")

set(LLAMA_CORE_SOURCES
    llama.cpp
    llama-adapter.cpp
    llama-arch.cpp
    llama-batch.cpp
    llama-chat.cpp
    llama-context.cpp
    llama-cparams.cpp
    llama-grammar.cpp
    llama-graph.cpp
    llama-hparams.cpp
    llama-hparams-loop.cpp
    llama-impl.cpp
    llama-io.cpp
    llama-kv-cache.cpp
    llama-kv-cache-iswa.cpp
    llama-kv-cache-dsa.cpp
    llama-kv-cache-dsa-iswa.cpp
    llama-kv-cache-msa.cpp
    llama-kv-cache-dsv4.cpp
    llama-memory.cpp
    llama-moe-cache.cpp
    llama-memory-hybrid.cpp
    llama-memory-hybrid-iswa.cpp
    llama-memory-hybrid-idx.cpp
    llama-memory-recurrent.cpp
    llama-mmap.cpp
    llama-moe-stream.cpp
    onebit-moe-predict.cpp
    llama-hrx-admission.cpp
    llama-ds4-compat.cpp
    llama-model-loader.cpp
    llama-model-saver.cpp
    llama-model.cpp
    llama-quant.cpp
    llama-sampler.cpp
    llama-vocab.cpp
    unicode-data.cpp
    unicode.cpp
)

add_library(llama
            ../include/llama.h
            ${LLAMA_CORE_SOURCES}
            llama-zha-dump.cpp
            llama-hadamard.cpp
            llama-kv-share.cpp
            llama-kv-zero.cpp
            unicode.h
            ${LLAMA_MODELS_SOURCES}
            )

set_target_properties(llama PROPERTIES
    VERSION ${LLAMA_VERSION_BASE}
    SOVERSION ${LLAMA_VERSION_MAJOR}
    MACHO_CURRENT_VERSION 0 # keep macOS linker from seeing oversized version number
    UNITY_BUILD ON
    UNITY_BUILD_BATCH_SIZE 16
)

# exclude non-model sources from unity build
set_source_files_properties(${LLAMA_CORE_SOURCES} ../include/llama.h unicode.h
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)

configure_file(llama-version.h.in ${CMAKE_CURRENT_BINARY_DIR}/llama-version.h @ONLY)

target_include_directories(llama PRIVATE . ${CMAKE_CURRENT_BINARY_DIR} ../ggml/src)
# The routed-expert admission (llama-hrx-admission.cpp) asks the same rule the HRX backend asks, and that rule has two
# forms: with the HIP add-on a Q2_0 expert GEMM is placeable and the 256-multiple contraction clause does not exist. The
# backend decides its form with this definition, so the loader has to be compiled with the same answer or it refuses a
# pack the device serves. Keep the two in step here rather than by convention.
if (GGML_HRX_HIP_ADDON_DIR)
    target_compile_definitions(llama PRIVATE GGML_HRX_HIP_ADDON)
endif()
target_include_directories(llama PUBLIC ../include)
target_compile_features   (llama PRIVATE cxx_std_17) # don't bump

find_package(Threads REQUIRED)
target_link_libraries(llama PUBLIC ggml PRIVATE Threads::Threads)
# CIRUPLE1 PLE sidecar reader (engine#3853): SHA-256 over every page it reads, JSON manifest.
target_link_libraries(llama PRIVATE vendor::hash vendor::nlohmann)

# 1bit: routed experts streamed from the model file (llama-moe-stream.h), Linux only (O_DIRECT,
# mlock); the streamed experts run on the CPU backend's vec_dot kernels. In DL builds
# ggml-cpu is a MODULE_LIBRARY (or, with GGML_CPU_ALL_VARIANTS, only per-variant modules exist)
# so it cannot be linked here: llama-moe-stream.cpp resolves the two CPU entry points through
# the loaded CPU backend's registry under GGML_BACKEND_DL.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND (TARGET ggml-cpu OR GGML_BACKEND_DL))
    target_sources(llama PRIVATE moe-expert-cache.cpp moe-gguf-index.cpp)
    target_compile_definitions(llama PRIVATE LLAMA_MOE_STREAM)
    if (TARGET ggml-cpu AND NOT GGML_BACKEND_DL)
        target_link_libraries(llama PRIVATE ggml-cpu)
    endif()
endif()

if (BUILD_SHARED_LIBS)
    set_target_properties(llama PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_compile_definitions(llama PRIVATE LLAMA_BUILD)
    target_compile_definitions(llama PUBLIC  LLAMA_SHARED)
endif()
