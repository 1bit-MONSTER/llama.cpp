find_package(Threads REQUIRED)

llama_add_compile_flags()

get_filename_component(LLAMA_SOURCE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

# Optional args:
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build source)
    set(options)
    set(oneValueArgs)
    set(multiValueArgs LINK)
    cmake_parse_arguments(LLAMA_BUILD "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_BUILD_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_BUILD_LINK)
        set(LLAMA_BUILD_LINK llama-common)
    endif()

    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_BUILD_LINK})
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
endfunction()

function(llama_test target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    set(TEST_TARGET ${target})

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

function(llama_test_cmd target)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_NAME ${LLAMA_TEST_NAME})
    else()
        set(TEST_NAME ${target})
    endif()

    add_test(
        NAME ${TEST_NAME}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND ${target}
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_NAME} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# Builds and runs a test source file.
# Optional args:
# - NAME: name of the executable & test target (defaults to the source file name without extension)
# - LABEL: label for the test (defaults to main)
# - ARGS: arguments to pass to the test executable
# - WORKING_DIRECTORY
# - LINK: libraries to link against (defaults to llama-common, which also brings llama)
function(llama_build_and_test source)
    include(CMakeParseArguments)
    set(options)
    set(oneValueArgs NAME LABEL WORKING_DIRECTORY)
    set(multiValueArgs ARGS LINK)
    cmake_parse_arguments(LLAMA_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    set(TEST_SOURCES ${source} ${LLAMA_TEST_UNPARSED_ARGUMENTS})

    if (NOT LLAMA_TEST_LINK)
        set(LLAMA_TEST_LINK llama-common)
    endif()

    if (NOT DEFINED LLAMA_TEST_LABEL)
        set(LLAMA_TEST_LABEL "main")
    endif()
    if (NOT DEFINED LLAMA_TEST_WORKING_DIRECTORY)
        set(LLAMA_TEST_WORKING_DIRECTORY .)
    endif()
    if (DEFINED LLAMA_TEST_NAME)
        set(TEST_TARGET ${LLAMA_TEST_NAME})
    else()
        get_filename_component(TEST_TARGET ${source} NAME_WE)
    endif()

    add_executable(${TEST_TARGET} ${TEST_SOURCES})
    target_compile_features(${TEST_TARGET} PRIVATE cxx_std_17)
    if (LLAMA_TESTS_INSTALL)
        install(TARGETS ${TEST_TARGET} RUNTIME)
    endif()
    target_link_libraries(${TEST_TARGET} PRIVATE ${LLAMA_TEST_LINK})

    add_test(
        NAME ${TEST_TARGET}
        WORKING_DIRECTORY ${LLAMA_TEST_WORKING_DIRECTORY}
        COMMAND $<TARGET_FILE:${TEST_TARGET}>
        ${LLAMA_TEST_ARGS})

    set_property(TEST ${TEST_TARGET} PROPERTY LABELS ${LLAMA_TEST_LABEL})
endfunction()

# build test-tokenizer-0 target once and add many tests
llama_build(test-tokenizer-0.cpp)

llama_test(test-tokenizer-0 NAME test-tokenizer-0-bert-bge        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-bert-bge.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-command-r       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-command-r.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-coder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-coder.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-deepseek-llm    LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-deepseek-llm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-falcon          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gemma-4         LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gemma-4.gguf --check-decode)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mmbert          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mmbert.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-gpt-2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-bpe       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-llama-spm       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-mpt             LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-phi-3           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-phi-3.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen2           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen2.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen35          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen35.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-qwen4           LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-qwen4.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-refact          LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
llama_test(test-tokenizer-0 NAME test-tokenizer-0-starcoder       LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

# engine#2433 regression arm: one llama-server request with MTP drafting, CPU only; needs ONEBIT_MTP_TEST_MODEL
# (a GGUF with its own MTP head), else it reports SKIP (77)
if (NOT WIN32 AND LLAMA_BUILD_SERVER)
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-mtp-one-request.sh
        NAME test-mtp-one-request
        LABEL behavior
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
    )
    # CI leaves ONEBIT_MTP_TEST_MODEL unset, so the row is SKIP there. TIMEOUT must exceed the script's own worst
    # case (health 200 x 5 s + the 600 s request = ~1600 s), or a slow load is cut off before its exit code prints
    set_tests_properties(test-mtp-one-request PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)

    # engine#3926 regression arm: a vision request with --mmproj while MTP drafting is on, and a text request after
    # it. Needs ONEBIT_Q4_MODEL (a GGUF with its own MTP head) and ONEBIT_Q4_MMPROJ; else SKIP (77), which is CI.
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-mtp-mmproj-3926.sh
        NAME test-mtp-mmproj-3926
        LABEL behavior
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
    )
    # worst case is health 200 x 3 s + the 900 s vision request + the 600 s text request, plus loading a large GGUF
    set_tests_properties(test-mtp-mmproj-3926 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 2400)

    # llama.cpp#391: the fast greedy path's log line is the only observable of whether the optimisation was TAKEN.
    # A round of review pointed out that the line had no consumer, which is the same defect one level up from the
    # regression it exists to catch; this row is the consumer. Needs a small GGUF (CPU only), else SKIP (77).
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-fast-greedy-log.sh
        NAME test-fast-greedy-log
        LABEL behavior
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
    )
    set_tests_properties(test-fast-greedy-log PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

if (NOT WIN32)
    # hy_v4_flash (ggml-org#32960): the fixture is written by gguf-py in seconds and the row is CPU-only, so
    # it runs wherever llama-cli is built. A missing binary or fixture exits 77, which ctest reports as SKIP.
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-hy-v4-flash-load.sh
        NAME test-hy-v4-flash-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli
    )
    set_tests_properties(test-hy-v4-flash-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # the gemma4 surface this branch carries: a published vocab file must parse as gemma4, nothing to decode
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-gemma4-load.sh
        NAME test-gemma4-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli
    )
    set_tests_properties(test-gemma4-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

    # a MODEL_TENSORS row that names an enum with no BPE string makes get_tensor_name_map() raise, so the
    # file cannot be converted at all. Needs a llama.cpp checkout to compare against; SKIPs (77) without one.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
        llama_test_cmd(
            ${Python3_EXECUTABLE}
            NAME test-vocab-kv-drift
            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-vocab-kv-drift.py
        )
        set_tests_properties(test-vocab-kv-drift PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

        # engine#4148: GPT2's attention-mask buffers are skipped, not emitted. The test builds a tiny
        # checkpoint and runs convert_hf_to_gguf.py; torch/transformers are optional (exit 77).
        llama_test_cmd(
            ${Python3_EXECUTABLE}
            NAME test-gpt2-convert
            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-gpt2-convert.py
        )
        set_tests_properties(test-gpt2-convert PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

        # Jina reranker: bert.pooler.dense is kept for jina-bert-v2 rerankers and the rank graph applies
        # pooler dense + tanh on CLS before the classifier (falling back when the tensor is absent).
        # Builds a tiny synthetic checkpoint, converts it in-process, and drives llama-server /v1/rerank.
        llama_test_cmd(
            ${Python3_EXECUTABLE}
            NAME test-jina-reranker-pooler
            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-jina-reranker-pooler.py
                 ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-server
        )
        set_tests_properties(test-jina-reranker-pooler PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    endif()

    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-tokenizers-repo.sh
        NAME test-tokenizers-ggml-vocabs
        LABEL behavior
        WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
        ARGS https://huggingface.co/ggml-org-dev/vocabs ${PROJECT_SOURCE_DIR}/models/ggml-vocabs
    )
endif()

if (NOT WIN32)
    # ricursive (Ripple): the fixture is written by gguf-py in a few seconds and is CPU-only,
    # so the row runs in CI; it reports 77 when llama-cli, the fixture or a model is absent
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-ricursive-load.sh
        NAME test-ricursive-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli
    )
    set_tests_properties(test-ricursive-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # xing4_0 (Xing4.0-29B-A4B): same shape as the ricursive row - gguf-py fixture, CPU only, 77 on skip
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-xing4-0-load.sh
        NAME test-xing4-0-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli
    )
    set_tests_properties(test-xing4-0-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # clover_moe (Clover): same shape as the ricursive row - gguf-py fixture, CPU only, 77 on skip
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-clover-moe-load.sh
        NAME test-clover-moe-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli
    )
    set_tests_properties(test-clover-moe-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # kimi_k31 (Kimi-K3.1): no downloadable checkpoint exists (2.8T params), so the fixture comes
    # from test-llama-archs -o; CPU only, 77 on skip
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-kimi-k31-load.sh
        NAME test-kimi-k31-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/test-llama-archs
    )
    set_tests_properties(test-kimi-k31-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # mistral-large4 (Mistral Large 4, 1T-A52B): no holdable checkpoint, so the fixture comes from
    # test-llama-archs -o; CPU only, 77 on skip
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-mistral-large4-load.sh
        NAME test-mistral-large4-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/test-llama-archs
    )
    set_tests_properties(test-mistral-large4-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # zaya1 (Zaya1 8B, Zyphra): every published pack is arch "zaya", so the fixture comes from
    # test-llama-archs -o; CPU only, 77 on skip
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-zaya1-load.sh
        NAME test-zaya1-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/test-llama-archs
    )
    set_tests_properties(test-zaya1-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # limite (ggml-org#29433): the fixture comes from test-llama-archs -o, and unlike most backports a
    # real published pack declares arch "limite" (mradermacher/limite-1b-violetto-GGUF), so the row can
    # be pointed at one with LIMITE_MODELS. CPU-only, 3 s.
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-limite-load.sh
        NAME test-limite-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/test-llama-archs
    )
    set_tests_properties(test-limite-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # metis16 (ggml-org#31134): fixture from test-llama-archs -o; real Lernex/Metis-1.6-Praxis packs
    # exist, so the row can be pointed at one with METIS16_MODELS. CPU-only, 2 s.
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-metis16-load.sh
        NAME test-metis16-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/test-llama-archs
    )
    set_tests_properties(test-metis16-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)

    # ouro (ggml-org#29823): a looped model, so the fixture shares 24 physical layers across 4 loops;
    # real ByteDance Ouro-1.4B packs exist and can be passed with OURO_MODELS. CPU-only, 2 s.
    llama_test_cmd(
        ${CMAKE_CURRENT_SOURCE_DIR}/test-ouro-load.sh
        NAME test-ouro-load
        ARGS ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-cli ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/test-llama-archs
    )
    set_tests_properties(test-ouro-load PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

if (LLAMA_LLGUIDANCE)
    llama_build_and_test(test-grammar-llguidance.cpp  LABEL "main behavior"  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf)
endif ()

# llama_context state tests: KV and recurrent state save, load, copy, rollback
set(LLAMA_CONTEXT_TEST_SRC
    test-llama-context.cpp
    llama-context/cases-kv.cpp
    llama-context/cases-rs.cpp
    llama-context/test-case.cpp
    llama-context/test-log.cpp
    llama-context/test-runner.cpp
    llama-context/test-util.cpp
)
llama_build(${LLAMA_CONTEXT_TEST_SRC})
llama_build_and_test(test-speculative-width.cpp)   # engine#4036 draft width
llama_build_and_test(test-sched-unplaced.cpp  LINK ggml)   # BACKLOG 12-11: name the node no backend can place
llama_build_and_test(test-rms-eps-loaded.cpp)   # BACKLOG 12-12: the GGUF's RMS eps reaches every RMS_NORM (qwen2vl built eps 0)
llama_build_and_test(test-vocab-eog.cpp)   # BACKLOG 12-23: tokenizer.ggml.eog_token_ids + FLINT <|developer|> EOG
llama_build_and_test(test-ds4-compat.cpp)   # engine#3849: ds4-format glm5-next GGUF names -> convert_hf_to_gguf layout
llama_build_and_test(test-backend-tensor-get-abort.cpp  LINK ggml)   # BACKLOG 12-11: name the tensor an OOB read was on

if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # these tests are disabled on Windows because they use internal functions not exported with LLAMA_API (when building with shared libraries)
    llama_build_and_test(test-kv-zero.cpp)
    target_include_directories(test-kv-zero PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-speculative-clip.cpp  LABEL "main behavior")  # engine#3613/#3627
    llama_build_and_test(test-unicode.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-sampling-fast-greedy.cpp LABEL behavior)
    llama_build_and_test(test-reasoning-budget.cpp  LABEL behavior)
    llama_build_and_test(test-onebit-mtp-budget.cpp LABEL behavior) # engine #2433
    llama_build_and_test(test-grammar-parser.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-grammar-integration.cpp  LABEL behavior)
    llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
    llama_build_and_test(test-kv-cache.cpp LABEL behavior)
    target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-chat PRIVATE server-context)
    llama_build_and_test(test-server-component.cpp  LABEL behavior)
    target_include_directories(test-server-component PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-component PRIVATE server-context)

    # engine#3948: two instances in one process, stopping one must not stop the other. Needs the whole server,
    # not just server-context, because the stop path lives in the instance/router run functions.
    llama_build_and_test(test-server-instances.cpp  LABEL behavior  LINK llama-server-impl)
    target_include_directories(test-server-instances PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
    target_link_libraries(test-server-instances PRIVATE llama-server-impl)
    if (WIN32)
        target_link_libraries(test-server-instances PRIVATE ws2_32)
    endif()
    llama_build_and_test(test-json-schema-to-grammar.cpp  LABEL behavior)

    if (NOT GGML_BACKEND_DL)
        llama_build(test-quantize-stats.cpp)
    endif()

    llama_build(test-gbnf-validator.cpp LINK llama)

    # build test-tokenizer-1-bpe target once and add many tests
    llama_build(test-tokenizer-1-bpe.cpp)

    # TODO: disabled due to slowness
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-aquila     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-aquila.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-falcon     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-falcon.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-2      LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-2.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-gpt-neox   LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-gpt-neox.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-llama-bpe  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-bpe.gguf --ignore-merges)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-mpt        LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-mpt.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-refact     LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-refact.gguf)
    #llama_test(test-tokenizer-1-bpe NAME test-tokenizer-1-starcoder  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-starcoder.gguf)

    # build test-tokenizer-1-spm target once and add many tests
    llama_build(test-tokenizer-1-spm.cpp)

    llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-llama-spm  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-llama-spm.gguf)
    #llama_test(test-tokenizer-1-spm  NAME test-tokenizer-1-baichuan  LABEL behavior  ARGS ${PROJECT_SOURCE_DIR}/models/ggml-vocab-baichuan.gguf)

    # llama_build_and_test(test-double-float.cpp) # SLOW

    llama_build_and_test(test-llama-archs.cpp)
    if (TARGET ggml-hrx)
        # Keep the randomized run above. At this seed F16 router operands swap
        # Clover's second expert at token 21 and fail the unchanged CPU NMSE check.
        llama_test(test-llama-archs NAME test-hrx-clover-router LABEL "hrx"
            ARGS --inline -b HRX0 -a clover_moe -s 130628637 -d 0.1)
        set_tests_properties(test-hrx-clover-router PROPERTIES
            FAIL_REGULAR_EXPRESSION "test skipped: no device available;no tests executed;no HRX dispatch registry;SKIP")
    endif()
    # the no-device arm for test-llama-archs' parent-side classification: a child that prints the registry message
    # AND exits non-zero must count as a failure, not a skip (BACKLOG 12-12, cl-review, follow-up to fork#636)
    llama_build_and_test(test-llama-archs-classify.cpp)

    llama_build_and_test(test-lora-inplace.cpp)
    target_include_directories(test-lora-inplace PRIVATE ${PROJECT_SOURCE_DIR}/src)

    set(MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models/")
    file(MAKE_DIRECTORY "${MODEL_DIR}")

    llama_test(
        test-llama-archs
        NAME test-generate-models
        LABEL main
        ARGS -o "${MODEL_DIR}"
    )
    set_tests_properties(test-generate-models PROPERTIES
        FIXTURES_SETUP generate-models
    )

    # a tensor split over a single non-CPU device is refused with a reason instead of aborting later in
    # ggml-backend.cpp; a layer split over the same device still works (BACKLOG 12-13, cl-review)
    llama_build_and_test(test-split-tensor-single-device.cpp ARGS -m "${MODEL_DIR}/llama-dense.gguf")
    set_tests_properties(test-split-tensor-single-device PROPERTIES FIXTURES_REQUIRED generate-models
        SKIP_RETURN_CODE 77 TIMEOUT 600)  # 77 = no non-CPU device to test the split on

    # engine#3853: qwen4exp graph inputs that set_input() writes even when no op reads them
    # (--ple-sidecar rows, MTP-context kpool inputs) must be allocated by the scheduler
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
        llama_test_cmd(
            ${Python3_EXECUTABLE}
            NAME test-qwen4exp-ple-mtp
            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-qwen4exp-ple-mtp.py
                 ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-server
                 ${MODEL_DIR}/qwen4exp-moe.gguf
                 ${PROJECT_SOURCE_DIR}/gguf-py
        )
        set_tests_properties(test-qwen4exp-ple-mtp PROPERTIES
            FIXTURES_REQUIRED generate-models SKIP_RETURN_CODE 77 TIMEOUT 600)
        llama_test_cmd(
            ${Python3_EXECUTABLE}
            NAME test-qwen4exp-c1-load
            ARGS ${CMAKE_CURRENT_SOURCE_DIR}/test-qwen4exp-c1-load.py
                 ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/llama-server
                 ${MODEL_DIR}/qwen4exp-moe.gguf
                 ${PROJECT_SOURCE_DIR}/gguf-py
        )
        set_tests_properties(test-qwen4exp-c1-load PROPERTIES
            FIXTURES_REQUIRED generate-models SKIP_RETURN_CODE 77 TIMEOUT 600)
    endif()

endif()

# test-llama-archs is built in the NOT WIN32 OR NOT BUILD_SHARED_LIBS block above
if (GGML_CPU AND (NOT WIN32 OR NOT BUILD_SHARED_LIBS))
    llama_build(test-fp8.cpp)
    set(FP8_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8")
    file(MAKE_DIRECTORY "${FP8_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-models LABEL "main behavior backend"
        ARGS -a llama -s 1 -o "${FP8_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-models PROPERTIES FIXTURES_SETUP fp8-models)
    llama_test(test-fp8 NAME test-fp8-requantize LABEL "main behavior backend"
        ARGS --models "${FP8_MODEL_DIR}")
    set(FP8_KV_MODEL_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-models-fp8-kv")
    file(MAKE_DIRECTORY "${FP8_KV_MODEL_DIR}")
    llama_test(test-llama-archs NAME test-generate-fp8-kv-models LABEL "main behavior backend"
        ARGS -a "^(llama|gemma3)$" -s 1 -o "${FP8_KV_MODEL_DIR}")
    set_tests_properties(test-generate-fp8-kv-models PROPERTIES FIXTURES_SETUP fp8-kv-models)
    llama_test(test-fp8 NAME test-fp8-kv LABEL "main behavior backend"
        ARGS --models "${FP8_KV_MODEL_DIR}" --kv)
    set_tests_properties(test-fp8-requantize PROPERTIES FIXTURES_REQUIRED fp8-models)
    set_tests_properties(test-fp8-kv PROPERTIES FIXTURES_REQUIRED fp8-kv-models)
endif()


# test-llama-archs is built only in the NOT WIN32 OR NOT BUILD_SHARED_LIBS block above, so the
# speculative target generation and its dependent test must be guarded the same way (BACKLOG 365,
# cl-review 12-18: Windows shared builds failed configure with 'No target "test-llama-archs"').
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    # Target model for test-speculative-rejection-sampling
    set(SPEC_TARGET_DIR "${CMAKE_CURRENT_BINARY_DIR}/test-speculative-models/target")
    file(MAKE_DIRECTORY "${SPEC_TARGET_DIR}")
    llama_test(
        test-llama-archs
        NAME test-generate-speculative-target
        LABEL main
        ARGS -a llama -s 999 -o "${SPEC_TARGET_DIR}"
    )
    set_tests_properties(
        test-generate-speculative-target
        PROPERTIES FIXTURES_SETUP speculative-model
    )

    # To avoid recreating the model use the fixture exclude any option:
    # -FA "^speculative-model$"
    llama_build_and_test(test-speculative-rejection-sampling.cpp ARGS
        -m "${SPEC_TARGET_DIR}/llama-dense.gguf")
    set_tests_properties(test-speculative-rejection-sampling PROPERTIES FIXTURES_REQUIRED speculative-model)
endif()

# Test context state handling across all architectures, using the generated dummy models. The dummy models come
# from test-generate-models (test-llama-archs), which is built only in the NOT WIN32 OR NOT BUILD_SHARED_LIBS block
# above, and MODEL_DIR is set there too: on Windows shared builds this row registered with an empty --models
# argument ("--models requires a directory argument"). The downloaded-model row test-llama-context-model still runs
# on every platform.
if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
    llama_test(
        test-llama-context
        LABEL "main behavior backend"
        ARGS --models "${MODEL_DIR}"
    )
    # abort on graph reallocations that the initial reserve should have covered
    set_tests_properties(test-llama-context PROPERTIES
        FIXTURES_REQUIRED generate-models
        ENVIRONMENT "GGML_SCHED_DEBUG_REALLOC=1"
    )
endif()

llama_build(test-fusion.cpp)

llama_build_and_test(test-chat-peg-parser.cpp peg-parser/simple-tokenize.cpp  LABEL behavior)
llama_build_and_test(test-jinja.cpp  LABEL behavior)
target_compile_definitions(test-jinja PRIVATE LLAMA_SOURCE_ROOT="${LLAMA_SOURCE_ROOT}")
llama_test(test-jinja  NAME test-jinja-py  ARGS -py  LABEL "python behavior")
llama_test_cmd(python3
    NAME test-conversion-fp8
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_conversion_fp8.py -v
)
llama_test_cmd(python3
    NAME test-kv-cache-scales
    LABEL "python behavior"
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    ARGS -m unittest discover -s tests -p test_kv_cache_scales.py -v
)
llama_build_and_test(test-json-schema.cpp  LABEL behavior)
llama_build_and_test(test-chat-auto-parser.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
llama_build_and_test(test-chat-template.cpp  LABEL behavior)
llama_build_and_test(test-laguna-default-thinking.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
# debug tool for chat template differential analysis (not registered as a test, run it manually)
llama_build(test-chat-analysis.cpp)
llama_build_and_test(test-log.cpp  LABEL behavior)
llama_build_and_test(test-log-thread.cpp  LABEL behavior  LINK llama)
llama_build_and_test(
    test-peg-parser.cpp
    peg-parser/simple-tokenize.cpp
    peg-parser/test-basic.cpp
    peg-parser/test-gbnf-generation.cpp
    peg-parser/test-json-parser.cpp
    peg-parser/test-python-dict-parser.cpp
    peg-parser/test-unicode.cpp
    peg-parser/tests.h
    LABEL behavior
)

if (NOT ${CMAKE_SYSTEM_PROCESSOR} MATCHES "s390x")
    set(MODEL_NAME "stories15M-q4_0.gguf")
    set(MODEL_HASH "SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739")
else()
    set(MODEL_NAME "stories15M-be.Q4_0.gguf")
    set(MODEL_HASH "SHA256=9aec857937849d976f30397e97eb1cabb53eb9dcb1ce4611ba8247fb5f44c65d")
endif()
set(MODEL_DEST "${CMAKE_BINARY_DIR}/${MODEL_NAME}")

add_test(NAME test-download-model COMMAND ${CMAKE_COMMAND}
    -DREPO=ggml-org-dev/stories15M
    -DDEST=${MODEL_DEST}
    -DNAME=${MODEL_NAME}
    -DHASH=${MODEL_HASH}
    -P ${PROJECT_SOURCE_DIR}/cmake/download-models.cmake
)
set_tests_properties(test-download-model PROPERTIES FIXTURES_SETUP test-download-model)

# the context state cases against a real model, the sweep above uses the generated dummy ones
llama_test(test-llama-context  NAME test-llama-context-model  LABEL "model behavior backend"  ARGS -m "${MODEL_DEST}")
set_tests_properties(test-llama-context-model PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-thread-safety.cpp  LABEL "main backend"  ARGS -m "${MODEL_DEST}" -ngl 99 -p "The meaning of life is" -n 128 -c 256 -ub 32 -np 4 -t 2)
set_tests_properties(test-thread-safety PROPERTIES FIXTURES_REQUIRED test-download-model)

llama_build_and_test(test-arg-parser.cpp  LABEL behavior)
# engine#3590: a --device none run must not initialise HRX or open /dev/kfd /dev/dri (our test)
llama_build_and_test(test-hrx-no-device.cpp LABEL behavior)
llama_build_and_test(test-quantize-target.cpp  LABEL "main behavior backend"  LINK llama)
llama_build_and_test(test-model-resolution.cpp  LABEL behavior)
# the test serves its repos from an httplib server, and the library links it privately
target_link_libraries(test-model-resolution PRIVATE cpp-httplib)

if (NOT LLAMA_SANITIZE_ADDRESS AND NOT GGML_SCHED_NO_REALLOC)
  # TODO: repair known memory leaks
  llama_build_and_test(test-opt.cpp  LABEL "main behavior backend"  LINK ggml)
endif()
if (GGML_METAL AND NOT GGML_BACKEND_DL)
    # calls the Metal backend's graph optimizer and fusion table directly
    llama_build_and_test(test-metal-graph-optimize.cpp  LABEL "main behavior backend"  LINK ggml ggml-metal)
    target_include_directories(test-metal-graph-optimize PRIVATE ${PROJECT_SOURCE_DIR}/ggml/src ${PROJECT_SOURCE_DIR}/ggml/src/ggml-metal)
endif()

llama_build(test-backend-ops.cpp LINK ggml Threads::Threads)
llama_test(test-backend-ops NAME test-backend-ops-selftest ARGS --selftest)

# 1bit MoE streaming host policy + GGUF expert index (CPU only, no model, no device)
llama_build(test-onebit-moe-predict.cpp)
target_include_directories(test-onebit-moe-predict PRIVATE ${PROJECT_SOURCE_DIR}/src)
if (WIN32 AND BUILD_SHARED_LIBS)
    # Windows shared builds export only LLAMA_API symbols; this host-side policy test calls
    # internal onebit::moe functions directly, so compile the implementation into the test.
    target_sources(test-onebit-moe-predict PRIVATE ../src/onebit-moe-predict.cpp)
endif()
llama_test(test-onebit-moe-predict)
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(test-moe-gguf-index test-moe-gguf-index.cpp ../src/moe-gguf-index.cpp)
    target_include_directories(test-moe-gguf-index PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test-moe-gguf-index COMMAND test-moe-gguf-index)
    add_executable(test-moe-expert-cache test-moe-expert-cache.cpp ../src/moe-gguf-index.cpp ../src/moe-expert-cache.cpp)
    target_include_directories(test-moe-expert-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
    add_test(NAME test-moe-expert-cache COMMAND test-moe-expert-cache)
    # With GGML_BACKEND_DL, ggml-cpu is a MODULE_LIBRARY and cannot be linked into the test
    # (nor exists as `ggml-cpu` with GGML_CPU_ALL_VARIANTS); the host layer test runs in the
    # linked-backend build, where its CPU vec_dot reference lives in ggml-cpu.
    if (NOT GGML_BACKEND_DL)
        llama_build(test-moe-stream-layer.cpp)
        target_include_directories(test-moe-stream-layer PRIVATE ${PROJECT_SOURCE_DIR}/src)
        target_link_libraries(test-moe-stream-layer PRIVATE ggml-cpu)
        llama_test(test-moe-stream-layer)
    endif()
endif()

# engine#3847: GGML_CPU_BF16_ACT_F32 -- BF16 MUL_MAT / MUL_MAT_ID on F32 activations (CPU)
llama_build(test-cpu-bf16-f32-act.cpp LINK ggml)
llama_test(test-cpu-bf16-f32-act NAME test-cpu-bf16-f32-act)

llama_build_and_test(test-backend-tensor.cpp LINK ggml)
llama_build_and_test(test-sleep.cpp LINK ggml)
llama_build_and_test(test-backend-sched.cpp LINK ggml)

if (BUILD_SHARED_LIBS)
    llama_build_and_test(test-llama-mmap.cpp ${PROJECT_SOURCE_DIR}/src/llama-impl.cpp ${PROJECT_SOURCE_DIR}/src/llama-mmap.cpp LABEL behavior)
    target_compile_definitions(test-llama-mmap PRIVATE LLAMA_BUILD)
else()
    llama_build_and_test(test-llama-mmap.cpp LABEL behavior)
endif()

llama_build_and_test(test-tiled-mulmat.cpp  LABEL "main behavior backend"  LINK ggml)
llama_build_and_test(test-model-load-cancel.cpp LABEL "model behavior")
llama_build_and_test(test-autorelease.cpp       LABEL "model behavior")
llama_build_and_test(test-backend-sampler.cpp   LABEL "model behavior backend")

if (APPLE)
    llama_build(test-rset-release.cpp)
    llama_build_and_test(test-host-buffer-release.cpp LINK ggml)
endif()

if (NOT GGML_BACKEND_DL AND GGML_CPU)
    # these tests use the backends directly and cannot be built with dynamic loading
    llama_build_and_test(test-barrier.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-quantize-fns.cpp  LABEL "main behavior"  LINK ggml)
    llama_build_and_test(test-cpu-repack-strided.cpp  LABEL "main behavior backend"  LINK ggml)  # engine#3531
    llama_build_and_test(test-quantize-perf.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-rope.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-col2im-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-conv-1d.cpp  LABEL "main behavior backend"  LINK ggml)
    llama_build_and_test(test-gelu-quick.cpp  LABEL "main behavior backend"  LINK ggml)
endif()

# libmtmd
llama_build_and_test(test-mtmd-c-api.c  LABEL behavior  LINK mtmd)

llama_build_and_test(test-mtmd-impl.cpp  LABEL behavior  LINK mtmd llama-common)
target_compile_definitions(test-mtmd-impl PRIVATE LLAMA_SOURCE_ROOT="${LLAMA_SOURCE_ROOT}")

# GGUF model data fetcher library for tests that need real model metadata
# Only compile when cpp-httplib has SSL support (CPPHTTPLIB_OPENSSL_SUPPORT)
if (TARGET cpp-httplib)
    get_target_property(_cpp_httplib_defs cpp-httplib INTERFACE_COMPILE_DEFINITIONS)
    if (_cpp_httplib_defs MATCHES "CPPHTTPLIB_OPENSSL_SUPPORT")
        add_library(gguf-model-data STATIC gguf-model-data.cpp)
        target_link_libraries(gguf-model-data PRIVATE llama-common cpp-httplib)
        target_include_directories(gguf-model-data PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

        add_executable(test-gguf-model-data test-gguf-model-data.cpp)
        target_link_libraries(test-gguf-model-data PRIVATE gguf-model-data llama-common)
        llama_test(test-gguf-model-data  LABEL "model behavior")

        # test-quant-type-selection requires gguf-model-data for remote model metadata
        llama_build_and_test(test-quant-type-selection.cpp  LABEL "model behavior"  LINK llama)
        target_link_libraries(test-quant-type-selection PRIVATE gguf-model-data)
        target_compile_definitions(test-quant-type-selection PRIVATE
            SNAPSHOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/snapshots")
    endif()
endif()

# dummy executable - not installed
get_filename_component(TEST_TARGET test-c.c NAME_WE)
add_executable(${TEST_TARGET} test-c.c)
target_link_libraries(${TEST_TARGET} PRIVATE llama)

if (NOT LLAMA_USE_SYSTEM_GGML)
    # Needs non-public ggml-impl.h
    llama_build_and_test(test-gguf.cpp  LABEL behavior  LINK ggml)

    # Needs non-public ggml{,-backend}-impl.h
    llama_build_and_test(test-alloc.cpp  LABEL "behavior backend"  LINK ggml)
endif()

llama_build(test-export-graph-ops.cpp)
# BACKLOG pi-catalog 12-13 14:00 / CORRECTED 14:37: a Q2_0 expert pack loaded 63 GB, printed `model loaded`, then aborted the
# process on the first decode ("... is not placed on HRX", ggml_abort in ggml_backend_sched_alloc_graph). The decision the
# scheduler makes is the same one; it only has to be made from metadata, before the weights load. Metadata-only GGUFs, no
# device, so this builds and runs in a CPU-only tree -- the header it exercises carries no HIP.
add_executable(test-hrx-mmid-admission test-hrx-mmid-admission.cpp)
target_include_directories(test-hrx-mmid-admission PRIVATE ../ggml/include ../ggml/src . ../src)
target_link_libraries(test-hrx-mmid-admission PRIVATE llama ggml)
if (GGML_HRX_HIP_ADDON_DIR)
    target_compile_definitions(test-hrx-mmid-admission PRIVATE GGML_HRX_HIP_ADDON)
endif()
add_test(NAME test-hrx-mmid-admission COMMAND test-hrx-mmid-admission)
# fork #673 review (12-17, cl-qkern): a GGML_BACKEND_DL=ON build -- the release shape -- loads ggml-hrx as a MODULE,
# so libllama must not reference a symbol only the module defines (libllama linked against
# ggml::hrx::hrx_hip_addon_has_iq2s() only at link time: "undefined reference" in the DL+add-on tree).
if (GGML_BACKEND_DL AND TARGET llama AND GGML_HRX_HIP_ADDON_DIR)
    add_test(NAME hrx_dl_llama_link COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/hrx_dl_llama_link_test.sh $<TARGET_FILE:llama>)
    set_tests_properties(hrx_dl_llama_link PROPERTIES SKIP_RETURN_CODE 77)
endif()

if (TARGET gguf-model-data)
    target_link_libraries(test-export-graph-ops PRIVATE gguf-model-data)
    target_compile_definitions(test-export-graph-ops PRIVATE LLAMA_HF_FETCH)
endif()

# the stall-aware /health decision: pure, no server and no model
add_executable(test-server-health test-server-health.cpp ../tools/server/server-health.cpp ../tools/server/server-device-lost.cpp)
target_link_libraries(test-server-health PRIVATE ggml)
target_include_directories(test-server-health PRIVATE ../tools/server)
add_test(NAME test-server-health COMMAND test-server-health)

# engine#2912: a device case that cannot see a device must not answer success. The caller runs one case to test a
# hypothesis and reads the exit code; on 2026-11-20 three device cases came back rc 0 in one second inside a held
# gpu-hold ticket, because another tenant was initialising into the GPU. The runner answers 77 now (the same "skipped"
# the engine's ctest rows use), and this row is the arm: no device, no model, ~0 s, and it fails on the old behaviour.
add_executable(test-testing-suite-skip test-testing-suite-skip.cpp)
add_test(NAME test-testing-suite-skip COMMAND test-testing-suite-skip)

# engine#4094: a llama-cli run that failed a turn must not exit 0. The CLI printed "Exiting..." and returned 0 whatever
# the server reported, so a graph whose kernels all failed to prepare ("failed to prepare command N kind=Kernel", then
# "Compute error", "[ Prompt: 0.0 t/s | Generation: 0.0 t/s ]") still looked like a clean run to anything reading $?.
# Pure: exit-code semantics only -- no server, no model, no device.
add_executable(test-cli-exit-status test-cli-exit-status.cpp)
target_include_directories(test-cli-exit-status PRIVATE ../tools/cli)
add_test(NAME test-cli-exit-status COMMAND test-cli-exit-status)

# engine#4091: WHICH kernel-load failure, with the kernel key still withheld. A closed code publisher (measured on
# strixhalo: `DEADLINE_EXCEEDED; [compute code publisher is closed]`, hrx-system code_queue.c:371) is a latch -- every
# later kernel fails to load too, so the 69/910 `failed to prepare command` lines that follow are one fact. Pure: the
# classifier over captured strings, no device.
llama_build_and_test(test-hrx-load-failure-class.cpp LABEL behavior)
target_include_directories(test-hrx-load-failure-class PRIVATE ../ggml/src/ggml-hrx ../ggml/src)


# engine#3853: the CIRUPLE1 PLE sidecar reader. Built on a fixture it writes itself, so it needs no
# model and no GPU; ONEBIT_PLE_SIDECAR=<dir> additionally opens a published sidecar on the box.
# engine#3873 row G6: ROCmFP4/ROCmFPX (ggml types 100/101) CPU reference dequant, bit-exact against
# the publisher's own decoder on a real tensor slice embedded in tests/rocmfp4_fixture.h.
# engine#3853 row G5: C1_G16 (ggml types 45/46) row decode against the publisher's arithmetic, on a
# real tensor slice embedded in tests/c1_fixture.h.
# ggml-c1.c / ggml-rocmfp4.c are part of ggml-base already (the dequant functions are GGML_API), so the tests
# link the library instead of compiling a second copy (Windows duplicate symbol) and need no separate libm (absent on
# Windows; ggml-base links m itself).
add_executable(test-c1 test-c1.cpp)
target_include_directories(test-c1 PRIVATE ../ggml/include ../ggml/src)
target_link_libraries(test-c1 PRIVATE ggml)
add_test(NAME test-c1 COMMAND test-c1)

add_executable(test-rocmfp4 test-rocmfp4.cpp)
target_include_directories(test-rocmfp4 PRIVATE ../ggml/include ../ggml/src)
target_link_libraries(test-rocmfp4 PRIVATE ggml)
add_test(NAME test-rocmfp4 COMMAND test-rocmfp4)
# loader-level: --dequant-rocmfp4 f16 must reach the constructor (its refusal runs there) and must turn
# mmap off for a converted tensor. Flag on/off x mmap on/off.
# a CIRU K=2560 tensor still written as type 43 is refused by name, upstream's FP8 (the new 43) is not
add_executable(test-ciru-old43 test-ciru-old43.cpp)
target_include_directories(test-ciru-old43 PRIVATE ../include ../src ../ggml/include ../ggml/src)
target_link_libraries(test-ciru-old43 PRIVATE llama ggml)
add_test(NAME test-ciru-old43 COMMAND test-ciru-old43)

add_executable(test-rocmfp4-load test-rocmfp4-load.cpp)
target_include_directories(test-rocmfp4-load PRIVATE ../include ../src ../ggml/include ../ggml/src)
target_link_libraries(test-rocmfp4-load PRIVATE llama ggml)
add_test(NAME test-rocmfp4-load COMMAND test-rocmfp4-load)

# f32 op bf16 -> f32 on the CPU, checked against host values (test-backend-ops uses the CPU as its reference)
add_executable(test-cpu-f32-bf16-binop test-cpu-f32-bf16-binop.cpp)
target_link_libraries(test-cpu-f32-bf16-binop PRIVATE ggml)
add_test(NAME test-cpu-f32-bf16-binop COMMAND test-cpu-f32-bf16-binop)

# CPU batch invariance: decode and small speculative-verify batches must give bit-identical values
add_executable(test-cpu-batch-invariance test-cpu-batch-invariance.cpp)
target_link_libraries(test-cpu-batch-invariance PRIVATE ggml)
add_test(NAME test-cpu-batch-invariance COMMAND test-cpu-batch-invariance)

# HRX batch invariance: the same token decoded alone (T=1, column by column) vs in a batch of T = 2,3,5,6,8,9,16,17,
# for MUL_MAT (F16/Q4_K/Q5_K/Q6_K/Q8_0, K=2048/5120), MUL_MAT_ID (8 experts, top-2, K=2048/5120), FLASH_ATTN_EXT
# (F16 KV, n_kv=64/512). Backend selected by name (default HRX0; pass CPU as the argument to verify a CPU build). Prints a
# graded max-abs / max-relative table per (op, type, shape, T). CPU requires every row EXACT; non-CPU backends are
# report-only for FAIL rows, while NON-FINITE and compute/unsupported errors are hard failures everywhere. Skips
# (77) when the named backend device is absent, so the row is harmless on a CPU-only CI build.
add_executable(test-hrx-batch-invariance test-hrx-batch-invariance.cpp)
target_link_libraries(test-hrx-batch-invariance PRIVATE ggml)
add_test(NAME test-hrx-batch-invariance COMMAND test-hrx-batch-invariance)
set_tests_properties(test-hrx-batch-invariance PROPERTIES SKIP_RETURN_CODE 77)


add_executable(test-ple-sidecar test-ple-sidecar.cpp)
target_include_directories(test-ple-sidecar PRIVATE ../src ../vendor)
target_link_libraries(test-ple-sidecar PRIVATE llama vendor::hash)
add_test(NAME test-ple-sidecar COMMAND test-ple-sidecar)

# Everything under this guard LINKS the HRX backend. With GGML_BACKEND_DL=ON `ggml-hrx` is a MODULE_LIBRARY (a
# backend that is loaded, not linked) and CMake refuses to link a module into another target -- 22 test targets, the
# first at the line the reviewer measured. So the HRX test block exists only when the backend is a normal library,
# the same rule as the `ggml-hrx-analyze-graph` tool guard in ggml/src/ggml-hrx/CMakeLists.txt.
if (TARGET ggml-hrx AND NOT GGML_BACKEND_DL)
    # engine#2774: every "<corpus>:<kernel>" literal hrx-ops-test.cpp expects must be one a GGML_HRX_KERNEL_REF
    # registers, and the old suppression table must not come back. From the source: no GPU, no build, ~1 s.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if (Python3_Interpreter_FOUND)
        add_test(NAME test-hrx-stale-expectations
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-hrx/tools/check_stale_expectations.py
                         --check --root ${CMAKE_CURRENT_SOURCE_DIR}/..)
        add_test(NAME test-hrx-stale-expectations-self
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../ggml/src/ggml-hrx/tools/check_stale_expectations.py
                         --self-test)
    endif()
    # the program cache's byte budget and LRU order: pure policy, no device and no HRX link
    # Which rotations the fused registrations accept, i.e. what the claim may assert (engine #1467).
    # Header-only: no device, no model, and the vision rotation must be rejected here.
    # engine#2986: the GTT reserve is a cap, not a constant -- a flat 16 GiB gave a 16 GB machine (about 8 GiB of GTT) a
    # ceiling of zero, so this refused the device at registration for every model. The arithmetic of one function: no
    # device, no runtime, no model.
    add_executable(test-hrx-gtt-reserve test-hrx-gtt-reserve.cpp ../ggml/src/ggml-hrx/hrx-1bit-safety.cpp)
    target_include_directories(test-hrx-gtt-reserve PRIVATE ../ggml/include ../ggml/src)
    target_link_libraries(test-hrx-gtt-reserve PRIVATE ggml)
    add_test(NAME test-hrx-gtt-reserve COMMAND test-hrx-gtt-reserve)

    # engine#4088: judge a program's whole weight set against the pool before the first copy, instead of refusing the
    # 51st of 140 weights 8.5 s into a load. The arithmetic of one decision: no device, no runtime, no model.
    add_executable(test-hrx-pool-plan test-hrx-pool-plan.cpp ../ggml/src/ggml-hrx/hrx-1bit-safety.cpp)
    target_include_directories(test-hrx-pool-plan PRIVATE ../ggml/include ../ggml/src)
    target_link_libraries(test-hrx-pool-plan PRIVATE ggml)
    add_test(NAME test-hrx-pool-plan COMMAND test-hrx-pool-plan)

    # engine#3382: the dynamic workload specialization the generic ops select, and the one-program-per-class key.
    # Plans and compiles only, no device: one compile of scale_f32 and two of concat_dim0_f32.
    add_executable(test-hrx-dynamic-workload test-hrx-dynamic-workload.cpp)
    target_link_libraries(test-hrx-dynamic-workload PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-dynamic-workload PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-dynamic-workload COMMAND test-hrx-dynamic-workload)

    add_executable(test-hrx-rope-claim-params test-hrx-rope-claim-params.cpp)
    target_include_directories(test-hrx-rope-claim-params PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-rope-claim-params COMMAND test-hrx-rope-claim-params)
    target_link_libraries(test-hrx-rope-claim-params PRIVATE ggml)

    # the flash-attention matchers' head-count bounds vs the kernels' declared config.decl ranges
    # (engine #3741: GLM-4.5-Air is 96 query / 8 kv heads; the old cap was 64). Header-only, no device.
    add_executable(test-hrx-flash-attention-head-count test-hrx-flash-attention-head-count.cpp)
    target_include_directories(test-hrx-flash-attention-head-count PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-flash-attention-head-count COMMAND test-hrx-flash-attention-head-count)
    target_link_libraries(test-hrx-flash-attention-head-count PRIVATE ggml)

    add_executable(test-hrx-graph-program-budget test-hrx-graph-program-budget.cpp
        ../ggml/src/ggml-hrx/runtime/graph-program-budget.cpp)
    target_include_directories(test-hrx-graph-program-budget PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-graph-program-budget COMMAND test-hrx-graph-program-budget)

    # engine#3916: only a code publication that outlived its budget may be retried -- header-only, no device, no link.
    add_executable(test-hrx-publication-timeout test-hrx-publication-timeout.cpp)
    target_include_directories(test-hrx-publication-timeout PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-publication-timeout COMMAND test-hrx-publication-timeout)

    # the host-weight arena refusal's wording: pure helper, no device and no HRX link (engine #900)
    # the backend's failure classification: resource failure vs compute failure, pure (engine #1618)
    add_executable(test-hrx-failure-status test-hrx-failure-status.cpp
        ../ggml/src/ggml-hrx/runtime/failure-status.cpp)
    target_include_directories(test-hrx-failure-status PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-failure-status COMMAND test-hrx-failure-status)

    # engine#4088: a weight set that cannot fit is refused once PER WEIGHT -- 81 near-identical lines on the measured
    # case (16.45 GiB MoE against a forced 12000 MiB budget: 108.0 MiB x31, 132.0 MiB x8, 243.4 MiB x1, ...). The first
    # refusal, and any LARGER one, print in full; the rest fold into one summary every 32, so the log says "one wall"
    # with the count and the largest request. Same shape as the budget test below: the source is compiled in, no device.
    add_executable(test-hrx-pool-refusal-fold test-hrx-pool-refusal-fold.cpp
                   ../ggml/src/ggml-hrx/hrx-1bit-safety.cpp)
    target_include_directories(test-hrx-pool-refusal-fold PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    target_link_libraries(test-hrx-pool-refusal-fold PRIVATE ggml)
    add_test(NAME test-hrx-pool-refusal-fold COMMAND test-hrx-pool-refusal-fold)

    add_executable(test-hrx-pool-refusal-budget test-hrx-pool-refusal-budget.cpp
                   ../ggml/src/ggml-hrx/hrx-1bit-safety.cpp)
    target_include_directories(test-hrx-pool-refusal-budget PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    target_link_libraries(test-hrx-pool-refusal-budget PRIVATE ggml)
    add_test(NAME test-hrx-pool-refusal-budget COMMAND test-hrx-pool-refusal-budget)
    # both sides of GGML_HRX_STRICT: the named by-design classes and the unexplained case that still aborts
    # (pure helper, no device and no ggml link -- engine#2450)
    add_executable(test-hrx-placement-classification test-hrx-placement-classification.cpp
                   ../ggml/src/ggml-hrx/placement-classification.cpp)
    # engine#2494: residence is not usage. Links ggml because it needs a real backend buffer to mark USAGE_WEIGHTS,
    # and the CPU device is the only one guaranteed present -- no GPU, no HRX runtime, no model.
    add_executable(test-hrx-host-resident test-hrx-host-resident.cpp
                   ../ggml/src/ggml-hrx/host-weight-placement.cpp)
    # backend-context.h pulls ggml-backend-impl.h and kernel-executable-cache.h pulls hrx_runtime.h, so the unit
    # needs ggml/src and the HRX headers; it still links no HRX library, which is the point of the test.
    target_include_directories(test-hrx-host-resident PRIVATE ../ggml/src/ggml-hrx ../ggml/include ../ggml/src)
    if(HRX_SOURCE_DIR)
        target_include_directories(test-hrx-host-resident PRIVATE "${HRX_SOURCE_DIR}/libhrx/include")
    elseif(TARGET hrx::hrx)
        get_target_property(_hrx_header_dirs hrx::hrx INTERFACE_INCLUDE_DIRECTORIES)
        if(_hrx_header_dirs)
            target_include_directories(test-hrx-host-resident PRIVATE ${_hrx_header_dirs})
        endif()
    endif()
    target_link_libraries(test-hrx-host-resident PRIVATE ggml)
    add_test(NAME test-hrx-host-resident COMMAND test-hrx-host-resident)
    target_include_directories(test-hrx-placement-classification PRIVATE ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-placement-classification COMMAND test-hrx-placement-classification)
    # engine #3824: the census counts only nodes with GGML_TENSOR_FLAG_COMPUTE (forward_select input branches; ggml link, no device)
    add_executable(test-hrx-placement-inactive test-hrx-placement-inactive.cpp)
    target_include_directories(test-hrx-placement-inactive PRIVATE ../ggml/src/ggml-hrx ../ggml/include)
    target_link_libraries(test-hrx-placement-inactive PRIVATE ggml)
    add_test(NAME test-hrx-placement-inactive COMMAND test-hrx-placement-inactive)
    # engine #3824: common.get_rows_strided_f32's rule and index formula against the CPU GET_ROWS (ggml link, no device)
    add_executable(test-hrx-get-rows-strided test-hrx-get-rows-strided.cpp)
    target_include_directories(test-hrx-get-rows-strided PRIVATE ../ggml/src/ggml-hrx/dispatch_registration/common ../ggml/include)
    target_link_libraries(test-hrx-get-rows-strided PRIVATE ggml)
    add_test(NAME test-hrx-get-rows-strided COMMAND test-hrx-get-rows-strided)
    # upstream gap: common.get_rows_general_f32's rule and index formula against the CPU GET_ROWS (ggml link, no device)
    add_executable(test-hrx-get-rows-general test-hrx-get-rows-general.cpp)
    target_include_directories(test-hrx-get-rows-general PRIVATE ../ggml/src/ggml-hrx/dispatch_registration/common ../ggml/include)
    target_link_libraries(test-hrx-get-rows-general PRIVATE ggml)
    add_test(NAME test-hrx-get-rows-general COMMAND test-hrx-get-rows-general)
    # engine#3521: binary launches past the Loom kernels' declared ranges are refused, and the host caps are the
    # kernels' own numbers (header-only helper plus the kernel sources as text: no device, no ggml link)
    add_executable(test-hrx-binary-span-cap test-hrx-binary-span-cap.cpp)
    target_include_directories(test-hrx-binary-span-cap PRIVATE ../ggml/src/ggml-hrx)
    target_compile_definitions(test-hrx-binary-span-cap PRIVATE
        HRX_LOOM_OPS_DIR="${PROJECT_SOURCE_DIR}/ggml/src/ggml-hrx/kernel-corpus/kernels/loom-libs/ops")
    add_test(NAME test-hrx-binary-span-cap COMMAND test-hrx-binary-span-cap)
    # engine#2704: the GET_ROWS accept predicate both the placement path and the matchers call. Compiles the predicate's
    # own translation unit only -- no device, no libhrx, no graph -- because the defect it prevents is the two callers
    # disagreeing, which neither caller's own test can catch.
    add_executable(test-hrx-get-rows-facts test-hrx-get-rows-facts.cpp
                   ../ggml/src/ggml-hrx/dispatch_registration/common/dispatch-get-rows-support.cpp)
    target_include_directories(test-hrx-get-rows-facts PRIVATE ../ggml/include ../ggml/src/ggml-hrx)
    # ggml.h is included for the GGML_TYPE_IQ3_S enum check only; nothing from the library is called.
    target_link_libraries(test-hrx-get-rows-facts PRIVATE ggml)
    add_test(NAME test-hrx-get-rows-facts COMMAND test-hrx-get-rows-facts)
    # engine#2861: the MoE partition table is written with one descriptor layout and read with another. Header-only --
    # no device, no libhrx, no graph -- because the defect is two separately-compiled sides disagreeing about bit
    # positions, and a device run can only report the fault it causes, not which pair of constants disagreed.
    add_executable(test-hrx-moe-routing-layout test-hrx-moe-routing-layout.cpp)
    target_include_directories(test-hrx-moe-routing-layout PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-moe-routing-layout COMMAND test-hrx-moe-routing-layout)
    add_executable(test-hrx-arena-refusal test-hrx-arena-refusal.cpp)
    target_include_directories(test-hrx-arena-refusal PRIVATE ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-arena-refusal COMMAND test-hrx-arena-refusal)
    # what the transient arena owes the pool when it grows: pure helper, no device and no HRX link (engine #1711)
    add_executable(test-hrx-transient-arena-charge test-hrx-transient-arena-charge.cpp)
    target_include_directories(test-hrx-transient-arena-charge PRIVATE ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-transient-arena-charge COMMAND test-hrx-transient-arena-charge)
    # the host staging buffer's charge: the ledger is the only thing under test, no device and no libhrx (engine #1711)
    # engine#4088 follow-up (release-critical at pin cfb4600b7 with -Wl,-Bsymbolic): the ledger lives once in
    # libggml-hrx (linked through ggml), not in a second copy compiled into this executable -- two copies made
    # the release from host-memory.cpp decrement the library's ledger while the test read its own.
    add_executable(test-hrx-staging-ledger test-hrx-staging-ledger.cpp)
    target_include_directories(test-hrx-staging-ledger PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    target_link_libraries(test-hrx-staging-ledger PRIVATE ggml)
    add_test(NAME test-hrx-staging-ledger COMMAND test-hrx-staging-ledger)

    # engine#1856: the same conservation for the HOST-WEIGHT arena's charge, which had no ledger arm while the staging
    # buffer has had one since #270. Device-free for the same reason: the charge is simulated on the object and the paths
    # that must return it are exercised directly.
    add_executable(test-hrx-arena-ledger test-hrx-arena-ledger.cpp)
    target_include_directories(test-hrx-arena-ledger PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    target_link_libraries(test-hrx-arena-ledger PRIVATE ggml)
    add_test(NAME test-hrx-arena-ledger COMMAND test-hrx-arena-ledger)

    # MemAvailable parsing for the unbounded-residency warning: pure, no device and no /proc (engine #669)
    add_executable(test-hrx-host-memory-available test-hrx-host-memory-available.cpp
        ../ggml/src/ggml-hrx/runtime/host-memory-available.cpp)
    target_include_directories(test-hrx-host-memory-available PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-host-memory-available COMMAND test-hrx-host-memory-available)

    # the one number a bounded run is judged on: the materialized bytes the model's host weights need (engine #669/#900)
    add_executable(test-hrx-host-weight-working-set test-hrx-host-weight-working-set.cpp
        ../ggml/src/ggml-hrx/runtime/host-weight-working-set.cpp)
    target_include_directories(test-hrx-host-weight-working-set PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-host-weight-working-set COMMAND test-hrx-host-weight-working-set)

    add_executable(test-hrx-buffer test-hrx-buffer.cpp)
    target_link_libraries(test-hrx-buffer PRIVATE ggml-hrx ggml hrx::hrx)
    target_include_directories(test-hrx-buffer PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-buffer COMMAND test-hrx-buffer)
    add_executable(hrx-buffer-test hrx-buffer-test.cpp)
    target_link_libraries(hrx-buffer-test PRIVATE ggml-hrx ggml hrx::hrx)
    target_include_directories(hrx-buffer-test PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME hrx-buffer-test COMMAND hrx-buffer-test
        --hrx-buffer-test-jobs 1 --hrx-buffer-test-output all --hrx-buffer-test-filter ".*")
    # engine #2500: the loader's mapping becomes HRX0_Mapped weight buffers (skips without LLAMACPP_TEST_MODELFILE)
    llama_build_and_test(test-hrx-loader-mapped.cpp LABEL "hrx")
    # 77 stays for the model skip; the device skip exits 1 and prints this string (test-hrx-ops' convention).
    # SKIP_RETURN_CODE wins over FAIL_REGULAR_EXPRESSION on ctest 4.2.3, so the exit code is what makes it loud.
    set_tests_properties(test-hrx-loader-mapped PROPERTIES SKIP_RETURN_CODE 77
        FAIL_REGULAR_EXPRESSION "test skipped: no device available")

    add_executable(hrx-backend-test hrx-backend-test.cpp)
    target_link_libraries(hrx-backend-test PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(hrx-backend-test PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    # our line's hrx-backend-test takes case names as its only arguments (no test_runner::Suite flags)
    add_test(NAME hrx-backend-test COMMAND hrx-backend-test)
    # engine#3126 review: the capacity-class contract on ITS OWN row, because the suite's own row is a baselined known
    # failure (engine's tools/ci/ctest_known_fail.txt) and a case inside it cannot turn CI red however it fails. This
    # case is device-free -- import_ggml_graph + DispatchScheduler, no backend, no add-on -- so the row costs seconds,
    # and the name is not in the baseline, which is what makes a regression here a NEW failure.
    add_test(NAME hrx_backend_get_rows_capacity COMMAND hrx-backend-test get_rows_token_capacity_class)
    if (GGML_HRX_HIP_ADDON_DIR)
        # engine#2392: hrx-backend-test labels the cases the add-on's own matchers take (hip_addon_known_fail)
        target_compile_definitions(hrx-backend-test PRIVATE GGML_HRX_HIP_ADDON)
        # engine#2392: with a HIP add-on built in, its matchers claim nodes whose Loom-path plan many host cases
        # assert, so an add-on build otherwise never checks the Loom path at all. This runs the same suite with every
        # add-on registration (all named hip.*) switched off; measured 87/0 host, 14/14 device at 5006d9308.
        add_test(NAME hrx-backend-test-loom COMMAND hrx-backend-test)
        set_tests_properties(hrx-backend-test-loom PROPERTIES
            ENVIRONMENT "GGML_HRX_DISABLE_DISPATCH=hip."
            LABELS hrx
            TIMEOUT 900
            FAIL_REGULAR_EXPRESSION "test skipped: no device available")
    endif()

    # our line's Loom JIT suite (the base's ctest row); AMD's hrx-loom-jit-test is a different file
    add_executable(test-hrx-loom-jit test-hrx-loom-jit.cpp)
    target_link_libraries(test-hrx-loom-jit PRIVATE ggml-hrx ggml-hrx-kernel-corpus hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-loom-jit PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-loom-jit COMMAND test-hrx-loom-jit)

    add_executable(hrx-loom-jit-test hrx-loom-jit-test.cpp)
    target_link_libraries(hrx-loom-jit-test PRIVATE ggml-hrx ggml-hrx-kernel-corpus hrx::hrx loomc::loomc)
    target_include_directories(hrx-loom-jit-test PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME hrx-loom-jit-test COMMAND hrx-loom-jit-test
        --hrx-loom-jit-test-jobs 2 --hrx-loom-jit-test-output all --hrx-loom-jit-test-filter ".*")

    # How a layout-alias node is judged when its input is PRODUCED vs EXTERNAL: engine #1467's projector is
    # refused at a no-op VIEW that the standalone oracle calls supported because it feeds the view from a leaf.
    add_executable(test-hrx-view-alias-elision test-hrx-view-alias-elision.cpp)
    target_link_libraries(test-hrx-view-alias-elision PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-view-alias-elision PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-view-alias-elision COMMAND test-hrx-view-alias-elision)

    # host-only: two nodes that share bytes through ggml-alloc without sharing a value keep ggml's order (engine #4625)
    add_executable(test-hrx-alias-order test-hrx-alias-order.cpp)
    target_link_libraries(test-hrx-alias-order PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-alias-order PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-alias-order COMMAND test-hrx-alias-order)
    # host-only: the copy registrations are typed, so a CPY pinned in HRX device memory is claimed by the registry
    # question and not the bare eager capability (fork #690 review); the pinned-buffer arm is in hrx-backend-test
    add_executable(test-hrx-copy-device-claim test-hrx-copy-device-claim.cpp)
    target_link_libraries(test-hrx-copy-device-claim PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-copy-device-claim PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-copy-device-claim COMMAND test-hrx-copy-device-claim)
    # the same hazard at a root only a fused registration can take (the knob is read once per process)
    add_test(NAME test-hrx-alias-order-fused-only-root COMMAND test-hrx-alias-order --fused-only-root)
    set_tests_properties(test-hrx-alias-order-fused-only-root PROPERTIES
        ENVIRONMENT "GGML_HRX_DISABLE_DISPATCH=common.mul_mat.,common.mul_mat_small,hip.")

    # host-only admission/op-param arms for the in-tree Loom SSM_SCAN kernels; no device
    add_executable(test-hrx-ssm-scan-facts test-hrx-ssm-scan-facts.cpp)
    target_link_libraries(test-hrx-ssm-scan-facts PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-ssm-scan-facts PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-ssm-scan-facts COMMAND test-hrx-ssm-scan-facts)

    # a view into storage the graph does not hold (the deepstack window of Qwen3-VL, engine #1467): the plan on the
    # host, the values on HRX0 when there is one
    add_executable(test-hrx-external-window-view test-hrx-external-window-view.cpp)
    target_link_libraries(test-hrx-external-window-view PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-external-window-view PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-external-window-view COMMAND test-hrx-external-window-view)
    # the device skip exits 1 (see the file); the regex is belt and braces, as on its siblings
    set_tests_properties(test-hrx-external-window-view PROPERTIES SKIP_RETURN_CODE 77
        FAIL_REGULAR_EXPRESSION "test skipped: no device available")

    # the fused GATED_DELTA_NET pattern when the scheduler has already elided one of its layout aliases (the state
    # RESHAPE visited before the L2_NORM root, engine #1925): host only
    add_executable(test-hrx-gdn-passed-alias test-hrx-gdn-passed-alias.cpp)
    target_link_libraries(test-hrx-gdn-passed-alias PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-gdn-passed-alias PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-gdn-passed-alias COMMAND test-hrx-gdn-passed-alias)

    # our line's HRX op suite (#2150's q6_k shortlist .repeat among its cases); AMD's hrx-ops-test is a different file
    add_executable(test-hrx-ops test-hrx-ops.cpp)
    target_link_libraries(test-hrx-ops PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-ops PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    if (GGML_HRX_HIP_ADDON_DIR)
        target_compile_definitions(test-hrx-ops PRIVATE GGML_HRX_HIP_ADDON)
    endif()
    add_test(NAME test-hrx-ops COMMAND test-hrx-ops)
    # engine#2393 / #355: the same suite with every add-on registration disabled, so the LOOM path is exercised at
    # all -- until now no row ran it, and the add-on's own kernels hid whatever the loom path does. Measured at
    # 7e91e98a7 with GGML_HRX_DISABLE_DISPATCH=hip.: 270 passed, 0 failed, 1 known-fail (a labelled one),
    # 0 unexpected-pass, 271 total, rc 0. The no-device guard below is not optional: without it this row passes on
    # a machine whose runtime never initialised, which is the defect #375 fixed for its two siblings.
    add_test(NAME test-hrx-ops-loom COMMAND test-hrx-ops)
    set_tests_properties(test-hrx-ops-loom PROPERTIES
        ENVIRONMENT "GGML_HRX_DISABLE_DISPATCH=hip.")


    # engine#2918: multi-stream FLASH_ATTN_EXT (n_seq_max > 1 without a unified KV cache) on HRX0 vs the CPU
    add_executable(test-hrx-fa-streams test-hrx-fa-streams.cpp)
    target_link_libraries(test-hrx-fa-streams PRIVATE ggml)
    add_test(NAME test-hrx-fa-streams COMMAND test-hrx-fa-streams)
    set_tests_properties(test-hrx-fa-streams PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-hadamard test-hrx-hadamard.cpp)
    target_link_libraries(test-hrx-hadamard PRIVATE ggml)
    add_test(NAME test-hrx-hadamard COMMAND test-hrx-hadamard)
    set_tests_properties(test-hrx-hadamard PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-mxfp4 test-hrx-mxfp4.cpp)
    target_link_libraries(test-hrx-mxfp4 PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-mxfp4 PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-mxfp4 COMMAND test-hrx-mxfp4)
    set_tests_properties(test-hrx-mxfp4 PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-nvfp4 test-hrx-nvfp4.cpp)
    target_link_libraries(test-hrx-nvfp4 PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-nvfp4 PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-nvfp4 COMMAND test-hrx-nvfp4)
    set_tests_properties(test-hrx-nvfp4 PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-q2_0 test-hrx-q2_0.cpp)
    target_link_libraries(test-hrx-q2_0 PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-q2_0 PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-q2_0 COMMAND test-hrx-q2_0)
    set_tests_properties(test-hrx-q2_0 PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-get-rows-iq test-hrx-get-rows-iq.cpp)
    target_link_libraries(test-hrx-get-rows-iq PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-get-rows-iq PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-get-rows-iq COMMAND test-hrx-get-rows-iq)
    set_tests_properties(test-hrx-get-rows-iq PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-decode-stride test-hrx-decode-stride.cpp)
    target_link_libraries(test-hrx-decode-stride PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-decode-stride PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-decode-stride COMMAND test-hrx-decode-stride)
    set_tests_properties(test-hrx-decode-stride PROPERTIES SKIP_RETURN_CODE 77)

    # batched F16-weight MUL_MAT with GQA broadcast planes and a permuted (strided) K weight: nemotron_h's kqv/kq
    # (engine#4644); skips without HRX0
    add_executable(test-hrx-batched-broadcast test-hrx-batched-broadcast.cpp)
    target_link_libraries(test-hrx-batched-broadcast PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-batched-broadcast PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-batched-broadcast COMMAND test-hrx-batched-broadcast)
    set_tests_properties(test-hrx-batched-broadcast PROPERTIES SKIP_RETURN_CODE 77)

    # prefill FLASH_ATTN_EXT through the transposed V at 256+ query tokens: values against the CPU and the launch plan
    # (engine #1989); skips without HRX0
    add_executable(test-hrx-fa-transposed-value test-hrx-fa-transposed-value.cpp)
    target_link_libraries(test-hrx-fa-transposed-value PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-fa-transposed-value PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-fa-transposed-value COMMAND test-hrx-fa-transposed-value)
    set_tests_properties(test-hrx-fa-transposed-value PROPERTIES SKIP_RETURN_CODE 77)

    # the fused Q projection at one token on head sizes that are not a power of two (engine #1926); skips without HRX0
    add_executable(test-hrx-attention-q-decode-head-size test-hrx-attention-q-decode-head-size.cpp)
    target_link_libraries(test-hrx-attention-q-decode-head-size PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-attention-q-decode-head-size PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-attention-q-decode-head-size COMMAND test-hrx-attention-q-decode-head-size)
    set_tests_properties(test-hrx-attention-q-decode-head-size PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-rocmfp4-experts test-hrx-rocmfp4-experts.cpp)
    target_link_libraries(test-hrx-rocmfp4-experts PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-rocmfp4-experts PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-rocmfp4-experts COMMAND test-hrx-rocmfp4-experts)

    add_executable(test-hrx-mul-mat-id-k32 test-hrx-mul-mat-id-k32.cpp)
    target_link_libraries(test-hrx-mul-mat-id-k32 PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-mul-mat-id-k32 PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-mul-mat-id-k32 COMMAND test-hrx-mul-mat-id-k32)
    set_tests_properties(test-hrx-mul-mat-id-k32 PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-moe-split test-hrx-moe-split.cpp)
    target_link_libraries(test-hrx-moe-split PRIVATE ggml)
    add_test(NAME test-hrx-moe-split COMMAND test-hrx-moe-split)
    set_tests_properties(test-hrx-moe-split PROPERTIES SKIP_RETURN_CODE 77)

    add_executable(test-hrx-fa-masked-v test-hrx-fa-masked-v.cpp)
    target_link_libraries(test-hrx-fa-masked-v PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-fa-masked-v PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-fa-masked-v COMMAND test-hrx-fa-masked-v)
    set_tests_properties(test-hrx-fa-masked-v PROPERTIES SKIP_RETURN_CODE 77)

    # the routed-down hook on llm.routed_ffn.decode_down_next_q8: plan and device kernel names, an fp64 oracle and the
    # CPU backend, with the add-on's kernel off (loom) and on (hip, only when a HIP add-on is built in)
    add_executable(test-hrx-routed-down-hip test-hrx-routed-down-hip.cpp)
    target_link_libraries(test-hrx-routed-down-hip PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-routed-down-hip PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-routed-down-loom COMMAND test-hrx-routed-down-hip --arm loom)
    set_tests_properties(test-hrx-routed-down-loom PROPERTIES SKIP_RETURN_CODE 77)
    if (GGML_HRX_HIP_ADDON_DIR)
        add_test(NAME test-hrx-routed-down-hip COMMAND test-hrx-routed-down-hip --arm hip)
        set_tests_properties(test-hrx-routed-down-hip PROPERTIES SKIP_RETURN_CODE 77)
        # Q4_K gate on: returns 77 when the add-on has no Q4_K kernel
        add_test(NAME test-hrx-routed-down-hip-q4k COMMAND test-hrx-routed-down-hip --arm hip-q4k)
        set_tests_properties(test-hrx-routed-down-hip-q4k PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    add_executable(test-hrx-attention-sink test-hrx-attention-sink.cpp)
    target_link_libraries(test-hrx-attention-sink PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(test-hrx-attention-sink PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    add_test(NAME test-hrx-attention-sink COMMAND test-hrx-attention-sink)
    add_executable(hrx-ops-test hrx-ops-test.cpp)
    target_link_libraries(hrx-ops-test PRIVATE ggml-hrx ggml hrx::hrx loomc::loomc)
    target_include_directories(hrx-ops-test PRIVATE ../ggml/include ../ggml/src ../ggml/src/ggml-hrx)
    if (GGML_HRX_HIP_ADDON_DIR)
        # engine#3488: five native-weight rows are known-fail in a no-add-on build and must pass here, so the test
        # needs the build's own answer rather than a runtime probe.
        target_compile_definitions(hrx-ops-test PRIVATE GGML_HRX_HIP_ADDON)
    endif()
    add_test(NAME hrx-ops-test COMMAND hrx-ops-test
        --hrx-test-jobs 4 --hrx-test-output all --hrx-test-filter ".*")

    # engine#2393: test-hrx-ops and test-hrx-buffer were missing from this list, and both print the same
    # "test skipped: no device available" line. Measured on a machine with the runtime unset: test-hrx-ops exited
    # **0** while skipping 267 of its 269 cases -- a green row for a suite that never touched a device. Their four
    # siblings fail in that state, which is the right answer for a row whose subject is the hardware.
    set_tests_properties(hrx-buffer-test hrx-backend-test hrx-loom-jit-test hrx-ops-test
                         test-hrx-ops test-hrx-buffer test-hrx-ops-loom PROPERTIES
        LABELS hrx
        TIMEOUT 900
        FAIL_REGULAR_EXPRESSION "test skipped: no device available")

    # engine #2146: TOP_K on HRX gives the same indices in the same order every run
    add_executable(test-hrx-top-k-repeat test-hrx-top-k-repeat.cpp)
    target_link_libraries(test-hrx-top-k-repeat PRIVATE ggml)
    target_include_directories(test-hrx-top-k-repeat PRIVATE ../ggml/include)
    add_test(NAME test-hrx-top-k-repeat COMMAND test-hrx-top-k-repeat)
    set_tests_properties(test-hrx-top-k-repeat PROPERTIES SKIP_RETURN_CODE 77)
    # the same cases with the kernel switched off: TOP_K must fall back to the CPU, not fail the graph (engine #2146)
    add_test(NAME test-hrx-top-k-declined COMMAND test-hrx-top-k-repeat)
    set_tests_properties(test-hrx-top-k-declined PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(test-hrx-top-k-declined PROPERTIES ENVIRONMENT "GGML_HRX_DISABLE_DISPATCH=top_k")
endif()
