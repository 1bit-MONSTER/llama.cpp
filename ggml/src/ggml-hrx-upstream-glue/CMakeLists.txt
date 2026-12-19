# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Glue that builds upstream llama.cpp's experimental HRX backend (remapped at ggml/src/ggml-hrx-upstream,
# byte-identical to the commit in upstream-pin.txt) beside our own ggml-hrx backend, as backend library
# ggml-hrx-upstream registering as HRXU (devices HRXU0..). Enabled by GGML_HRX_UPSTREAM (default OFF;
# requires GGML_HRX=ON). No file under ggml-hrx-upstream/ is edited: include/ggml-hrx.h in this directory
# renames the public C API (ggml_backend_hrxu_*) and the backend name (HRXU) at compile time. The kernel
# .loomb embedding and kernels.generated.h generation run upstream's own unedited ggml-hrx-upstream/loomb.cmake
# (included from this glue in a function scope; no copy of upstream code lives in this directory).

set(GGML_HRX_UPSTREAM_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../ggml-hrx-upstream" CACHE PATH
    "ggml: upstream llama.cpp experimental HRX backend source tree (ggml-hrx-upstream)")
get_filename_component(GGML_HRX_UPSTREAM_SOURCE_DIR "${GGML_HRX_UPSTREAM_SOURCE_DIR}" ABSOLUTE)
if(NOT EXISTS "${GGML_HRX_UPSTREAM_SOURCE_DIR}/kernels/kernels.cmake")
    message(FATAL_ERROR "GGML_HRX_UPSTREAM_SOURCE_DIR does not hold the upstream HRX backend tree: ${GGML_HRX_UPSTREAM_SOURCE_DIR}")
endif()

if(CMAKE_VERSION VERSION_LESS 3.26)
    message(FATAL_ERROR "GGML_HRX_UPSTREAM requires CMake 3.26 or newer")
endif()

# Both HRX backends use the same hrx_* symbol names for their runtimes. They coexist only when each runtime is
# inside its own shared object (separate modules, or shared libraries linked into the program): there the
# upstream runtime has hidden visibility and our shared libhrx.so.0 serves our backend. In one fully static
# binary the linker binds every hrx_* reference to the first provider: measured 2026-12-19 with
# -DBUILD_SHARED_LIBS=OFF -DGGML_BACKEND_DL=OFF, libhrx.so.0 from our tree came first in the link line and
# upstream's objects resolved against it (its v0.2.0 archive was never pulled in).
if(NOT GGML_BACKEND_DL AND NOT BUILD_SHARED_LIBS)
    message(FATAL_ERROR
        "GGML_HRX_UPSTREAM needs separate shared objects for the two HRX runtimes: configure with "
        "GGML_BACKEND_DL=ON (the shipped shape) or BUILD_SHARED_LIBS=ON. A fully static binary "
        "(BUILD_SHARED_LIBS=OFF, GGML_BACKEND_DL=OFF) can link only one hrx_* provider; see "
        "ggml/src/ggml-hrx/README.md 'Built beside: GGML_HRX_UPSTREAM'.")
endif()

# Upstream's backend is written against hrx-system v0.2.0 and links its runtime and Loom compiler
# statically from source (upstream's hrx.cmake). Point GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR (env or
# cache) at a local v0.2.0 checkout to build without the download.
set(GGML_HRX_UPSTREAM_RUNTIME_VERSION "0.2.0")
set(GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR "$ENV{GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR}" CACHE PATH
    "Local ROCm/hrx-system v0.2.0 source directory for the upstream HRX backend (downloaded if empty)")
if(NOT GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR)
    include(FetchContent)
    set(GGML_HRX_UPSTREAM_RUNTIME_SHA256 "6b1111ddc1eb992a5458a4f68f64ab39c1d21d894f1afc0f7bfdcad4522e9e94")
    FetchContent_Declare(hrx_upstream_runtime
        URL "https://github.com/ROCm/hrx-system/archive/refs/tags/v${GGML_HRX_UPSTREAM_RUNTIME_VERSION}.tar.gz"
        URL_HASH "SHA256=${GGML_HRX_UPSTREAM_RUNTIME_SHA256}"
        SOURCE_SUBDIR unused)
    FetchContent_MakeAvailable(hrx_upstream_runtime)
    set(GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR "${hrx_upstream_runtime_SOURCE_DIR}")
elseif(NOT EXISTS "${GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR}/libhrx/build_tools/cmake/hrx_project.cmake")
    message(FATAL_ERROR "GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR must point to the HRX v${GGML_HRX_UPSTREAM_RUNTIME_VERSION} sources")
endif()

function(ggml_hrx_upstream_add_runtime)
    set(BUILD_SHARED_LIBS OFF)
    set(IREE_BUILD_TESTS OFF)
    set(IREE_BUILD_BENCHMARKS OFF)
    set(IREE_ENABLE_WERROR_FLAG OFF)
    set(IREE_ENABLE_POSITION_INDEPENDENT_CODE ON)
    set(IREE_HAL_DRIVER_AMD_XDNA OFF)
    set(LIBHRX_BUILD ON)
    set(LIBHRX_BUILD_CTS OFF)
    set(LIBHRX_BUILD_PASSTHROUGH OFF)
    set(LIBHRX_BUILD_HIP_BINDING OFF)
    set(LOOM_BUILD ON)
    set(LOOM_TARGET_ALL_AMD_GPU ON)
    set(LOOM_IMPORT_CXX OFF)
    set(LOOM_LINK_SHARED_TOOLS OFF)
    set(LOOM_SERVE_IMAGE_INPUT OFF)
    set(LOOM_SERVE_AUDIO_CODECS "")
    # ggml's fatal warning flags must not apply to the third-party sources.
    get_directory_property(ggml_compile_options COMPILE_OPTIONS)
    if(LINUX)
        add_compile_options(-Wno-error -w)
    endif()
    # Upstream's hrx-system v0.2.0 declares project(HRX), so add_subdirectory() writes the computed
    # cache variable HRX_SOURCE_DIR (capitalized project name + _SOURCE_DIR) and would overwrite our own
    # HRX_SOURCE_DIR cache entry, which means something else (our ggml-hrx dependency source tree).
    # Save it and put it back after the upstream runtime has been added.
    get_property(_ggml_hrx_source_dir_in_cache CACHE HRX_SOURCE_DIR PROPERTY VALUE SET)
    if(_ggml_hrx_source_dir_in_cache)
        get_property(_ggml_hrx_source_dir_value CACHE HRX_SOURCE_DIR PROPERTY VALUE)
        get_property(_ggml_hrx_source_dir_type CACHE HRX_SOURCE_DIR PROPERTY TYPE)
        get_property(_ggml_hrx_source_dir_doc CACHE HRX_SOURCE_DIR PROPERTY HELPSTRING)
    endif()
    # Upstream's hrx-system v0.2.0 also includes FetchContent and declares its own dependency cache
    # variables (FETCHCONTENT_BASE_DIR, FETCHCONTENT_SOURCE_DIR_*). Our fork's ggml-hrx/CMakeLists.txt
    # forwards FETCHCONTENT_BASE_DIR to its own ExternalProject when set, so those entries must not
    # leak out of this directory: snapshot them, point the base into this glue's build dir, restore.
    get_cmake_property(_fc_vars_before CACHE_VARIABLES)
    set(_fc_names "")
    foreach(_v IN LISTS _fc_vars_before)
        if(_v MATCHES "^FETCHCONTENT_")
            list(APPEND _fc_names "${_v}")
            get_property(_fc_val_${_v} CACHE ${_v} PROPERTY VALUE)
            get_property(_fc_type_${_v} CACHE ${_v} PROPERTY TYPE)
            get_property(_fc_doc_${_v} CACHE ${_v} PROPERTY HELPSTRING)
        endif()
    endforeach()
    set(FETCHCONTENT_BASE_DIR "${CMAKE_CURRENT_BINARY_DIR}/upstream-fetchcontent" CACHE PATH "" FORCE)
    add_subdirectory("${GGML_HRX_UPSTREAM_RUNTIME_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/hrx-upstream-runtime" EXCLUDE_FROM_ALL SYSTEM)
    get_cmake_property(_fc_vars_after CACHE_VARIABLES)
    foreach(_v IN LISTS _fc_vars_after)
        if(_v MATCHES "^FETCHCONTENT_")
            unset(${_v} CACHE)
        endif()
    endforeach()
    foreach(_v IN LISTS _fc_names)
        set(${_v} "${_fc_val_${_v}}" CACHE ${_fc_type_${_v}} "${_fc_doc_${_v}}" FORCE)
    endforeach()
    if(_ggml_hrx_source_dir_in_cache)
        unset(HRX_SOURCE_DIR CACHE)
        set(HRX_SOURCE_DIR "${_ggml_hrx_source_dir_value}" CACHE ${_ggml_hrx_source_dir_type} "${_ggml_hrx_source_dir_doc}" FORCE)
        set(HRX_SOURCE_DIR "${_ggml_hrx_source_dir_value}" PARENT_SCOPE)
    else()
        unset(HRX_SOURCE_DIR CACHE)
    endif()
    set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "${ggml_compile_options}")
endfunction()
ggml_hrx_upstream_add_runtime()

set(GGML_HRX_LOOM_LINK "$<TARGET_FILE:loom_tools_loom-link_loom-link>")
set(GGML_HRX_UPSTREAM_KERNELS_H "${CMAKE_CURRENT_BINARY_DIR}/kernels.generated.h")

# The .loomb and kernels.generated.h rules come from upstream's unedited
# ggml-hrx-upstream/loomb.cmake. Its parent scope derives the kernel tree and the output directory from
# CMAKE_CURRENT_SOURCE_DIR / CMAKE_CURRENT_BINARY_DIR, so it is included in a function scope with the source
# dir pointed at the remapped upstream tree: no upstream file is copied or edited here, and the script mode
# the generated command runs with -P is upstream's own file.
function(ggml_hrx_upstream_add_kernels)
    set(CMAKE_CURRENT_SOURCE_DIR "${GGML_HRX_UPSTREAM_SOURCE_DIR}")
    include("${GGML_HRX_UPSTREAM_SOURCE_DIR}/loomb.cmake")
endfunction()
ggml_hrx_upstream_add_kernels()

file(GLOB GGML_HRX_UPSTREAM_SOURCES CONFIGURE_DEPENDS
    "${GGML_HRX_UPSTREAM_SOURCE_DIR}/*.cpp"
    "${GGML_HRX_UPSTREAM_SOURCE_DIR}/ops/*.cpp")

ggml_add_backend_library(ggml-hrx-upstream
    ${GGML_HRX_UPSTREAM_SOURCES}
    ggml-hrx-upstream-gap.cpp
    "${GGML_HRX_UPSTREAM_KERNELS_H}"
)

target_include_directories(ggml-hrx-upstream PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${GGML_HRX_UPSTREAM_SOURCE_DIR}"
    "${CMAKE_CURRENT_BINARY_DIR}"
)
target_link_libraries(ggml-hrx-upstream PRIVATE
    libhrx_src_libhrx_hrx_static
    loom::binding::c::loomc
    loom::binding::c::target::amdgpu
)
target_compile_features(ggml-hrx-upstream PUBLIC cxx_std_17)

if (NOT GGML_BACKEND_DL)
    # Static build: ggml-backend-reg.cpp registers ggml_backend_hrxu_reg() after HRX and before the CPU.
    target_compile_definitions(ggml PUBLIC GGML_USE_HRX_UPSTREAM)
    target_include_directories(ggml PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endif()
