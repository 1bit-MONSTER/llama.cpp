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

# HIP kernels for the HRX backend: every hip/kernels/*.hip is compiled by amdclang++ into one raw
# code object per target in GGML_HRX_HIP_TARGETS and embedded in libggml-hrx. Nothing here links
# the HIP runtime: HRX loads and dispatches the code objects. See hip/README.md.

set(GGML_HRX_HIP_TARGETS "gfx1151" CACHE STRING "GPU targets for the HRX HIP kernels (semicolon list)")
set(GGML_HRX_HIP_FLAGS "-O3" CACHE STRING "Extra amdclang++ flags for the HRX HIP kernels")
set(GGML_HRX_HIP_ADDON_DIR "" CACHE PATH
    "Optional HIP kernel add-on directory: <dir>/kernels/*.hip join the code objects, <dir>/*.cpp join ggml-hrx, <dir>/addon.cmake is included if present (hip/README.md)")

set(_ggml_hrx_hip_default_compiler "")
if (CMAKE_CXX_COMPILER MATCHES "amdclang\\+\\+$")
    set(_ggml_hrx_hip_default_compiler "${CMAKE_CXX_COMPILER}")
endif()
find_program(GGML_HRX_HIP_COMPILER NAMES amdclang++
    HINTS ${_ggml_hrx_hip_default_compiler} /opt/rocm-therock/bin $ENV{ROCM_PATH}/bin /opt/rocm/bin
    DOC "amdclang++ used to compile the HRX HIP kernels")
if (_ggml_hrx_hip_default_compiler AND NOT GGML_HRX_HIP_COMPILER)
    set(GGML_HRX_HIP_COMPILER "${_ggml_hrx_hip_default_compiler}")
endif()
if (NOT GGML_HRX_HIP_COMPILER)
    message(FATAL_ERROR "GGML_HRX needs amdclang++ for its HIP kernels; set GGML_HRX_HIP_COMPILER")
endif()

file(GLOB GGML_HRX_HIP_KERNEL_SOURCES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hip/kernels/*.hip")

# Add-on: its kernels are built and embedded exactly like the ones above, its matchers are compiled into
# ggml-hrx, and register_hip_dispatches calls the ggml_hrx_hip_addon_register it defines.
set(GGML_HRX_HIP_ADDON_SOURCES)
if (GGML_HRX_HIP_ADDON_DIR)
    get_filename_component(GGML_HRX_HIP_ADDON_PATH "${GGML_HRX_HIP_ADDON_DIR}" ABSOLUTE BASE_DIR "${CMAKE_SOURCE_DIR}")
    if (NOT IS_DIRECTORY "${GGML_HRX_HIP_ADDON_PATH}/kernels")
        message(FATAL_ERROR "GGML_HRX_HIP_ADDON_DIR=${GGML_HRX_HIP_ADDON_DIR}: no kernels/ directory")
    endif()
    file(GLOB _ggml_hrx_hip_addon_kernels CONFIGURE_DEPENDS "${GGML_HRX_HIP_ADDON_PATH}/kernels/*.hip")
    file(GLOB GGML_HRX_HIP_ADDON_SOURCES CONFIGURE_DEPENDS "${GGML_HRX_HIP_ADDON_PATH}/*.cpp" "${GGML_HRX_HIP_ADDON_PATH}/*.h")
    list(APPEND GGML_HRX_HIP_KERNEL_SOURCES ${_ggml_hrx_hip_addon_kernels})
    list(LENGTH _ggml_hrx_hip_addon_kernels _ggml_hrx_hip_addon_kernel_count)
    message(STATUS "GGML_HRX: HIP kernel add-on ${GGML_HRX_HIP_ADDON_PATH} (${_ggml_hrx_hip_addon_kernel_count} kernels)")
endif()

# Code objects are looked up by file stem, so stems must be unique across this directory and the add-on.
set(_ggml_hrx_hip_stems)
foreach(_source ${GGML_HRX_HIP_KERNEL_SOURCES})
    get_filename_component(_stem "${_source}" NAME_WE)
    if (_stem IN_LIST _ggml_hrx_hip_stems)
        message(FATAL_ERROR "GGML_HRX: two HIP kernels named '${_stem}' (${_source})")
    endif()
    list(APPEND _ggml_hrx_hip_stems "${_stem}")
endforeach()

separate_arguments(_ggml_hrx_hip_flags UNIX_COMMAND "${GGML_HRX_HIP_FLAGS}")

# amdclang++ locates the device-library bitcode at <resource-dir>/../../../amdgcn/bitcode. In a pip
# (TheRock-style) SDK that is not where the driver looks, so every changed .hip fails with "cannot find
# ROCm device library" while the already-built .hsaco hide it. Point at it unless the caller did.
if (NOT GGML_HRX_HIP_FLAGS MATCHES "--rocm-(device-lib-)?path")
    execute_process(COMMAND "${GGML_HRX_HIP_COMPILER}" --print-resource-dir
        OUTPUT_VARIABLE _ggml_hrx_hip_resource_dir OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    get_filename_component(_ggml_hrx_hip_device_lib
        "${_ggml_hrx_hip_resource_dir}/../../../amdgcn/bitcode" ABSOLUTE)
    if (IS_DIRECTORY "${_ggml_hrx_hip_device_lib}")
        list(APPEND _ggml_hrx_hip_flags "--rocm-device-lib-path=${_ggml_hrx_hip_device_lib}")
    endif()
endif()

# A kernel includes headers from its own directory (the add-on's kernels/*.h, the metadata header), and
# amdclang++ writes no depfile with --cuda-device-only: its -MD/-MF are reported "unused during
# compilation", so the DEPFILE below stays empty. Without these the code objects depend on the .hip alone,
# and a header-only change (hrx_build_metadata.h's fingerprint included) leaves every .hsaco stale while the
# build still succeeds. Coarse on purpose: a header recompiles the kernels that live beside it.
set(_ggml_hrx_hip_shared_headers)
file(GLOB _ggml_hrx_hip_shared_headers CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/hip/kernels/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/hip/kernels/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/hip/kernels/*.inc" "${CMAKE_CURRENT_SOURCE_DIR}/hip/kernels/*.cuh")

set(_ggml_hrx_hip_dir "${CMAKE_CURRENT_BINARY_DIR}/hip-code-objects")
set(_ggml_hrx_hip_addon_depends)   # engine#2935: the add-on content stamp, filled below when one is configured
# engine#2935: a `.hsaco` is keyed by kernel file STEM, so its path says nothing about which add-on tree produced it,
# and the only freshness signal is the mtime of the sources it DEPENDS on. A pin switch that preserves mtimes -- a
# staged copy, `cp -a`, an unpacked tarball -- therefore leaves every code object stale while the generated registry
# headers (`kernels/hrx_kernel_ids.h`, from `hrx_kernel_names.txt`) move with the checkout, and the mismatch is only
# found when a server loads a model ("26 HIP kernel registration(s) do not match their compiled code objects").
# This stamp carries a CONTENT identity of the add-on's kernels; adding it to DEPENDS makes that switch visible to
# ninja regardless of mtimes. Written only when the value changes, so an ordinary reconfigure rebuilds nothing.
#
# Two things that first version (fork #444) left open, both measured on a build tree (engine#2935):
#   - it hashed kernels/*.hip only, and at CONFIGURE time only. A header the kernels include (kernels/hrx_kernel_ids.h
#     is one: it decides every kernel symbol) replaced in place with an older mtime changed neither the stamp nor any
#     mtime ninja compares, and nothing re-ran CMake: `ninja` rebuilt 0 code objects and the library kept a kernel
#     symbol the header no longer names;
#   - it compared the stamp it read (which ends in the newline it was written with) against the identity without one,
#     so the two were never equal, the stamp was rewritten by every configure, and every re-run of CMake recompiled
#     all 64 code objects.
# The identity is now computed by hip/hip_addon_identity.py over every file the add-on contributes to the build
# (kernels/*, the matchers' *.cpp and *.h, addon.cmake): once here so the stamp exists, and again by every build.
# The rule below hangs off an output that is never created, so ninja always runs it, and because the script leaves
# the stamp alone when the identity is unchanged (CMake's ninja rules carry restat = 1) nothing downstream moves.
if (GGML_HRX_HIP_ADDON_DIR)
    set(_ggml_hrx_hip_addon_stamp "${_ggml_hrx_hip_dir}/addon-kernels.stamp")
    set(_ggml_hrx_hip_addon_identity_command ${Python3_EXECUTABLE}
        "${CMAKE_CURRENT_SOURCE_DIR}/hip/hip_addon_identity.py" "${_ggml_hrx_hip_addon_stamp}" "${GGML_HRX_HIP_ADDON_PATH}")
    file(MAKE_DIRECTORY "${_ggml_hrx_hip_dir}")
    execute_process(COMMAND ${_ggml_hrx_hip_addon_identity_command} RESULT_VARIABLE _ggml_hrx_hip_addon_identity_rc)
    if (NOT _ggml_hrx_hip_addon_identity_rc EQUAL 0)
        message(FATAL_ERROR "GGML_HRX: hip/hip_addon_identity.py could not stamp ${GGML_HRX_HIP_ADDON_PATH}")
    endif()
    set(_ggml_hrx_hip_addon_always "${_ggml_hrx_hip_dir}/addon-kernels.every-build")
    add_custom_command(OUTPUT "${_ggml_hrx_hip_addon_always}" COMMAND ${CMAKE_COMMAND} -E true VERBATIM)
    set_source_files_properties("${_ggml_hrx_hip_addon_always}" PROPERTIES SYMBOLIC TRUE)
    add_custom_command(
        OUTPUT "${_ggml_hrx_hip_addon_stamp}"
        COMMAND ${_ggml_hrx_hip_addon_identity_command}
        DEPENDS "${_ggml_hrx_hip_addon_always}" "${CMAKE_CURRENT_SOURCE_DIR}/hip/hip_addon_identity.py"
        COMMENT "HIP add-on identity"
        VERBATIM)
    set(_ggml_hrx_hip_addon_depends "${_ggml_hrx_hip_addon_stamp}")
    # The matchers too: a compiler depfile is mtime-based like everything else, and a matcher compiled against the
    # previous hrx_kernel_ids.h asks the new code objects for ids they no longer carry.
    foreach(_addon_source ${GGML_HRX_HIP_ADDON_SOURCES})
        if (_addon_source MATCHES "\\.cpp$")
            set_property(SOURCE "${_addon_source}" APPEND PROPERTY OBJECT_DEPENDS "${_ggml_hrx_hip_addon_stamp}")
        endif()
    endforeach()
endif()
file(MAKE_DIRECTORY "${_ggml_hrx_hip_dir}")

set(_ggml_hrx_hip_objects)
set(_ggml_hrx_hip_entries)
foreach(_source ${GGML_HRX_HIP_KERNEL_SOURCES})
    get_filename_component(_stem "${_source}" NAME_WE)
    get_filename_component(_source_dir "${_source}" DIRECTORY)
    # the headers beside this kernel, plus the backend's own if the kernel is an add-on
    file(GLOB _source_headers CONFIGURE_DEPENDS
        "${_source_dir}/*.h" "${_source_dir}/*.hpp" "${_source_dir}/*.inc" "${_source_dir}/*.cuh")
    set(_ggml_hrx_hip_kernel_headers ${_source_headers} ${_ggml_hrx_hip_shared_headers})
    foreach(_target ${GGML_HRX_HIP_TARGETS})
        set(_object "${_ggml_hrx_hip_dir}/${_stem}.${_target}.hsaco")
        add_custom_command(
            OUTPUT "${_object}"
            COMMAND "${GGML_HRX_HIP_COMPILER}" -x hip -std=c++17 --offload-arch=${_target} --cuda-device-only
                    --no-gpu-bundle-output ${_ggml_hrx_hip_flags}
                    -I "${_source_dir}" -I "${CMAKE_CURRENT_SOURCE_DIR}/hip/kernels"
                    -MD -MF "${_object}.d" -o "${_object}" "${_source}"
            DEPENDS "${_source}" ${_ggml_hrx_hip_kernel_headers} ${_ggml_hrx_hip_addon_depends}
            DEPFILE "${_object}.d"
            COMMENT "HIP code object ${_stem} (${_target})"
            VERBATIM)
        list(APPEND _ggml_hrx_hip_objects "${_object}")
        list(APPEND _ggml_hrx_hip_entries "${_stem}:${_target}:${_object}")
    endforeach()
endforeach()

set(GGML_HRX_HIP_CODE_OBJECTS_INC "${CMAKE_CURRENT_BINARY_DIR}/ggml-hrx-hip-code-objects.inc")
add_custom_command(
    OUTPUT "${GGML_HRX_HIP_CODE_OBJECTS_INC}"
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_CURRENT_SOURCE_DIR}/hip/embed_hip_code_objects.py"
            "${GGML_HRX_HIP_CODE_OBJECTS_INC}" ${_ggml_hrx_hip_entries}
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hip/embed_hip_code_objects.py" ${_ggml_hrx_hip_objects}
    COMMENT "Embedding HRX HIP code objects"
    VERBATIM)
add_custom_target(ggml-hrx-hip-code-objects DEPENDS "${GGML_HRX_HIP_CODE_OBJECTS_INC}")

# Code objects + kernel registry live with the kernel corpus (resolve_kernel_definition finds HIP
# kernels there); the loader that feeds the executable cache lives in ggml-hrx.
target_sources(ggml-hrx-kernel-corpus PRIVATE
    hip/hip-code-objects.cpp
    hip/hip-code-objects.h
    hip/hip-kernel-registry.cpp
    hip/hip-kernel-registry.h
    "${GGML_HRX_HIP_CODE_OBJECTS_INC}")
add_dependencies(ggml-hrx-kernel-corpus ggml-hrx-hip-code-objects)
target_sources(ggml-hrx PRIVATE
    hip/hip-kernel-loader.cpp
    hip/hip-kernel-loader.h
    hip/hip-capabilities.cpp
    hip/hip-capabilities.h
    hip/hip-dispatches.cpp
    hip/hip-dispatches.h
    hip/dispatch-hip-scale.cpp
    hip/dispatch-hip-set-rows.cpp
    hip/dispatch-hip-top-k.cpp
    hip/dispatch-hip-kda.cpp
    ${GGML_HRX_HIP_ADDON_SOURCES})
if (GGML_HRX_HIP_ADDON_DIR)
    target_compile_definitions(ggml-hrx PRIVATE GGML_HRX_HIP_ADDON)
endif()

# Standalone check that HRX loads and runs a hipcc code object (hip/kernels/hip_smoke.hip).
add_executable(ggml-hrx-hip-smoke hip/hip-smoke.cpp hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-hip-smoke PRIVATE hrx::hrx)
target_include_directories(ggml-hrx-hip-smoke PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-hip-smoke PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-hip-smoke ggml-hrx-hip-code-objects)

# Add-on extras (standalone harnesses, benches); paths in it resolve as in this file.
if (GGML_HRX_HIP_ADDON_DIR)
    include("${GGML_HRX_HIP_ADDON_PATH}/addon.cmake" OPTIONAL)
endif()
