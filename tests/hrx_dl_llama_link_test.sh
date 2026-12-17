#!/usr/bin/env bash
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
# GGML_BACKEND_DL=ON build (the release shape): ggml-hrx is a MODULE, loaded at run time, so libllama must not
# reference a symbol that only the module defines. Fork #673 added one (ggml::hrx::hrx_hip_addon_has_iq2s(), called
# from src/llama-hrx-admission.cpp) and the module-backend build with the add-on stopped linking:
#   ld.lld: error: undefined reference: ggml::hrx::hrx_hip_addon_has_iq2s()
# (cl-qkern, 12-17 11:46; `nm -D --undefined-only bin/libllama.so` showed it as U). libllama's admission must stay
# header-inline over ggml types only.
#
# usage: tests/hrx_dl_llama_link_test.sh <path to libllama.so>
set -uo pipefail

lib=${1:?usage: hrx_dl_llama_link_test.sh <path to libllama.so>}
if [ ! -e "$lib" ]; then
    echo "FAIL no libllama at $lib"
    exit 1
fi
if ! command -v nm >/dev/null 2>&1; then
    echo "nm not available; skipping the undefined-symbol check"
    exit 77
fi

# Demangled names (nm -C): the modules' namespace is ggml::hrx. An nm that cannot read the library is a FAILURE --
# an empty answer from a broken tool must not read as "no undefined symbols" (fork #673 review 13:13).
undef=$(nm -D -C --undefined-only "$lib" 2>&1) || {
    echo "FAIL nm could not read $lib:"
    printf '%s\n' "$undef" | head -3
    exit 1
}
hits=$(printf '%s\n' "$undef" | grep 'ggml::hrx' || true)
if [ -n "$hits" ]; then
    echo "FAIL libllama references ggml-hrx symbols (a DL=ON build loads that module at run time):"
    printf '  %s\n' $hits
    exit 1
fi
echo "ok   libllama has no undefined ggml-hrx symbol (DL module boundary clean)"
exit 0
