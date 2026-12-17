// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once
// Reader shim for the old meaning of ggml type 43.
//
// Until the v1.1.1 sync this fork kept 43 and 44 reserved for the CIRU publisher's C1_G16 K=2560 and K=640
// tensors (it never decoded them; it refused them by number). Upstream then took 43 for GGML_TYPE_F8_E4M3, and
// this fork follows upstream; its own reservation for the two CIRU widths moved to 243 and 244. A CIRU vendor
// file still writes 43, so without this check its K=2560 codes would be read as FP8 bytes.
//
// A C1_G16 tensor never ships alone: <weight>.c1_rows and <weight>.c1_table sit beside it (ggml-c1.h). An FP8
// tensor has no such companions. So a type-43 tensor with either companion is a CIRU K=2560 tensor, and the
// load is refused with its name and the way out.

#include "ggml.h"

#include <stdexcept>
#include <string>

inline bool llama_ciru_is_old43(struct ggml_context * ctx, const struct ggml_tensor * t) {
    if (ctx == nullptr || t == nullptr || t->type != GGML_TYPE_F8_E4M3) {
        return false;
    }
    const std::string name = t->name;
    return ggml_get_tensor(ctx, (name + ".c1_rows").c_str())  != nullptr ||
           ggml_get_tensor(ctx, (name + ".c1_table").c_str()) != nullptr;
}

inline void llama_ciru_refuse_old43(struct ggml_context * ctx, const struct ggml_tensor * t) {
    if (!llama_ciru_is_old43(ctx, t)) {
        return;
    }
    throw std::runtime_error(
            std::string("tensor '") + t->name + "' is ggml type 43 with c1_rows/c1_table companions: it is a CIRU "
            "C1_G16 K=2560 tensor written with the publisher's old number, not FP8 (43 is GGML_TYPE_F8_E4M3 since the "
            "v1.1.1 sync). This build does not decode K=2560. Way out: repack the file to Q8_0 with the engine's "
            "tools/ciru_c1.py repack, then load the repacked file");
}
