// Copyright 2026 The 1bit Authors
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
//
// ds4-format GGUFs (written for antirez's ds4 engine, e.g. antirez/glm-5.3-flash-gguf) carry the same weights as
// a convert_hf_to_gguf.py GGUF under other key and tensor names (engine#3849). The loader maps them here onto the
// names conversion/glm.py writes, so the model code reads one layout. Nothing is guessed from data: a key or tensor
// is mapped only when its ds4 name is present and the canonical name is absent.

#pragma once

#include "llama.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>

struct gguf_context;
struct ggml_tensor;

struct llama_ds4_compat {
    bool active = false;                          // the file is a ds4-format GGUF of a mapped architecture
    std::map<std::string, std::string> renames;   // ds4 tensor name -> canonical tensor name
    std::set<std::string> neg_exp;                // canonical tensors whose file data is x and must hold -exp(x)
    std::set<std::string> keys_set;               // canonical keys this mapping wrote (logged)
};

// Detects a ds4-format GGUF of `arch` and rewrites its metadata in place (canonical keys added; MLA key/value
// lengths moved to their *_mla keys). Tensors are renamed one by one with llama_ds4_compat_rename.
// Returns .active == false and changes nothing for any other file.
LLAMA_API llama_ds4_compat llama_ds4_compat_apply(gguf_context * meta, const std::string & arch);

// Renames a tensor (blk.N.<ds4 name>) of an active mapping to its canonical name, in `cur` (if not null) and in
// `name`, and records it (renames, neg_exp). Works per tensor, so split files are covered. Returns true if renamed.
LLAMA_API bool llama_ds4_compat_rename(llama_ds4_compat & compat, struct ggml_tensor * cur, std::string & name);

// In-place -exp(x) on F32 values (the ds4 file stores A_log, the model code reads -exp(A_log)).
LLAMA_API void llama_ds4_compat_neg_exp(float * data, size_t n);

// A u32 key read from a GGUF that stored it as u64: accepted when the value fits (engine#3849: ds4 writes
// context_length as u64). Returns false if the key is not u64 or the value does not fit.
LLAMA_API bool llama_gguf_u64_as_u32(const gguf_context * meta, int64_t kid, uint32_t & out);
