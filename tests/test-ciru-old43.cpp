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

// A type-43 tensor with C1 companions is a CIRU K=2560 tensor under the publisher's old number: the loader must
// refuse it by name and say how to get out. A type-43 tensor without companions is upstream's FP8 and must not
// be refused by this check.

#include "llama.h"
#include "llama-model-loader.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <string>
#include <vector>

static void make_gguf(const std::string & path, bool companions) {
    struct ggml_init_params ip = { 16 * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);

    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 1);

    struct ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F8_E4M3, 32, 4);
    ggml_set_name(t, "blk.0.test.weight");
    gguf_add_tensor(g, t);
    if (companions) {
        struct ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 4);
        ggml_set_name(rows, "blk.0.test.weight.c1_rows");
        gguf_add_tensor(g, rows);
        struct ggml_tensor * table = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 512);
        ggml_set_name(table, "blk.0.test.weight.c1_table");
        gguf_add_tensor(g, table);
    }

    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
}

static bool load(const std::string & path, std::string & message) {
    std::vector<std::string> splits;
    try {
        llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, LLAMA_LOAD_MODE_NONE,
                              false, false, false, nullptr, nullptr, 0);
        return true;
    } catch (const std::exception & e) {
        message = e.what();
        return false;
    }
}

int main() {
    int failures = 0;

    {
        const std::string path = "test-ciru-old43-c1.gguf";
        make_gguf(path, true);
        std::string msg;
        const bool accepted = load(path, msg);
        const bool ok = !accepted &&
                        msg.find("blk.0.test.weight") != std::string::npos &&
                        msg.find("K=2560") != std::string::npos &&
                        msg.find("ciru_c1.py repack") != std::string::npos;
        std::printf("%s old-43 CIRU file: %s%s\n", ok ? "ok  " : "FAIL", accepted ? "accepted" : "refused: ", msg.c_str());
        failures += !ok;
        std::remove(path.c_str());
    }
    {
        const std::string path = "test-ciru-old43-fp8.gguf";
        make_gguf(path, false);
        std::string msg;
        const bool accepted = load(path, msg);
        const bool ok = accepted || msg.find("CIRU") == std::string::npos;
        std::printf("%s FP8 file without companions: %s%s\n", ok ? "ok  " : "FAIL", accepted ? "accepted" : "refused for another reason: ", msg.c_str());
        failures += !ok;
        std::remove(path.c_str());
    }

    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
