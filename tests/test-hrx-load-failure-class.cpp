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

// Host test for runtime/load-failure-class.h: the class of a kernel-load failure, from strings measured on this box.
// Pure -- no device, no model, ~0 s.
//
// The case it exists for (engine#4091, #4094): a run on strixhalo printed `load_kernel_executable: <withheld:
// GGML_HRX_REPORT=1>` and then 69 to 910 `failed to prepare command` lines, so every reader of the log -- including
// the two issues -- had to guess whether that was one kernel or the whole runtime. It was the whole runtime: the AMDF
// code publisher had closed, which `code_queue.c` documents as "closed for good". The text that says so contains no
// kernel name, so it can be classified and printed with the gate closed.

#include "runtime/load-failure-class.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#define REQUIRE(condition)                                                                           \
    do {                                                                                             \
        if (!(condition)) {                                                                          \
            std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (false)

using ggml::hrx::classify_load_failure;
using ggml::hrx::load_failure_advice;
using ggml::hrx::load_failure_class_name;
using ggml::hrx::LoadFailureClass;

int main() {
    // The exact text captured on strixhalo 2026-12-10 from the shipped HRX build (hrx-system 74e4fa85), abridged only
    // at the kernel key in front of it -- which is what the gate withholds and what this class deliberately ignores.
    const char * closed =
        "hrx-system/runtime/src/iree/hal/driver/amd/gpu/code_queue.c:371: DEADLINE_EXCEEDED; "
        "[compute code publisher is closed] libamdf API status 0x00000007";
    REQUIRE(classify_load_failure(closed) == LoadFailureClass::PublisherClosed);
    REQUIRE(std::strcmp(load_failure_class_name(LoadFailureClass::PublisherClosed), "publisher-closed") == 0);
    // It must carry advice that says the run cannot recover: that is the sentence the two issues needed.
    const char * closed_advice = load_failure_advice(LoadFailureClass::PublisherClosed);
    REQUIRE(closed_advice != nullptr);
    REQUIRE(std::strstr(closed_advice, "has to be restarted") != nullptr);
    REQUIRE(std::strstr(closed_advice, "every later kernel load will fail") != nullptr);

    // A publication that outlived its budget is the case the loader already retries (publication-timeout.h, engine#3916);
    // its text is the one `is_publication_timeout` matches, and the two classifiers must agree on it.
    const char * timeout =
        "code_queue.c:371: DEADLINE_EXCEEDED; [wait for compute code publication] libamdf API status 0x00000007";
    REQUIRE(classify_load_failure(timeout) == LoadFailureClass::PublicationTimeout);
    REQUIRE(std::strcmp(load_failure_class_name(LoadFailureClass::PublicationTimeout), "publication-timeout") == 0);

    // A CLOSED publisher is not a publication timeout even though both are DEADLINE_EXCEEDED: retrying a latched
    // publisher is futile, and a classifier that folded the two together would have the loader retry into the latch
    // and report it as a straggling publication.
    REQUIRE(classify_load_failure(closed) != LoadFailureClass::PublicationTimeout);

    // Anything else stays unclassified, and unclassified says nothing rather than inventing a cause.
    REQUIRE(classify_load_failure("hrx-system: invalid ELF header") == LoadFailureClass::Other);
    REQUIRE(classify_load_failure("") == LoadFailureClass::Other);
    REQUIRE(std::strcmp(load_failure_class_name(LoadFailureClass::Other), "unclassified") == 0);
    REQUIRE(load_failure_advice(LoadFailureClass::Other) == nullptr);
    // "DEADLINE_EXCEEDED" alone is not enough, and neither is the label alone: the pair is what publication-timeout
    // means, which is the same rule is_publication_timeout encodes.
    REQUIRE(classify_load_failure("DEADLINE_EXCEEDED") == LoadFailureClass::Other);
    REQUIRE(classify_load_failure("wait for compute code publication") == LoadFailureClass::Other);

    std::printf("load-failure-class: all checks passed\n");
    return 0;
}
