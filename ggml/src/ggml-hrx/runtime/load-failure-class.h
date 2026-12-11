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

#include <string_view>

namespace ggml::hrx {

// Why a kernel executable failed to load, as a class the log may print (engine#4091, #4094).
//
// The raw text names the kernel key -- target, content hash, kernel name, recipe and workload -- which is the private
// part of this runtime, so `disclosed()` withholds it unless GGML_HRX_REPORT=1. The class does not name anything, so
// it can be printed always: on this box a run that lost its code publisher reported `load_kernel_executable:
// <withheld: GGML_HRX_REPORT=1>` thirteen times and then 69 to 910 `failed to prepare command` lines, with nothing in
// the log saying that every one of them was the same non-kernel fact.
enum class LoadFailureClass {
    // Nothing recognised: the detail stays behind the gate.
    Other,
    // A publication that outlived its budget; the compiled kernel is good and the loader retries it
    // (runtime/publication-timeout.h, engine#3916).
    PublicationTimeout,
    // The AMDF code publisher is closed for this process. `hrx-system`'s code_queue.c says of the latched status:
    // "|failure| (which means the publisher is closed for good)". Every later kernel load returns the same status
    // without trying, so one transient failure becomes a graph in which every command fails to prepare, and no
    // amount of retrying helps -- the process has to be restarted (engine#4091).
    PublisherClosed,
};

inline LoadFailureClass classify_load_failure(std::string_view message) {
    // Measured, strixhalo 2026-12-10, shipped HRX build: "hrx-system/runtime/src/iree/hal/driver/amd/gpu/
    // code_queue.c:371: DEADLINE_EXCEEDED; [compute code publisher is closed] libamdf API status 0x00000007".
    if (message.find("compute code publisher is closed") != std::string_view::npos) return LoadFailureClass::PublisherClosed;
    if (message.find("wait for compute code publication") != std::string_view::npos &&
        message.find("DEADLINE_EXCEEDED") != std::string_view::npos)
        return LoadFailureClass::PublicationTimeout;
    return LoadFailureClass::Other;
}

// The class name, for a log line that has to stay safe to paste in public.
inline const char * load_failure_class_name(LoadFailureClass failure_class) {
    switch (failure_class) {
        case LoadFailureClass::PublisherClosed: return "publisher-closed";
        case LoadFailureClass::PublicationTimeout: return "publication-timeout";
        case LoadFailureClass::Other: break;
    }
    return "unclassified";
}

// One sentence of what it means and what to do, or nullptr when there is nothing to add beyond the detail itself.
inline const char * load_failure_advice(LoadFailureClass failure_class) {
    switch (failure_class) {
        case LoadFailureClass::PublisherClosed:
            return "the compute code publisher is closed for this process, so every later kernel load will fail too: "
                   "this run cannot recover and the process has to be restarted. The kernel and the graph are not "
                   "at fault, and the earlier kernel-load line in this log says why it closed (engine#4091).";
        case LoadFailureClass::PublicationTimeout:
            return "the publication outlived its budget and is retried; if the retry also fails the run is over.";
        case LoadFailureClass::Other: break;
    }
    return nullptr;
}

}  // namespace ggml::hrx
