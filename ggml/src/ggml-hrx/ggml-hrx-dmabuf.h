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

#include <cstddef>

#include "hrx_runtime.h"

namespace ggml::hrx {

// Export an HRX buffer as an independently owned dma-buf, so another device
// (Vulkan, or the NPU through engine#753's importer) can map the same bytes
// with no copy. |offset| locates the buffer's first byte in the exported
// object, which may be larger than the buffer (a pooled suballocation).
bool export_dmabuf(hrx_buffer_t buffer, int * fd, size_t * offset);

}  // namespace ggml::hrx
