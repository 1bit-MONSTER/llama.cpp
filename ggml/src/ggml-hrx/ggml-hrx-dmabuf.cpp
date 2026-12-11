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

#include "ggml-hrx-dmabuf.h"

#include <cstdint>

namespace ggml::hrx {

bool export_dmabuf(hrx_buffer_t buffer, int * fd, size_t * offset) {
    uint64_t off = 0;
    const hrx_status_t status = hrx_buffer_export_dmabuf(buffer, fd, &off);
    if (!hrx_status_is_ok(status)) {
        hrx_status_ignore(status);
        return false;
    }
    *offset = (size_t) off;
    return true;
}

}  // namespace ggml::hrx
