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
//
// Compile-time rename shim for the upstream experimental HRX backend.
//
// The upstream sources include "ggml-hrx.h" and declare/define the public C API and the backend
// name under our own names. This directory is first on their include path, so the tokens are
// renamed here without editing any file under ggml/src/ggml-hrx-upstream/: the backend registers as
// HRXU (devices HRXU0..), its C API is ggml_backend_hrxu_*, and both backends can live in one
// process.

#pragma once

#define ggml_backend_hrx_init             ggml_backend_hrxu_init
#define ggml_backend_is_hrx               ggml_backend_is_hrxu
#define ggml_backend_hrx_get_device_count ggml_backend_hrxu_get_device_count
#define ggml_backend_hrx_buffer_type      ggml_backend_hrxu_buffer_type
#define ggml_backend_hrx_reg              ggml_backend_hrxu_raw_reg

#include "ggml-hrx-upstream.h"

// Upstream's header defines GGML_HRX_NAME; the backend name it reports and the device names it
// builds (GGML_HRX_NAME + index) must not collide with ours ("HRX", HRX0..).
#undef GGML_HRX_NAME
#define GGML_HRX_NAME "HRXU"

// The registry entry point is wrapped by our glue (ggml-hrx-upstream-gap.cpp) so its devices report
// GGML_BACKEND_DEVICE_TYPE_ACCEL: the shim renames upstream's function to ggml_backend_hrxu_raw_reg
// and the upstream translation unit must not emit the dynamic-backend entry point
// (ggml_backend_init); the glue defines it for ggml_backend_hrxu_reg instead.
#include "ggml-backend-impl.h"
#undef GGML_BACKEND_DL_IMPL
#define GGML_BACKEND_DL_IMPL(reg_fn)
