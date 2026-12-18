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
// Placement claim for the SSM_SCAN gap-strided state-store CPY (common.copy_strided_dest_f32).
// Split from ggml-hrx.cpp so the device-free facts test can check C3: the copy may only be claimed
// when the SSM_SCAN it consumes stays on HRX too (scan_on_hrx).

#pragma once

struct ggml_tensor;

namespace ggml::hrx {

bool ssm_scan_state_copy_claim_supported(const ggml_tensor * op, bool scan_on_hrx);

}  // namespace ggml::hrx
