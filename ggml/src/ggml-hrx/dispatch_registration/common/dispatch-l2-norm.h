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

#include "dispatch_registration/dispatch-registry.h"

namespace ggml::hrx {

// Orchestrator 2026-12-19 (option 1, gap op 2): standalone f32 L2_NORM (ggml_l2_norm_f32).
void register_l2_norm_dispatches(DispatchRegistryBuilder & registry);

}  // namespace ggml::hrx
