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
#include "graph/graph.h"

namespace ggml::hrx {

// A 5-input FLASH_ATTN_EXT whose fifth input is F32 sinks, one per query head.
bool attention_sinks_supported(const Graph & graph, const GraphNode & node);

// Appends the in-place sink rescale of the node's output (run after the FlashAttention dispatch).
bool append_attention_sink_dispatch(const Graph & graph, const GraphNode & node, DispatchMatch & dispatch_match);

// BACKLOG line 76 (#3849): the same rescale for a FLASH_ATTN_EXT whose dim 3 carries KV streams (q [d, tokens, heads,
// streams], key [d, capacity, kv_heads, streams], mask [key_count, tokens, 1, streams], output [dv, heads, tokens,
// streams]), once per stream with each binding at that stream's nb[3]. The caller
// (dispatch-flash-attention-streams.cpp) has checked the per-stream layouts; the sinks, one per query head, are shared
// by every stream.
bool append_attention_sink_streams_dispatches(const Graph &     graph,
                                              const GraphNode & node,
                                              DispatchMatch &   dispatch_match);

}  // namespace ggml::hrx
