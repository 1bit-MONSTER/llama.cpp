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

// Where a graph's host time goes (engine #572). GGML_HRX_HOST_GAP=1 turns on two cheap
// steady_clock reads per phase and an atexit summary on stderr: the totals per phase and the
// per-graph replay accounting the executor already computes (build, launch, dispatches). Device
// kernel time is not in here. It CANNOT be taken from rocprofv3 on this route: the HRX runtime dlopens its own
// ROCr and writes its own AQL packets, so rocprofv3 exits 0 and writes no trace at all (docs/hrx.md:994,
// docs/bench.md:121). The per-dispatch device time that pairs with these host gaps comes from the backend's own CSV
// instead -- `GGML_HRX_LOG_DISPATCH_CSV=...` with `GGML_HRX_DISABLE_GRAPH_REPLAY=1` -- and the two together are what
// the host/device gap is measured from (BACKLOG, pi-recut 12-11). Off, this compiles to an
// `if (enabled)` on a cached static and costs nothing.

#ifndef GGML_HRX_HOST_GAP_PROFILE_H
#define GGML_HRX_HOST_GAP_PROFILE_H

#include <cstdint>

namespace ggml::hrx {

bool host_gap_enabled();

// Times one named phase of the host path while in scope.
class HostGapScope {
  public:
    explicit HostGapScope(const char * phase);
    ~HostGapScope();

    HostGapScope(const HostGapScope &)             = delete;
    HostGapScope & operator=(const HostGapScope &) = delete;

  private:
    const char * phase_    = nullptr;
    uint64_t     start_ns_ = 0;
};

// One graph compute, as the executor already accounts it.
void host_gap_begin_graph();
void host_gap_end_graph(uint64_t wall_ns, uint64_t build_ns, uint64_t launch_ns, uint64_t dispatches);

}  // namespace ggml::hrx

#endif  // GGML_HRX_HOST_GAP_PROFILE_H
