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

// Host test for the refusal-folding policy in runtime/../hrx-1bit-safety.h (engine#4088). Pure -- no device, ~0 s.
//
// The case it exists for: a 16.45 GiB MoE against a forced 12000 MiB budget refused 81 times, once per weight
// (108.0 MiB x31, 132.0 MiB x8, 1.0 MiB x9, 0.7 MiB x8, 0.6 MiB x8, 243.4 MiB x1, ...), each line carrying the ledger and
// none carrying the count. The policy here keeps the first refusal, keeps any NEW MAXIMUM (that is information), and
// folds the rest into one summary every kPoolRefusalSummaryEvery, so a reader sees ~4 lines instead of 81.

#include "hrx-1bit-safety.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#define REQUIRE(condition)                                                                           \
    do {                                                                                             \
        if (!(condition)) {                                                                          \
            std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (false)

using ggml::hrx::onebit::kPoolRefusalSummaryEvery;
using ggml::hrx::onebit::pool_refusal_reset;
using ggml::hrx::onebit::pool_refusal_summary;
using ggml::hrx::onebit::PoolRefusalLogAction;
using ggml::hrx::onebit::record_pool_refusal;

namespace {

constexpr size_t kMiB = 1024 * 1024;

}  // namespace

int main() {
    // 1. The first refusal of a wave prints in full: the line the issues quote stays byte-identical.
    pool_refusal_reset();
    REQUIRE(record_pool_refusal(108 * kMiB) == PoolRefusalLogAction::Full);

    // 2. A stream of same-or-smaller weights is silent, so 81 refusals do not become 81 lines...
    for (int i = 0; i < 10; ++i) REQUIRE(record_pool_refusal(108 * kMiB) == PoolRefusalLogAction::Silent);

    // 3. ... but a LARGER request is new information and prints in full, and it clears the folding counter.
    REQUIRE(record_pool_refusal(243 * kMiB) == PoolRefusalLogAction::Full);
    REQUIRE(record_pool_refusal(108 * kMiB) == PoolRefusalLogAction::Silent);

    // 4. After kPoolRefusalSummaryEvery silent refusals one summary appears, and the counter restarts.
    {
        pool_refusal_reset();
        REQUIRE(record_pool_refusal(64 * kMiB) == PoolRefusalLogAction::Full);  // count 1, since_log 0
        size_t silent = 0, summaries = 0;
        for (size_t i = 0; i < kPoolRefusalSummaryEvery * 2; ++i) {
            switch (record_pool_refusal(64 * kMiB)) {
                case PoolRefusalLogAction::Silent: ++silent; break;
                case PoolRefusalLogAction::Summary: ++summaries; break;
                case PoolRefusalLogAction::Full: REQUIRE(false); break;
            }
        }
        // Two summary periods of identical weights: one summary per period, everything else silent.
        REQUIRE(summaries == 2);
        REQUIRE(silent == kPoolRefusalSummaryEvery * 2 - 2);
    }

    // 5. A reserve that fit ends the wave: the next program's first refusal prints in full again, not as a continuation
    //    of the previous program's count.
    pool_refusal_reset();
    REQUIRE(record_pool_refusal(128 * kMiB) == PoolRefusalLogAction::Full);
    REQUIRE(record_pool_refusal(128 * kMiB) == PoolRefusalLogAction::Silent);
    pool_refusal_reset();  // what a successful reserve does
    REQUIRE(record_pool_refusal(16 * kMiB) == PoolRefusalLogAction::Full);

    // 6. The folded line carries the count, the largest request, the ledger and the issue: a reader must be able to tell
    //    one wall from N problems without the 81 lines it replaced.
    const std::string summary = pool_refusal_summary(81, 243 * kMiB + kMiB / 2, 11976 * kMiB, 12000 * kMiB);
    REQUIRE(summary.find("81 refusal(s) so far") != std::string::npos);
    REQUIRE(summary.find("largest 243.5 MiB") != std::string::npos);
    REQUIRE(summary.find("ledger 11976.0 of 12000.0 MiB") != std::string::npos);
    REQUIRE(summary.find("same wall") != std::string::npos);
    REQUIRE(summary.find("engine#4088") != std::string::npos);
    // and the two levers, because the weights term is the one a batch size cannot fix
    REQUIRE(summary.find("GGML_HRX_POOL_LIMIT_MB") != std::string::npos);
    REQUIRE(summary.find("-ngl") != std::string::npos);

    std::printf("pool-refusal-fold: all checks passed\n");
    return 0;
}
