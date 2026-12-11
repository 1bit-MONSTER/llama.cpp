// #4036 step 2: the per-cycle draft width rule.
//
// The MTP draft loop used to always spend n_max slots. With HRX_MTP_ADAPT=1 the width for a
// cycle comes from common_speculative_adaptive_width(), which maximises
//
//     emitted(w) / cost(w),   emitted(w) = 1 + a1 + a1*a2 + ... + a1*...*aw
//
// over the measured per-width cycle costs. emitted(w) counts the drafted tokens that survive
// verification; cost(w) is relative to a width-0 cycle, so both sides scale together and box
// drift cancels. With the measured Qwen4 table one extra verified token per cycle is nearly
// free, the third and fourth are not, so a low first-slot acceptance must pick width 0 - that
// is the case the old "scale n_max by p" rule got wrong (it could never return 0).
//
// Width only decides how many slots are offered: a greedy run must emit the same tokens
// whatever width is picked. This test pins the rule that decides it.
//
//   ./tests/test-speculative-width
//
// Exit 0 pass, 1 fail.

#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <limits>

static int n_fail = 0;

static void expect(const char * what, int32_t got, int32_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %d, want %d\n", what, (int) got, (int) want);
        n_fail++;
    }
}

// measured on Qwen4-35B-A3B-UD-Q4_K_XL, 512-token coding prompt, strixhalo Vulkan0:
// 1.00 / 1.90 / 2.48 / 2.75 width-0 cycles for 1 / 2 / 3 / 4 verified tokens
static const float measured[] = { 1.00f, 1.90f, 2.48f, 2.75f };

// per-slot acceptance we actually measured on that box: 0.73 / 0.47 / 0.29
static const float real_accept[] = { 0.73f, 0.47f, 0.29f };

int main() {
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // the honest answer for our box: drafting loses at every width, so draft nothing
    expect("measured accepts -> 0", common_speculative_adaptive_width(real_accept, 3, 3, measured, 4), 0);

    // a perfect first slot cannot pay for a full cycle at 1.90, but a perfect chain can
    const float perfect[] = { 1.0f, 1.0f, 1.0f };
    expect("perfect chain", common_speculative_adaptive_width(perfect, 3, 3, measured, 4), 3);
    expect("high first slot", common_speculative_adaptive_width(real_accept, 1, 3, measured, 4), 0);

    // verify rows for free (flat cost): keep every slot
    const float flat[] = { 1.0f, 1.0f, 1.0f, 1.0f };
    expect("flat cost -> ceiling", common_speculative_adaptive_width(real_accept, 3, 3, flat, 4), 3);

    // a cheap table would make the same acceptance profitable: the table is the lever
    const float cheap[] = { 1.00f, 1.10f, 1.20f, 1.30f };
    expect("cheap table -> 2", common_speculative_adaptive_width(real_accept, 3, 3, cheap, 4), 2);

    // a tie keeps the narrower width (never pay for a slot that only breaks even)
    const float even[] = { 1.0f, 2.0f };
    const float one[]  = { 1.0f };
    expect("tie keeps narrow", common_speculative_adaptive_width(one, 1, 1, even, 2), 0);

    // a one-entry table (HRX_MTP_COSTS="2.0") is flat, not extrapolated from its own total: the wider
    // cycle must not be charged 2.0 more per slot just because the table has one row
    const float single[] = { 2.0f };
    expect("single-entry table is flat", common_speculative_adaptive_width(real_accept, 3, 3, single, 1), 3);

    // unknown history: not enough information to widen, so do not draft
    expect("null accepts",  common_speculative_adaptive_width(nullptr, 0, 3, measured, 4), 0);
    expect("no slots known", common_speculative_adaptive_width(real_accept, 0, 3, measured, 4), 0);

    // never outside [0, n_max], and never wider than the ceiling
    for (int32_t n_max = 0; n_max <= 8; ++n_max) {
        for (int k = 0; k <= 20; ++k) {
            float a[8] = { 0 };
            for (int j = 0; j < 8; ++j) {
                a[j] = (float) k / 20.0f;
            }
            const int32_t w = common_speculative_adaptive_width(a, 8, n_max, measured, 4);
            if (w < 0 || w > n_max) {
                fprintf(stderr, "FAIL range k=%d n_max=%d: got %d\n", k, (int) n_max, (int) w);
                n_fail++;
            }
        }
    }

    // a NaN or >1 slot acceptance is treated as no chance / certain, not as garbage
    const float bad[] = { nan, 3.0f, 0.5f };
    const int32_t w_bad = common_speculative_adaptive_width(bad, 3, 3, measured, 4);
    if (w_bad < 0 || w_bad > 3) {
        fprintf(stderr, "FAIL NaN slot: got %d\n", (int) w_bad);
        n_fail++;
    }

    // monotone in the first slot: better acceptance never drafts less
    for (int32_t n_max = 1; n_max <= 4; ++n_max) {
        int32_t prev = 0;
        for (int k = 0; k <= 20; ++k) {
            float a[3] = { (float) k / 20.0f, (float) k / 20.0f, (float) k / 20.0f };
            const int32_t w = common_speculative_adaptive_width(a, 3, n_max, measured, 4);
            if (w < prev) {
                fprintf(stderr, "FAIL monotone n_max=%d: %d < %d\n", (int) n_max, (int) w, (int) prev);
                n_fail++;
            }
            prev = w;
        }
    }

    if (n_fail != 0) {
        fprintf(stderr, "%d check(s) failed\n", n_fail);
        return 1;
    }

    printf("test-speculative-width: all checks passed\n");
    return 0;
}
