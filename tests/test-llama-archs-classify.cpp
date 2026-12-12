// The arm the parent-skip fix needs, with no device and no HRX anywhere: it feeds the classifier the four shapes a
// finished child can have, and pins the direction #636 got wrong -- a child that prints the registry message AND
// exits non-zero is a FAILURE, not a skip. A future edit that "counts any row mentioning the registry as skipped"
// fails here instead of turning a real failure green (BACKLOG 12-12, cl-review, follow-up to fork#636).
#include "llama-archs-child-outcome.h"

#include <cstdio>
#include <string>

static int g_failed = 0;
static int g_arms   = 0;

static const char * name(llama_archs::ChildOutcome o) {
    switch (o) {
        case llama_archs::ChildOutcome::Passed:          return "Passed";
        case llama_archs::ChildOutcome::SkippedRegistry: return "SkippedRegistry";
        case llama_archs::ChildOutcome::Failed:          return "Failed";
    }
    return "?";
}

static void check(const char * label, bool exited, int code, const std::string & err,
                  llama_archs::ChildOutcome want) {
    ++g_arms;
    const auto got = llama_archs::classify_child_exit(exited, code, err);
    if (got != want) {
        ++g_failed;
        std::printf("FAIL %-46s exit=%s%d want=%s got=%s\n", label, exited ? "" : "sig/", code,
                    name(want), name(got));
    }
}

int main() {
    using llama_archs::ChildOutcome;
    const std::string msg = std::string(llama_archs::kRegistrySkipMessage) + "gfx1151\n";

    // the ordinary outcomes
    check("a clean child",                    true,  0, "",                              ChildOutcome::Passed);
    check("a clean child with warnings",      true,  0, "warn: something\n",             ChildOutcome::Passed);

    // the skip: the child exited 0 and said why
    check("registry skip",                    true,  0, msg,                             ChildOutcome::SkippedRegistry);
    check("registry skip among other lines",  true,  0, "I loading\n" + msg + "I done\n", ChildOutcome::SkippedRegistry);

    // THE CASE THIS EXISTS FOR: the message plus a non-zero exit is a failure, every time
    check("message AND exit 1",               true,  1, msg,                             ChildOutcome::Failed);
    check("message AND exit 2",               true,  2, msg,                             ChildOutcome::Failed);
    check("message AND exit 77 (skip code)",  true, 77, msg,                             ChildOutcome::Failed);
    check("message AND signalled",            false, 0, msg,                             ChildOutcome::Failed);

    // ordinary failures, no message
    check("exit 1, other error",              true,  1, "error: cannot load\n",           ChildOutcome::Failed);
    check("signalled, no message",            false, 0, "",                              ChildOutcome::Failed);

    // a near miss is not the message
    check("mentions the registry, not the phrase", true, 0, "no dispatch registry for target gfx1151\n", ChildOutcome::Passed);

    if (g_failed != 0) {
        std::printf("%d of %d arm(s) FAILED\n", g_failed, g_arms);
        return 1;
    }
    std::printf("all %d checks passed\n", g_arms);
    return 0;
}
