// How the parent reads a finished child in test-llama-archs.
//
// The registry skip is a CHILD-side decision: it marks the row skipped, leaves `all_ok` alone, and main returns
// `all_ok ? 0 : 1` (engine#4083 / fork#634). A pure registry skip therefore exits 0, and "exit 0 plus the message"
// is what makes the skip sound rather than a coincidence. The corollary is the one #636 got wrong: a NON-ZERO exit
// is a failure *whatever the child also printed*, because the only way to see both is a child that printed the
// message and then failed something else -- exactly the case that must stay a failure.
//
// Kept as a pure function, with no device and no process spawn in it, so tests/test-llama-archs-classify.cpp can pin
// that direction: see the arm that feeds (exited, 1, message) and expects Failed.
#pragma once

#include <string>

namespace llama_archs {

// The exact phrase a backend prints when this device is not served by the HRX dispatch registry.
static constexpr const char * kRegistrySkipMessage = "no HRX dispatch registry for target ";

enum class ChildOutcome {
    Passed,           // exited 0, nothing to report
    SkippedRegistry,  // exited 0 and said why: the device has no dispatch registry
    Failed,           // anything else, including a non-zero exit that also printed the skip message
};

inline ChildOutcome classify_child_exit(bool exited, int exit_code, const std::string & child_err) {
    if (!exited) {
        return ChildOutcome::Failed;  // signalled or otherwise not a normal exit
    }
    if (exit_code != 0) {
        return ChildOutcome::Failed;  // whatever it printed on the way out
    }
    if (child_err.find(kRegistrySkipMessage) != std::string::npos) {
        return ChildOutcome::SkippedRegistry;
    }
    return ChildOutcome::Passed;
}

}  // namespace llama_archs
