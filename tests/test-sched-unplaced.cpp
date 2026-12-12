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

// A node that no backend supports must be named when the scheduler gives up on it (engine BACKLOG, 12-11: a
// clef-omni load died on a bare `GGML_ASSERT(*cur_backend_id != -1)` in ggml_backend_sched_split_graph's pass 4, and
// the report could not say which op was unplaceable). The child builds a CPU-only scheduler and reserves a graph with
// one CPY into IQ2_XXS -- the CPU backend declines it (no from_float) -- and the parent checks that the abort names the
// node, its op and its type.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <string>

#if defined(_WIN32)
int main() {
    std::printf("test-sched-unplaced: skipped (needs fork/waitpid)\n");
    return 0;
}
#else
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>

static void child_reserve_unplaceable() {
    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_IQ2_XXS, 256);
    ggml_tensor * c = ggml_cpy(ctx, a, b);
    ggml_set_name(c, "unplaced_cpy");
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t backends[1] = { cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 1, 64, false, true);
    ggml_backend_sched_reserve(sched, gf);   // must not return: nothing can place the CPY
    std::printf("REACHED_AFTER_RESERVE\n");
    std::fflush(stdout);
    _exit(0);
}

int main() {
    int fds[2];
    if (pipe(fds) != 0) { std::perror("pipe"); return 1; }
    const pid_t pid = fork();
    if (pid < 0) { std::perror("fork"); return 1; }
    if (pid == 0) {
        close(fds[0]);
        dup2(fds[1], 1);
        dup2(fds[1], 2);
        child_reserve_unplaceable();
    }
    close(fds[1]);
    std::string out;
    char buf[4096];
    for (ssize_t n; (n = read(fds[0], buf, sizeof buf)) > 0;) out.append(buf, size_t(n));
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);

    int fails = 0;
    auto check = [&](bool ok, const char * what) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
        fails += ok ? 0 : 1;
    };
    check(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT, "the scheduler aborts on a node no backend supports");
    check(out.find("REACHED_AFTER_RESERVE") == std::string::npos, "reserve does not return with the node unplaced");
    check(out.find("unplaced_cpy") != std::string::npos, "the abort names the node");
    check(out.find("CPY") != std::string::npos, "the abort names the op");
    check(out.find("iq2_xxs") != std::string::npos, "the abort names the node's type");
    check(out.find("CPU") != std::string::npos, "the abort lists the backends it tried");
    const size_t at = out.find("no backend supports");
    if (at != std::string::npos) {
        std::printf("abort: %s\n", out.substr(at, out.find('\n', at) - at).c_str());
    }
    if (fails) {
        std::printf("--- child output ---\n%s--- end ---\n", out.c_str());
    }
    std::printf("test-sched-unplaced: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
#endif
