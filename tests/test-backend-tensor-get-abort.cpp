// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// A read past the end of a tensor must say WHICH tensor (engine BACKLOG 12-11: a `llama-server` load of clef-omni
// without `--mmproj` died in the warm-up encode with `GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read
// out of bounds") failed` and nothing else -- no name, no shape, no backend, so the report could not say whether the
// offset was wrong or the tensor was). The child builds one tensor and reads two bytes past it; the parent checks that
// the abort names the tensor, its type, its size, the offset/size asked for and the backend.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>

#if defined(_WIN32)
int main() {
    std::printf("test-backend-tensor-get-abort: skipped (needs fork/waitpid)\n");
    return 0;
}
#else
#include <csignal>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

static void child_read_past_the_end() {
    ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);   // 256 bytes
    ggml_set_name(t, "encode_out.0");
    void * data = malloc(ggml_nbytes(t) + 8);
    t->data = data;   // allocated, so the bounds check is the one that fires (not "tensor not allocated")
    ggml_backend_t backend = ggml_backend_cpu_init();

    ggml_backend_tensor_get_async(backend, t, data, ggml_nbytes(t) - 2, 8);   // 2 bytes past the end
    _exit(0);   // the parent fails the test if the child gets here
}

int main() {
    fflush(stdout);
    int fds[2];
    if (pipe(fds) != 0) {
        std::printf("test-backend-tensor-get-abort: could not pipe\n");
        return 1;
    }
    pid_t pid = fork();
    if (pid == 0) {
        dup2(fds[1], 2);   // the abort writes to stderr
        close(fds[0]);
        close(fds[1]);
        child_read_past_the_end();
    }
    close(fds[1]);
    std::string err;
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) {
        err.append(buf, (size_t) n);
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);

    const struct { const char * what; const char * want; } checks[] = {
        { "the abort names the function",        "ggml_backend_tensor_get_async" },
        { "the abort names the failure",         "tensor read out of bounds" },
        { "the abort names the tensor",          "encode_out.0" },
        { "the abort names the tensor's type",   "f32" },
        { "the abort gives the tensor's bytes",  "256 bytes" },
        { "the abort gives the offset asked for", "offset 254" },
        { "the abort names the backend",         "CPU" },
    };
    int failed = 0;
    for (const auto & c : checks) {
        const bool ok = err.find(std::string(c.want)) != std::string::npos;
        std::printf("%s   %s\n", ok ? "ok  " : "FAIL", c.what);
        failed += ok ? 0 : 1;
    }
    const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
    std::printf("%s   the child aborted rather than returning\n", aborted ? "ok  " : "FAIL");
    failed += aborted ? 0 : 1;
    if (!aborted || failed != 0) {
        std::printf("%s\n", "--- child stderr ---");
        std::printf("%s\n", err.c_str());
    }
    std::printf("test-backend-tensor-get-abort: %s\n", failed == 0 ? "ok" : "FAILED");
    return failed == 0 ? 0 : 1;
}
#endif   // !_WIN32 -- after main(), not before: a stub main() and the real one in the same TU is a redefinition on
         // Windows, and the real one calls pipe/fork/waitpid (cl-review on #628, measured with g++ -fsyntax-only -D_WIN32)
