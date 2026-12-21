// engine#3848 multi-instance RAG: the per-thread logging override keeps one server instance's fit
// log filter from replacing the process-global callback another instance logs through.
#include "llama.h"

#include <atomic>
#include <cstdio>
#include <thread>

static void global_cb(ggml_log_level, const char *, void *) {}
static void local_cb(ggml_log_level, const char *, void *) {}
static void nested_cb(ggml_log_level, const char *, void *) {}

int main() {
    llama_log_set(global_cb, nullptr);
    std::atomic<int> fails{0};
    std::atomic<int> step{0};

    std::thread worker([&]() {
        ggml_log_callback cb = nullptr;
        void * ud = &fails;
        if (llama_log_get_thread(&cb, &ud) || cb != global_cb || ud != nullptr) fails++;
        llama_log_set_thread(local_cb, nullptr);
        cb = nullptr;
        ud = &fails;
        if (!llama_log_get_thread(&cb, &ud) || cb != local_cb || ud != nullptr) fails++;
        // a nested scope (another fit wrapper) chain-preserves the outer thread override
        llama_log_set_thread(nested_cb, nullptr);
        cb = nullptr;
        ud = &fails;
        if (!llama_log_get_thread(&cb, &ud) || cb != nested_cb || ud != nullptr) fails++;

        step.store(1);
        while (step.load() < 2) {
            std::this_thread::yield();
        }
        llama_log_set_thread(nullptr, nullptr);
        cb = nullptr;
        ud = &fails;
        if (llama_log_get_thread(&cb, &ud) || cb != global_cb || ud != nullptr) fails++;
    });

    while (step.load() < 1) {
        std::this_thread::yield();
    }
    // The worker's thread-local override must not replace what this thread sees.
    ggml_log_callback cb = nullptr;
    void * ud = &fails;
    if (llama_log_get_thread(&cb, &ud) || cb != global_cb || ud != nullptr) fails++;
    step.store(2);
    worker.join();

    llama_log_set(nullptr, nullptr);
    if (fails.load() != 0) {
        std::fprintf(stderr, "FAIL test-log-thread (%d failures)\n", fails.load());
        return 1;
    }
    std::printf("ok test-log-thread\n");
    return 0;
}
