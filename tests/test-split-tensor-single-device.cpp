//
// test-split-tensor-single-device - a tensor split over a single device must be refused, not abort later
//
// `-sm tensor` over one device is a degenerate split: the weights are pre-allocated in that device's buffer,
// and the first tensor whose operation the backend cannot run aborts the process inside ggml-backend.cpp
// ("pre-allocated tensor (...) in a buffer (...) that cannot run the operation (...)"). Measured on the HRX
// backend as `llama-completion -dev HRX0 -ngl 99 -sm tensor` -> rc 134, while `-sm layer` exits 0 (BACKLOG
// 12-13). llama_context now refuses that split with a reason instead of a warning.
//
// the case needs a non-CPU device: a tensor split over the CPU alone runs today and stays allowed, so this
// test exits 77 (not applicable) when no non-CPU device is visible, the convention the fleet's harnesses use
//

#include "llama.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static std::string g_log;

static void log_cb(enum ggml_log_level level, const char * text, void * /* user_data */) {
    if (level >= GGML_LOG_LEVEL_WARN) {
        g_log += text;
    }
}

static bool log_has(const char * needle) {
    return g_log.find(needle) != std::string::npos;
}

static ggml_backend_dev_t find_dev(const std::string & want) {
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        if (name != nullptr && want == name) {
            return dev;
        }
    }
    return nullptr;
}

// both cases over the same device: the tensor split must be refused (a layer split must not), and the
// refusal must name the alternative so that the caller can act on it
static bool expect_refused(const std::string & model_path, ggml_backend_dev_t dev, int n_gpu_layers) {
    ggml_backend_dev_t devs[2] = { dev, nullptr };

    llama_model_params mparams = llama_model_default_params();
    mparams.devices      = devs;
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.split_mode   = LLAMA_SPLIT_MODE_TENSOR;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        printf("FAIL: the model did not load, so the split was never reached\n");
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 64;
    cparams.n_batch         = 8;
    cparams.n_ubatch        = 8;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; // required by the tensor split

    g_log.clear();
    llama_context * ctx = llama_init_from_model(model, cparams);

    bool ok = true;
    if (ctx != nullptr) {
        printf("FAIL: a tensor split over one device (%s) was accepted\n", ggml_backend_dev_name(dev));
        ok = false;
        llama_free(ctx);
    } else if (!log_has("needs at least two devices")) {
        printf("FAIL: refused without a reason naming the device count\n--- log ---\n%s\n", g_log.c_str());
        ok = false;
    } else if (!log_has("-sm layer")) {
        printf("FAIL: refused without naming the alternative (-sm layer)\n--- log ---\n%s\n", g_log.c_str());
        ok = false;
    }

    llama_model_free(model);

    // the same device with a layer split still works, so the refusal is about the split and not the device
    mparams.split_mode = LLAMA_SPLIT_MODE_LAYER;
    model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        printf("FAIL: the model did not load with a layer split\n");
        return false;
    }

    g_log.clear();
    ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        printf("FAIL: a layer split over the same device (%s) was refused too\n--- log ---\n%s\n",
               ggml_backend_dev_name(dev), g_log.c_str());
        ok = false;
    } else {
        llama_free(ctx);
    }

    llama_model_free(model);
    return ok;
}

// a tensor split over the CPU alone is not refused: it runs today and nothing is pre-allocated into a backend
// that cannot serve it, so the guard must not reach it
static bool expect_cpu_allowed(const std::string & model_path) {
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        printf("FAIL: no CPU device\n");
        return false;
    }

    ggml_backend_dev_t devs[2] = { cpu, nullptr };
    llama_model_params mparams = llama_model_default_params();
    mparams.devices      = devs;
    mparams.n_gpu_layers = 0;
    mparams.split_mode   = LLAMA_SPLIT_MODE_TENSOR;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        printf("FAIL: the model did not load on the CPU\n");
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx    = 64;
    cparams.n_batch  = 8;
    cparams.n_ubatch = 8;

    g_log.clear();
    llama_context * ctx = llama_init_from_model(model, cparams);
    bool ok = true;
    if (ctx == nullptr) {
        printf("FAIL: a CPU-only tensor split was refused, which it was not before\n--- log ---\n%s\n", g_log.c_str());
        ok = false;
    } else {
        llama_free(ctx);
    }
    llama_model_free(model);
    return ok;
}

int main(int argc, char ** argv) {
    std::string model;
    std::string device;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "-m") == 0 || std::strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model = argv[++i];
        } else if ((std::strcmp(argv[i], "-d") == 0 || std::strcmp(argv[i], "--device") == 0) && i + 1 < argc) {
            device = argv[++i];
        } else {
            printf("usage: %s -m MODEL [-d DEVICE_NAME]\n", argv[0]);
            return 1;
        }
    }
    if (model.empty()) {
        printf("usage: %s -m MODEL [-d DEVICE_NAME]\n", argv[0]);
        return 1;
    }

    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    // any device that is not the CPU: the split is refused for all of them, and the type enum differs between
    // ggml revisions (ROCm registers as ACCEL on this fork), so do not match on the type value
    ggml_backend_dev_t gpu = nullptr;
    if (!device.empty()) {
        gpu = find_dev(device);
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count() && gpu == nullptr; ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                gpu = d;
            }
        }
    }

    int rc = 0;
    if (gpu == nullptr) {
        printf("devices visible (%zu):", ggml_backend_dev_count());
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            printf(" [%s type=%d]", ggml_backend_dev_name(d), (int) ggml_backend_dev_type(d));
        }
        printf("\n");
        printf("not applicable: no %sdevice is visible, so a one-device tensor split cannot be built\n",
               device.empty() ? "non-CPU " : device.c_str());
        rc = 77;
    } else {
        printf("using device %s (%s)\n", ggml_backend_dev_name(gpu), ggml_backend_dev_description(gpu));
        rc = expect_refused(model, gpu, 999) ? 0 : 1;
    }

    // independent of the device: the CPU-only arm must keep working
    if (!expect_cpu_allowed(model)) {
        rc = 1;
    }

    if (rc == 0) {
        printf("OK\n");
    }

    llama_backend_free();
    return rc;
}
