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
//
// Gap mechanism for upstream llama.cpp's experimental HRX backend (GGML_HRX_UPSTREAM).
//
// This file wraps the upstream registry and its devices so the devices report
// GGML_BACKEND_DEVICE_TYPE_ACCEL instead of GPU. llama.cpp puts every GPU device into the layer
// device list (src/llama.cpp) and splits layers across them, so two GPU-typed HRX backends would
// move ops from ours to theirs and count the same GTT twice. An ACCEL device is skipped there and
// added by llama_context after the model devices and before the CPU (llama-context.cpp), so the
// scheduler offers HRXU only the nodes the model's own backends declined. The upstream files are
// not edited: the compile-time shim renames their registry entry point to
// ggml_backend_hrxu_raw_reg() and this file wraps it.

#include "ggml-hrx-upstream-glue.h"
#include "ggml-backend-impl.h"

#include <memory>
#include <vector>

extern "C" ggml_backend_reg_t ggml_backend_hrxu_raw_reg(void);

namespace {

struct wrapped_registry {
    ggml_backend_reg_t raw = nullptr;
    ggml_backend_reg  reg = {};
    std::vector<ggml_backend_device>      devs;
    std::vector<ggml_backend_device_i>    orig_ifaces;
    std::vector<ggml_backend_dev_t>       dev_ptrs;
};

wrapped_registry * gap_registry();

const char * gap_reg_name(ggml_backend_reg_t reg) {
    auto * w = static_cast<wrapped_registry *>(reg->context);
    return w->raw->iface.get_name(w->raw);
}

size_t gap_reg_device_count(ggml_backend_reg_t reg) {
    auto * w = static_cast<wrapped_registry *>(reg->context);
    return w->dev_ptrs.size();
}

ggml_backend_dev_t gap_reg_device(ggml_backend_reg_t reg, size_t index) {
    auto * w = static_cast<wrapped_registry *>(reg->context);
    return index < w->dev_ptrs.size() ? w->dev_ptrs[index] : nullptr;
}

void * gap_reg_proc_address(ggml_backend_reg_t reg, const char * name) {
    auto * w = static_cast<wrapped_registry *>(reg->context);
    return w->raw->iface.get_proc_address ? w->raw->iface.get_proc_address(w->raw, name) : nullptr;
}

enum ggml_backend_dev_type gap_dev_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

void gap_dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    wrapped_registry * w = gap_registry();
    for (size_t i = 0; i < w->devs.size(); ++i) {
        if (&w->devs[i] == dev) {
            w->orig_ifaces[i].get_props(dev, props);
            props->type = GGML_BACKEND_DEVICE_TYPE_ACCEL;
            return;
        }
    }
    GGML_ABORT("ggml-hrx-upstream: gap_dev_get_props on an unknown device");
}

wrapped_registry * gap_registry() {
    static std::unique_ptr<wrapped_registry> w = [] {
        auto out = std::make_unique<wrapped_registry>();
        out->raw = ggml_backend_hrxu_raw_reg();
        const size_t n = out->raw->iface.get_device_count(out->raw);
        out->devs.resize(n);
        out->orig_ifaces.resize(n);
        out->dev_ptrs.resize(n);
        out->reg.api_version = GGML_BACKEND_API_VERSION;
        out->reg.iface.get_name        = gap_reg_name;
        out->reg.iface.get_device_count = gap_reg_device_count;
        out->reg.iface.get_device       = gap_reg_device;
        out->reg.iface.get_proc_address = gap_reg_proc_address;
        out->reg.context                = out.get();
        for (size_t i = 0; i < n; ++i) {
            ggml_backend_dev_t orig = out->raw->iface.get_device(out->raw, i);
            out->orig_ifaces[i] = orig->iface;
            out->devs[i] = *orig;
            out->devs[i].reg = &out->reg;
            out->devs[i].iface.get_type  = gap_dev_get_type;
            out->devs[i].iface.get_props = gap_dev_get_props;
            out->dev_ptrs[i] = &out->devs[i];
        }
        return out;
    }();
    return w.get();
}

}  // namespace

extern "C" GGML_BACKEND_API ggml_backend_reg_t ggml_backend_hrxu_reg(void) {
    return &gap_registry()->reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_hrxu_reg)
