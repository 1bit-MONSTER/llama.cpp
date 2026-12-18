#pragma once

#include "llama.h"

#include <string>

struct llama_model_loader;

// HRX routed-expert admission, decided from GGUF metadata before any weight is read.
//
// `llama_hrx_strict_requested` answers the same question as the backend's `environment_flag_enabled("GGML_HRX_STRICT")`
// (any non-empty value whose first character is not '0'), read here so a caller that runs before the backend is asked
// anything can see the same switch.
//
// `llama_hrx_expert_admission_refusal` returns one line naming the first routed-expert tensor that libggml-hrx cannot
// place (or "" when every one of them can). It never reads tensor data: the facts come from the loader's metadata map.
// Reason it exists: BACKLOG, pi-catalog 12-13 14:00 / CORRECTED 14:37 -- a Q2_0 expert pack loaded 63 GB, said
// `model loaded`, and died with `ggml_abort` in `ggml_backend_sched_alloc_graph` on the first decode.
LLAMA_API bool llama_hrx_strict_requested();

LLAMA_API std::string llama_hrx_expert_admission_refusal(const llama_model_loader & ml);
