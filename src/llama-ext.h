#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// [1bit] Zero-copy KV sharing between two contexts of one model on two devices of the same GPU (llama-kv-share.cpp).
// The next llama_init_from_model on this thread allocates its KV cache as one exportable region (dma-buf) with a fixed layout.
LLAMA_API void llama_kv_share_next(bool enabled);

// [1bit] Put the KV tensors of dst into the region of src (created after llama_kv_share_next), mapped with no copy.
// Needs the same model and context params. Frees the KV buffer dst had.
LLAMA_API bool llama_kv_share_from(struct llama_context * dst, struct llama_context * src);

// [1bit] Copy KV cell metadata (positions, sequences) from src to dst after src ran. Tensor data is shared, not copied.
LLAMA_API bool llama_kv_cells_copy(struct llama_context * dst, const struct llama_context * src);

// [1bit] A KV region as it travels to a provider in another process: a dma-buf fd plus the owner's byte offset,
// size and layout hash. Move it with SCM_RIGHTS (/proc/<pid>/fd cannot be reopened for a dma-buf on Linux).
struct llama_kv_share_region {
    int      fd;
    size_t   offset;
    size_t   size;
    uint64_t layout;
};

// [1bit] Target 1, the provider's half of a handoff: one cache tensor inside the region it was mapped into. Offsets
// are bytes from the start of `region` (the ordinal of the region list), and `row_elems` is the width of one
// position's row -- a token's K|V row is contiguous in a prefill's output and is NOT contiguous here: K and V are
// different tensors at different offsets, which is why a writer needs both.
struct llama_kv_share_tensor {
    uint32_t layer;      // the model's layer index
    uint32_t is_v;       // 0 = K, 1 = V
    uint32_t region;     // which entry of the region list
    uint64_t offset;     // bytes from the start of that region
    uint64_t bytes;      // the whole tensor
    uint64_t row_elems;  // elements per position
};

// [1bit] Target 1: the tensors of a context that imported a shared region, in cache order (K then V per layer). Writes
// at most n_out, returns how many there are (so a caller can size first). Empty for a context that did not import.
LLAMA_API size_t llama_kv_share_tensor_map(struct llama_context * ctx, struct llama_kv_share_tensor * out, size_t n_out);

// [1bit] Target 1: the regions a context created after llama_kv_share_next(true) exported, in buffer order.
// Returns how many regions exist; fills at most n_out of them.
LLAMA_API size_t llama_kv_share_regions(struct llama_context * ctx, struct llama_kv_share_region * out, size_t n_out);

// [1bit] Target 1: the layout a context EXPECTS of its regions -- one entry per chunk, `size` bytes and the `layout` hash an
// importer checks -- with no exporter in the loop. `llama_kv_share_regions` reports what a context *did* export (which needs
// one); this reports what it would *accept*, so a provider can be tested against a region the test fabricates
// (engine#753: the NPU writer's gate then needs no GPU).
// Entries of `out` at or beyond `min(n_out, returned)` are left UNTOUCHED: a caller that ignores the return value and
// iterates `n_out` entries reads uninitialised memory for the tail.
LLAMA_API size_t llama_kv_share_layout(struct llama_context * ctx, struct llama_kv_share_region * out, size_t n_out);

// [1bit] Target 1: map those regions in a context of the same model and context params (the prefill provider),
// so its KV tensors are the owner's memory. Needs a backend that can map a dma-buf (ggml-cpu can; HRX exports).
LLAMA_API bool llama_kv_share_import(struct llama_context * ctx, const struct llama_kv_share_region * regions, size_t n_regions);

// [1bit] Target 1: the provider has filled the shared region; take cells 0..n-1 as positions 0..n-1 of seq_id.
// Copies no data: this is the file route's ?action=restore, without the file.
LLAMA_API bool llama_kv_cells_adopt(struct llama_context * ctx, uint32_t n_tokens, llama_seq_id seq_id);

// [1bit] Target 1: the context params a provider has to reproduce for its cache to lay out like the owner's
// (the layout hash only says yes or no; this says what to build).
struct llama_kv_share_cparams {
    uint32_t n_ctx;
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    int32_t  flash_attn; // llama_flash_attn_type
    int32_t  type_k;     // ggml_type
    int32_t  type_v;
    uint32_t n_rs_seq;   // widens the recurrent state's rows (hybrid models): the provider must build the same
};

LLAMA_API bool llama_kv_share_params(const struct llama_context * ctx, struct llama_kv_share_cparams * out);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
