#pragma once

#include "dispatch/dispatch.h"
#include "ggml.h"
#include "runtime/host-buffer-registry.h"
#include "hrx-1bit-safety.h"   // pool_tally (engine #1711/#1823)
#include "runtime/host-memory-refusal.h"
#include "status.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

typedef struct hrx_buffer_s * hrx_buffer_t;
typedef struct hrx_device_s * hrx_device_t;
typedef struct hrx_stream_s * hrx_stream_t;

namespace ggml::hrx {

struct HostTransferStats {
    uint64_t uploads        = 0;
    uint64_t downloads      = 0;
    size_t   upload_bytes   = 0;
    size_t   download_bytes = 0;
};

class HostTransferManager {
  public:
    Status upload_synchronous(hrx_stream_t stream,
                              const void * host_source,
                              hrx_buffer_t destination,
                              size_t       offset,
                              size_t       size);
    Status upload_async(hrx_stream_t stream,
                        const void * host_source,
                        hrx_buffer_t destination,
                        size_t       offset,
                        size_t       size);
    Status download_synchronous(hrx_stream_t stream,
                                hrx_buffer_t source,
                                size_t       offset,
                                void *       host_destination,
                                size_t       size);
    HostTransferStats stats() const;
    void              clear();

  private:
    mutable std::mutex mutex_;
    HostTransferStats  stats_;
};

struct HostWeightSource {
    const void * host_data  = nullptr;
    hrx_buffer_t device_buffer       = nullptr;
    uint64_t     identity   = 0;
    uint64_t     generation = 0;
    size_t       capacity   = 0;
    size_t       offset     = 0;
    size_t       length     = 0;
    size_t       materialized_length = 0;
    std::string  layout              = kNativeWeightLayout;
    ggml_type    source_type         = GGML_TYPE_COUNT;
    int64_t      input_size          = 0;
    int64_t      output_size         = 0;
};

// Residency counts cache-owned representations, not buffers retained after an explicit clear.
// Two kinds of field (engine#2393). Lifetime counters (hits, misses, evictions, materialized_bytes, duplicate_warnings)
// only grow, and HostWeightCache::clear() keeps them. Live gauges (allocation_count, resident_bytes) describe the
// entries resident now, and clear() zeroes them with the entries. A new field must say which it is, and clear() must
// follow.
struct HostWeightCacheStats {
    // lifetime counters
    uint64_t hits             = 0;
    uint64_t misses           = 0;
    uint64_t evictions        = 0;
    size_t   materialized_bytes = 0;
    uint64_t duplicate_warnings = 0;
    // live gauges
    size_t   allocation_count = 0;
    size_t   resident_bytes   = 0;
};

// The pairing every pooled allocation in this file needs (engine #1711/#1823): charge before the allocation, return
// exactly what was charged when the object dies. Kept as a free pair rather than repeated inline so the contract can be
// tested with no device -- a tally that is not zeroed on release gives the bytes back twice, and that is the failure the
// #270 review found in a move-assignment before this existed.
namespace pool_tally {

// Returns false when the pool refuses; leaves both the ledger and `charged` untouched in that case.
inline bool charge(std::size_t budget, std::size_t bytes, std::size_t & charged, const char * what) {
    if (budget == 0 || bytes == 0) {
        return true;   // uncharged mode (device size unknown): nothing to reserve and nothing to release
    }
    if (!onebit::pool_reserve(budget, bytes, what)) {
        return false;
    }
    charged = bytes;
    return true;
}

// Releases what was charged and zeroes the tally, so a second call (a destructor reached twice by a move, say) is a no-op
// rather than an underflow of somebody else's bytes.
inline void release(std::size_t & charged) {
    if (charged == 0) {
        return;
    }
    onebit::pool_release(charged);
    charged = 0;
}

}  // namespace pool_tally

class HostWeightLease {
  public:
    HostWeightLease() = default;

    bool                valid() const;
    hrx_buffer_t        buffer() const;
    // Every resident weight lives in one arena buffer (engine #669), so the binding is (buffer, offset, length).
    size_t              offset() const;
    size_t              length() const;
    const std::string & layout() const;

  private:
    struct Entry;
    // The cache owns the entry, so a lease is a *borrowed* snapshot: `buffer_`/`length_`/`layout_` are what the
    // caller binds, and `entry_` only says whether it is still there. On eviction (which synchronizes the stream
    // first) the entry goes away, valid() turns false, and the next execution re-acquires and rebinds. This is what
    // makes the residency bounded: a prepared program no longer keeps a materialized weight alive by holding it.
    std::weak_ptr<Entry> entry_;
    hrx_buffer_t         buffer_ = nullptr;
    size_t               offset_ = 0;
    size_t               length_ = 0;
    std::string          layout_;

    explicit HostWeightLease(const std::shared_ptr<Entry> & entry);
    friend class HostWeightCache;
};

struct HostWeightAcquireResult {
    HostWeightLease lease;
    Status          status;

    bool valid() const { return lease.valid() && status.success(); }
};

// Owns each immutable source representation until explicit clearing or backend teardown.
class HostWeightCache {
  public:
    HostWeightCache() = default;
    ~HostWeightCache();

    HostWeightCache(const HostWeightCache &)             = delete;
    HostWeightCache & operator=(const HostWeightCache &) = delete;

    HostWeightAcquireResult acquire(hrx_device_t             device,
                                    hrx_stream_t             stream,
                                    HostTransferManager &    transfers,
                                    const HostWeightSource & source,
                                    size_t                   pool_budget = 0);
    HostWeightCacheStats    stats() const;
    void fail_cold_acquire_after_for_test(size_t successful_acquires);
    // Clears cache residency; existing leases remain valid and cumulative diagnostics are preserved.
    void                    clear();

    // Bytes of materialized host weights the cache may keep resident (GGML_HRX_HOST_WEIGHT_LIMIT_MB, default 0 =
    // off: per-weight residency, and no bounded-path refusal can fire). A single weight larger than a non-zero
    // budget is refused rather than made resident.
    // engine #669: one command-program execution at a time. While one is in flight the slots the cache frees are
    // parked and only returned to the free list when it ends: a lease is a weak snapshot, so "evicted" is not
    // "unbound", and handing a slot to another weight while the running program still binds its old offset is
    // what produced NaN logits.
    void        begin_execution();
    void        end_execution();

    // engine#4088: the default (unbounded) mode never evicts, so a weight's device buffer and its pool charge both
    // live until the process ends and the tally climbs to whatever the run materialises. Measured on
    // qwen3-coder-30b-a3b at GGML_HRX_POOL_LIMIT_MB=12000: 11,951.9 MiB charged and 84 weights refused, for a load
    // whose per-program residency in the arena mode is 232.5 MiB with evict=0 -- i.e. the tally was counting device
    // memory ever needed, not in use. Drop what nothing is bound to (the same lease test evict_for() uses) so the
    // Entry destructors free the buffers and release the charges; called only when a charge would otherwise refuse.
    size_t reclaim_unleased();

    size_t        limit() const;
    // The same budget without a cache instance, for the placement guard (host-weight-placement.cpp).
    static size_t residency_limit();

  private:
    struct SourceKey {
        uint64_t identity   = 0;
        uint64_t generation = 0;
        size_t   capacity   = 0;
        size_t   offset     = 0;
        size_t   length     = 0;
        size_t      materialized_length = 0;
        std::string layout;
        ggml_type   source_type = GGML_TYPE_COUNT;
        int64_t     input_size  = 0;
        int64_t     output_size = 0;

        bool operator==(const SourceKey & other) const {
            return identity == other.identity && generation == other.generation && capacity == other.capacity &&
                   offset == other.offset && length == other.length &&
                   materialized_length == other.materialized_length && layout == other.layout &&
                   source_type == other.source_type && input_size == other.input_size &&
                   output_size == other.output_size;
        }
    };

    struct SourceKeyHash {
        size_t operator()(const SourceKey & key) const;
    };

    void report_new_representation(const SourceKey & key, const HostWeightLease::Entry & entry);

    mutable std::mutex                                                                    mutex_;
    std::unordered_map<SourceKey, std::shared_ptr<HostWeightLease::Entry>, SourceKeyHash> entries_;
    std::unordered_map<SourceKey, uint64_t, SourceKeyHash>                                last_use_;
    HostWeightCacheStats                                                                  stats_;
    size_t                                                                                limit_          = 0;
    size_t                                                                                resident_bytes_ = 0;
    // test hook (fail_cold_acquire_after_for_test): SIZE_MAX = off, otherwise the cold acquires left before one fails
    size_t fail_cold_after_ = SIZE_MAX;
    uint64_t                                                                              use_clock_      = 0;
    bool                                                                                  limit_resolved_ = false;
    // engine #669: with the limit unset (the default) nothing bounds host-weight residency, so an OOM reads like an
    // ordinary allocation failure. The first materialization records what the box had available at that moment, and
    // once the residents pass it the cache says so - once, with the number and the flag.
    size_t                                                                                available_at_first_weight_ = 0;
    bool                                                                                  oversize_warned_           = false;
    std::mutex                                                                            evict_mutex_;

    // One device buffer holds every resident weight (engine #669). Materializing each weight with its own
    // allocate/release made libhrx's per-size allocator pools retain the churn (~6700 releases returned nothing:
    // GTT sat at 7393 MiB with 61 MiB resident). One arena is one size class, and eviction frees a slot, not a
    // buffer. The arena grows by doubling up to the residency limit, and a growth drops every entry (the stream
    // is synchronized first), so the peak stays at the working set rather than at the knob.
    hrx_buffer_t                           arena_          = nullptr;
    // Bytes this cache holds against the pool ledger (engine#1711). Tracked separately from arena_capacity_ so clear()
    // returns exactly what was charged, including the case where a grow released a superseded arena.
    size_t                                 charged_bytes_  = 0;
  public:
    // engine#1856: the ledger figure a test has to see and set. `tests/test-hrx-arena-ledger.cpp` simulates a charge the
    // way `test-hrx-staging-ledger.cpp` simulates the staging buffer's -- reserve against the pool, record the tally, then
    // exercise the paths that must return it -- because what is under test is conservation in the ledger, not the
    // allocation. The staging object gets this for free by being a struct; the arena needs the seam named.
    size_t held_bytes_for_test() const { return charged_bytes_; }
    void   set_held_bytes_for_test(size_t bytes) { charged_bytes_ = bytes; }
  private:
    size_t                                 arena_capacity_ = 0;
    size_t                                 arena_free_bytes_ = 0;
    std::vector<std::pair<size_t, size_t>> arena_free_;

    bool        arena_reserve(hrx_device_t device,
                              hrx_stream_t stream,
                              size_t       size,
                              size_t       pool_budget,
                              hrx_buffer_t & buffer,
                              size_t &     offset,
                              size_t &     slot);
    void        arena_reclaim_locked(size_t offset, size_t slot);
    bool        arena_take_locked(size_t aligned, hrx_buffer_t & buffer, size_t & offset, size_t & slot);
    // Free the oldest residents until their slots add up to `aligned`; the caller then retries the take.
    bool        arena_make_room(hrx_stream_t stream, size_t aligned);
    size_t                                    executions_    = 0;
    std::vector<std::pair<size_t, size_t>>    arena_deferred_;
    // engine #788: latched once a weight cannot be served at the configured budget even after evicting everything
    // evictable. From then on every acquire refuses immediately, so a budget below the model's per-execution working
    // set stops at the first ubatch with the numbers instead of churning for minutes and emitting wrong logits.
    // The miss is kept whole (not just its size) because a later acquire repeats it, and the repeated refusal has to
    // tell the same story as the first one: fragmented or short (engine #900).
    bool                                      budget_refusal_       = false;
    ArenaMiss                                 refusal_;
    // The bytes the arena may hand out: its own capacity, so eviction reacts to the buffer that exists rather
    // than to the knob. Called with `mutex_` held.
    size_t      arena_budget_locked() const;

    void        resolve_limit();
    // Drop least recently used entries until `needed` more bytes fit. Called with `mutex_` NOT held; it
    // synchronizes the stream before freeing anything, because a dispatch from an earlier command program may
    // still be reading the buffer.
    void        evict_for(hrx_stream_t stream, size_t needed);
};

// RAII over HostWeightCache::begin_execution/end_execution for one command-program execution.
class HostWeightExecutionScope {
  public:
    explicit HostWeightExecutionScope(HostWeightCache * cache) : cache_(cache) {
        if (cache_ != nullptr) {
            cache_->begin_execution();
        }
    }
    ~HostWeightExecutionScope() {
        if (cache_ != nullptr) {
            cache_->end_execution();
        }
    }

    HostWeightExecutionScope(const HostWeightExecutionScope &)             = delete;
    HostWeightExecutionScope & operator=(const HostWeightExecutionScope &) = delete;

  private:
    HostWeightCache * cache_ = nullptr;
};

struct HostStagingBuffer {
    HostStagingBuffer() = default;
    // engine#1711: bytes this staging buffer holds against the pool ledger. The object owns exactly one buffer, so the
    // charge is taken on allocate and given back in clear() -- no delta arithmetic, unlike the two arenas.
    ~HostStagingBuffer();

    HostStagingBuffer(HostStagingBuffer && other) noexcept;
    HostStagingBuffer & operator=(HostStagingBuffer && other) noexcept;

    HostStagingBuffer(const HostStagingBuffer &)             = delete;
    HostStagingBuffer & operator=(const HostStagingBuffer &) = delete;

    hrx_buffer_t buffer    = nullptr;
    void *       host_data = nullptr;
    HostBufferRef source_host_buffer;
    int32_t      value     = -1;
    size_t       length    = 0;
    size_t       charged_bytes_ = 0;   // engine#1711: pool bytes held for this buffer
    bool         upload    = false;
    bool         download  = false;

    void clear();
};

Status allocate_host_staging_buffer(hrx_device_t device, size_t size, HostStagingBuffer & staging,
                                    size_t pool_budget = 0);
Status allocate_mapped_host_staging_buffer(hrx_device_t device,
                                           size_t       size,
                                           hrx_buffer_t & buffer,
                                           void *&      host_data);

}  // namespace ggml::hrx
