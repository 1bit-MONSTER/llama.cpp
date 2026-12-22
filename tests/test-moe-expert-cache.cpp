// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Host-side test for the routed-expert cache (src/moe-expert-cache.cpp) on a crafted GGUF:
// slots, per-layer layout, acquire/release, prefetch, eviction and the unpinned fallback.
#include "moe-expert-cache.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;
using onebit::moe::CacheOptions;
using onebit::moe::ExpertCache;
using onebit::moe::GgufIndex;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

struct Gguf {
    std::string b;
    template <class T> Gguf& put(T v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); return *this; }
    Gguf& str(const std::string& s) { put<uint64_t>(s.size()); b += s; return *this; }
};

}  // namespace

int main() {
    const fs::path root = fs::current_path() / ("moe_expert_cache_test." + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);

    const int n_layer = 2, n_expert = 4, n_part = 3;
    const size_t part_bytes = 32;  // [8, 1, n_expert] F32 -> 8 * 4 bytes per expert
    // The index sorts a layer's parts by tensor name: down, gate, up.
    const char * part_name[3] = { "ffn_down_exps", "ffn_gate_exps", "ffn_up_exps" };
    auto byte_at = [&](int il, int e, int p) -> unsigned char {
        return (unsigned char) (il * 100 + e * 10 + p);
    };

    // Header: magic, version 3, n_layer*n_part tensors, one alignment KV.
    Gguf g;
    g.put<uint32_t>(0x46554747u).put<uint32_t>(3).put<uint64_t>(n_layer * n_part).put<uint64_t>(1);
    g.str("general.alignment").put<uint32_t>(4).put<uint32_t>(32);
    // Tensor infos: offsets are relative to the aligned data start.
    std::vector<uint64_t> tensor_off(n_layer * n_part);
    uint64_t at = 0;
    for (int il = 0; il < n_layer; ++il) {
        for (int p = 0; p < n_part; ++p) {
            const int idx = il * n_part + p;
            tensor_off[idx] = at;
            at += part_bytes * n_expert;
            g.str("blk." + std::to_string(il) + "." + part_name[p] + ".weight");
            g.put<uint32_t>(3).put<uint64_t>(8).put<uint64_t>(1).put<uint64_t>(n_expert);
            g.put<uint32_t>(0).put<uint64_t>(tensor_off[idx]);
        }
    }
    while (g.b.size() % 32 != 0) g.b.push_back('\0');
    const size_t data_start = g.b.size();
    g.b.resize(data_start + at, '\0');
    // Parts are written in file order down, gate, up; index sorting keeps that order.
    for (int il = 0; il < n_layer; ++il) {
        for (int p = 0; p < n_part; ++p) {
            const uint64_t base = data_start + tensor_off[il * n_part + p];
            for (int e = 0; e < n_expert; ++e) {
                for (size_t k = 0; k < part_bytes; ++k) {
                    g.b[base + (size_t) e * part_bytes + k] = (char) byte_at(il, e, p);
                }
            }
        }
    }
    const fs::path path = root / "cache.gguf";
    std::ofstream(path, std::ios::binary) << g.b;

    try {
        const GgufIndex idx = GgufIndex::open(path.string());
        check(idx.n_expert == n_expert && idx.experts.size() == (size_t) n_layer, "the crafted file has two MoE layers");

        CacheOptions opt;
        opt.slots = 4;
        opt.per_layer = true;
        opt.io_threads = 2;
        opt.read_chunk = 0;
        opt.pin = true;  // an unprivileged test process may hit RLIMIT_MEMLOCK: the cache must fall back unpinned
        ExpertCache cache(idx, opt);
        check(cache.layout(0).n_slots == 2 && cache.layout(1).n_slots == 2, "per-layer slots split 4 as 2 + 2");
        check(cache.layout(0).part_bytes.size() == (size_t) n_part, "one slot layout has all three parts");
        check(cache.pinned_bytes() > 0, "the slots have a layout region");

        auto verify = [&](const std::vector<ExpertCache::Resident>& res, int il, const std::vector<int>& experts) {
            bool ok = res.size() == experts.size();
            for (size_t i = 0; ok && i < res.size(); ++i) {
                const int e = experts[i];
                ok = res[i].parts.size() == (size_t) n_part;
                for (int p = 0; ok && p < n_part; ++p) {
                    const unsigned char want = byte_at(il, e, p);
                    for (size_t k = 0; ok && k < part_bytes; ++k) ok = res[i].parts[p][k] == want;
                }
            }
            return ok;
        };

        auto r0 = cache.acquire(0, { 0, 1 });
        check(verify(r0, 0, { 0, 1 }) && cache.resident(0, 0) && cache.resident(0, 1), "acquire reads layer 0 experts 0,1");
        cache.release(0, { 0, 1 });

        cache.prefetch(1, { 0, 1 });
        auto r1 = cache.acquire(1, { 0, 1 });
        check(verify(r1, 1, { 0, 1 }), "prefetch + acquire reads layer 1 experts 0,1");
        check(cache.stats().prefetches == 2, "two prefetches were started");
        cache.release(1, { 0, 1 });

        // layer 0 keeps two slots: experts 2,3 evict 0,1
        auto r2 = cache.acquire(0, { 2, 3 });
        check(verify(r2, 0, { 2, 3 }), "evicted slots load layer 0 experts 2,3");
        check(!cache.resident(0, 0) || !cache.resident(0, 1), "old layer 0 entries were evicted");
        cache.release(0, { 2, 3 });

        const auto st = cache.stats();
        check(st.misses >= 4 && st.reads >= 12, "misses and part reads were counted");

        // caller-owned slot regions (the device host-buffer path in llama-moe-stream.cpp)
        std::vector<std::vector<uint8_t>> regions(2);
        CacheOptions opt2 = opt;
        opt2.io_threads = 1;
        opt2.region = [&](int list, size_t bytes) -> uint8_t * {
            regions[(size_t) list].assign(bytes, 0);
            return regions[(size_t) list].data();
        };
        ExpertCache cache2(idx, opt2);
        check(cache2.layout(0).base == regions[0].data() && cache2.layout(1).base == regions[1].data(),
              "caller-owned slot regions are laid out in place");
        auto rr = cache2.acquire(0, { 1 });
        check(verify(rr, 0, { 1 }), "a caller-owned region receives the streamed expert bytes");
        cache2.release(0, { 1 });
    } catch (const std::exception& e) {
        check(false, std::string("unexpected exception: ") + e.what());
    }

    fs::remove_all(root);
    std::printf("%s\n", failures ? "FAILED" : "all cases ok");
    return failures ? 1 : 0;
}
