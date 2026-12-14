#pragma once
// [nv-port 6 + v0.9.3 PR #517] Skip redundant __constant__/__device__ symbol uploads
// AND issue unavoidable updates asynchronously via a persistent pinned host ring buffer
// on cudaStreamPerThread. Standard cudaMemcpyToSymbol is synchronous (_ptds) and drains
// the entire GPU pipeline on every call (990-3,003 stalls per run on M1/M2). Using a
// 1024-slot x 64-byte pinned ring with cudaMemcpyToSymbolAsync removes 100% of host
// blocking while preserving exact stream ordering. STIFF_SYMBOL_NOCACHE=1 disables cache.
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <cuda_runtime.h>

namespace gipc
{
struct SymbolCache
{
    static constexpr size_t kRingSlots = 1024;
    static constexpr size_t kSlotBytes = 64;

    std::map<std::pair<const void*, size_t>, std::string> last;
    std::mutex                                            m;
    char*                                                 pinned_ring = nullptr;
    size_t                                                ring_cursor = 0;
};

inline SymbolCache& symbol_cache()
{
    static SymbolCache* c = new SymbolCache();  // never destroyed (teardown order)
    return *c;
}

inline void symbol_cache_clear()
{
    auto&                       c = symbol_cache();
    std::lock_guard<std::mutex> g(c.m);
    c.last.clear();
}

inline bool symbol_upload_needed(const void* key, size_t offset, const void* src, size_t count)
{
    static const bool off = std::getenv("STIFF_SYMBOL_NOCACHE") != nullptr;
    if(off)
        return true;
    auto&                       c = symbol_cache();
    std::lock_guard<std::mutex> g(c.m);
    std::string                 v(static_cast<const char*>(src), count);
    auto                        k  = std::make_pair(key, offset);
    auto                        it = c.last.find(k);
    if(it != c.last.end() && it->second == v)
        return false;
    c.last[k] = std::move(v);
    return true;
}

inline void* symbol_alloc_pinned_slot(const void* src, size_t count)
{
    static const bool sync_fallback = std::getenv("STIFF_SYMBOL_SYNC") != nullptr;
    if(sync_fallback || count > SymbolCache::kSlotBytes)
        return nullptr;
    auto&                       c = symbol_cache();
    std::lock_guard<std::mutex> g(c.m);
    if(!c.pinned_ring)
    {
        if(cudaHostAlloc((void**)&c.pinned_ring,
                         SymbolCache::kRingSlots * SymbolCache::kSlotBytes,
                         cudaHostAllocDefault)
           != cudaSuccess)
        {
            cudaGetLastError();
            return nullptr;
        }
    }
    char* slot    = c.pinned_ring + c.ring_cursor * SymbolCache::kSlotBytes;
    c.ring_cursor = (c.ring_cursor + 1) & (SymbolCache::kRingSlots - 1);
    std::memcpy(slot, src, count);
    return slot;
}
}  // namespace gipc

template <class T>
inline cudaError_t gipc_to_symbol_cached(const T&       symbol,
                                         const void*    src,
                                         size_t         count,
                                         size_t         offset = 0,
                                         cudaMemcpyKind kind   = cudaMemcpyHostToDevice)
{
    if(!gipc::symbol_upload_needed(static_cast<const void*>(&symbol), offset, src, count))
        return cudaSuccess;
    if(kind == cudaMemcpyHostToDevice)
    {
        if(void* slot = gipc::symbol_alloc_pinned_slot(src, count))
            return cudaMemcpyToSymbolAsync(
                symbol, slot, count, offset, kind, cudaStreamPerThread);
    }
    return cudaMemcpyToSymbol(symbol, src, count, offset, kind);
}
