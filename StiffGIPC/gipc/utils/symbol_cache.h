#pragma once
// [nv-port 6] Skip redundant __constant__/__device__ symbol uploads.
// cudaMemcpyToSymbol is synchronous: every call drains the GPU. The engine re-uploads small
// host-owned configuration symbols (feature flags, capacities, scratch pointers, debug targets)
// before every query / assembly although their value rarely changes -- 24-35 uploads per Newton
// iteration on the benchmark scenes. gipc_to_symbol_cached() remembers the bytes last uploaded to
// (symbol, offset) and skips an identical upload. Only for symbols that device code never writes
// (g_max_stack, written by atomicMax in the BVH audit, keeps plain cudaMemcpyToSymbol). The engine
// never calls cudaDeviceReset (which would restore initialisers behind the cache's back);
// symbol_cache_clear() exists for any future reset path. STIFF_SYMBOL_NOCACHE=1 disables the cache.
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
    std::map<std::pair<const void*, size_t>, std::string> last;
    std::mutex                                            m;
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
    return cudaMemcpyToSymbol(symbol, src, count, offset, kind);
}
