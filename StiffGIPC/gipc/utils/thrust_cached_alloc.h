#pragma once
// [nv-port 5] Caching temporary allocator for thrust algorithms.
// thrust::sort_by_key / exclusive_scan allocate their temporary storage with cudaMalloc and release it
// with cudaFree on every call; cudaFree synchronises the whole device. The BVH builds call sort_by_key
// for every line-search trial, so a Newton iteration paid several malloc/free pairs plus a device-wide
// sync each. This allocator keeps released blocks (keyed by size) and hands them out again; together
// with thrust::cuda::par_nosync it also drops the stream synchronisation thrust adds at the end of a
// blocking algorithm. Everything runs on one stream, so stream order protects a reused block.
// Same idea as libuipc PR #512 (NVIDIA: CUB wrappers on a cached per-stream workspace).
#include <cstddef>
#include <cstdlib>
#include <map>
#include <mutex>
#include <new>
#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/system/cuda/execution_policy.h>

namespace gipc
{
class ThrustCachedAllocator
{
  public:
    using value_type = char;

    char* allocate(std::ptrdiff_t n)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_free.lower_bound(static_cast<std::size_t>(n));
        if(it != m_free.end() && it->first <= 2 * static_cast<std::size_t>(n) + (1 << 20))
        {
            char*       p    = it->second;
            std::size_t size = it->first;
            m_free.erase(it);
            m_used.emplace(p, size);
            return p;
        }
        char* p = nullptr;
        if(cudaMalloc(reinterpret_cast<void**>(&p), static_cast<std::size_t>(n)) != cudaSuccess)
        {
            // drop the cache and retry once before giving up
            release_cache_locked();
            if(cudaMalloc(reinterpret_cast<void**>(&p), static_cast<std::size_t>(n)) != cudaSuccess)
                throw std::bad_alloc();
        }
        m_used.emplace(p, static_cast<std::size_t>(n));
        return p;
    }

    void deallocate(char* p, std::size_t)
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        auto                        it = m_used.find(p);
        if(it == m_used.end())
            return;
        m_free.emplace(it->second, p);
        m_used.erase(it);
    }

    ~ThrustCachedAllocator()
    {
        // process teardown: the CUDA runtime may already be unloading; leaking is harmless then
    }

  private:
    void release_cache_locked()
    {
        for(auto& kv : m_free)
            cudaFree(kv.second);
        m_free.clear();
    }

    std::multimap<std::size_t, char*> m_free;
    std::map<char*, std::size_t>      m_used;
    std::mutex                        m_mutex;
};

inline ThrustCachedAllocator& thrust_cached_allocator()
{
    static ThrustCachedAllocator* a = new ThrustCachedAllocator();  // never destroyed (teardown order)
    return *a;
}
}  // namespace gipc

// Execution policy for the engine's thrust calls: cached temporaries, no trailing stream sync.
#define GIPC_THRUST_POLICY                                                                    \
    (thrust::cuda::par_nosync(gipc::thrust_cached_allocator()))
