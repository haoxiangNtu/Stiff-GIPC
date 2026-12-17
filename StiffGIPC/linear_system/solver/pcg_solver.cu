#include <linear_system/solver/pcg_solver.h>
#include <cooperative_groups.h>
#include <MASPreconditioner.cuh>
#include <gipc/utils/symbol_cache.h>  // [nv-port 6]
#include <linear_system/linear_system/global_linear_system.h>   // [P3] system_ptr()->m_s4_*
#include <linear_system/utils/binned_reduce.cuh>                // [P3] exact per-env dot
#include <gipc/utils/timer.h>
#include <gipc/statistics.h>
#include <cuda_tools/cuda_tools.h>
#include <cub/device/device_reduce.cuh>
#include <cub/iterator/transform_input_iterator.cuh>
#include <cub/iterator/counting_input_iterator.cuh>
#include <vector>
#include <cstdlib>

// [decouple probe] global (non-namespaced) frame/Newton-iter counters defined in GIPC.cu — used to
// gate the STIFF_H_DUMP rz0 dump to a specific frame/iteration.
extern int g_dec_frame;
extern int g_dec_k;

// ===================== [multi-env P3] segmented (block-diagonal) PCG kernels =====================
// Per-env dot via binned deposit (exact, order-independent ⇒ per-env deterministic AND, for
// identical envs, cross-env symmetric). DOF i → block i/3 → group d2g[i/3].
// [P3 perf] block-level shared-memory binning, then one flush per block per bin. Cuts the global
// atomic contention from ~(DOFs/env) to ~(#blocks) per bin (~64x here) and stays EXACT: each block's
// bin slice is a multiple of that bin's ULP, and there are <2^30 blocks ⇒ the flush atomicAdd never
// rounds ⇒ order-independent. Shared = ng*BINNED_K doubles (8KB at ng=256).
// [multienv-mode] binned (order-free) per-env dot = strict-only determinism. merged/isolated use the
// fast plain shared-atomic into bin 0 (correct, non-deterministic order). Combine sums K bins → works
// for both (non-binned leaves bins 1..K-1 = 0). Set once from STIFF_FAST_GRAD (same gate as g_binned_on).
__device__ int g_seg_binned = 1;
static void set_seg_binned(int v){ CUDA_SAFE_CALL(gipc_to_symbol_cached(g_seg_binned, &v, sizeof(int))); }
// [warp-reduce] per-warp fixed-tree pre-sum before the shared-bin deposit: one deposit per WARP
// instead of one per thread (32x fewer same-address shared atomics — ncu shows this kernel at
// healthy 62-79% occupancy yet 18.5% of the strict frame: pure atomic-replay serialization).
// Determinism: the lane→DOF mapping is fixed by the launch config, the shuffle tree order is fixed,
// and env k's absolute DOF range doesn't depend on N ⇒ run-to-run bit-identity AND batch-invariance
// hold. (The pre-sum rounds before binning, so values differ from the per-lane version — a wheel
// version change, same as any kernel edit. Identical envs may now differ from EACH OTHER in final
// ulps because their DOF ranges sit at different warp phases; each env stays deterministic.)
// Warps straddling an env boundary (~1 per 1000 with ~32k DOFs/env) fall back to per-lane deposits.
__device__ int g_seg_warp = 1;
static void set_seg_warp(int v){ CUDA_SAFE_CALL(gipc_to_symbol_cached(g_seg_warp, &v, sizeof(int))); }
__global__ void _seg_dot_deposit(const double* a, const double* b, const int* d2g,
                                 double* segbin, int ng, int n)
{
    extern __shared__ double sbin[];
    for(int j = threadIdx.x; j < ng * BINNED_K; j += blockDim.x) sbin[j] = 0.0;
    __syncthreads();
    int    i = blockIdx.x * blockDim.x + threadIdx.x;
    int    g = -1;
    double v = 0.0;
    if(i < n)
    {
        int gg = d2g[i / 3];
        if(gg >= 0 && gg < ng) { g = gg; v = a[i] * b[i]; }
    }
    if(g_seg_warp)
    {
        const unsigned full = 0xffffffffu;   // no early returns above ⇒ all 32 lanes present
        unsigned       has  = __ballot_sync(full, g >= 0);
        if(has)
        {
            int lg = __shfl_sync(full, g, __ffs(has) - 1);
            if(__all_sync(full, g < 0 || g == lg))
            {   // whole warp in one env segment (dominant case): tree-sum, lane 0 deposits
                double s = v;
#pragma unroll
                for(int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(full, s, o);
                if((threadIdx.x & 31) == 0)
                {
                    if(g_seg_binned) binned_deposit(sbin + (size_t)lg * BINNED_K, s);
                    else atomicAdd(&sbin[(size_t)lg * BINNED_K], s);
                }
            }
            else if(g >= 0)
            {   // env-boundary warp: per-lane (original path)
                if(g_seg_binned) binned_deposit(sbin + (size_t)g * BINNED_K, v);
                else atomicAdd(&sbin[(size_t)g * BINNED_K], v);
            }
        }
    }
    else if(g >= 0)
    {
        if(g_seg_binned) binned_deposit(sbin + (size_t)g * BINNED_K, v);
        else atomicAdd(&sbin[(size_t)g * BINNED_K], v);   // fast: plain shared-atomic → bin 0
    }
    __syncthreads();
    for(int j = threadIdx.x; j < ng * BINNED_K; j += blockDim.x)
    {
        double vb = sbin[j];
        if(vb != 0.0) atomicAdd(&segbin[j], vb);   // exact: block slices share the bin's exponent
    }
}
__global__ void _seg_dot_combine(double* out_g, double* segbin, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double* b = segbin + (size_t)g * BINNED_K;
    out_g[g]  = binned_combine(b);
#pragma unroll
    for(int kk = 0; kk < BINNED_K; ++kk) b[kk] = 0.0;   // re-zero for the next binned dot
}
// [opt B] non-binned SINGLE-kernel seg dot: block-local plain sum → direct atomicAdd to out_g[g].
// Skips the d_segbin + separate combine kernel (2 launches → 1) for merged/isolated (not bit-identical).
// out_g must be pre-zeroed. shared = ng doubles.
__global__ void _seg_dot_fused(const double* a, const double* b, const int* d2g,
                               double* out_g, int ng, int n)
{
    extern __shared__ double ssum[];
    for(int j = threadIdx.x; j < ng; j += blockDim.x) ssum[j] = 0.0;
    __syncthreads();
    int    i = blockIdx.x * blockDim.x + threadIdx.x;
    int    g = -1;
    double v = 0.0;
    if(i < n)
    {
        int gg = d2g[i / 3];
        if(gg >= 0 && gg < ng) { g = gg; v = a[i] * b[i]; }
    }
    if(g_seg_warp)
    {   // [warp-reduce] same pre-sum as _seg_dot_deposit (no bit-identity claim on this path)
        const unsigned full = 0xffffffffu;
        unsigned       has  = __ballot_sync(full, g >= 0);
        if(has)
        {
            int lg = __shfl_sync(full, g, __ffs(has) - 1);
            if(__all_sync(full, g < 0 || g == lg))
            {
                double s = v;
#pragma unroll
                for(int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(full, s, o);
                if((threadIdx.x & 31) == 0) atomicAdd(&ssum[lg], s);
            }
            else if(g >= 0) atomicAdd(&ssum[g], v);
        }
    }
    else if(g >= 0) atomicAdd(&ssum[g], v);
    __syncthreads();
    for(int j = threadIdx.x; j < ng; j += blockDim.x)
        if(ssum[j] != 0.0) atomicAdd(&out_g[j], ssum[j]);
}
// x += α_g c; r -= α_g Ap; α_g = rz_g/dot_g. Converged envs (brk_g) and bad dot are frozen.
__global__ void _seg_axpy_xr(double* dx, double* r, const double* c, const double* q,
                             const double* rz_g, const double* dot_g, const int* brk_g,
                             const int* d2g, int ng, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int g = d2g[i / 3];
    if(g < 0 || g >= ng || brk_g[g]) return;
    double dot = dot_g[g];
    if(!isfinite(dot) || dot <= 0.0) return;
    double a = rz_g[g] / dot;
    dx[i] += a * c[i];
    r[i]  -= a * q[i];
}
// p = z + β_g p; β_g = rzn_g/rz_g.
__global__ void _seg_axpy_p(double* c, const double* z, const double* rzn_g, const double* rz_g,
                            const int* brk_g, const int* d2g, int ng, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int g = d2g[i / 3];
    if(g < 0 || g >= ng || brk_g[g]) return;
    double rzo = rz_g[g];
    if(!isfinite(rzo) || rzo == 0.0) return;
    double bb = rzn_g[g] / rzo;
    c[i] = z[i] + bb * c[i];
}
// per-env swap (rz_g=rzn_g) + convergence (brk_g=1 when |rzn_g|<=tol*rz0_g).
__global__ void _seg_swap_check(double* rz_g, const double* rzn_g, const double* rz0_g,
                                double tol, int* brk_g, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double v  = rzn_g[g];
    rz_g[g]   = v;
    if(fabs(v) <= tol * rz0_g[g]) brk_g[g] = 1;
}
// [seg-fused dot] combine the spmv-fused per-env dot partials (ng x PSTRIDE, block-hashed) into
// out_g AND re-zero the slots for the next iteration (no separate memset). Launch: ng blocks x 256.
__global__ void _seg_partial_combine(double* out_g, double* partials, int ng)
{
    __shared__ double sh[256];
    int g = blockIdx.x;
    if(g >= ng) return;
    double v = partials[(size_t)g * 256 + threadIdx.x];
    partials[(size_t)g * 256 + threadIdx.x] = 0.0;   // re-zero for the next spmv
    sh[threadIdx.x] = v;
    __syncthreads();
    for(int s = 128; s > 0; s >>= 1)
    {
        if(threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if(threadIdx.x == 0) out_g[g] = sh[0];
}
// [micro-fusion (3)] partial-combine WITH the per-env convergence check folded in (replaces the
// separate _seg_swap_check launch; the rz swap itself becomes a host-side POINTER ping-pong).
// tol2_g == nullptr -> scalar tol. Bit-identical values to combine-then-check.
__global__ void _seg_partial_combine_ck(double* out_g, double* partials, const double* rz0_g,
                                        const double* tol2_g, double tol, int* brk_g, int ng)
{
    __shared__ double sh[256];
    int g = blockIdx.x;
    if(g >= ng) return;
    double v = partials[(size_t)g * 256 + threadIdx.x];
    partials[(size_t)g * 256 + threadIdx.x] = 0.0;
    sh[threadIdx.x] = v;
    __syncthreads();
    for(int st = 128; st > 0; st >>= 1)
    {
        if(threadIdx.x < st) sh[threadIdx.x] += sh[threadIdx.x + st];
        __syncthreads();
    }
    if(threadIdx.x == 0)
    {
        double rzn = sh[0];
        out_g[g]   = rzn;
        double t   = tol2_g ? tol2_g[g] : tol;
        if(fabs(rzn) <= t * rz0_g[g]) brk_g[g] = 1;
    }
}
// [micro-fusion (3)] binned-dot combine WITH the check folded in (strict path equivalent).
__global__ void _seg_dot_combine_ck(double* out_g, double* segbin, const double* rz0_g,
                                    const double* tol2_g, double tol, int* brk_g, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double* b   = segbin + (size_t)g * BINNED_K;
    double  rzn = binned_combine(b);
#pragma unroll
    for(int kk = 0; kk < BINNED_K; ++kk) b[kk] = 0.0;
    out_g[g] = rzn;
    double t = tol2_g ? tol2_g[g] : tol;
    if(fabs(rzn) <= t * rz0_g[g]) brk_g[g] = 1;
}
// [micro-fusion (3)] check-only variant (fast-path fallback when the precond-fused dot is not
// armed): brk from an already-combined rzn.
__global__ void _seg_check_only(const double* rzn_g, const double* rz0_g, const double* tol2_g,
                                double tol, int* brk_g, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double t = tol2_g ? tol2_g[g] : tol;
    if(fabs(rzn_g[g]) <= t * rz0_g[g]) brk_g[g] = 1;
}
// [warm-start (1)] r = b - Ap (Ap = A*x0 from the extra spmv).
__global__ void _warm_residual(double* r, const double* b, const double* Ap, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) r[i] = b[i] - Ap[i];
}
// [warm-start (1)] per-env decision: keep x0 iff its residual is no worse than the zero start
// (||r0_g||^2 <= ||b_g||^2). Uses ONLY env g's own data -> batch-invariant by construction.
__global__ void _warm_select(const double* rr_g, const double* bb_g, int* use_warm, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double rr = rr_g[g], bb = bb_g[g];
    use_warm[g] = (isfinite(rr) && rr <= bb) ? 1 : 0;
}
// [warm-start (1)] envs that rejected the warm start reset to the zero start (x=0, r=b).
__global__ void _warm_fixup(double* x, double* r, const double* b, const int* d2g,
                            const int* use_warm, int ng, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int g = d2g[i / 3];
    if(g < 0 || g >= ng || use_warm[g]) return;
    x[i] = 0.0;
    r[i] = b[i];
}
// [E-W (2)] per-env Eisenstat-Walker forcing term (choice 2, alpha=2): the residual-REDUCTION
// target for THIS solve is eta_g = gamma * (||g_k||/||g_{k-1}||)^2 = gamma * rz0_k/rz0_{k-1}
// (rz0 = b.M^-1 b per env = squared-norm proxy), so the rz-space tolerance is tol2 = eta^2.
// Clamped to [tol_floor2 (the configured tol), tol_max2]. prev is then updated to rz0_k.
// Depends ONLY on env g's own history -> mate-independent -> batch-invariant.
__global__ void _ew_eta(const double* rz0_g, double* prev_g, double* tol2_g,
                        double gamma, double tol_max2, double tol_floor2, int ng)
{
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if(g >= ng) return;
    double rz0 = rz0_g[g];
    double pr  = prev_g[g];
    double t2  = tol_max2;   // first solve (no history) -> loosest
    if(pr > 0.0 && rz0 > 0.0 && isfinite(pr) && isfinite(rz0))
    {
        double eta = gamma * (rz0 / pr);
        t2         = eta * eta;
    }
    if(!(t2 > tol_floor2)) t2 = tol_floor2;   // never looser than... (tighter floor; NaN-safe)
    if(t2 > tol_max2) t2 = tol_max2;
    tol2_g[g]  = t2;
    prev_g[g]  = rz0;
}



__global__ void PCG_vdv_Reduction(double* squeue, const double* a, const double* b, int numbers)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;

    extern __shared__ double tep[];

    if(idx >= numbers)
        return;

    double temp = a[idx] * b[idx];

    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    //double nextTp;
    int    warpNum;
    if(blockIdx.x == gridDim.x - 1)
    {
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(threadIdx.x >= warpNum)
        return;
    if(warpNum > 1)
    {
        temp = tep[threadIdx.x];
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        squeue[blockIdx.x] = temp;
    }
}



__global__ void add_reduction(double* mem, int numbers)
{
    int idof = blockIdx.x * blockDim.x;
    int idx  = threadIdx.x + idof;
    extern __shared__ double tep[];
    if(idx >= numbers)
        return;
    double temp = mem[idx];
    int    warpTid = threadIdx.x % 32;
    int    warpId  = (threadIdx.x >> 5);
    int    warpNum;
    if(blockIdx.x == gridDim.x - 1)
    {
        warpNum = ((numbers - idof + 31) >> 5);
    }
    else
    {
        warpNum = ((blockDim.x) >> 5);
    }
    for(int i = 1; i < 32; i = (i << 1))
    {
        temp += __shfl_down_sync(0xffffffff, temp, i);
    }
    if(warpTid == 0)
    {
        tep[warpId] = temp;
    }
    __syncthreads();
    if(threadIdx.x >= warpNum)
        return;
    if(warpNum > 1)
    {
        temp = tep[threadIdx.x];
        for(int i = 1; i < warpNum; i = (i << 1))
        {
            temp += __shfl_down_sync(0xffffffff, temp, i);
        }
    }
    if(threadIdx.x == 0)
    {
        mem[blockIdx.x] = temp;
    }
}



__global__ void update_vector_dx_r(
    double* dx, double* r, const double* c, const double* q, double alpha, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers)
        return;
    dx[idx] = dx[idx] + alpha * c[idx];
    r[idx]  = r[idx] - alpha * q[idx];
}

__global__ void update_vector_c(
    double* c, const double* s, double beta, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers)
        return;
    c[idx] = s[idx] + beta * c[idx];
}

// === Device-scalar variants for PCG D2H elimination audit ===

__global__ void update_vector_dx_r_dev(
    double* dx, double* r, const double* c, const double* q, const double* d_alpha, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers) return;
    double a = *d_alpha;
    dx[idx] = dx[idx] + a * c[idx];
    r[idx]  = r[idx] - a * q[idx];
}

__global__ void update_vector_c_dev(
    double* c, const double* s, const double* d_beta, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers) return;
    c[idx] = s[idx] + (*d_beta) * c[idx];
}

// === Step E: fused PCG kernels ===
// Each thread re-derives alpha = *d_rz / *d_dot_res. Saves 1 launch per
// PCG iter (the separate compute_alpha_kernel<<<1,1>>>). Cost: every
// thread does the divide instead of just one — negligible for 25K-thread
// kernels (one div is ~30ns on Ada FP64; launch overhead is ~500ns).
// Soundness: if dot_res <= 0 || !isfinite, thread 0 sets d_break (same
// guard the original compute_alpha_kernel had); axpy still runs with
// alpha = inf/nan but won't propagate further because d_break causes the
// host-side break check to fire on next K-stride sync.
__global__ void update_vector_dx_r_fused(
    double* dx, double* r, const double* c, const double* q,
    const double* d_rz, const double* d_dot_res, int* d_break, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers) return;
    double dot = *d_dot_res;
    // Soundness: same exit criteria as original compute_alpha_kernel —
    // dot_res<=0 or non-finite means PCG has effectively converged (PD A
    // implies p^T A p > 0 unless p = 0). Set break flag and SKIP axpy
    // on every thread (otherwise alpha=inf/nan would propagate into x/r).
    if(!isfinite(dot) || dot <= 0.0)
    {
        if(idx == 0) *d_break = 1;
        return;
    }
    double a = (*d_rz) / dot;
    dx[idx] = dx[idx] + a * c[idx];
    r[idx]  = r[idx] - a * q[idx];
}

// Same trick for beta + axpy on p. Swap (d_rz = d_rz_new) and convergence
// check are deferred to a tiny <<<1,1>>> post kernel below.
__global__ void update_vector_c_fused(
    double* c, const double* s, const double* d_rz_new, const double* d_rz_old, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers) return;
    double rz_old = *d_rz_old;
    // Soundness: rz_old should be > 0 in a healthy PCG (it's |r|_M from
    // previous iter). If it's 0/non-finite, original compute_beta_and_swap
    // would have produced inf and propagated. Skip axpy under the same
    // condition the original would have failed on.
    if(!isfinite(rz_old) || rz_old == 0.0) return;
    double b = (*d_rz_new) / rz_old;
    c[idx] = s[idx] + b * c[idx];
}

// Combines the swap (d_rz = d_rz_new) with the convergence check into one
// <<<1,1>>> kernel. Replaces the separate compute_beta_and_swap_kernel +
// check_convergence_kernel pair (saves 1 launch per iter).
__global__ void post_iter_swap_and_check(
    double* d_rz, const double* d_rz_new, const double* d_rz0,
    double tol_rate, int* d_break)
{
    double new_v = *d_rz_new;
    *d_rz = new_v;
    if(fabs(new_v) <= tol_rate * (*d_rz0))
        *d_break = 1;
}

// Fuses convergence flag update into update_vector_c_fused (paired with host-side
// rz_cur <-> rz_next pointer ping-pong across even-K batches), eliminating the
// per-iteration post_iter_swap_and_check<<<1,1>>> launch while keeping every
// iterate p/x/r mathematically identical across all K steps of the batch.
__global__ void update_vector_c_check_fused(
    double* c, const double* s, const double* d_rz_new, const double* d_rz_old,
    const double* d_rz0, double tol_rate, int* d_break, int numbers)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers) return;
    double rz_n = *d_rz_new;
    if(idx == 0 && fabs(rz_n) <= tol_rate * (*d_rz0))
        *d_break = 1;
    double rz_old = *d_rz_old;
    if(!isfinite(rz_old) || rz_old == 0.0) return;
    double b = rz_n / rz_old;
    c[idx] = s[idx] + b * c[idx];
}

// Combine 256 block-hashed scalar dot partials into *out and re-zero partials for the next step.
__global__ void _scalar_partial_combine(double* out, double* partials)
{
    __shared__ double sh[256];
    double v = partials[threadIdx.x];
    partials[threadIdx.x] = 0.0;
    sh[threadIdx.x] = v;
    __syncthreads();
    for(int s = 128; s > 0; s >>= 1)
    {
        if(threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if(threadIdx.x == 0) *out = sh[0];
}

// Initial rz0 combine: sums partials -> *d_rz & *d_rz0, resets *d_break = 0, and zeroes partials.
__global__ void _scalar_partial_combine_init(double* d_rz, double* d_rz0, int* d_break, double* partials)
{
    __shared__ double sh[256];
    double v = partials[threadIdx.x];
    partials[threadIdx.x] = 0.0;
    sh[threadIdx.x] = v;
    __syncthreads();
    for(int s = 128; s > 0; s >>= 1)
    {
        if(threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if(threadIdx.x == 0)
    {
        double rz = sh[0];
        *d_rz    = rz;
        *d_rz0   = rz;
        *d_break = 0;
    }
}

// alpha = rz / dot_res; if dot_res <= 0 or non-finite, set break flag.
__global__ void compute_alpha_kernel(const double* d_rz,
                                     const double* d_dot_res,
                                     double*       d_alpha,
                                     int*          d_break)
{
    double dot = *d_dot_res;
    if(!isfinite(dot) || dot <= 0.0)
    {
        *d_break = 1;
        *d_alpha = 0.0;
        return;
    }
    *d_alpha = (*d_rz) / dot;
}

// beta = rz_new / rz; copy rz_new -> rz for next iter.
__global__ void compute_beta_and_swap_kernel(double* d_rz,
                                             const double* d_rz_new,
                                             double* d_beta)
{
    double new_v = *d_rz_new;
    *d_beta = new_v / (*d_rz);
    *d_rz   = new_v;
}

// converged if |rz| <= tol * rz0; OR-into d_break.
__global__ void check_convergence_kernel(const double* d_rz,
                                         const double* d_rz0,
                                         double        tol_rate,
                                         int*          d_break)
{
    if(fabs(*d_rz) <= tol_rate * (*d_rz0))
        *d_break = 1;
}

// d_rz0 = d_rz (init only).
__global__ void copy_scalar_kernel(double* dst, const double* src)
{
    *dst = *src;
}

// A device-launchable graph executes K ordinary PCG iterations and ends in
// this kernel.  If another full K-batch fits and convergence has not been
// reached, enqueue the same executable graph as a tail launch.  Tail launches
// are serialized after the current graph, so PCG's iteration order is exactly
// the same as the host K-stride loop while the convergence decision stays on
// the GPU.  Device graph launch is available before conditional graph nodes
// (CUDA 12.0 vs 12.3), which keeps this path usable on the A800's R535 driver.
// [v0.9.3] Single-Block Shared-Memory Persistent PCG for pure-ABD small-DoF solves (n <= 768).
// Keeps x, r, p, Ap (24 KB SMEM) completely on-chip for the entire solve: 1 single kernel
// launch instead of 6*iters launches (~1.8 us/iter vs ~31 us/iter on M1 36-cube pile!).
static __device__ __forceinline__ double _smem_block_dot(const double* a,
                                                         const double* b,
                                                         int           n,
                                                         double*       s_red)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    double    sum  = 0.0;
    for(int i = tid; i < n; i += blockDim.x)
        sum = fma(a[i], b[i], sum);
#pragma unroll
    for(int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, off);
    if(lane == 0)
        s_red[warp] = sum;
    __syncthreads();
    double tot = 0.0;
    if(warp == 0)
    {
        tot = (lane < 8) ? s_red[lane] : 0.0;
#pragma unroll
        for(int off = 4; off > 0; off >>= 1)
            tot += __shfl_down_sync(0xffffffffu, tot, off);
        if(lane == 0)
            s_red[0] = tot;
    }
    __syncthreads();
    return s_red[0];
}

static __device__ __forceinline__ void _smem_apply_abd_precond(const double*       sr,
                                                               double*             sz,
                                                               int                 n,
                                                               const gipc::Matrix12x12* inv_diag,
                                                               const double*       coupled_inv)
{
    const int tid = threadIdx.x;
    if(coupled_inv)
    {
        for(int row = tid; row < n; row += blockDim.x)
        {
            const double* rp  = coupled_inv + (size_t)row * n;
            double        sum = 0.0;
            for(int j = 0; j < n; ++j)
                sum = fma(rp[j], sr[j], sum);
            sz[row] = sum;
        }
    }
    else
    {
        for(int i = tid; i < n; i += blockDim.x)
        {
            const int     b    = i / 12;
            const int     row  = i - b * 12;
            const double* M    = inv_diag[b].data();
            const double* rseg = sr + b * 12;
            double        sum  = 0.0;
#pragma unroll
            for(int c = 0; c < 12; ++c)
                sum = fma(M[c * 12 + row], rseg[c], sum);
            sz[i] = sum;
        }
    }
}


// =============================================================================
// [v0.9.3] Single-Kernel Persistent Cooperative Grid-Group Fused PCG + MAS + ABD
// Executes the ENTIRE PCG iteration loop (SpMV + p·Ap + x/r update + MAS
// BuildR/Schwarz(self-clear coarse R)/CollectZ + ABD 12x12/coupled + Diag3 +
// r·z + convergence + p update) inside ONE cudaLaunchCooperativeKernel launch
// using cooperative_groups::this_grid().sync().
// Eliminates CUDA Graph launch overhead, inter-kernel node transitions, per-iter
// Ap memset, per-iter MAS mR memset, and separate dot combine kernels.
// Register-only segmented SpMV and self-clearing Schwarz patterns inspired by
// Apache-2.0 upstream NVIDIA PR #516 / libuipc.
// =============================================================================
static __device__ __forceinline__ void _coop_warp_seg_sum3(
    double& vx, double& vy, double& vz, int is_head, int lane_id)
{
    const unsigned int head_mask = __ballot_sync(0xffffffffu, is_head != 0);
    const unsigned int next_mask = head_mask & (~((1u << (lane_id + 1)) - 1u));
    const int          last_lane = next_mask ? (__ffs(next_mask) - 2) : 31;
#pragma unroll
    for(int off = 1; off < 32; off <<= 1)
    {
        const double ox = __shfl_down_sync(0xffffffffu, vx, off);
        const double oy = __shfl_down_sync(0xffffffffu, vy, off);
        const double oz = __shfl_down_sync(0xffffffffu, vz, off);
        if(lane_id + off <= last_lane)
        {
            vx += ox;
            vy += oy;
            vz += oz;
        }
    }
}

static __device__ __forceinline__ double _coop_block_sum256(double v, double* sm_red)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for(int off = 16; off > 0; off >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, off);
    if(lane == 0)
        sm_red[warp] = v;
    __syncthreads();
    double tot = 0.0;
    if(warp == 0)
    {
        tot = (lane < 8) ? sm_red[lane] : 0.0;
#pragma unroll
        for(int off = 4; off > 0; off >>= 1)
            tot += __shfl_down_sync(0xffffffffu, tot, off);
    }
    return tot;
}

static __device__ __forceinline__ void _coop_mas_build_R(
    const gipc::CoopPcgDesc& desc,
    double* __restrict__     x,
    const double* __restrict__ p,
    double* __restrict__     r,
    const double* __restrict__ Ap_cur,
    double                   alpha,
    bool                     do_xr_update,
    float*                   sm_res,     // [256 * 3]
    int*                     sm_prefix)  // [16]
{
    constexpr int kBank = 16;
    const int total_map = desc.mas_total_map;
    const int levelNum  = desc.mas_levelnum;
    const int fem_off   = desc.fem_dof_offset;
    Eigen::Vector3f*    mas_mR = static_cast<Eigen::Vector3f*>(desc.mas_mR);
    const int*          goingNext    = desc.mas_going_next;
    const int*          prefixOrigin = desc.mas_prefix_orig;
    const unsigned int* fineMsk      = desc.mas_fine_msk;
    const int*          partToReal   = desc.mas_part_to_real;

    const int laneId      = threadIdx.x & (kBank - 1);
    const int localWarpId = threadIdx.x >> 4;
    const int tile_stride = gridDim.x * 256;

    for(int base = blockIdx.x * 256; base < total_map; base += tile_stride)
    {
        const int  pdx     = base + threadIdx.x;
        const bool inRange = (pdx < total_map);
        const int  gwarpId = pdx >> 4;

        int   idx = inRange ? partToReal[pdx] : -1;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;

        if(idx >= 0)
        {
            const int d0 = fem_off + idx * 3;
            if(do_xr_update)
            {
                const double rn0 = fma(-alpha, Ap_cur[d0 + 0], r[d0 + 0]);
                const double rn1 = fma(-alpha, Ap_cur[d0 + 1], r[d0 + 1]);
                const double rn2 = fma(-alpha, Ap_cur[d0 + 2], r[d0 + 2]);
                x[d0 + 0] = fma(alpha, p[d0 + 0], x[d0 + 0]);
                x[d0 + 1] = fma(alpha, p[d0 + 1], x[d0 + 1]);
                x[d0 + 2] = fma(alpha, p[d0 + 2], x[d0 + 2]);
                r[d0 + 0] = rn0;
                r[d0 + 1] = rn1;
                r[d0 + 2] = rn2;
                r0 = (float)rn0;
                r1 = (float)rn1;
                r2 = (float)rn2;
            }
            else
            {
                r0 = (float)r[d0 + 0];
                r1 = (float)r[d0 + 1];
                r2 = (float)r[d0 + 2];
            }
        }

        if(inRange)
        {
            mas_mR[pdx][0] = r0;
            mas_mR[pdx][1] = r1;
            mas_mR[pdx][2] = r2;
        }

        const unsigned int activeMsk = __ballot_sync(0xffffffffu, idx >= 0);
        if(laneId == 0)
            sm_prefix[localWarpId] = inRange ? prefixOrigin[gwarpId] : 1;
        __syncwarp();

        const bool warpTree = __all_sync(0xffffffffu, sm_prefix[localWarpId] == 1);
        if(warpTree)
        {
            const unsigned int interval = (kBank - 1) - laneId;
#pragma unroll
            for(int iter = 1; iter < kBank; iter <<= 1)
            {
                const float tx = __shfl_down_sync(0xffffffffu, r0, iter);
                const float ty = __shfl_down_sync(0xffffffffu, r1, iter);
                const float tz = __shfl_down_sync(0xffffffffu, r2, iter);
                if(interval >= (unsigned int)iter)
                {
                    r0 += tx;
                    r1 += ty;
                    r2 += tz;
                }
            }
            if(laneId == 0 && idx >= 0)
            {
                int cur = idx;
                for(int lvl = 1; lvl < levelNum; ++lvl)
                {
                    cur = goingNext[cur];
                    atomicAdd(&mas_mR[cur][0], r0);
                    atomicAdd(&mas_mR[cur][1], r1);
                    atomicAdd(&mas_mR[cur][2], r2);
                }
            }
        }
        else if(idx >= 0)
        {
            const unsigned int connectMsk = fineMsk[idx];
            sm_res[threadIdx.x]       = r0;
            sm_res[threadIdx.x + 256] = r1;
            sm_res[threadIdx.x + 512] = r2;
            __syncwarp(activeMsk);

            const unsigned int lt_mask = (1u << laneId) - 1u;
            if(__popc(connectMsk & lt_mask) == 0)
            {
                float sx = 0.0f, sy = 0.0f, sz = 0.0f;
                const int b0 = localWarpId * kBank;
                for(unsigned int m = connectMsk; m; m &= (m - 1u))
                {
                    const int l = __ffs(m) - 1;
                    sx += sm_res[b0 + l];
                    sy += sm_res[b0 + l + 256];
                    sz += sm_res[b0 + l + 512];
                }
                int cur = idx;
                for(int lvl = 1; lvl < levelNum; ++lvl)
                {
                    cur = goingNext[cur];
                    atomicAdd(&mas_mR[cur][0], sx);
                    atomicAdd(&mas_mR[cur][1], sy);
                    atomicAdd(&mas_mR[cur][2], sz);
                }
            }
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ void _coop_mas_schwarz_clearR(
    const gipc::CoopPcgDesc& desc,
    float (*sm_mR)[3])
{
    constexpr int kBank = 16;
    const __GEIGEN__::MasMatrixSymf* Pred =
        static_cast<const __GEIGEN__::MasMatrixSymf*>(desc.mas_pred);
    Eigen::Vector3f* mas_mR = static_cast<Eigen::Vector3f*>(desc.mas_mR);
    Precision_T3*    mas_mZ = static_cast<Precision_T3*>(desc.mas_mZ);

    const int clusterCount = desc.mas_total_clust;
    const int coarseBegin  = desc.mas_total_map;
    const int matrixCount  = clusterCount >> 4;
    const int localRow     = threadIdx.x >> 4;
    const int localCol     = threadIdx.x & 15;
    const unsigned int interval = 15u - (unsigned int)localCol;
    const bool upper = (localCol >= localRow);
    const int  symIdx = upper
                            ? (kBank * localRow - localRow * (localRow + 1) / 2 + localCol)
                            : (kBank * localCol - localCol * (localCol + 1) / 2 + localRow);

    for(int c = blockIdx.x; c < matrixCount; c += gridDim.x)
    {
        if(threadIdx.x < kBank)
        {
            const int node = (c << 4) + threadIdx.x;
            const Eigen::Vector3f v = mas_mR[node];
            sm_mR[threadIdx.x][0] = v[0];
            sm_mR[threadIdx.x][1] = v[1];
            sm_mR[threadIdx.x][2] = v[2];
        }
        __syncthreads();

        // Self-clear coarse residual slots immediately after SMEM load (eliminates per-iter memset!)
        if(threadIdx.x < kBank)
        {
            const int node = (c << 4) + threadIdx.x;
            if(node >= coarseBegin)
            {
                mas_mR[node][0] = 0.0f;
                mas_mR[node][1] = 0.0f;
                mas_mR[node][2] = 0.0f;
            }
        }

        const Eigen::Vector3f inp(sm_mR[localCol][0], sm_mR[localCol][1], sm_mR[localCol][2]);
        const Eigen::Matrix3f& M = Pred[c].M[symIdx];
        Eigen::Vector3f rd; if(upper) rd = M * inp; else rd = M.transpose() * inp;

#pragma unroll
        for(int off = 1; off < kBank; off <<= 1)
        {
            const float x = __shfl_down_sync(0xffffffffu, rd[0], off);
            const float y = __shfl_down_sync(0xffffffffu, rd[1], off);
            const float z = __shfl_down_sync(0xffffffffu, rd[2], off);
            if(interval >= (unsigned int)off)
            {
                rd[0] += x;
                rd[1] += y;
                rd[2] += z;
            }
        }

        if(localCol == 0)
        {
            const int row = (c << 4) + localRow;
            mas_mZ[row] = make_float3(rd[0], rd[1], rd[2]);
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ double _coop_mas_collect_Z_dot(
    const gipc::CoopPcgDesc& desc,
    const double* __restrict__ r,
    double* __restrict__       z)
{
    const Precision_T3*       mas_mZ     = static_cast<const Precision_T3*>(desc.mas_mZ);
    const __GEIGEN__::itable* coarseTab  = static_cast<const __GEIGEN__::itable*>(desc.mas_coarse_table);
    const int*                realToPart = desc.mas_real_to_part;
    const int                 levelnum   = desc.mas_levelnum;
    const int                 numNodes   = desc.mas_total_nodes;
    const int                 fem_off    = desc.fem_dof_offset;
    const int                 stride     = gridDim.x * 256;

    double dot_acc = 0.0;
    for(int idx = blockIdx.x * 256 + threadIdx.x; idx < numNodes; idx += stride)
    {
        const int rdx = realToPart[idx];
        float cx = mas_mZ[rdx].x;
        float cy = mas_mZ[rdx].y;
        float cz = mas_mZ[rdx].z;
        const int* tptr = coarseTab[idx].index;
        for(int l = 1; l < levelnum; ++l)
        {
            const int now = tptr[l - 1];
            cx += mas_mZ[now].x;
            cy += mas_mZ[now].y;
            cz += mas_mZ[now].z;
        }
        const double zx = (double)cx;
        const double zy = (double)cy;
        const double zz = (double)cz;
        const int d0 = fem_off + idx * 3;
        z[d0 + 0] = zx;
        z[d0 + 1] = zy;
        z[d0 + 2] = zz;
        dot_acc = fma(r[d0 + 0], zx, fma(r[d0 + 1], zy, fma(r[d0 + 2], zz, dot_acc)));
    }
    return dot_acc;
}

static __device__ __forceinline__ double _coop_abd_block12_fused(
    const gipc::CoopPcgDesc&   desc,
    double* __restrict__       x,
    const double* __restrict__ p,
    double* __restrict__       r,
    const double* __restrict__ Ap_cur,
    double* __restrict__       z,
    double                     alpha,
    bool                       do_xr_update)
{
    // 1 warp (32 threads) per 12-DoF ABD body; lanes 0..11 own rows 0..11.
    const int total_warps = gridDim.x * 8;
    const int gwarp       = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane        = threadIdx.x & 31;
    const int off0        = desc.abd_dof_offset;
    double    dot_acc     = 0.0;

    for(int b = gwarp; b < desc.abd_bodies; b += total_warps)
    {
        double rv = 0.0;
        const int i = off0 + b * 12 + lane;
        if(lane < 12)
        {
            if(do_xr_update)
            {
                x[i] = fma(alpha, p[i], x[i]);
                rv   = fma(-alpha, Ap_cur[i], r[i]);
                r[i] = rv;
            }
            else
            {
                rv = r[i];
            }
        }
        const double* M = desc.abd_inv_diag[b].data();
        double zv = 0.0;
#pragma unroll
        for(int col = 0; col < 12; ++col)
        {
            const double rc = __shfl_sync(0xffffffffu, rv, col);
            if(lane < 12)
                zv = fma(M[col * 12 + lane], rc, zv);
        }
        if(lane < 12)
        {
            z[i] = zv;
            dot_acc = fma(rv, zv, dot_acc);
        }
    }
    return dot_acc;
}

static __device__ __forceinline__ double _coop_diag3_tail_fused(
    const gipc::CoopPcgDesc&   desc,
    double* __restrict__       x,
    const double* __restrict__ p,
    double* __restrict__       r,
    const double* __restrict__ Ap_cur,
    double* __restrict__       z,
    double                     alpha,
    bool                       do_xr_update)
{
    const int n_blocks  = desc.total_dofs / 3;
    const int abd_b0    = desc.abd_dof_offset / 3;
    const int abd_b1    = abd_b0 + desc.abd_bodies * 4;
    const int fem_b0    = desc.fem_dof_offset / 3;
    const int fem_b1    = fem_b0 + desc.mas_total_nodes;
    const int stride    = gridDim.x * 256;
    double    dot_acc   = 0.0;

    for(int blk = blockIdx.x * 256 + threadIdx.x; blk < n_blocks; blk += stride)
    {
        if((desc.abd_bodies > 0 && blk >= abd_b0 && blk < abd_b1)
           || (desc.mas_total_nodes > 0 && blk >= fem_b0 && blk < fem_b1))
            continue;
        const int d0 = blk * 3;
        double r0, r1, r2;
        if(do_xr_update)
        {
            x[d0 + 0] = fma(alpha, p[d0 + 0], x[d0 + 0]);
            x[d0 + 1] = fma(alpha, p[d0 + 1], x[d0 + 1]);
            x[d0 + 2] = fma(alpha, p[d0 + 2], x[d0 + 2]);
            r0 = fma(-alpha, Ap_cur[d0 + 0], r[d0 + 0]);
            r1 = fma(-alpha, Ap_cur[d0 + 1], r[d0 + 1]);
            r2 = fma(-alpha, Ap_cur[d0 + 2], r[d0 + 2]);
            r[d0 + 0] = r0;
            r[d0 + 1] = r1;
            r[d0 + 2] = r2;
        }
        else
        {
            r0 = r[d0 + 0];
            r1 = r[d0 + 1];
            r2 = r[d0 + 2];
        }
        const gipc::Matrix3x3 D = desc.diag_inv3[blk];
        const double z0 = D(0, 0) * r0 + D(0, 1) * r1 + D(0, 2) * r2;
        const double z1 = D(1, 0) * r0 + D(1, 1) * r1 + D(1, 2) * r2;
        const double z2 = D(2, 0) * r0 + D(2, 1) * r1 + D(2, 2) * r2;
        z[d0 + 0] = z0;
        z[d0 + 1] = z1;
        z[d0 + 2] = z2;
        dot_acc = fma(r0, z0, fma(r1, z1, fma(r2, z2, dot_acc)));
    }
    return dot_acc;
}

template <bool T_MAS, bool T_ABD, bool T_DIAG>
static __global__ void __launch_bounds__(256, 4) _pcg_coop_persistent_k(
    gipc::CoopPcgDesc                desc,
    double* __restrict__             x,
    const double* __restrict__       b,
    double* __restrict__             r,
    double* __restrict__             z,
    double* __restrict__             p,
    double* __restrict__             Ap0,
    double* __restrict__             Ap1,
    double* __restrict__             scalars,     // [4]: pAp0, pAp1, rz_new0, rz_new1
    double                           pcg_tol,
    int                              max_iter,
    unsigned long long* __restrict__ dst_mapped)
{
    namespace cg = cooperative_groups;
    cg::grid_group grid = cg::this_grid();

    __shared__ union
    {
        struct
        {
            float res[256 * 3];
            int   prefix[16];
        } mas_r;
        float  mas_schwarz_mR[16][3];
        double red[8];
    } smem;

    const int n         = desc.total_dofs;
    const int n_trip    = desc.d_n_trip ? (*desc.d_n_trip) : desc.n_trip;
    const int gtid      = blockIdx.x * 256 + threadIdx.x;
    const int gstride   = gridDim.x * 256;
    const int lane_id   = threadIdx.x & 31;
    constexpr bool has_mas  = T_MAS;
    constexpr bool has_abd  = T_ABD;
    constexpr bool has_diag = T_DIAG;
    const bool     abd_coup = (T_ABD && desc.abd_coupled_inv != nullptr);

    // ---- Phase 0: Initialize x=0, r=b, Ap0=Ap1=0, coarse mas_mR=0, scalars=0 ----
    for(int i = gtid; i < n; i += gstride)
    {
        x[i]   = 0.0;
        r[i]   = b[i];
        Ap0[i] = 0.0;
        Ap1[i] = 0.0;
    }
    if constexpr(has_mas)
    {
        Eigen::Vector3f* mas_mR = static_cast<Eigen::Vector3f*>(desc.mas_mR);
        for(int c = desc.mas_total_map + gtid; c < desc.mas_total_clust; c += gstride)
        {
            mas_mR[c][0] = 0.0f;
            mas_mR[c][1] = 0.0f;
            mas_mR[c][2] = 0.0f;
        }
    }
    if(gtid < 4)
        scalars[gtid] = 0.0;
    grid.sync();

    // ---- Initial Precondition: z = M^{-1} r, rz0 = r · z -> scalars[2] ----
    double dot0 = 0.0;
    if constexpr(has_mas)
        _coop_mas_build_R(desc, x, p, r, Ap0, 0.0, false, smem.mas_r.res, smem.mas_r.prefix);
    if(T_ABD && !abd_coup)
        dot0 += _coop_abd_block12_fused(desc, x, p, r, Ap0, z, 0.0, false);
    if constexpr(has_diag)
        dot0 += _coop_diag3_tail_fused(desc, x, p, r, Ap0, z, 0.0, false);
    if((has_abd && !abd_coup) || has_diag)
    {
        __syncthreads();
        const double bs = _coop_block_sum256(dot0, smem.red);
        if(threadIdx.x == 0 && bs != 0.0)
            atomicAdd(&scalars[2], bs);
    }
    if constexpr(has_mas)
    {
        grid.sync();
        _coop_mas_schwarz_clearR(desc, smem.mas_schwarz_mR);
        grid.sync();
        const double d_mas = _coop_mas_collect_Z_dot(desc, r, z);
        const double bs    = _coop_block_sum256(d_mas, smem.red);
        if(threadIdx.x == 0 && bs != 0.0)
            atomicAdd(&scalars[2], bs);
    }
    if(abd_coup)
    {
        const int D = desc.abd_bodies * 12;
        const int off0 = desc.abd_dof_offset;
        const int gwarp = blockIdx.x * 8 + (threadIdx.x >> 5);
        const int total_warps = gridDim.x * 8;
        double d_c = 0.0;
        for(int row = gwarp; row < D; row += total_warps)
        {
            const double* rp = desc.abd_coupled_inv + (size_t)row * D;
            double s = 0.0;
            for(int j = lane_id; j < D; j += 32)
                s = fma(rp[j], r[off0 + j], s);
#pragma unroll
            for(int off = 16; off > 0; off >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, off);
            if(lane_id == 0)
            {
                z[off0 + row] = s;
                d_c = fma(r[off0 + row], s, d_c);
            }
        }
        const double bs = _coop_block_sum256(d_c, smem.red);
        if(threadIdx.x == 0 && bs != 0.0)
            atomicAdd(&scalars[2], bs);
    }
    grid.sync();

    const double rz0 = scalars[2];
    double       rz  = rz0;
    unsigned long long k_done = 1ULL;

    if(isfinite(rz0) && fabs(rz0) > 0.0)
    {
        const double rz_thresh = pcg_tol * fabs(rz0);
        for(int i = gtid; i < n; i += gstride)
            p[i] = z[i];
        if(gtid == 0)
        {
            scalars[2] = 0.0;
            scalars[3] = 0.0;
        }
        grid.sync();

        for(int k = 1; k < max_iter; ++k)
        {
            const int s  = k & 1;
            const int ns = s ^ 1;
            double* __restrict__ Ap_cur = (s == 0) ? Ap0 : Ap1;
            double* __restrict__ Ap_nxt = (s == 0) ? Ap1 : Ap0;

            // ---- Stage 1: Grid-stride RBK Sym SpMV + p·Ap + clear Ap_nxt/pAp_nxt/rz_nxt ----
            double pAp_local = 0.0;
            for(int base = blockIdx.x * 256; base < n_trip; base += gstride)
            {
                if((base + (threadIdx.x & ~31)) >= n_trip)
                    break;
                const int  idx   = base + threadIdx.x;
                const bool valid = (idx < n_trip);

                int    i = -1, prev_i = -1;
                double vx = 0.0, vy = 0.0, vz = 0.0;

                if(valid)
                {
                    i = desc.rows[idx];
                    const int j = desc.cols[idx];
                    if(idx > 0)
                        prev_i = desc.rows[idx - 1];

                    const Eigen::Matrix3d M = desc.vals[idx];
                    const double pj0 = p[j * 3 + 0];
                    const double pj1 = p[j * 3 + 1];
                    const double pj2 = p[j * 3 + 2];
                    vx = M(0, 0) * pj0 + M(0, 1) * pj1 + M(0, 2) * pj2;
                    vy = M(1, 0) * pj0 + M(1, 1) * pj1 + M(1, 2) * pj2;
                    vz = M(2, 0) * pj0 + M(2, 1) * pj1 + M(2, 2) * pj2;

                    if(i != j)
                    {
                        const double pi0 = p[i * 3 + 0];
                        const double pi1 = p[i * 3 + 1];
                        const double pi2 = p[i * 3 + 2];
                        const double lx = M(0, 0) * pi0 + M(1, 0) * pi1 + M(2, 0) * pi2;
                        const double ly = M(0, 1) * pi0 + M(1, 1) * pi1 + M(2, 1) * pi2;
                        const double lz = M(0, 2) * pi0 + M(1, 2) * pi1 + M(2, 2) * pi2;
                        atomicAdd(&Ap_cur[j * 3 + 0], lx);
                        atomicAdd(&Ap_cur[j * 3 + 1], ly);
                        atomicAdd(&Ap_cur[j * 3 + 2], lz);
                        pAp_local = fma(2.0, pi0 * vx + pi1 * vy + pi2 * vz, pAp_local);
                    }
                    else
                    {
                        pAp_local = fma(1.0, pj0 * vx + pj1 * vy + pj2 * vz, pAp_local);
                    }
                }

                const int is_head = (!valid || lane_id == 0 || prev_i != i) ? 1 : 0;
                _coop_warp_seg_sum3(vx, vy, vz, is_head, lane_id);

                if(valid && is_head)
                {
                    atomicAdd(&Ap_cur[i * 3 + 0], vx);
                    atomicAdd(&Ap_cur[i * 3 + 1], vy);
                    atomicAdd(&Ap_cur[i * 3 + 2], vz);
                }
            }

            // Pipelined clear of opposite Ap & scalar slots
            for(int i = gtid; i < n; i += gstride)
                Ap_nxt[i] = 0.0;
            if(gtid == 0)
            {
                scalars[ns]     = 0.0;
                scalars[2 + ns] = 0.0;
            }
            const double pAp_blk = _coop_block_sum256(pAp_local, smem.red);
            if(threadIdx.x == 0 && pAp_blk != 0.0)
                atomicAdd(&scalars[s], pAp_blk);
            grid.sync();

            const double pAp = scalars[s];
            if(!isfinite(pAp) || pAp <= 0.0)
            {
                k_done = static_cast<unsigned long long>(k);
                break;
            }
            const double alpha = rz / pAp;

            // ---- Stage 2: Fused x/r update + MAS BuildR + ABD block12 + Diag3 tail ----
            double dot_s2 = 0.0;
            if constexpr(has_mas)
                _coop_mas_build_R(desc, x, p, r, Ap_cur, alpha, true, smem.mas_r.res, smem.mas_r.prefix);
            if constexpr(has_abd)
            {
                if(!abd_coup)
                {
                    dot_s2 += _coop_abd_block12_fused(desc, x, p, r, Ap_cur, z, alpha, true);
                }
                else
                {
                    const int D    = desc.abd_bodies * 12;
                    const int off0 = desc.abd_dof_offset;
                    for(int i = gtid; i < D; i += gstride)
                    {
                        const int d = off0 + i;
                        x[d] = fma(alpha, p[d], x[d]);
                        r[d] = fma(-alpha, Ap_cur[d], r[d]);
                    }
                }
            }
            if constexpr(has_diag)
                dot_s2 += _coop_diag3_tail_fused(desc, x, p, r, Ap_cur, z, alpha, true);
            if((has_abd && !abd_coup) || has_diag)
            {
                __syncthreads();
                const double bs = _coop_block_sum256(dot_s2, smem.red);
                if(threadIdx.x == 0 && bs != 0.0)
                    atomicAdd(&scalars[2 + s], bs);
            }
            grid.sync();

            // ---- Stage 3 & 4 (only if MAS or coupled ABD) ----
            if constexpr(has_mas)
            {
                _coop_mas_schwarz_clearR(desc, smem.mas_schwarz_mR);
                grid.sync();
                const double d_mas = _coop_mas_collect_Z_dot(desc, r, z);
                const double bs    = _coop_block_sum256(d_mas, smem.red);
                if(threadIdx.x == 0 && bs != 0.0)
                    atomicAdd(&scalars[2 + s], bs);
            }
            if(abd_coup)
            {
                const int D    = desc.abd_bodies * 12;
                const int off0 = desc.abd_dof_offset;
                const int gwarp = blockIdx.x * 8 + (threadIdx.x >> 5);
                const int total_warps = gridDim.x * 8;
                double d_c = 0.0;
                for(int row = gwarp; row < D; row += total_warps)
                {
                    const double* rp = desc.abd_coupled_inv + (size_t)row * D;
                    double acc = 0.0;
                    for(int j = lane_id; j < D; j += 32)
                        acc = fma(rp[j], r[off0 + j], acc);
#pragma unroll
                    for(int off = 16; off > 0; off >>= 1)
                        acc += __shfl_down_sync(0xffffffffu, acc, off);
                    if(lane_id == 0)
                    {
                        z[off0 + row] = acc;
                        d_c = fma(r[off0 + row], acc, d_c);
                    }
                }
                const double bs = _coop_block_sum256(d_c, smem.red);
                if(threadIdx.x == 0 && bs != 0.0)
                    atomicAdd(&scalars[2 + s], bs);
            }
            if(has_mas || abd_coup)
                grid.sync();

            // ---- Stage 5: Check convergence & update p = z + beta * p ----
            const double rz_new = scalars[2 + s];
            k_done = static_cast<unsigned long long>(k + 1);
            if(!isfinite(rz_new) || fabs(rz_new) <= rz_thresh || rz == 0.0)
                break;
            const double beta = rz_new / rz;
            rz                = rz_new;
            for(int i = gtid; i < n; i += gstride)
                p[i] = fma(beta, p[i], z[i]);
            grid.sync();
        }
    }

    if(gtid == 0 && dst_mapped)
    {
        dst_mapped[0] = k_done;
        dst_mapped[1] = 1ULL;
    }
}

static __global__ void _pcg_small_abd_persistent_k(double* __restrict__                 x_out,
                                                   const double* __restrict__           b_in,
                                                   int                                  n,
                                                   const Eigen::Matrix3d* __restrict__  vals,
                                                   const int* __restrict__              rows,
                                                   const int* __restrict__              cols,
                                                   int                                  n_trip_in,
                                                   const int* __restrict__              d_n_trip,
                                                   const gipc::Matrix12x12* __restrict__ inv_diag,
                                                   const double* __restrict__           coupled_inv,
                                                   double                               pcg_tol,
                                                   int                                  max_iter,
                                                   unsigned long long* __restrict__     dst_mapped)
{
    __shared__ double sx[768];
    __shared__ double sr[768];
    __shared__ double sp[768];
    __shared__ double sAp[768];
    __shared__ double sRed[8];

    const int n_trip = d_n_trip ? (*d_n_trip) : n_trip_in;
    const int tid = threadIdx.x;
    for(int i = tid; i < n; i += blockDim.x)
    {
        sx[i] = 0.0;
        sr[i] = b_in[i];
    }
    __syncthreads();

    _smem_apply_abd_precond(sr, sp, n, inv_diag, coupled_inv);
    __syncthreads();

    double rz0 = _smem_block_dot(sr, sp, n, sRed);
    double rz  = rz0;
    unsigned long long k_done = 1ULL;

    if(isfinite(rz0) && fabs(rz0) > 0.0)
    {
        const double rz_thresh = pcg_tol * fabs(rz0);
        for(int k = 1; k < max_iter; ++k)
        {
            for(int i = tid; i < n; i += blockDim.x)
                sAp[i] = 0.0;
            __syncthreads();

            // Symmetric BCOO SpMV directly into shared memory sAp!
            for(int t = tid; t < n_trip; t += blockDim.x)
            {
                const int r_blk = rows[t];
                const int c_blk = cols[t];
                const Eigen::Matrix3d M = vals[t];
                const double pc0 = sp[c_blk * 3 + 0];
                const double pc1 = sp[c_blk * 3 + 1];
                const double pc2 = sp[c_blk * 3 + 2];
                atomicAdd(&sAp[r_blk * 3 + 0], M(0, 0) * pc0 + M(0, 1) * pc1 + M(0, 2) * pc2);
                atomicAdd(&sAp[r_blk * 3 + 1], M(1, 0) * pc0 + M(1, 1) * pc1 + M(1, 2) * pc2);
                atomicAdd(&sAp[r_blk * 3 + 2], M(2, 0) * pc0 + M(2, 1) * pc1 + M(2, 2) * pc2);
                if(r_blk != c_blk)
                {
                    const double pr0 = sp[r_blk * 3 + 0];
                    const double pr1 = sp[r_blk * 3 + 1];
                    const double pr2 = sp[r_blk * 3 + 2];
                    atomicAdd(&sAp[c_blk * 3 + 0], M(0, 0) * pr0 + M(1, 0) * pr1 + M(2, 0) * pr2);
                    atomicAdd(&sAp[c_blk * 3 + 1], M(0, 1) * pr0 + M(1, 1) * pr1 + M(2, 1) * pr2);
                    atomicAdd(&sAp[c_blk * 3 + 2], M(0, 2) * pr0 + M(1, 2) * pr1 + M(2, 2) * pr2);
                }
            }
            __syncthreads();

            const double dot = _smem_block_dot(sp, sAp, n, sRed);
            if(!isfinite(dot) || dot <= 0.0)
            {
                k_done = static_cast<unsigned long long>(k);
                break;
            }
            const double alpha = rz / dot;
            for(int i = tid; i < n; i += blockDim.x)
            {
                sx[i] = fma(alpha, sp[i], sx[i]);
                sr[i] = fma(-alpha, sAp[i], sr[i]);
            }
            __syncthreads();

            // Reuse sAp buffer to store z = M^{-1} r
            _smem_apply_abd_precond(sr, sAp, n, inv_diag, coupled_inv);
            __syncthreads();

            const double rz_new = _smem_block_dot(sr, sAp, n, sRed);
            k_done = static_cast<unsigned long long>(k + 1);
            if(!isfinite(rz_new) || fabs(rz_new) <= rz_thresh)
                break;
            if(rz == 0.0)
                break;
            const double beta = rz_new / rz;
            rz                = rz_new;
            for(int i = tid; i < n; i += blockDim.x)
                sp[i] = fma(beta, sp[i], sAp[i]);
            __syncthreads();
        }
    }

    for(int i = tid; i < n; i += blockDim.x)
        x_out[i] = sx[i];
    if(tid == 0 && dst_mapped)
    {
        dst_mapped[0] = k_done;
        dst_mapped[1] = 1ULL;
    }
}

#if CUDART_VERSION >= 12040
// [v0.9.3 PR #516] Native CUDA 12.4+ conditional WHILE-loop PCG kernels.
// Inspired by NVIDIA PR #516 LinearFusedPCG (2-iteration ping-pong body inside
// a cudaGraphCondTypeWhile node with non-blocking mapped-pinned iteration read-back).
__global__ void pcg_while_setup_k(const double*              d_rz0,
                                  int*                       d_break,
                                  unsigned long long*        state,
                                  unsigned long long         max_iter,
                                  cudaGraphConditionalHandle handle)
{
    const double rz0 = *d_rz0;
    const bool   done = (!isfinite(rz0) || fabs(rz0) == 0.0 || max_iter <= 1ULL);
    state[0]          = 1ULL;
    state[1]          = done ? 1ULL : 0ULL;
    *d_break          = done ? 1 : 0;
    cudaGraphSetConditional(handle, done ? 0u : 1u);
}

__global__ void update_vector_dx_r_while_fused(double*                    dx,
                                               double*                    r,
                                               const double*              c,
                                               const double*              q,
                                               const double*              d_rz,
                                               const double*              d_dot_res,
                                               int*                       d_break,
                                               unsigned long long*        state,
                                               int                        numbers,
                                               cudaGraphConditionalHandle handle)
{
    if(*d_break)
        return;
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers)
        return;
    const double dot = *d_dot_res;
    if(!isfinite(dot) || dot <= 0.0)
    {
        if(idx == 0)
        {
            *d_break = 1;
            state[1] = 1ULL;
            cudaGraphSetConditional(handle, 0u);
        }
        return;
    }
    const double a = (*d_rz) / dot;
    dx[idx]        = fma(a, c[idx], dx[idx]);
    r[idx]         = fma(-a, q[idx], r[idx]);
}

__global__ void update_vector_c_while_fused(double*                    c,
                                            const double*              s,
                                            const double*              d_rz_new,
                                            const double*              d_rz_old,
                                            const double*              d_rz0,
                                            double                     tol_rate,
                                            int*                       d_break,
                                            unsigned long long*        state,
                                            unsigned long long         max_iter,
                                            int                        numbers,
                                            cudaGraphConditionalHandle handle)
{
    if(*d_break)
        return;
    const int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if(idx >= numbers)
        return;
    const double rz_n   = *d_rz_new;
    const double rz_old = *d_rz_old;
    if(idx == 0)
    {
        const unsigned long long k    = state[0] + 1ULL;
        state[0]                      = k;
        const bool               conv = (!isfinite(rz_n)) || (fabs(rz_n) <= tol_rate * (*d_rz0));
        if(conv || k >= max_iter)
        {
            *d_break = 1;
            state[1] = 1ULL;
            cudaGraphSetConditional(handle, 0u);
        }
    }
    if(!isfinite(rz_old) || rz_old == 0.0)
        return;
    const double b = rz_n / rz_old;
    c[idx]         = fma(b, c[idx], s[idx]);
}

__global__ void pcg_while_epilogue_k(const unsigned long long* src,
                                     unsigned long long*       dst_mapped)
{
    dst_mapped[0] = src[0];
    dst_mapped[1] = src[1];
}
#endif

__global__ void pcg_graph_state_init(unsigned long long* state,
                                     unsigned long long  first_iteration)
{
    state[0] = first_iteration;
    state[1] = 0;
}

__global__ void pcg_graph_tail_relaunch(unsigned long long* state,
                                        const int*          d_break,
                                        unsigned long long  max_iter,
                                        unsigned long long  check_k)
{
    if(threadIdx.x != 0 || blockIdx.x != 0)
        return;

    const unsigned long long next = state[0] + check_k;
    state[0] = next;
    state[1] = static_cast<unsigned long long>(*d_break != 0);
    if(*d_break == 0 && next + check_k <= max_iter)
        cudaGraphLaunch(cudaGetCurrentGraphExec(), cudaStreamGraphTailLaunch);
}

__global__ void pcg_seg_graph_tail_relaunch(unsigned long long* state,
                                            const int*          d_break_g,
                                            int                 ng,
                                            unsigned long long  max_iter,
                                            unsigned long long  check_k)
{
    if(threadIdx.x != 0 || blockIdx.x != 0)
        return;

    bool all_converged = true;
    for(int g = 0; g < ng; ++g)
        if(d_break_g[g] == 0)
        {
            all_converged = false;
            break;
        }

    const unsigned long long next = state[0] + check_k;
    state[0] = next;
    state[1] = static_cast<unsigned long long>(all_converged);
    if(!all_converged && next + check_k <= max_iter)
        cudaGraphLaunch(cudaGetCurrentGraphExec(), cudaStreamGraphTailLaunch);
}


double My_PCG_General_v_v_Reduction_Algorithm(double* temp, double* A, double* B, int vertexNum)
{

    int numbers = vertexNum;
    if(numbers < 1)
        return 0;
    const unsigned int threadNum = 256;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);
    PCG_vdv_Reduction<<<blockNum, threadNum, sharedMsize>>>(temp, A, B, numbers);


    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        add_reduction<<<blockNum, threadNum, sharedMsize>>>(temp, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }
    double result;
    cudaMemcpy(&result, temp, sizeof(double), cudaMemcpyDeviceToHost);
    return result;
}

// === Step E: cub-based fused dot product ===
// Uses cub::DeviceReduce::Sum + a TransformInputIterator that fuses the
// elementwise multiply (a[i] * b[i]) with the tree reduction, into a
// single kernel launch (instead of the 2-3 launches of the manual
// PCG_vdv_Reduction + add_reduction loop).
struct DotProductOp
{
    const double* a;
    const double* b;
    __host__ __device__ __forceinline__
    double operator()(int i) const { return a[i] * b[i]; }
};

// Cached cub temp storage (lives in PCGSolver, passed in by ref).
void Cub_PCG_DotReduction(double* A, double* B, int n, double* d_out,
                          void** cub_temp_ptr, size_t* cub_temp_bytes)
{
    if(n < 1) {
        cudaMemset(d_out, 0, sizeof(double));
        return;
    }

    cub::CountingInputIterator<int>                       counter(0);
    cub::TransformInputIterator<double, DotProductOp,
                                cub::CountingInputIterator<int>> input(
        counter, DotProductOp{A, B});

    // Query temp size on first call; alloc lazily.
    if(*cub_temp_ptr == nullptr)
    {
        cub::DeviceReduce::Sum(nullptr, *cub_temp_bytes, input, d_out, n);
        cudaMalloc(cub_temp_ptr, *cub_temp_bytes);
    }
    cub::DeviceReduce::Sum(*cub_temp_ptr, *cub_temp_bytes, input, d_out, n);
}

// Device-output variant: leaves the reduced scalar in *d_out (which can be
// `temp` itself or any device address). Skips the final cudaMemcpy/D2H.
void My_PCG_General_v_v_Reduction_DeviceOut(double* temp, double* A, double* B,
                                            int vertexNum, double* d_out)
{
    int numbers = vertexNum;
    if(numbers < 1) {
        cudaMemset(d_out, 0, sizeof(double));
        return;
    }
    const unsigned int threadNum = 256;
    int                blockNum  = (numbers + threadNum - 1) / threadNum;

    unsigned int sharedMsize = sizeof(double) * (threadNum >> 5);
    PCG_vdv_Reduction<<<blockNum, threadNum, sharedMsize>>>(temp, A, B, numbers);

    numbers  = blockNum;
    blockNum = (numbers + threadNum - 1) / threadNum;

    while(numbers > 1)
    {
        add_reduction<<<blockNum, threadNum, sharedMsize>>>(temp, numbers);
        numbers  = blockNum;
        blockNum = (numbers + threadNum - 1) / threadNum;
    }

    if(d_out != temp)
        cudaMemcpyAsync(d_out, temp, sizeof(double), cudaMemcpyDeviceToDevice);
}

extern void My_PCG_General_v_v_Reduction_DeviceOut(double* temp, double* A, double* B,
                                                   int vertexNum, double* d_out);

extern double g_pcg_setup_ms, g_pcg_iter_ms;   // [audit] defined in global_linear_system.cu
namespace gipc
{
PCGSolver::PCGSolver(const PCGSolverConfig& cfg)
    : m_config(cfg)
{
}

PCGSolver::~PCGSolver()
{
    // Executables retain kernel arguments pointing at the scalar/segmented
    // buffers, so release them before the referenced allocations.
    if(m_while_exec)
        cudaGraphExecDestroy(m_while_exec);
    if(m_while_graph)
        cudaGraphDestroy(m_while_graph);
    if(m_while_done_event)
        cudaEventDestroy(m_while_done_event);
    if(m_d_coop_scalars)
        cudaFree(m_d_coop_scalars);
    if(m_h_graph_state_mapped)
        cudaFreeHost(m_h_graph_state_mapped);
    if(m_device_loop_exec)
        cudaGraphExecDestroy(m_device_loop_exec);
    if(m_seg_device_loop_exec)
        cudaGraphExecDestroy(m_seg_device_loop_exec);
    if(d_scalars_alloced)
    {
        cudaFree(d_rz);
        cudaFree(d_rz0);
        cudaFree(d_rz_new);
        cudaFree(d_dot_res);
        cudaFree(d_alpha);
        cudaFree(d_beta);
        cudaFree(d_break);
        cudaFree(d_graph_state);
    }
    if(d_scalar_dot_partials) cudaFree(d_scalar_dot_partials);
    if(cub_temp_ptr) cudaFree(cub_temp_ptr);
    if(m_seg_alloced)
    { cudaFree(d_rz_g); cudaFree(d_rz0_g); cudaFree(d_rzn_g); cudaFree(d_dot_g);
      cudaFree(d_segbin); cudaFree(d_break_g); cudaFree(d_dot_partials);
      cudaFree(d_rr_g); cudaFree(d_bb_g); cudaFree(d_use_warm);
      cudaFree(d_ew_prev); cudaFree(d_tol2_g); }
}

SizeT PCGSolver::flush_pending_iters()
{
    if(!m_has_pending_while)
        return 0;
    if(m_while_done_event)
        CUDA_SAFE_CALL(cudaEventSynchronize(m_while_done_event));
    m_has_pending_while = false;
    return m_h_graph_state_mapped ? static_cast<SizeT>(m_h_graph_state_mapped[0]) : 0;
}

SizeT PCGSolver::solve(muda::DenseVectorView<Float> x, muda::CDenseVectorView<Float> b)
{
    Timer timer{"pcg"};

    z.resize(b.size());
    p.resize(b.size());
    r.resize(b.size());
    Ap.resize(b.size());

    if(!d_scalars_alloced)
    {
        cudaMalloc(&d_rz,      sizeof(Float));
        cudaMalloc(&d_rz0,     sizeof(Float));
        cudaMalloc(&d_rz_new,  sizeof(Float));
        cudaMalloc(&d_dot_res, sizeof(Float));
        cudaMalloc(&d_alpha,   sizeof(Float));
        cudaMalloc(&d_beta,    sizeof(Float));
        cudaMalloc(&d_break,   sizeof(int));
        cudaMalloc(&d_graph_state, 2 * sizeof(unsigned long long));
        d_scalars_alloced = true;
    }

    const int* d2g = nullptr;
    int        ng  = 0;
    if(getenv("STIFF_SEGMENTED_PCG") && system_ptr())
    {
        d2g = system_ptr()->m_s4_dof_to_group;
        ng  = system_ptr()->m_s4_ng;
    }
    if(d2g && ng > 0)
    {
        if(x.size() > 0)
            CUDA_SAFE_CALL(cudaMemsetAsync(
                x.data(), 0, x.size() * sizeof(Float), cudaStreamPerThread));
        return seg_pcg(x, b, m_config.max_iter_ratio * b.size(), d2g, ng);
    }

    // [live-prefix PCG] iterate on the leading m_live_n DOFs when the system declared
    // the rest exactly inert (see GlobalLinearSystem::live_prefix_for_solve). When
    // n < n_full we pre-zero x over its whole length so the dead tail returns 0;
    // when n == n_full (standard path), defer zeroing x into pcg() so persistent
    // kernels (_pcg_small_abd_persistent_k / _pcg_coop_persistent_k), which already
    // initialize x[i] = 0 and r[i] = b[i] in Phase 0, skip the redundant driver
    // cudaMemsetAsync(x) and cudaMemcpyAsync(r, b) launches every Newton step.
    const SizeT n_full = b.size();
    const SizeT n      = (m_live_n > 0 && m_live_n < n_full) ? m_live_n : n_full;
    SizeT       n_dot  = n;
    if(n < n_full)
    {
        if(x.size() > 0)
            CUDA_SAFE_CALL(cudaMemsetAsync(
                x.data(), 0, x.size() * sizeof(Float), cudaStreamPerThread));
        // the cub scratch requirement grows with n: size it for the full length once,
        // so every prefix length fits (the lazy query would size it for the first n)
        cub_dot_reserve((int)n_full);
        if(m_dot_n > n)
        {
            // verification: dots over [0, n_dot) with exactly-zero tails reproduce the
            // full-length reduction partition bit for bit
            n_dot = std::min(m_dot_n, n_full);
            const size_t tail = (size_t)(n_dot - n) * sizeof(Float);
            CUDA_SAFE_CALL(cudaMemsetAsync(z.view().data() + n, 0, tail));
            CUDA_SAFE_CALL(cudaMemsetAsync(r.view().data() + n, 0, tail));
            CUDA_SAFE_CALL(cudaMemsetAsync(p.view().data() + n, 0, tail));
            CUDA_SAFE_CALL(cudaMemsetAsync(Ap.view().data() + n, 0, tail));
        }
    }
    return pcg(x.subview(0, (int)n), b.subview(0, (int)n), m_config.max_iter_ratio * n_full, n_dot);
}

void PCGSolver::cub_dot_reserve(int n)
{
    cub::CountingInputIterator<int> counter(0);
    cub::TransformInputIterator<double, DotProductOp, cub::CountingInputIterator<int>> input(
        counter, DotProductOp{nullptr, nullptr});
    size_t need = 0;
    cub::DeviceReduce::Sum(nullptr, need, input, d_rz, n);
    if(cub_temp_ptr == nullptr || need > cub_temp_bytes)
    {
        if(cub_temp_ptr)
            CUDA_SAFE_CALL(cudaFree(cub_temp_ptr));
        CUDA_SAFE_CALL(cudaMalloc(&cub_temp_ptr, need));
        cub_temp_bytes = need;
    }
}


namespace
{
// [audit] STIFF_PCG_SPLIT: GPU-timeline split of one solve into setup (initial residual,
// preconditioner, dot, p = z and -- as GPU idle -- the host graph capture/update/upload)
// and the iteration batches.
struct PcgSplit
{
    bool        on      = false;
    bool        started = false;
    cudaEvent_t a = nullptr, b = nullptr, c = nullptr;
    PcgSplit()
    {
        static const bool env = getenv("STIFF_PCG_SPLIT") != nullptr;
        on = env;
        if(on) { cudaEventCreate(&a); cudaEventCreate(&b); cudaEventCreate(&c); cudaEventRecord(a, cudaStreamPerThread); }
    }
    void mark_iterations_start()
    {
        if(on && !started) { cudaEventRecord(b, cudaStreamPerThread); started = true; }
    }
    ~PcgSplit()
    {
        if(!on) return;
        if(!started) cudaEventRecord(b, cudaStreamPerThread);
        cudaEventRecord(c, cudaStreamPerThread);
        cudaEventSynchronize(c);
        float ab = 0, bc = 0;
        cudaEventElapsedTime(&ab, a, b);
        cudaEventElapsedTime(&bc, b, c);
        ::g_pcg_setup_ms += ab;
        ::g_pcg_iter_ms += bc;
        cudaEventDestroy(a); cudaEventDestroy(b); cudaEventDestroy(c);
    }
};
}  // namespace

SizeT PCGSolver::pcg(muda::DenseVectorView<Float> x, muda::CDenseVectorView<Float> b, SizeT max_iter,
                     SizeT n_dot_in)
{
    SizeT k = 0;
    PcgSplit split;

    // [live-prefix PCG] n = DOFs iterated on (x/b are leading views of that length;
    // == the full length unless the system declared an inert tail); the member work
    // vectors keep their full allocation and are used through same-length prefixes.
    const int n     = (int)x.size();
    if(n < 1)
        return 0;
    const int n_dot = (int)std::max<SizeT>(n_dot_in, (SizeT)n);
    auto      zv    = z.view().subview(0, n);
    auto      rv    = r.view().subview(0, n);
    auto      pv    = p.view().subview(0, n);
    auto      Apv   = Ap.view().subview(0, n);
    const bool spmv_det = (getenv("STIFF_SPMV_DET") != nullptr);

    // [v0.9.3] Single-Block Shared-Memory Persistent PCG fast path for pure-ABD (n <= 768)
    {
        static const bool s_no_small_abd =
            (getenv("STIFF_NO_SMALL_ABD_PCG") != nullptr)
            || (getenv("STIFF_KSUM") != nullptr);
        const Eigen::Matrix3d* sm_vals    = nullptr;
        const int*             sm_rows    = nullptr;
        const int*             sm_cols    = nullptr;
        int                    sm_ntrip   = 0;
        const int*             sm_d_ntrip = nullptr;
        const Matrix12x12*     sm_invd    = nullptr;
        const double*          sm_cinv    = nullptr;
        if(!s_no_small_abd && !spmv_det && m_live_n == 0 && system_ptr()
           && system_ptr()->try_get_small_abd_pcg(
               (SizeT)b.size(), sm_vals, sm_rows, sm_cols, sm_ntrip, sm_d_ntrip, sm_invd, sm_cinv))
        {
            SizeT prev_harvested = flush_pending_iters();
            if(!m_h_graph_state_mapped)
            {
                CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_graph_state_mapped,
                                             2 * sizeof(unsigned long long),
                                             cudaHostAllocMapped));
                CUDA_SAFE_CALL(cudaHostGetDevicePointer(
                    (void**)&m_d_graph_state_mapped, m_h_graph_state_mapped, 0));
                CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_while_done_event, cudaEventDisableTiming));
            }
            const double pcg_tol_sm = getenv("STIFF_PCG_TOL") ? atof(getenv("STIFF_PCG_TOL"))
                                                              : m_config.global_tol_rate;
            _pcg_small_abd_persistent_k<<<1, 256, 0, cudaStreamPerThread>>>(
                x.data(), b.data(), (int)b.size(),
                sm_vals, sm_rows, sm_cols, sm_ntrip, sm_d_ntrip,
                sm_invd, sm_cinv, pcg_tol_sm, (int)max_iter,
                m_d_graph_state_mapped);
            CUDA_SAFE_CALL(cudaEventRecord(m_while_done_event, cudaStreamPerThread));
            m_has_pending_while = true;
            static bool once_sm = false;
            if(!once_sm)
            {
                once_sm = true;
                printf("[pcg-small-abd] single-block SMEM persistent PCG active (n=%d, coupled=%d)\n",
                       (int)b.size(), sm_cinv ? 1 : 0);
            }
            static int s_async_sm = -1;
            if(s_async_sm < 0) { const char* e = getenv("STIFF_PCG_ASYNC"); s_async_sm = e ? atoi(e) : 1; }
            if(!s_async_sm)
                return prev_harvested + flush_pending_iters();
            return prev_harvested;
        }
    }

    // [v0.9.3] Single-Kernel Persistent Cooperative Grid-Group Fused PCG + MAS + ABD
    {
        static const int s_coop_env = [] {
            const char* e = getenv("STIFF_PCG_COOP");
            return e ? atoi(e) : 1;
        }();
        static const bool s_coop_blocked =
            (s_coop_env <= 0)
            || (getenv("STIFF_NO_COOP_PCG") != nullptr)
            || (getenv("STIFF_KSUM") != nullptr)
            || (getenv("STIFF_NO_FUSED_PCG") != nullptr);
        struct CoopKernelTable
        {
            const void* fn[5]         = {};
            int         max_blocks[5] = {};
            int         num_sms       = 0;
            bool        ok            = false;
            CoopKernelTable()
            {
                int dev = 0, coop_ok = 0;
                cudaGetDevice(&dev);
                cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev);
                cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
                if(!coop_ok || num_sms <= 0)
                    return;
                fn[0] = (const void*)_pcg_coop_persistent_k<true,  false, false>; // pure MAS (M2/M3/M5/M6/M7/E24)
                fn[1] = (const void*)_pcg_coop_persistent_k<false, true,  false>; // pure ABD (M1/balls01)
                fn[2] = (const void*)_pcg_coop_persistent_k<true,  true,  false>; // hybrid ABD+MAS (M4/E15..E31/case2)
                fn[3] = (const void*)_pcg_coop_persistent_k<false, true,  true>;  // hybrid ABD+Diag (E18 diag)
                fn[4] = (const void*)_pcg_coop_persistent_k<true,  true,  true>;  // general fallback (MAS+ABD+Diag)
                for(int i = 0; i < 5; ++i)
                {
                    int bpsm = 0;
                    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, fn[i], 256, 0);
                    max_blocks[i] = bpsm * num_sms;
                }
                ok = true;
            }
        };
        static const CoopKernelTable s_coop_tbl;
        CoopPcgDesc cdesc;
        if(!s_coop_blocked && !spmv_det && s_coop_tbl.ok && m_live_n == 0 && system_ptr()
           && system_ptr()->try_get_coop_pcg((SizeT)b.size(), cdesc))
        {
            const bool hm = (cdesc.mas_total_nodes > 0);
            const bool ha = (cdesc.abd_bodies > 0);
            const bool hd = cdesc.has_diag_tail;
            int kid = 4;
            if(hm && !ha && !hd)      kid = 0;
            else if(!hm && ha && !hd) kid = 1;
            else if(hm && ha && !hd)  kid = 2;
            else if(!hm && ha && hd)  kid = 3;
            const int max_blks = s_coop_tbl.max_blocks[kid];
            if(max_blks > 0)
            {
            SizeT prev_harvested = flush_pending_iters();
            if(Ap_alt.size() < b.size())
                Ap_alt.resize(b.size());
            if(!m_d_coop_scalars)
                CUDA_SAFE_CALL(cudaMalloc((void**)&m_d_coop_scalars, 4 * sizeof(double)));
            if(!m_h_graph_state_mapped)
            {
                CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_graph_state_mapped,
                                             2 * sizeof(unsigned long long),
                                             cudaHostAllocMapped));
                CUDA_SAFE_CALL(cudaHostGetDevicePointer(
                    (void**)&m_d_graph_state_mapped, m_h_graph_state_mapped, 0));
                CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_while_done_event, cudaEventDisableTiming));
            }
            const double pcg_tol_c = getenv("STIFF_PCG_TOL") ? atof(getenv("STIFF_PCG_TOL"))
                                                             : m_config.global_tol_rate;
            const int struct_est = cdesc.abd_bodies * 32 + (cdesc.total_dofs / 3) * 8;
            const int trip_est   = cdesc.d_n_trip
                                 ? std::min(std::max(1, cdesc.n_trip_bound / 4), std::max(256, struct_est))
                                 : cdesc.n_trip;
            int       work_blocks = (trip_est + 255) / 256;
            const int dof_blocks = (cdesc.total_dofs + 255) / 256;
            const int mas_blocks = cdesc.mas_total_clust / 16;
            const int abd_blocks = (cdesc.abd_bodies + 7) / 8;
            if(dof_blocks > work_blocks) work_blocks = dof_blocks;
            if(mas_blocks > work_blocks) work_blocks = mas_blocks;
            if(abd_blocks > work_blocks) work_blocks = abd_blocks;
            if(work_blocks < 1) work_blocks = 1;
            static const int s_coop_blk_cap = [] {
                const char* e = getenv("STIFF_PCG_COOP_MAX_BLKS");
                return (e && e[0]) ? atoi(e) : 0;
            }();
            static const int s_coop_bpsm = [] {
                const char* e = getenv("STIFF_PCG_COOP_BPSM");
                return (e && e[0]) ? atoi(e) : 1;
            }();
            // Default 1 block/SM minimizes 5x grid.sync() barrier latency & scalar atomic
            // contention while keeping 100% SM coverage and dedicated per-SM L1 cache.
            int default_cap = (s_coop_bpsm > 0) ? (s_coop_bpsm * s_coop_tbl.num_sms) : max_blks;
            if(default_cap > max_blks) default_cap = max_blks;
            int eff_max_blks = (s_coop_blk_cap > 0 && s_coop_blk_cap < max_blks) ? s_coop_blk_cap : default_cap;
            const int grid_blocks = (work_blocks < eff_max_blks) ? work_blocks : eff_max_blks;

            double*             x_ptr    = x.data();
            const double*       b_ptr    = b.data();
            double*             r_ptr    = r.view().data();
            double*             z_ptr    = z.view().data();
            double*             p_ptr    = p.view().data();
            double*             ap0_ptr  = Ap.view().data();
            double*             ap1_ptr  = Ap_alt.view().data();
            double*             sc_ptr   = m_d_coop_scalars;
            double              tol_arg  = pcg_tol_c;
            int                 max_arg  = (int)max_iter;
            unsigned long long* map_ptr  = m_d_graph_state_mapped;
            void* kargs[] = {
                &cdesc, &x_ptr, &b_ptr, &r_ptr, &z_ptr, &p_ptr,
                &ap0_ptr, &ap1_ptr, &sc_ptr, &tol_arg, &max_arg, &map_ptr
            };
            CUDA_SAFE_CALL(cudaLaunchCooperativeKernel(
                s_coop_tbl.fn[kid],
                dim3(grid_blocks), dim3(256), kargs, 0, cudaStreamPerThread));
            CUDA_SAFE_CALL(cudaEventRecord(m_while_done_event, cudaStreamPerThread));
            m_has_pending_while = true;
            static bool once_coop = false;
            if(!once_coop)
            {
                once_coop = true;
                printf("[pcg-coop] persistent grid-group PCG active (kid=%d, n=%d, ntrip=%d, blocks=%d/%d, mas=%d, abd=%d, diag=%d)\n",
                       kid, cdesc.total_dofs, cdesc.n_trip, grid_blocks, max_blks,
                       cdesc.mas_total_nodes, cdesc.abd_bodies, cdesc.has_diag_tail ? 1 : 0);
            }
            static int s_async_c = -1;
            if(s_async_c < 0) { const char* e = getenv("STIFF_PCG_ASYNC"); s_async_c = e ? atoi(e) : 1; }
            if(!s_async_c)
                return prev_harvested + flush_pending_iters();
            return prev_harvested;
            }
        }
    }

    // Fallback non-persistent PCG path: zero x (if not already zeroed by live-prefix branch) and copy r = b.
    if(!(m_live_n > 0 && (SizeT)n < r.size()))
        CUDA_SAFE_CALL(cudaMemsetAsync(
            x.data(), 0, (size_t)n * sizeof(Float), cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaMemcpyAsync(
        rv.data(), b.data(), (size_t)n * sizeof(Float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));

    static const bool s_no_fused_pcg = getenv("STIFF_NO_FUSED_PCG") != nullptr;
    const bool fast_pcg = !s_no_fused_pcg
                       && !getenv("STIFF_SPMV_DET")
                       && !getenv("STIFF_DIAG_BINNED_GRAD")
                       && system_ptr() != nullptr
                       && system_ptr()->m_s4_active == nullptr
                       && n_dot == n;
    const bool fuse_ap_dot = fast_pcg;
    const bool fuse_rz_dot = fast_pcg
                          && ((SizeT)n == r.size())
                          && system_ptr()->can_arm_precond_scalar_dot((SizeT)n);

    if((fuse_ap_dot || fuse_rz_dot) && !d_scalar_dot_partials)
    {
        CUDA_SAFE_CALL(cudaMalloc(&d_scalar_dot_partials, 256 * sizeof(double)));
        CUDA_SAFE_CALL(cudaMemsetAsync(d_scalar_dot_partials, 0, 256 * sizeof(double), cudaStreamPerThread));
    }

    if(fuse_rz_dot)
    {
        CUDA_SAFE_CALL(cudaMemsetAsync(d_scalar_dot_partials, 0, 256 * sizeof(double), cudaStreamPerThread));
        system_ptr()->arm_precond_scalar_dot(d_scalar_dot_partials, (SizeT)n);
        apply_preconditioner(zv, rv);
        _scalar_partial_combine_init<<<1, 256>>>(d_rz, d_rz0, d_break, d_scalar_dot_partials);
    }
    else
    {
        if(fuse_ap_dot)
            CUDA_SAFE_CALL(cudaMemsetAsync(d_scalar_dot_partials, 0, 256 * sizeof(double), cudaStreamPerThread));
        apply_preconditioner(zv, rv);
        Cub_PCG_DotReduction(rv.data(),
                             zv.data(),
                             n_dot,
                             d_rz,
                             &cub_temp_ptr, &cub_temp_bytes);
        copy_scalar_kernel<<<1, 1>>>(d_rz0, d_rz);
        CUDA_SAFE_CALL(cudaMemsetAsync(d_break, 0, sizeof(int), cudaStreamPerThread));
    }

    CUDA_SAFE_CALL(cudaMemcpyAsync(
        pv.data(), zv.data(), (size_t)n * sizeof(Float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));

    // [perf] convergence-check period: each check is a BLOCKING D2H (host loop needs the flag to
    // break) → the dominant host-bound cost (nsys: cudaMemcpy 68% of API). Larger K = fewer syncs at
    // the cost of ≤K extra iters after convergence. Fixed value → deterministic iter count (strict OK).
    const SizeT K = getenv("STIFF_PCG_CHECK_K") ? (SizeT)atoi(getenv("STIFF_PCG_CHECK_K")) : 8;
    const double pcg_tol = getenv("STIFF_PCG_TOL") ? atof(getenv("STIFF_PCG_TOL"))
                                                   : m_config.global_tol_rate;
    const bool ping_pong = (K > 0) && ((K & 1) == 0) && !s_no_fused_pcg;
    double*    rz_cur    = d_rz;
    double*    rz_next   = d_rz_new;

    // [pcg-graph] one FULL iteration of the (shape-constant-within-a-solve) inner loop.
    auto body = [&]()
    {
        if(fuse_ap_dot)
            system_ptr()->set_seg_dot_accum(d_scalar_dot_partials, -1);
        spmv(pv, Apv);
        if(fuse_ap_dot)
            _scalar_partial_combine<<<1, 256>>>(d_dot_res, d_scalar_dot_partials);
        else
            Cub_PCG_DotReduction(pv.data(), Apv.data(), n_dot,
                                 d_dot_res, &cub_temp_ptr, &cub_temp_bytes);

        LaunchCudaKernal_default(n, 256, 0, update_vector_dx_r_fused,
                                 x.data(), rv.data(),
                                 (const double*)pv.data(),
                                 (const double*)Apv.data(),
                                 (const double*)rz_cur, (const double*)d_dot_res,
                                 d_break, n);

        if(fuse_rz_dot)
            system_ptr()->arm_precond_scalar_dot(d_scalar_dot_partials, (SizeT)n);
        apply_preconditioner(zv, rv);
        if(fuse_rz_dot)
            _scalar_partial_combine<<<1, 256>>>(rz_next, d_scalar_dot_partials);
        else
            Cub_PCG_DotReduction(rv.data(), zv.data(), n_dot,
                                 rz_next, &cub_temp_ptr, &cub_temp_bytes);

        if(ping_pong)
        {
            LaunchCudaKernal_default(n, 256, 0, update_vector_c_check_fused,
                                     pv.data(), (const double*)zv.data(),
                                     (const double*)rz_next, (const double*)rz_cur,
                                     (const double*)d_rz0, pcg_tol, d_break, n);
            std::swap(rz_cur, rz_next);
        }
        else
        {
            LaunchCudaKernal_default(n, 256, 0, update_vector_c_fused,
                                     pv.data(), (const double*)zv.data(),
                                     (const double*)rz_next, (const double*)rz_cur, n);
            post_iter_swap_and_check<<<1, 1>>>(rz_cur, rz_next, d_rz0, pcg_tol, d_break);
        }
    };

    // [pcg-graph] capture K iterations into a CUDA graph and replay between break checks.
    static int s_graph_env = -1;
    if(s_graph_env < 0)
    { const char* e = getenv("STIFF_PCG_GRAPH"); s_graph_env = e ? atoi(e) : 1; }
    bool use_graph = s_graph_env && !getenv("STIFF_SPMV_DET")
                     && !getenv("STIFF_KSUM")
                     && !getenv("STIFF_MAS_FUSE_VALIDATE")
                     && !getenv("STIFF_MAS_DUMP")
                     && system_ptr() && system_ptr()->precond_graph_capturable();

    static int s_device_loop_env = -1;
    if(s_device_loop_env < 0)
    {
        const char* e = getenv("STIFF_PCG_DEVICE_LOOP");
        s_device_loop_env = e ? atoi(e) : 1;
    }
    static int s_driver_version = -1;
    if(s_driver_version < 0)
        cudaDriverGetVersion(&s_driver_version);
    const bool use_device_loop = use_graph && s_device_loop_env
                              && s_driver_version >= 12000
                              && K > 0 && 1 + K <= max_iter;

#if CUDART_VERSION >= 12040
    static int s_while_env = -1;
    if(s_while_env < 0)
    {
        const char* e = getenv("STIFF_PCG_WHILE");
        s_while_env = e ? atoi(e) : 1;
    }
    static int s_async_env = -1;
    if(s_async_env < 0)
    {
        const char* e = getenv("STIFF_PCG_ASYNC");
        s_async_env = e ? atoi(e) : 1;
    }
    const bool use_while_loop = use_graph && s_while_env
                             && !s_no_fused_pcg
                             && s_driver_version >= 12040
                             && max_iter >= 2;
    if(use_while_loop)
    {
        // Harvest previous non-blocking solve iteration count (already completed on GPU -> ~0 us)
        SizeT prev_harvested = flush_pending_iters();

        if(!m_h_graph_state_mapped)
        {
            CUDA_SAFE_CALL(cudaHostAlloc((void**)&m_h_graph_state_mapped,
                                         2 * sizeof(unsigned long long),
                                         cudaHostAllocMapped));
            CUDA_SAFE_CALL(cudaHostGetDevicePointer(
                (void**)&m_d_graph_state_mapped, m_h_graph_state_mapped, 0));
            CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_while_done_event, cudaEventDisableTiming));
        }

        uint64_t cur_sig = system_ptr()->pcg_graph_signature();
        {
            auto     mix      = [&](uint64_t v) { cur_sig ^= v; cur_sig *= 1099511628211ULL; };
            uint64_t tol_bits = 0;
            std::memcpy(&tol_bits, &pcg_tol, sizeof(double));
            mix((uint64_t)(uintptr_t)x.data());
            mix((uint64_t)(uintptr_t)rv.data());
            mix((uint64_t)(uintptr_t)zv.data());
            mix((uint64_t)(uintptr_t)pv.data());
            mix((uint64_t)(uintptr_t)Apv.data());
            mix((uint64_t)(uintptr_t)cub_temp_ptr);
            mix((uint64_t)cub_temp_bytes);
            mix((uint64_t)n);
            mix((uint64_t)n_dot);
            mix((uint64_t)max_iter);
            mix(tol_bits);
            mix((uint64_t)fuse_ap_dot);
            mix((uint64_t)fuse_rz_dot);
        }
        static const bool s_no_graph_cache = getenv("STIFF_NO_PCG_GRAPH_CACHE") != nullptr;
        const bool sig_hit = !s_no_graph_cache
                          && m_while_exec != nullptr
                          && m_has_while_sig
                          && (m_while_sig == cur_sig);

        bool ready = sig_hit;
        if(!sig_hit)
        {
            if(m_while_exec)  { cudaGraphExecDestroy(m_while_exec); m_while_exec = nullptr; }
            if(m_while_graph) { cudaGraphDestroy(m_while_graph);    m_while_graph = nullptr; }
            m_has_while_sig = false;

            cudaGraph_t                outer_g = nullptr;
            cudaGraph_t                setup_g = nullptr;
            cudaGraph_t                epi_g   = nullptr;
            cudaGraphConditionalHandle handle  = 0;
            cudaError_t                err     = cudaGraphCreate(&outer_g, 0);
            if(err == cudaSuccess)
                err = cudaGraphConditionalHandleCreate(
                    &handle, outer_g, 1u, cudaGraphCondAssignDefault);

            // 1. Setup node: initialize loop state & early-exit on rz0 == 0
            if(err == cudaSuccess)
            {
                err = cudaStreamBeginCapture(
                    cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
                if(err == cudaSuccess)
                {
                    pcg_while_setup_k<<<1, 1, 0, cudaStreamPerThread>>>(
                        d_rz0, d_break, d_graph_state,
                        static_cast<unsigned long long>(max_iter), handle);
                    err = cudaStreamEndCapture(cudaStreamPerThread, &setup_g);
                }
            }
            cudaGraphNode_t setup_node = nullptr;
            if(err == cudaSuccess && setup_g)
                err = cudaGraphAddChildGraphNode(&setup_node, outer_g, nullptr, 0, setup_g);
            if(setup_g) { cudaGraphDestroy(setup_g); setup_g = nullptr; }

            // 2. Conditional WHILE node with 2-iteration ping-pong body captured directly
            cudaGraphNode_t while_node     = nullptr;
            cudaGraph_t     body_container = nullptr;
            if(err == cudaSuccess)
            {
                cudaGraphNodeParams params{};
                params.type               = cudaGraphNodeTypeConditional;
                params.conditional.handle = handle;
                params.conditional.type   = cudaGraphCondTypeWhile;
                params.conditional.size   = 1;
#if CUDART_VERSION >= 13000
                err = cudaGraphAddNode(&while_node, outer_g, &setup_node, nullptr, 1, &params);
#else
                err = cudaGraphAddNode(&while_node, outer_g, &setup_node, 1, &params);
#endif
                if(err == cudaSuccess && params.conditional.phGraph_out)
                    body_container = params.conditional.phGraph_out[0];
            }
            if(err == cudaSuccess && body_container)
            {
                err = cudaStreamBeginCaptureToGraph(cudaStreamPerThread,
                                                    body_container,
                                                    nullptr,
                                                    nullptr,
                                                    0,
                                                    cudaStreamCaptureModeThreadLocal);
                if(err == cudaSuccess)
                {
                    double* w_rz_cur  = d_rz;
                    double* w_rz_next = d_rz_new;
                    for(int slot = 0; slot < 2; ++slot)
                    {
                        if(fuse_ap_dot)
                            system_ptr()->set_seg_dot_accum(d_scalar_dot_partials, -1);
                        spmv(pv, Apv);
                        if(fuse_ap_dot)
                            _scalar_partial_combine<<<1, 256, 0, cudaStreamPerThread>>>(
                                d_dot_res, d_scalar_dot_partials);
                        else
                            Cub_PCG_DotReduction(pv.data(), Apv.data(), n_dot,
                                                 d_dot_res, &cub_temp_ptr, &cub_temp_bytes);

                        LaunchCudaKernal_default(n, 256, 0, update_vector_dx_r_while_fused,
                                                 x.data(), rv.data(),
                                                 (const double*)pv.data(),
                                                 (const double*)Apv.data(),
                                                 (const double*)w_rz_cur,
                                                 (const double*)d_dot_res,
                                                 d_break, d_graph_state, n, handle);

                        if(fuse_rz_dot)
                            system_ptr()->arm_precond_scalar_dot(d_scalar_dot_partials, (SizeT)n);
                        apply_preconditioner(zv, rv);
                        if(fuse_rz_dot)
                            _scalar_partial_combine<<<1, 256, 0, cudaStreamPerThread>>>(
                                w_rz_next, d_scalar_dot_partials);
                        else
                            Cub_PCG_DotReduction(rv.data(), zv.data(), n_dot,
                                                 w_rz_next, &cub_temp_ptr, &cub_temp_bytes);

                        LaunchCudaKernal_default(n, 256, 0, update_vector_c_while_fused,
                                                 pv.data(), (const double*)zv.data(),
                                                 (const double*)w_rz_next,
                                                 (const double*)w_rz_cur,
                                                 (const double*)d_rz0, pcg_tol,
                                                 d_break, d_graph_state,
                                                 static_cast<unsigned long long>(max_iter),
                                                 n, handle);
                        std::swap(w_rz_cur, w_rz_next);
                    }
                    err = cudaStreamEndCapture(cudaStreamPerThread, nullptr);
                }
            }

            // 3. Epilogue node: write {iters, broke} straight into Mapped Pinned host slot
            if(err == cudaSuccess && while_node)
            {
                err = cudaStreamBeginCapture(
                    cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
                if(err == cudaSuccess)
                {
                    pcg_while_epilogue_k<<<1, 1, 0, cudaStreamPerThread>>>(
                        d_graph_state, m_d_graph_state_mapped);
                    err = cudaStreamEndCapture(cudaStreamPerThread, &epi_g);
                }
                cudaGraphNode_t epi_node = nullptr;
                if(err == cudaSuccess && epi_g)
                    err = cudaGraphAddChildGraphNode(&epi_node, outer_g, &while_node, 1, epi_g);
                if(epi_g) { cudaGraphDestroy(epi_g); epi_g = nullptr; }
            }

            if(err == cudaSuccess && outer_g)
            {
                err = cudaGraphInstantiateWithFlags(&m_while_exec, outer_g, 0);
                if(err == cudaSuccess && m_while_exec)
                {
                    m_while_graph   = outer_g;
                    outer_g         = nullptr;
                    m_while_sig     = cur_sig;
                    m_has_while_sig = true;
                    ready           = true;
                    if(getenv("STIFF_PCG_GRAPH_DIAG"))
                        printf("[pcg-while] conditional WHILE graph built (n=%d, max_iter=%zu)\n", n, (size_t)max_iter);
                }
            }
            if(outer_g) { cudaGraphDestroy(outer_g); outer_g = nullptr; }
            if(!ready)  { cudaGetLastError(); }
        }

        if(ready)
        {
            split.mark_iterations_start();
            CUDA_SAFE_CALL(cudaGraphLaunch(m_while_exec, cudaStreamPerThread));
            CUDA_SAFE_CALL(cudaEventRecord(m_while_done_event, cudaStreamPerThread));
            m_has_pending_while = true;

            static bool once_w = false;
            if(!once_w)
            {
                once_w = true;
                printf("[pcg-while] native CUDA conditional WHILE-loop active (async=%d, driver=%d)\n",
                       s_async_env, s_driver_version);
            }

            if(!s_async_env)
                return prev_harvested + flush_pending_iters();
            return prev_harvested;
        }
        if(prev_harvested > 0)
            k += prev_harvested;
    }
#endif

    if(use_device_loop)
    {
        uint64_t cur_sig = system_ptr()->pcg_graph_signature();
        {
            auto mix = [&](uint64_t v) { cur_sig ^= v; cur_sig *= 1099511628211ULL; };
            uint64_t tol_bits = 0;
            std::memcpy(&tol_bits, &pcg_tol, sizeof(double));
            mix((uint64_t)(uintptr_t)x.data());
            mix((uint64_t)(uintptr_t)rv.data());
            mix((uint64_t)(uintptr_t)zv.data());
            mix((uint64_t)(uintptr_t)pv.data());
            mix((uint64_t)(uintptr_t)Apv.data());
            mix((uint64_t)(uintptr_t)cub_temp_ptr);
            mix((uint64_t)cub_temp_bytes);
            mix((uint64_t)n);
            mix((uint64_t)n_dot);
            mix((uint64_t)max_iter);
            mix((uint64_t)K);
            mix(tol_bits);
            mix((uint64_t)fuse_ap_dot);
            mix((uint64_t)fuse_rz_dot);
            mix((uint64_t)ping_pong);
        }
        static const bool s_no_graph_cache = getenv("STIFF_NO_PCG_GRAPH_CACHE") != nullptr;
        const bool sig_hit = !s_no_graph_cache
                          && m_device_loop_exec != nullptr
                          && m_has_device_loop_sig
                          && (m_device_loop_sig == cur_sig);

        cudaGraph_t     dg        = nullptr;
        bool            ready     = sig_hit;
        bool            rebuilt   = false;
        cudaError_t     capture_status = cudaSuccess;

        if(!sig_hit)
        {
            capture_status = cudaStreamBeginCapture(
                cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
            if(capture_status == cudaSuccess)
            {
                for(SizeT i = 0; i < K; ++i)
                    body();
                pcg_graph_tail_relaunch<<<1, 1>>>(
                    d_graph_state,
                    d_break,
                    static_cast<unsigned long long>(max_iter),
                    static_cast<unsigned long long>(K));
                capture_status = cudaStreamEndCapture(cudaStreamPerThread, &dg);
                if(capture_status == cudaSuccess && dg)
                {
                    if(m_device_loop_exec)
                    {
                        cudaGraphExecUpdateResultInfo update_info{};
                        capture_status = cudaGraphExecUpdate(
                            m_device_loop_exec, dg, &update_info);
                        ready = capture_status == cudaSuccess
                             && update_info.result == cudaGraphExecUpdateSuccess;
                        if(!ready)
                        {
                            cudaGetLastError();
                            cudaGraphExecDestroy(m_device_loop_exec);
                            m_device_loop_exec = nullptr;
                            m_has_device_loop_sig = false;
                        }
                    }
                    if(!m_device_loop_exec)
                    {
                        capture_status = cudaGraphInstantiateWithFlags(
                            &m_device_loop_exec,
                            dg,
                            cudaGraphInstantiateFlagDeviceLaunch);
                        ready   = capture_status == cudaSuccess && m_device_loop_exec;
                        rebuilt = ready;
                    }
                }
            }
            else
            {
                cudaGetLastError();
            }
        }

        if(ready)
        {
            if(!sig_hit)
            {
                CUDA_SAFE_CALL(cudaGraphUpload(m_device_loop_exec, cudaStreamPerThread));
                CUDA_SAFE_CALL(cudaGraphDestroy(dg));
                dg = nullptr;
                m_device_loop_sig     = cur_sig;
                m_has_device_loop_sig = true;
            }
            pcg_graph_state_init<<<1, 1>>>(d_graph_state, 1ULL);
            split.mark_iterations_start();
            CUDA_SAFE_CALL(cudaGraphLaunch(m_device_loop_exec, cudaStreamPerThread));

            unsigned long long graph_state[2] = {1ULL, 0ULL};
            CUDA_SAFE_CALL(cudaMemcpy(graph_state,
                                      d_graph_state,
                                      sizeof(graph_state),
                                      cudaMemcpyDeviceToHost));
            k       = static_cast<SizeT>(graph_state[0]);
            h_break = static_cast<int>(graph_state[1]);

            static bool once = false;
            if(!once)
            {
                once = true;
                printf("[pcg-device-loop] self-tail graph active (K=%d, driver=%d)\n",
                       (int)K,
                       s_driver_version);
            }
            if(rebuilt && getenv("STIFF_PCG_GRAPH_DIAG"))
                printf("[pcg-device-loop] executable rebuilt\n");

            if(!h_break)
                for(; k < max_iter; ++k)
                    body();
            return k;
        }

        if(dg)  cudaGraphDestroy(dg);
        m_has_device_loop_sig = false;
        cudaGetLastError();
        static bool oncef = false;
        if(!oncef)
        {
            oncef = true;
            printf("[pcg-device-loop] unavailable (%s) -> host graph fallback\n",
                   cudaGetErrorString(capture_status));
        }
    }

    cudaGraph_t     pg  = nullptr;
    cudaGraphExec_t pge = nullptr;
    bool            captured = false;
    k = 1;
    split.mark_iterations_start();
    while(k < max_iter)
    {
        if(captured && k + K <= (SizeT)max_iter)
        {
            cudaGraphLaunch(pge, cudaStreamPerThread);   // = K iterations
            k += K;
        }
        else
        {
            SizeT stop = (k + K < max_iter) ? k + K : max_iter;
            for(; k < stop; ++k) body();
            if(use_graph && !captured && k + K <= (SizeT)max_iter)
            {
                if(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal)
                   == cudaSuccess)
                {
                    for(SizeT i = 0; i < K; ++i) body();   // recorded, not executed
                    if(cudaStreamEndCapture(cudaStreamPerThread, &pg) == cudaSuccess && pg
                       && cudaGraphInstantiate(&pge, pg, nullptr, nullptr, 0) == cudaSuccess)
                    {
                        captured = true;
                        static bool once = false;
                        if(!once) { once = true; printf("[pcg-graph] merged loop captured (K=%d)\n", (int)K); }
                    }
                }
                if(!captured)
                {
                    use_graph = false;   // permanent fallback for this solve
                    if(pg) { cudaGraphDestroy(pg); pg = nullptr; }
                    cudaGetLastError();  // clear sticky capture error
                    static bool oncef = false;
                    if(oncef == false) { oncef = true; printf("[pcg-graph] merged capture FAILED -> plain loop\n"); }
                }
            }
        }
        cudaMemcpy(&h_break, d_break, sizeof(int), cudaMemcpyDeviceToHost);
        if(h_break) break;
    }
    if(pge) cudaGraphExecDestroy(pge);
    if(pg) cudaGraphDestroy(pg);

    // Final sync of break flag (in case loop exited on max_iter).
    cudaMemcpy(&h_break, d_break, sizeof(int), cudaMemcpyDeviceToHost);
    if(getenv("STIFF_SEG_DIAG"))
    { static int _c = 0; if(_c++ < 4) printf("[seg-diag] SCALAR solve#%d: k=%zu (max=%zu)\n",
                                             _c, (size_t)k, (size_t)max_iter); }
    return k;
}

// [multi-env P3] segmented binned dot: out_g[g] = Σ_{i:d2g[i/3]==g} a[i]*b[i] (exact, per-env).
static int s_seg_binned_host = 1;   // [opt B] host mirror of g_seg_binned (set in seg_pcg)
void PCGSolver::seg_dot(const Float* a, const Float* b, const int* d2g, int ng, int n, Float* out_g)
{
    int bs = 256;
    if(!s_seg_binned_host)
    {   // [opt B] fast fused path (merged/isolated): 1 kernel instead of deposit+combine
        cudaMemsetAsync(out_g, 0, (size_t)ng * sizeof(double));
        _seg_dot_fused<<<(n + bs - 1) / bs, bs, (size_t)ng * sizeof(double)>>>(a, b, d2g, out_g, ng, n);
        return;
    }
    // [strict-perf] no per-call memset: _seg_dot_combine re-zeroes each bin after reading
    // (d_segbin zeroed once at alloc). Bit-identical by construction.
    size_t shmem = (size_t)ng * BINNED_K * sizeof(double);   // block-local bins (8KB at ng=256)
    _seg_dot_deposit<<<(n + bs - 1) / bs, bs, shmem>>>(a, b, d2g, d_segbin, ng, n);
    _seg_dot_combine<<<(ng + bs - 1) / bs, bs>>>(out_g, d_segbin, ng);
}

// [multi-env P3] block-diagonal PCG: per-env α/β/convergence. Each env is an INDEPENDENT solve
// (matrix block-diagonal after P1, preconditioner intra-env), so the per-env binned dots are the
// only change vs the scalar PCG. For identical envs every env's iteration is bit-identical ⇒
// cross-env bit-identical. Frozen (converged) envs are skipped in the axpy.
SizeT PCGSolver::seg_pcg(muda::DenseVectorView<Float> x, muda::CDenseVectorView<Float> b,
                         SizeT max_iter, const int* d2g, int ng)
{
    int n = (int)b.size();
    static bool s_seg_binned_set = false;   // [multienv-mode] binned seg-dot only for strict (bit-identity)
    if(!s_seg_binned_set) {
        // [det-gating] binned seg-dot = strict-only (positive gate); STIFF_SEG_BINNED=1 forces.
        int on = (getenv("STIFF_SPMV_DET") || getenv("STIFF_SEG_BINNED")) ? 1 : 0;
        set_seg_binned(on); s_seg_binned_host = on; s_seg_binned_set = true;   // device + host mirror
        // [warp-reduce] DETERMINISM FIX (was: default ON for all modes — WRONG). The per-warp float
        // pre-sum is NOT binned-exact, AND the warp grouping depends on the GLOBAL DOF layout (env k
        // starts at offset Σ_{j<k} N_j, which is not 32-aligned), so env0 and env1 sum DIFFERENT lane
        // groups → ~ULP cross-env/batch divergence that chaotic contact amplifies to macroscopic.
        // It preserves run-to-run (layout fixed within a run) but breaks cross-env AND batch. So:
        // strict (binned, requires bit-identity) MUST take the plain per-lane binned deposit;
        // merged/isolated keep the 7.9× warp pre-sum (they don't require bit-identity). Override:
        // STIFF_SEG_WARP=1 forces it on even for strict (A/B only, breaks determinism).
        const char* w = getenv("STIFF_SEG_WARP");
        set_seg_warp(w ? atoi(w) : (on ? 0 : 1));
        // [warp-reduce diag] STIFF_SEG_WARP=2: audit d2g at 32-DOF (warp) granularity. Mixed warps
        // silently degrade the pre-sum to the per-lane fallback — this measures how often.
        if(w && atoi(w) == 2)
        {
            int nb = (int)b.size() / 3;
            std::vector<int> hd(nb);
            cudaMemcpy(hd.data(), d2g, (size_t)nb * sizeof(int), cudaMemcpyDeviceToHost);
            long nn = (long)b.size(), uni = 0, mix = 0;
            for(long w0 = 0; w0 < nn; w0 += 32)
            {
                int lg = -2; bool u = true;
                for(long i = w0; i < w0 + 32 && i < nn; i++)
                {
                    int gg = hd[i / 3];
                    if(gg < 0) continue;
                    if(lg == -2) lg = gg;
                    else if(gg != lg) { u = false; break; }
                }
                (u ? uni : mix)++;
            }
            long tot = uni + mix; if(tot < 1) tot = 1;
            printf("[seg-warp] d2g audit: n=%ld nb=%d warps uni=%ld mix=%ld (%.1f%% mixed)\n",
                   nn, nb, uni, mix, 100.0 * mix / tot);
            printf("[seg-warp] d2g[0..47]:");
            for(int j = 0; j < 48 && j < nb; j++) printf(" %d", hd[j]);
            printf("\n[seg-warp] d2g[mid..mid+23]:");
            for(int j = nb / 2; j < nb / 2 + 24 && j < nb; j++) printf(" %d", hd[j]);
            printf("\n");
            fflush(stdout);
        }
    }
    if(!m_seg_alloced || m_seg_ng < ng)
    {
        if(m_seg_alloced)
        {
          if(m_seg_device_loop_exec)
          { cudaGraphExecDestroy(m_seg_device_loop_exec); m_seg_device_loop_exec = nullptr; }
          cudaFree(d_rz_g); cudaFree(d_rz0_g); cudaFree(d_rzn_g); cudaFree(d_dot_g);
          cudaFree(d_segbin); cudaFree(d_break_g); cudaFree(d_dot_partials);
          cudaFree(d_rr_g); cudaFree(d_bb_g); cudaFree(d_use_warm);
          cudaFree(d_ew_prev); cudaFree(d_tol2_g); }
        cudaMalloc(&d_rz_g,   ng * sizeof(Float));
        cudaMalloc(&d_rz0_g,  ng * sizeof(Float));
        cudaMalloc(&d_rzn_g,  ng * sizeof(Float));
        cudaMalloc(&d_dot_g,  ng * sizeof(Float));
        cudaMalloc(&d_segbin, (size_t)ng * BINNED_K * sizeof(double));
        cudaMemset(d_segbin, 0, (size_t)ng * BINNED_K * sizeof(double));   // combine re-zeroes after
        cudaMalloc(&d_break_g, ng * sizeof(int));
        // [seg-fused dot] spmv-fused per-env dot partials (block-hashed strided slots); zeroed once
        // here, then the combine kernel re-zeroes after each read.
        cudaMalloc(&d_dot_partials, (size_t)ng * 256 * sizeof(double));
        cudaMemset(d_dot_partials, 0, (size_t)ng * 256 * sizeof(double));
        // [warm-start (1)] + [E-W (2)] per-env state (all ng-sized)
        cudaMalloc(&d_rr_g,     ng * sizeof(Float));
        cudaMalloc(&d_bb_g,     ng * sizeof(Float));
        cudaMalloc(&d_use_warm, ng * sizeof(int));
        cudaMalloc(&d_ew_prev,  ng * sizeof(Float));
        cudaMemset(d_ew_prev, 0, ng * sizeof(Float));   // 0 = "no history" -> loosest eta first solve
        cudaMalloc(&d_tol2_g,   ng * sizeof(Float));
        m_seg_ng = ng;
        m_seg_alloced = true;
    }
    int bs = 256, gn = (n + bs - 1) / bs;

    SizeT k = 0;
    // [batch-invariance] x0 = 0 (matches scalar pcg() line ~455). seg_pcg sets r=b below, which
    // ASSUMES x0=0; without this fill x was the stale previous m_x (warm-start) → result was
    // x_stale + H⁻¹b (a latent correctness bug) AND batch-dependent (the stale m_x carries the
    // mates' influence from the prior solve). Zeroing makes the solve a pure function of (H,b).
    // [warm-start (1)] STIFF_PCG_WARM=1 (default off, non-binned/isolated path first): x0 = the
    // previous solve's solution (m_x persists in GlobalLinearSystem across Newton iters), with the
    // CORRECT residual r0 = b - A*x0 (the old removed warm start set r=b — that was the bug) and a
    // PER-ENV SAFEGUARD: env g keeps x0 only if ||r0_g||^2 <= ||b_g||^2, else it resets to the zero
    // start. Both the decision and the history are per-env-local -> batch-invariant by construction.
    // The convergence reference rz0_g stays the b-based one (b . M^-1 b), so the absolute target is
    // unchanged vs the zero-start solver.
    static int s_warm = -1;
    if(s_warm < 0) { const char* e = getenv("STIFF_PCG_WARM"); s_warm = e ? atoi(e) : 0; }
    const bool warm = s_warm && !s_seg_binned_host;
    static int s_ew = -1;
    if(s_ew < 0) { const char* e = getenv("STIFF_PCG_EW"); s_ew = e ? atoi(e) : 0; }
    const bool ew = s_ew && !s_seg_binned_host;

    if(warm)
    {
        // b-based convergence reference FIRST (z is scratch here): rz0_g = b . M^-1 b per env.
        apply_preconditioner(z, b);
        seg_dot(b.buffer_view().data(), z.buffer_view().data(), d2g, ng, n, d_rz0_g);
        // r0 = b - A*x0 (x = previous solution, NOT zeroed), then the per-env safeguard.
        spmv(x.as_const(), Ap.view());
        _warm_residual<<<gn, bs>>>(r.buffer_view().data(), b.buffer_view().data(),
                                   (const double*)Ap.buffer_view().data(), n);
        seg_dot(r.buffer_view().data(), r.buffer_view().data(), d2g, ng, n, d_rr_g);
        seg_dot(b.buffer_view().data(), b.buffer_view().data(), d2g, ng, n, d_bb_g);
        _warm_select<<<(ng + bs - 1) / bs, bs>>>(d_rr_g, d_bb_g, d_use_warm, ng);
        _warm_fixup<<<gn, bs>>>(x.buffer_view().data(), r.buffer_view().data(),
                                b.buffer_view().data(), d2g, d_use_warm, ng, n);
        apply_preconditioner(z, r);
        seg_dot(r.buffer_view().data(), z.buffer_view().data(), d2g, ng, n, d_rz_g);
    }
    else
    {
        if(n > 0)
        {
            CUDA_SAFE_CALL(cudaMemsetAsync(
                x.data(), 0, (size_t)n * sizeof(Float), cudaStreamPerThread));
            CUDA_SAFE_CALL(cudaMemcpyAsync(
                r.view().data(), b.data(), (size_t)n * sizeof(Float), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        }
        apply_preconditioner(z, r);
        seg_dot(r.buffer_view().data(), z.buffer_view().data(), d2g, ng, n, d_rz_g);
    }
    if(getenv("STIFF_SEG_DIAG"))   // [P3 debug] is the per-env dot a correct partition of the global?
    {
        static bool _once = false;
        if(!_once)
        {
            _once = true;
            std::vector<double> hrz(ng);
            cudaMemcpy(hrz.data(), d_rz_g, ng * sizeof(double), cudaMemcpyDeviceToHost);
            double sumg = 0; for(int g = 0; g < ng; g++) sumg += hrz[g];
            Cub_PCG_DotReduction(r.buffer_view().data(), z.buffer_view().data(), z.size(),
                                 d_rz, &cub_temp_ptr, &cub_temp_bytes);
            double fullrz = 0; cudaMemcpy(&fullrz, d_rz, sizeof(double), cudaMemcpyDeviceToHost);
            printf("[seg-diag] n=%d ng=%d  full_rz=%.10e  sum_rz_g=%.10e  diff=%.3e (nonzero ⇒ ungrouped DOFs!)\n",
                   n, ng, fullrz, sumg, fullrz - sumg);
            printf("[seg-diag] rz_g[0..7]:");
            for(int g = 0; g < ng && g < 8; g++) printf(" %.6e", hrz[g]);
            printf("  (identical envs ⇒ should be equal)\n");
        }
    }
    if(!warm)   // warm path already set the b-based rz0_g
        cudaMemcpyAsync(d_rz0_g, d_rz_g, ng * sizeof(Float), cudaMemcpyDeviceToDevice);
    cudaMemsetAsync(d_break_g, 0, ng * sizeof(int));
    p = z;
    // [E-W (2)] per-env Eisenstat-Walker forcing term for THIS solve. Semantics: the existing
    // check |rzn| <= T * rz0 operates on rz = ||r||^2_{M^-1} (a NORM-SQUARED), so a norm-reduction
    // target eta corresponds to T = eta^2. EW choice-2 with alpha=2 on norms gives
    // eta_g = gamma * (||g_k||/||g_{k-1}||)^2 = gamma * rz0_g / prev_g  (rz0 IS the norm^2 proxy).
    // T_g = eta_g^2 clamped to [configured tol (tightest), eta_max^2 (loosest)]; prev <- rz0.
    // Per-env-local history -> batch-invariant. Constant within a solve -> graph-safe (baked ptr).
    double ew_gamma = 0.9, ew_max2 = 0.25;   // eta_max=0.5 -> T_max=0.25
    if(ew)
    {
        static double s_g = -1.0, s_m2 = -1.0;
        if(s_g < 0)
        {
            const char* g1 = getenv("STIFF_PCG_EW_GAMMA");
            const char* g2 = getenv("STIFF_PCG_EW_ETAMAX");
            s_g            = g1 ? atof(g1) : 0.9;
            double em      = g2 ? atof(g2) : 0.5;
            s_m2           = em * em;
        }
        ew_gamma = s_g;
        ew_max2  = s_m2;
    }

    // [decouple probe] rz0 = b·M⁻¹b per env. b (gradient) is bit-exact across batches; if rz0_g[0]
    // differs A-vs-B, H's DIAGONAL (preconditioner) differs ⇒ Hessian H_0 is batch-dependent.
    if(getenv("STIFF_H_DUMP"))
    {
        int wf = getenv("STIFF_DUMP_FRAME") ? atoi(getenv("STIFF_DUMP_FRAME")) : -1;
        int wk = getenv("STIFF_PROBE_K") ? atoi(getenv("STIFF_PROBE_K")) : 0;
        if(::g_dec_frame == wf && ::g_dec_k == wk)
        {
            std::vector<double> h0(ng);
            cudaDeviceSynchronize();
            cudaMemcpy(h0.data(), d_rz0_g, ng * sizeof(Float), cudaMemcpyDeviceToHost);
            printf("[h-dump] frame=%d k=%d rz0_g[0..3]= %.17e %.17e %.17e %.17e\n",
                   g_dec_frame, g_dec_k, h0[0], h0[1], h0[2], h0[3]);
            // [localize] dump z = M⁻¹b (full vector) + d2g. z differs across batches ONLY where the
            // H DIAGONAL differs (b is bit-exact) → the differing DOF indices localize the seed
            // (FEM-cloth dofs vs ABD-body dofs are contiguous blocks at known offsets).
            if(getenv("STIFF_Z_DUMP"))
            {
                int nb = n / 3;   // d2g is per vertex/body BLOCK (indexed by dof/3)
                std::vector<double> hz(n), hb(n); std::vector<int> hd(nb);
                cudaMemcpy(hz.data(), z.buffer_view().data(), (size_t)n * sizeof(Float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hb.data(), r.buffer_view().data(), (size_t)n * sizeof(Float), cudaMemcpyDeviceToHost);  // r == b here
                cudaMemcpy(hd.data(), d2g, (size_t)nb * sizeof(int), cudaMemcpyDeviceToHost);
                const char* zf = getenv("STIFF_Z_DUMP");
                FILE* f = fopen(zf, "wb"); if(f){ fwrite(hz.data(), sizeof(double), n, f); fclose(f); }
                FILE* fb = fopen((std::string(zf) + ".b").c_str(), "wb"); if(fb){ fwrite(hb.data(), sizeof(double), n, fb); fclose(fb); }
                FILE* d = fopen((std::string(zf) + ".d2g").c_str(), "wb"); if(d){ fwrite(hd.data(), sizeof(int), nb, d); fclose(d); }
                printf("[z-dump] wrote %d dofs (z + .b RHS) -> %s\n", n, zf);
            }
        }
    }

    // [perf] convergence-check period: each check is a BLOCKING D2H (host loop needs the flag to
    // break) → the dominant host-bound cost (nsys: cudaMemcpy 68% of API). Larger K = fewer syncs at
    // the cost of ≤K extra iters after convergence. Fixed value → deterministic iter count (strict OK).
    const SizeT K = getenv("STIFF_PCG_CHECK_K") ? (SizeT)atoi(getenv("STIFF_PCG_CHECK_K")) : 8;
    std::vector<int> h_brk(ng);
    double tol = getenv("STIFF_PCG_TOL") ? atof(getenv("STIFF_PCG_TOL")) : m_config.global_tol_rate;
    if(ew)   // [E-W (2)] per-env tolerance for this solve (floor = the configured tol)
        _ew_eta<<<(ng + bs - 1) / bs, bs>>>(d_rz0_g, d_ew_prev, d_tol2_g, ew_gamma, ew_max2, tol, ng);
    const double* tol2_arg = ew ? d_tol2_g : nullptr;

    // [seg-fused dot] fast path: the spmv itself accumulates the per-env p·Ap (strided partials),
    // the combine kernel folds them into d_dot_g (and re-zeroes) — replaces the standalone
    // seg_dot(p,Ap) full-vector pass + its memset. strict (binned) keeps the standalone exact dot.
    GlobalLinearSystem* fsys     = system_ptr();
    const bool          fuse_dot = (!s_seg_binned_host && fsys != nullptr);

    // [pcg-graph] one FULL seg iteration (break check at iteration boundaries — the second half
    // only touches p/rz/brk, so x and r are bit-identical at every exit point).
    // [micro-fusion (3)] the convergence check is FOLDED into the rz combine kernels and the rz
    // swap became a host-side POINTER PING-PONG (rz_cur/rz_next) — removes the swap kernel. Values
    // are bit-identical (same numbers, different storage). NOTE: freshly-converged envs now skip
    // their final p-update (axpy_p reads brk set in the same iteration) — p is never read again
    // for a broken env, so x/r remain bit-identical. K is even and each check boundary runs whole
    // K-blocks, so the ping-pong parity at capture/replay boundaries is stable.
    double* rz_cur  = d_rz_g;
    double* rz_next = d_rzn_g;
    auto body = [&]()
    {
        if(fuse_dot) fsys->set_seg_dot_accum(d_dot_partials, ng);   // baked into kernel args on capture
        spmv(p.cview(), Ap.view());
        if(fuse_dot)
            _seg_partial_combine<<<ng, 256>>>(d_dot_g, d_dot_partials, ng);
        else
            seg_dot(p.buffer_view().data(), Ap.buffer_view().data(), d2g, ng, n, d_dot_g);
        _seg_axpy_xr<<<gn, bs>>>(x.buffer_view().data(), r.buffer_view().data(),
                                 (const double*)p.buffer_view().data(),
                                 (const double*)Ap.buffer_view().data(),
                                 rz_cur, d_dot_g, d_break_g, d2g, ng, n);
        // [seg-fused dot] preconditioners accumulate per-env r·z alongside their z-write
        // (final-z exact via the ABD correction); falls back if any preconditioner isn't capable.
        bool rz_armed = fuse_dot && fsys->arm_precond_seg_dot(d_dot_partials, d2g, ng, b.size());
        apply_preconditioner(z, r);
        if(rz_armed)
            _seg_partial_combine_ck<<<ng, 256>>>(rz_next, d_dot_partials, d_rz0_g,
                                                 tol2_arg, tol, d_break_g, ng);
        else if(!s_seg_binned_host)
        {   // fast path without armed preconditioners (e.g. MAS): standalone fast dot + check
            seg_dot(r.buffer_view().data(), z.buffer_view().data(), d2g, ng, n, rz_next);
            _seg_check_only<<<(ng + bs - 1) / bs, bs>>>(rz_next, d_rz0_g, tol2_arg, tol, d_break_g, ng);
        }
        else
        {   // binned (strict) path: deposit + combine-with-check
            size_t shmem = (size_t)ng * BINNED_K * sizeof(double);
            _seg_dot_deposit<<<gn, bs, shmem>>>(r.buffer_view().data(), z.buffer_view().data(),
                                                d2g, d_segbin, ng, n);
            _seg_dot_combine_ck<<<(ng + bs - 1) / bs, bs>>>(rz_next, d_segbin, d_rz0_g,
                                                            tol2_arg, tol, d_break_g, ng);
        }
        _seg_axpy_p<<<gn, bs>>>(p.buffer_view().data(), (const double*)z.buffer_view().data(),
                                rz_next, rz_cur, d_break_g, d2g, ng, n);
        std::swap(rz_cur, rz_next);   // pointer ping-pong (replaces the swap kernel)
    };

    // [pcg-graph] capture K iterations, replay between break checks (see pcg() — same design).
    // Gated to the fast (non-binned) path — strict keeps the plain loop byte-for-byte.
    static int s_graph_env_seg = -1;
    if(s_graph_env_seg < 0)
    { const char* e = getenv("STIFF_PCG_GRAPH"); s_graph_env_seg = e ? atoi(e) : 1; }
    // [strict-perf] graphs are arithmetic-neutral (same kernels/order/args) — enable for the
    // binned (strict) path too; verified by the full determinism battery.
    bool use_graph = (s_graph_env_seg != 0)
                     && !getenv("STIFF_KSUM")
                     && !getenv("STIFF_MAS_FUSE_VALIDATE")
                     && !getenv("STIFF_MAS_DUMP")
                     && system_ptr() && system_ptr()->precond_graph_capturable();

    // The segmented solver uses two rz buffers with host-side pointer
    // ping-pong.  An even K returns to the same orientation at graph boundaries,
    // making the captured batch safely repeatable.  The final graph kernel
    // checks all per-environment break flags and self-tail-launches on device.
    static int s_device_loop_env_seg = -1;
    if(s_device_loop_env_seg < 0)
    {
        const char* e = getenv("STIFF_PCG_DEVICE_LOOP");
        s_device_loop_env_seg = e ? atoi(e) : 1;
    }
    static int s_driver_version_seg = -1;
    if(s_driver_version_seg < 0)
        cudaDriverGetVersion(&s_driver_version_seg);
    const bool use_device_loop = use_graph && s_device_loop_env_seg
                              && s_driver_version_seg >= 12000
                              && K > 0 && (K & 1) == 0
                              && 1 + K <= max_iter;

    if(use_device_loop)
    {
        // The deterministic SpMV owns a lazily-sized binned accumulator. Its
        // first call performs cudaMalloc/cudaMemset, which is illegal inside a
        // stream capture and used to invalidate the real strict+grouped graph
        // before the first PCG iteration. Prime only Ap here (no solver state
        // changes); the captured body overwrites Ap before consuming it. Work
        // is ordered on the same PTDS stream, so no host synchronization is
        // needed. merged/isolated use the non-binned SpMV and skip this cost.
        if(getenv("STIFF_SPMV_DET"))
            spmv(p.cview(), Ap.view());

        uint64_t cur_sig = 1469598103934665603ULL;
        auto mix_sig = [&](uint64_t v) { cur_sig ^= v; cur_sig *= 1099511628211ULL; };
        mix_sig(fsys ? fsys->pcg_graph_signature() : 0ULL);
        mix_sig((uint64_t)(uintptr_t)x.data());
        mix_sig((uint64_t)(uintptr_t)r.view().data());
        mix_sig((uint64_t)(uintptr_t)z.view().data());
        mix_sig((uint64_t)(uintptr_t)p.view().data());
        mix_sig((uint64_t)(uintptr_t)Ap.view().data());
        mix_sig((uint64_t)(uintptr_t)d2g);
        mix_sig((uint64_t)ng);
        mix_sig((uint64_t)n);
        mix_sig((uint64_t)K);
        mix_sig((uint64_t)max_iter);
        uint64_t tol_bits = 0;
        std::memcpy(&tol_bits, &tol, sizeof(tol_bits));
        mix_sig(tol_bits);
        mix_sig((uint64_t)(uintptr_t)tol2_arg);
        mix_sig((uint64_t)s_seg_binned_host);

        const bool sig_hit = m_seg_device_loop_exec
                          && m_has_seg_device_loop_sig
                          && m_seg_device_loop_sig == cur_sig;

        cudaGraph_t dg = nullptr;
        bool ready = sig_hit;
        bool rebuilt = false;
        cudaError_t capture_status = cudaSuccess;
        if(!sig_hit)
        {
            capture_status = cudaStreamBeginCapture(
                cudaStreamPerThread, cudaStreamCaptureModeThreadLocal);
            if(capture_status == cudaSuccess)
            {
                for(SizeT i = 0; i < K; ++i)
                    body();
                pcg_seg_graph_tail_relaunch<<<1, 1>>>(
                    d_graph_state,
                    d_break_g,
                    ng,
                    static_cast<unsigned long long>(max_iter),
                    static_cast<unsigned long long>(K));
                capture_status = cudaStreamEndCapture(cudaStreamPerThread, &dg);
                if(capture_status == cudaSuccess && dg)
                {
                    if(m_seg_device_loop_exec)
                    {
                        cudaGraphExecUpdateResultInfo update_info{};
                        capture_status = cudaGraphExecUpdate(
                            m_seg_device_loop_exec, dg, &update_info);
                        ready = capture_status == cudaSuccess
                             && update_info.result == cudaGraphExecUpdateSuccess;
                        if(!ready)
                        {
                            cudaGetLastError();
                            cudaGraphExecDestroy(m_seg_device_loop_exec);
                            m_seg_device_loop_exec     = nullptr;
                            m_has_seg_device_loop_sig = false;
                        }
                    }
                    if(!m_seg_device_loop_exec)
                    {
                        capture_status = cudaGraphInstantiateWithFlags(
                            &m_seg_device_loop_exec,
                            dg,
                            cudaGraphInstantiateFlagDeviceLaunch);
                        ready   = capture_status == cudaSuccess && m_seg_device_loop_exec;
                        rebuilt = ready;
                    }
                }
            }
            else
            {
                cudaGetLastError();
            }
        }

        if(ready)
        {
            if(!sig_hit)
            {
                CUDA_SAFE_CALL(cudaGraphUpload(m_seg_device_loop_exec,
                                               cudaStreamPerThread));
                CUDA_SAFE_CALL(cudaGraphDestroy(dg));
                dg = nullptr;
                m_seg_device_loop_sig     = cur_sig;
                m_has_seg_device_loop_sig = true;
            }
            pcg_graph_state_init<<<1, 1>>>(d_graph_state, 1ULL);
            CUDA_SAFE_CALL(cudaGraphLaunch(m_seg_device_loop_exec,
                                           cudaStreamPerThread));

            unsigned long long graph_state[2] = {1ULL, 0ULL};
            CUDA_SAFE_CALL(cudaMemcpy(graph_state,
                                      d_graph_state,
                                      sizeof(graph_state),
                                      cudaMemcpyDeviceToHost));
            k = static_cast<SizeT>(graph_state[0]);
            const bool all_converged = graph_state[1] != 0;

            static bool once = false;
            if(!once)
            {
                once = true;
                printf("[pcg-device-loop] segmented self-tail graph active "
                       "(K=%d, driver=%d)\n",
                       (int)K,
                       s_driver_version_seg);
            }
            if(rebuilt && getenv("STIFF_PCG_GRAPH_DIAG"))
                printf("[pcg-device-loop] segmented executable rebuilt\n");

            if(!all_converged)
                for(; k < max_iter; ++k)
                    body();
            return k;
        }

        if(dg) cudaGraphDestroy(dg);
        cudaGetLastError();
        static bool oncef = false;
        if(!oncef)
        {
            oncef = true;
            printf("[pcg-device-loop] segmented unavailable (%s) "
                   "-> host graph fallback\n",
                   cudaGetErrorString(capture_status));
        }
    }

    cudaGraph_t     pg  = nullptr;
    cudaGraphExec_t pge = nullptr;
    bool            captured = false;
    k = 1;
    while(k < max_iter)
    {
        if(captured && k + K <= max_iter)
        {
            cudaGraphLaunch(pge, cudaStreamPerThread);   // = K iterations
            k += K;
        }
        else
        {
            SizeT stop = (k + K < max_iter) ? k + K : max_iter;
            for(; k < stop; ++k) body();
            if(use_graph && !captured && k + K <= max_iter)
            {
                if(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal)
                   == cudaSuccess)
                {
                    for(SizeT i = 0; i < K; ++i) body();   // recorded, not executed
                    if(cudaStreamEndCapture(cudaStreamPerThread, &pg) == cudaSuccess && pg
                       && cudaGraphInstantiate(&pge, pg, nullptr, nullptr, 0) == cudaSuccess)
                    {
                        captured = true;
                        static bool once = false;
                        if(!once) { once = true; printf("[pcg-graph] seg loop captured (K=%d)\n", (int)K); }
                    }
                }
                if(!captured)
                {
                    use_graph = false;
                    if(pg) { cudaGraphDestroy(pg); pg = nullptr; }
                    cudaGetLastError();
                    static bool oncef = false;
                    if(oncef == false) { oncef = true; printf("[pcg-graph] seg capture FAILED -> plain loop\n"); }
                }
            }
        }
        cudaMemcpy(h_brk.data(), d_break_g, ng * sizeof(int), cudaMemcpyDeviceToHost);
        bool all = true;
        for(int g = 0; g < ng; g++) if(!h_brk[g]) { all = false; break; }
        if(all) break;
    }
    if(pge) cudaGraphExecDestroy(pge);
    if(pg) cudaGraphDestroy(pg);
    if(getenv("STIFF_SEG_DIAG"))   // [P3 debug] converged or ran to max_iter?
    {
        static int _c = 0;
        if(_c++ < 4)
        {
            std::vector<double> hr(ng), h0(ng);
            cudaMemcpy(hr.data(), d_rz_g,  ng * sizeof(double), cudaMemcpyDeviceToHost);
            cudaMemcpy(h0.data(), d_rz0_g, ng * sizeof(double), cudaMemcpyDeviceToHost);
            printf("[seg-diag] seg solve#%d: k=%zu (max=%zu) tol=%.2e  env0 rz/rz0=%.3e/%.3e ratio=%.3e\n",
                   _c, (size_t)k, (size_t)max_iter, tol, hr[0], h0[0], h0[0]!=0?hr[0]/h0[0]:0.0);
        }
    }
    return k;
}

}  // namespace gipc
