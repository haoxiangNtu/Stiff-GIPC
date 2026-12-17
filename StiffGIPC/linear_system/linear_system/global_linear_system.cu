#include <linear_system/linear_system/global_linear_system.h>
#include <linear_system/linear_system/i_linear_system_solver.h>
#include <linear_system/linear_system/i_preconditioner.h>
#include <gipc/utils/timer.h>
#include <string>
#include <vector>
#include <cmath>
#include <algorithm>

extern std::vector<double> g_audit_abd_P, g_audit_abd_M;
extern int g_audit_abd_nb;
namespace gipc
{
bool GlobalLinearSystem::build_linear_system()
{
    auto hessian_provider_count  = m_subsystems.size();
    auto gradient_provider_count = m_inner_subsystems.size();

    // right hand side can only be provided by both LinearSubsystem
    m_rhs_count_per_subsystem.resize(gradient_provider_count);
    m_rhs_offset_per_subsystem.resize(gradient_provider_count);

    for(auto& subsystem : m_subsystems)
        subsystem->report_subsystem_info();

    for(auto& gp : m_inner_subsystems)
    {
        auto i                       = gp->gid();
        m_rhs_count_per_subsystem[i] = gp->right_hand_side_dof();
    }

    std::exclusive_scan(m_rhs_count_per_subsystem.begin(),
                        m_rhs_count_per_subsystem.end(),
                        m_rhs_offset_per_subsystem.begin(),
                        0);

    for(auto& gp : m_inner_subsystems)
    {
        auto i = gp->gid();
        gp->dof_offset(m_rhs_offset_per_subsystem[i]);
    }

    auto total_rhs_count =
        m_rhs_offset_per_subsystem.back() + m_rhs_count_per_subsystem.back();


    if(gipc_global_triplet->global_triplet_offset == 0 || total_rhs_count == 0)
    {
        std::cout << "The global linear system is empty, skip *assembling, *solving and *solution distributing phase."
                  << std::endl;
        return false;
    }


    m_b.resize(total_rhs_count);
    m_x.resize(total_rhs_count);
    gipc_global_triplet->reshape(static_cast<int>(total_rhs_count / 3),
                                 static_cast<int>(total_rhs_count / 3));
    // PCG's initial guess must start finite; ::resize() leaves new elements
    // uninitialized and the IterativeSolver reads x on the very first spmv.
    CUDA_SAFE_CALL(cudaMemsetAsync(m_x.view().data(), 0,
                                   total_rhs_count * sizeof(Float),
                                   cudaStreamPerThread));

    // [P0-mem pre-grow → towel-strict root fix] grow the triplet storage before
    // the solve. The original [P0-mem] version used ensure_capacity_discard here
    // on the assumption that the buffer held "last iteration's dead triplets" —
    // WRONG: GIPC assembles the full triplet stream in computeGradientAndHessian
    // BEFORE solve_linear_system(), so this point sits AFTER assembly and the
    // buffer holds the live matrix. The discarding grow destroyed it the first
    // time 2*length crossed the current allocation (towel strict frame 26:
    // 2*168469=336938 > oldcap 336199 → matrix row/col replaced by stale pages,
    // all (0,0) → unique-key reduction collapses to 32 → SpMV reads garbage rows
    // like 105631 ≫ dof=961 → illegal address). Now grows PRESERVING [0:length)
    // with the same absolute
    // margin cap; the converter scratch [length:2length) needs no preservation.
    // Hash scratch stays discard-resized (update_hash_value/convert rewrite it).
    {
        auto*           gt     = gipc_global_triplet;
        const long long length = gt->global_triplet_offset;
        gt->ensure_capacity_preserve((size_t)length, (size_t)(2LL * length));
        if(gt->global_external_max_capcity < length)
        {
            long long hm = length * 3 / 10;
            long long hcap_bytes = 512ll * 1024 * 1024 / (long long)sizeof(uint64_t);
            if(hm > hcap_bytes) hm = hcap_bytes;
            gt->resize_collision_hash_size((size_t)(length + hm));
            gt->global_external_max_capcity = (int)(length + hm);
        }
    }

    auto rhs_view = m_b.view();

    for(auto& subsystem : m_subsystems)
        subsystem->do_assemble(rhs_view);

    static const bool s_no_precond_overlap = [] {
        const char* e = std::getenv("STIFF_NO_PRECOND_OVERLAP");
        return e && e[0] && e[0] != '0';
    }();
    const bool use_precond_overlap = !s_no_precond_overlap && !std::getenv("STIFF_AUDIT_ABDPRE")
                                  && !m_local_preconditioners.empty();
    bool side_stream_used = false;
    if(use_precond_overlap)
    {
        if(!m_precond_stream)
            CUDA_SAFE_CALL(cudaStreamCreateWithFlags(&m_precond_stream, cudaStreamNonBlocking));
        if(!m_precond_fork_ev)
            CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_precond_fork_ev, cudaEventDisableTiming));
        if(!m_precond_join_ev)
            CUDA_SAFE_CALL(cudaEventCreateWithFlags(&m_precond_join_ev, cudaEventDisableTiming));
    }

    int start_preconditioner_id = 0;
    if(m_local_preconditioners.size() && m_local_preconditioners[0]->preconditioner_id == 0)
    {
        if(use_precond_overlap)
        {
            m_local_preconditioners[0]->assemble_overlap(m_precond_stream, m_precond_fork_ev);
            side_stream_used = true;
        }
        else
        {
            m_local_preconditioners[0]->assemble();
        }
        start_preconditioner_id++;
    }
    if(use_precond_overlap && start_preconditioner_id < (int)m_local_preconditioners.size())
    {
        CUDA_SAFE_CALL(cudaEventRecord(m_precond_fork_ev, cudaStreamPerThread));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(m_precond_stream, m_precond_fork_ev, 0));
        for(int i = start_preconditioner_id; i < (int)m_local_preconditioners.size(); ++i)
        {
            if(m_local_preconditioners[i]->prepare_before_convert(m_precond_stream))
                side_stream_used = true;
        }
    }
    convert_new();
    if(side_stream_used)
    {
        CUDA_SAFE_CALL(cudaEventRecord(m_precond_join_ev, m_precond_stream));
        CUDA_SAFE_CALL(cudaStreamWaitEvent(cudaStreamPerThread, m_precond_join_ev, 0));
    }

    // [audit 2026-10-09] STIFF_AUDIT_ABDPRE=1: compare each ABD body's preconditioner block (before
    // inversion) with the same 12x12 diagonal block of the assembled matrix; print the difference
    // relative to the body's mass matrix (a difference equal to M means the mass is counted twice).
    if(getenv("STIFF_AUDIT_ABDPRE") && g_audit_abd_nb > 0)
    {
        static int prints = 0;
        if(prints < 12)
        {
            ++prints;
            const int nb = g_audit_abd_nb, nu = gipc_global_triplet->h_unique_key_number;
            std::vector<int>    hr(nu), hc(nu);
            std::vector<double> hv((size_t)nu * 9);
            CUDA_SAFE_CALL(cudaMemcpy(hr.data(), gipc_global_triplet->block_row_indices(), nu * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(hc.data(), gipc_global_triplet->block_col_indices(), nu * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_SAFE_CALL(cudaMemcpy(hv.data(), gipc_global_triplet->block_values(), (size_t)nu * 9 * sizeof(double), cudaMemcpyDeviceToHost));
            std::vector<double> T((size_t)nb * 144, 0.0);
            for(int t = 0; t < nu; ++t)
            {
                int r = hr[t], c = hc[t];
                if(r / 4 != c / 4 || r / 4 >= nb) continue;
                double* B = &T[(size_t)(r / 4) * 144];
                const double* H = &hv[(size_t)t * 9];   // Eigen column-major 3x3
                for(int a = 0; a < 3; ++a)
                    for(int b = 0; b < 3; ++b)
                    {
                        double h = H[b * 3 + a];
                        B[((r % 4) * 3 + a) * 12 + (c % 4) * 3 + b] += h;
                        if(r != c) B[((c % 4) * 3 + b) * 12 + (r % 4) * 3 + a] += h;
                    }
            }
            double worst_dm = 0.0, worst_d = 0.0, mean_dm = 0.0;
            for(int b = 0; b < nb; ++b)
            {
                double nm = 0, nd = 0, ndm = 0, na = 0;
                for(int q = 0; q < 144; ++q)
                {
                    // P and M are Eigen 12x12 column-major; T is row-major -> transpose index
                    int i = q / 12, j = q % 12;
                    double p = g_audit_abd_P[(size_t)b * 144 + j * 12 + i];
                    double m = g_audit_abd_M[(size_t)b * 144 + j * 12 + i];
                    double a = T[(size_t)b * 144 + q];
                    double d = p - a;
                    nm += m * m; nd += d * d; ndm += (d - m) * (d - m); na += a * a;
                }
                nm = std::sqrt(nm); nd = std::sqrt(nd); ndm = std::sqrt(ndm); na = std::sqrt(na);
                worst_d  = std::max(worst_d, nd / std::max(nm, 1e-300));
                worst_dm = std::max(worst_dm, ndm / std::max(nm, 1e-300));
                mean_dm += ndm / std::max(nm, 1e-300) / nb;
                if(prints <= 2)
                    printf("[audit-abdpre] body %2d: |A_bb| %.3e |M| %.3e | |P - A_bb|/|A_bb| %.3e | (P - A_bb) vs M: |(P-A)-M|/|M| %.3e, |(P-A)-M|/|A_bb| %.3e\n",
                           b, na, nm, nd / std::max(na, 1e-300), ndm / std::max(nm, 1e-300), ndm / std::max(na, 1e-300));
            }
            printf("[audit-abdpre] %d bodies: max |P - A_bb|/|M| %.3e; |(P - A_bb) - M|/|M| max %.3e mean %.3e\n",
                   nb, worst_d, worst_dm, mean_dm);
        }
    }

    if(m_global_preconditioner)
        m_global_preconditioner->do_assemble(*gipc_global_triplet);

    for(int i = start_preconditioner_id; i < m_local_preconditioners.size(); i++)
    {
        m_local_preconditioners[i]->assemble();
    }

    return true;
}

void GlobalLinearSystem::distribute_solution()
{
    auto x_view = std::as_const(m_x).view();

    for(auto& subsystem : m_inner_subsystems)
        subsystem->do_retrieve_solution(x_view);

    // All subsystem retrieval kernels and the subsequent GIPC line-search work
    // use the per-thread default stream (the project is compiled with
    // --default-stream=per-thread). Stream ordering is sufficient here; the
    // former wait_device() stalled every device stream once per Newton step.
}

DiagonalSubsystem& GlobalLinearSystem::_create_subsystem(U<DiagonalSubsystem>&& subsystem)
{
    auto ptr = subsystem.get();
    ptr->gid(m_inner_subsystems.size());
    m_inner_subsystems.push_back(ptr);  // push to gradient providers

    ptr->hid(m_subsystems.size());
    ptr->system(*this);
    m_subsystems.emplace_back(std::move(subsystem));  // push to hessian providers

    return *ptr;
}



IterativeSolver& GlobalLinearSystem::_create_solver(U<IterativeSolver>&& solver)
{
    m_solver = std::move(solver);
    m_solver->system(*this);
    return *m_solver;
}

GlobalLinearSystem::~GlobalLinearSystem()
{
    if(m_precond_join_ev) { cudaEventDestroy(m_precond_join_ev); m_precond_join_ev = nullptr; }
    if(m_precond_fork_ev) { cudaEventDestroy(m_precond_fork_ev); m_precond_fork_ev = nullptr; }
    if(m_precond_stream)  { cudaStreamDestroy(m_precond_stream); m_precond_stream  = nullptr; }
}

LocalPreconditioner& GlobalLinearSystem::_create_preconditioner(U<LocalPreconditioner>&& preconditioner)
{
    preconditioner->system(*this);
    return *m_local_preconditioners.emplace_back(std::move(preconditioner));
}

GlobalPreconditioner& GlobalLinearSystem::_create_preconditioner(U<GlobalPreconditioner>&& preconditioner)
{
    MUDA_ASSERT(m_global_preconditioner == nullptr, "Global preconditioner already exists.");
    preconditioner->system(*this);
    m_global_preconditioner = std::move(preconditioner);
    return *m_global_preconditioner;
}

// [multi-env S4] zero the RHS for masked-env DOFs. DOF i -> block i/3 -> group
// dof_to_group[i/3]; if that env is masked, b[i]=0. Makes masked envs produce 0
// in the PCG (block-diagonal after P1 -> no pollution of the shared alpha/beta).
__global__ void _s4_zero_masked_rhs(double* b, const int* active, const int* d2g,
                                    int n, int ng)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n) return;
    int g = d2g[i / 3];
    if(g >= 0 && g < ng && active[g] == 0) b[i] = 0.0;
}

// [live-prefix PCG] first index in the (row, col)-sorted unique triplets whose row >= key.
__global__ void _live_lower_bound(const int* rows, int n, int key, int* out)
{
    int lo = 0, hi = n;
    while(lo < hi)
    {
        int mid = lo + (hi - lo) / 2;
        if(rows[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    *out = lo;
}

// [live-prefix PCG] verification: count unique blocks that couple a live block to a
// dead one with any nonzero entry, and dead RHS entries that are nonzero.
__global__ void _live_coupling_check(const Eigen::Matrix3d* vals, const int* rows, const int* cols,
                                     int n_trip, int live_blocks, const double* b, int n_full,
                                     int n_live, unsigned long long* out)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if(t < n_trip)
    {
        int  i = rows[t], j = cols[t];
        bool li = i < live_blocks, lj = j < live_blocks;
        if(li != lj)
        {
            const double* m = vals[t].data();
            bool nz = false;
            for(int q = 0; q < 9; ++q) nz |= (m[q] != 0.0);
            if(nz) atomicAdd(&out[0], 1ull);
            atomicAdd(&out[1], 1ull);
        }
    }
    int d = n_live + t;
    if(d < n_full && b[d] != 0.0) atomicAdd(&out[2], 1ull);
}

SizeT GlobalLinearSystem::live_prefix_for_solve(SizeT n_full)
{
    static int s_env = -1;
    if(s_env < 0)
    {
        const char* e = getenv("STIFF_PCG_LIVE");
        s_env = e ? atoi(e) : 1;
    }
    const SizeT n = m_live_dof_request;
    if(!s_env || n == 0 || n >= n_full || (n % 3) != 0)
        return 0;
    if(m_s4_active)  // multi-env masked path keeps the full-length solve
        return 0;
    if(getenv("STIFF_SEGMENTED_PCG") && m_s4_dof_to_group && m_s4_ng > 0)
        return 0;  // seg_pcg: not prefix-aware
    if(!m_global_preconditioner || !m_global_preconditioner->prefix_capable())
        return 0;
    for(auto& p : m_local_preconditioners)
    {
        const SizeT off = (SizeT)p->m_subsystem->dof_offset()[0];
        const SizeT cnt = p->m_subsystem->right_hand_side_dof();
        if(off + cnt > n)
            return 0;
    }
    return n;
}

void GlobalLinearSystem::begin_live_solve(SizeT n_live)
{
    const int live_blocks = (int)(n_live / 3);
    const int n_trip      = gipc_global_triplet->h_unique_key_number;
    static int* d_lb      = nullptr;
    if(!d_lb)
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_lb, sizeof(int)));
    _live_lower_bound<<<1, 1>>>(gipc_global_triplet->block_row_indices(), n_trip, live_blocks, d_lb);
    int cut = n_trip;
    CUDA_SAFE_CALL(cudaMemcpy(&cut, d_lb, sizeof(int), cudaMemcpyDeviceToHost));
    // Round up to a whole warp: the SpMV's warp-segmented row reduce then sees exactly
    // the lanes of the full-length launch for every live row (lanes past the cut hold
    // dead rows, which the kernel reduces but never deposits).
    long long cut32 = ((long long)cut + 31) / 32 * 32;
    if(cut32 > n_trip) cut32 = n_trip;
    m_spmv_triplets    = (int)cut32;
    m_spmv_live_blocks = live_blocks;
    m_solver->m_live_n = n_live;
    static const bool fulldot = getenv("STIFF_PCG_LIVE_FULLDOT") != nullptr;
    m_solver->m_dot_n = fulldot ? m_b.size() : 0;
}

void GlobalLinearSystem::end_live_solve()
{
    m_spmv_triplets    = -1;
    m_spmv_live_blocks = 0;
    m_solver->m_live_n = 0;
    m_solver->m_dot_n  = 0;
}

// STIFF_PCG_LIVE_VERIFY=1: solve every system full-length AND on the live prefix and
// compare (=2 adds a second full-length solve: the run-to-run noise floor). Keeps the
// live-prefix result, so the run follows the optimized trajectory.
SizeT GlobalLinearSystem::verify_live_solve(SizeT n_live, SizeT n_full)
{
    const int live_blocks = (int)(n_live / 3);
    // structural check: no nonzero block may couple a live and a dead block
    static unsigned long long* d_cnt = nullptr;
    if(!d_cnt)
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_cnt, 3 * sizeof(unsigned long long)));
    CUDA_SAFE_CALL(cudaMemset(d_cnt, 0, 3 * sizeof(unsigned long long)));
    {
        int n_trip = gipc_global_triplet->h_unique_key_number;
        int n_dead = (int)(n_full - n_live);
        int n      = std::max(n_trip, n_dead);
        _live_coupling_check<<<(n + 255) / 256, 256>>>(gipc_global_triplet->block_values(),
                                                       gipc_global_triplet->block_row_indices(),
                                                       gipc_global_triplet->block_col_indices(),
                                                       n_trip, live_blocks, m_b.view().data(),
                                                       (int)n_full, (int)n_live, d_cnt);
    }
    unsigned long long cnt[3] = {0, 0, 0};
    CUDA_SAFE_CALL(cudaMemcpy(cnt, d_cnt, sizeof(cnt), cudaMemcpyDeviceToHost));

    static int verify = atoi(getenv("STIFF_PCG_LIVE_VERIFY"));
    auto fetch = [&](std::vector<double>& h)
    {
        h.resize(n_full);
        CUDA_SAFE_CALL(cudaMemcpy(h.data(), m_x.view().data(), n_full * sizeof(double),
                                  cudaMemcpyDeviceToHost));
    };
    std::vector<double> xa, xb, xc;
    SizeT ka = m_solver->solve(m_x, m_b);
    fetch(xa);
    SizeT kb = 0;
    if(verify >= 2)
    {
        kb = m_solver->solve(m_x, m_b);
        fetch(xb);
    }
    begin_live_solve(n_live);
    SizeT kc = m_solver->solve(m_x, m_b);
    end_live_solve();
    fetch(xc);

    auto cmp = [&](const std::vector<double>& u, const std::vector<double>& v,
                   double& maxabs, long long& ndiff)
    {
        maxabs = 0.0;
        ndiff  = 0;
        for(SizeT q = 0; q < n_full; ++q)
            if(u[q] != v[q])
            {
                ++ndiff;
                maxabs = std::max(maxabs, std::fabs(u[q] - v[q]));
            }
    };
    double    xmax = 0.0;
    long long tail_nz = 0;
    for(SizeT q = 0; q < n_full; ++q)
    {
        xmax = std::max(xmax, std::fabs(xa[q]));
        if(q >= n_live && xa[q] != 0.0) ++tail_nz;
    }
    double    d_ac = 0.0, d_ab = 0.0;
    long long n_ac = 0, n_ab = 0;
    cmp(xa, xc, d_ac, n_ac);
    if(verify >= 2) cmp(xa, xb, d_ab, n_ab);
    static int call = 0;
    char kb_s[32] = "", ab_s[96] = "";
    if(verify >= 2)
    {
        snprintf(kb_s, sizeof(kb_s), " / %zu", (size_t)kb);
        snprintf(ab_s, sizeof(ab_s), " | full-vs-full: %lld differ, max %.3e (rel %.3e)", n_ab, d_ab,
                 xmax > 0 ? d_ab / xmax : 0.0);
    }
    printf("[live-verify] #%d dof %zu live %zu (%.1f%%) iters full %zu%s live %zu | "
           "full-vs-live: %lld differ, max %.3e (rel %.3e)%s | full tail nonzero %lld | "
           "live/dead coupling blocks %llu (nonzero %llu) | dead rhs nonzero %llu\n",
           call++, (size_t)n_full, (size_t)n_live, 100.0 * n_live / n_full, (size_t)ka, kb_s,
           (size_t)kc, n_ac, d_ac, xmax > 0 ? d_ac / xmax : 0.0, ab_s, tail_nz, cnt[1], cnt[0],
           cnt[2]);
    return kc;
}

}  // namespace gipc
// [audit 2026-10-09] PCG phase split (STIFF_PCG_SPLIT=1; synchronising event timers, per frame,
// reset and printed by GIPC::solve_subIP under STIFF_AUDIT_STATS).
double    g_pcg_build_ms = 0.0, g_pcg_solve_ms = 0.0, g_pcg_setup_ms = 0.0, g_pcg_iter_ms = 0.0;
long long g_pcg_solves = 0;
namespace gipc
{
static bool pcg_split_on() { static const bool on = getenv("STIFF_PCG_SPLIT") != nullptr; return on; }

// [v0.9.5] Multi-block SMEM scatter for large raw triplet counts onto small dense matrix (n <= 48).
static __global__ void _scatter_small_dense_A_k(double* __restrict__                d_A,
                                                const Eigen::Matrix3d* __restrict__ vals,
                                                const int* __restrict__             rows,
                                                const int* __restrict__             cols,
                                                int                                 n_raw,
                                                int                                 n)
{
    extern __shared__ double sA[];
    const int nn  = n * n;
    const int nb  = n / 3;
    const int tid = threadIdx.x;
    for(int k = tid; k < nn; k += blockDim.x)
        sA[k] = 0.0;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for(int t = blockIdx.x * blockDim.x + tid; t < n_raw; t += stride)
    {
        const int rb = rows[t];
        const int cb = cols[t];
        if(rb < 0 || cb < 0 || rb >= nb || cb >= nb)
            continue;
        const Eigen::Matrix3d M  = vals[t];
        const int             r0 = rb * 3;
        const int             c0 = cb * 3;
#pragma unroll
        for(int a = 0; a < 3; ++a)
        {
#pragma unroll
            for(int b = 0; b < 3; ++b)
            {
                const double v = M(a, b);
                if(v != 0.0)
                {
                    atomicAdd(&sA[(r0 + a) * n + (c0 + b)], v);
                    if(rb != cb)
                        atomicAdd(&sA[(c0 + b) * n + (r0 + a)], v);
                }
            }
        }
    }
    __syncthreads();
    for(int k = tid; k < nn; k += blockDim.x)
    {
        const double v = sA[k];
        if(v != 0.0)
            atomicAdd(&d_A[k], v);
    }
}

// [v0.9.5] Direct single-block right-looking parallel dense Cholesky solver for small SPD
// linear systems (n <= 48 DOFs, e.g., 1..4 pure-ABD bodies such as E01/E02/E05..E07).
// When d_pre_A != nullptr, consumes and clears the pre-scattered dense matrix; otherwise
// accumulates raw upper-triangular 3x3 triplets directly in SMEM. Computes exact FP64
// Cholesky A = L L^T with cached inverse diagonals and parallel right-looking forward/back
// substitution (~4-6 us), falling back in-kernel to Jacobi-PCG if any pivot <= 1e-30.
static __global__ void _solve_small_direct_cholesky_k(double* __restrict__                x_out,
                                                      const double* __restrict__          b_in,
                                                      double* __restrict__                d_pre_A,
                                                      const Eigen::Matrix3d* __restrict__ vals,
                                                      const int* __restrict__             rows,
                                                      const int* __restrict__             cols,
                                                      int                                 n_raw,
                                                      int                                 n)
{
    constexpr int MAX_N = 48;
    __shared__ double sA[MAX_N * MAX_N];
    __shared__ double sL[MAX_N * MAX_N];
    __shared__ double sInvDiag[MAX_N];
    __shared__ double sb[MAX_N];
    __shared__ double sy[MAX_N];
    __shared__ double sx[MAX_N];
    __shared__ int    s_chol_ok;

    const int tid = threadIdx.x;
    const int nn  = n * n;
    const int nb  = n / 3;
    const int U   = nb * (nb + 1) / 2;

    if(tid < n)
    {
        sb[tid] = b_in[tid];
        sx[tid] = 0.0;
    }

    // Fast path: canonical unique upper-triangular 3x3 triplets from _fuse_small_abd_hessian_k
    // (verified in-kernel via __syncthreads_and -> ZERO SMEM atomicAdd, ZERO symmetrization pass!).
    bool used_canonical = false;
    if(!d_pre_A && n_raw == U)
    {
        bool match = true;
        for(int u = tid; u < U; u += blockDim.x)
        {
            int rb = 0, rem = u;
            while(rem >= nb - rb) { rem -= (nb - rb); ++rb; }
            const int cb = rb + rem;
            if(rows[u] != rb || cols[u] != cb)
                match = false;
        }
        if(__syncthreads_and(match))
        {
            used_canonical = true;
            for(int u = tid; u < U; u += blockDim.x)
            {
                const int             rb = rows[u];
                const int             cb = cols[u];
                const Eigen::Matrix3d M  = vals[u];
                const int             r0 = rb * 3;
                const int             c0 = cb * 3;
                if(rb == cb)
                {
#pragma unroll
                    for(int a = 0; a < 3; ++a)
                    {
                        sL[(r0 + a) * n + (r0 + a)] = M(a, a);
                        sA[(r0 + a) * n + (r0 + a)] = M(a, a);
#pragma unroll
                        for(int b = a + 1; b < 3; ++b)
                        {
                            const double sym = 0.5 * (M(a, b) + M(b, a));
                            sL[(r0 + a) * n + (r0 + b)] = sym;
                            sL[(r0 + b) * n + (r0 + a)] = sym;
                            sA[(r0 + a) * n + (r0 + b)] = sym;
                            sA[(r0 + b) * n + (r0 + a)] = sym;
                        }
                    }
                }
                else
                {
#pragma unroll
                    for(int a = 0; a < 3; ++a)
                    {
#pragma unroll
                        for(int b = 0; b < 3; ++b)
                        {
                            const double v = M(a, b);
                            sL[(r0 + a) * n + (c0 + b)] = v;
                            sL[(c0 + b) * n + (r0 + a)] = v;
                            sA[(r0 + a) * n + (c0 + b)] = v;
                            sA[(c0 + b) * n + (r0 + a)] = v;
                        }
                    }
                }
            }
            if(tid == 0)
                s_chol_ok = 1;
            __syncthreads();
        }
    }

    if(!used_canonical)
    {
        if(d_pre_A)
        {
            for(int idx = tid; idx < nn; idx += blockDim.x)
            {
                sA[idx]      = d_pre_A[idx];
                d_pre_A[idx] = 0.0;
            }
        }
        else
        {
            for(int idx = tid; idx < nn; idx += blockDim.x)
                sA[idx] = 0.0;
        }
        __syncthreads();

        if(!d_pre_A)
        {
            for(int t = tid; t < n_raw; t += blockDim.x)
            {
                const int rb = rows[t];
                const int cb = cols[t];
                if(rb < 0 || cb < 0 || rb >= nb || cb >= nb)
                    continue;
                const Eigen::Matrix3d M  = vals[t];
                const int             r0 = rb * 3;
                const int             c0 = cb * 3;
#pragma unroll
                for(int a = 0; a < 3; ++a)
                {
#pragma unroll
                    for(int b = 0; b < 3; ++b)
                    {
                        const double v = M(a, b);
                        if(v != 0.0)
                        {
                            atomicAdd(&sA[(r0 + a) * n + (c0 + b)], v);
                            if(rb != cb)
                                atomicAdd(&sA[(c0 + b) * n + (r0 + a)], v);
                        }
                    }
                }
            }
            __syncthreads();
        }

        // Symmetrize diagonal 3x3 blocks (defensive against 1-ULP asymmetry) and copy to sL.
        for(int idx = tid; idx < nn; idx += blockDim.x)
        {
            const int    r   = idx / n;
            const int    c   = idx - r * n;
            const double sym = 0.5 * (sA[idx] + sA[c * n + r]);
            sL[idx]          = sym;
        }
        __syncthreads();
        for(int idx = tid; idx < nn; idx += blockDim.x)
            sA[idx] = sL[idx];
        if(tid == 0)
            s_chol_ok = 1;
        __syncthreads();
    }

    // Parallel right-looking in-SMEM Cholesky factorization: A = L L^T (lower triangle of sL).
    for(int k = 0; k < n; ++k)
    {
        if(tid == 0)
        {
            const double d = sL[k * n + k];
            if(!isfinite(d) || d <= 1e-30)
            {
                s_chol_ok = 0;
            }
            else
            {
                const double lkk = sqrt(d);
                sL[k * n + k]    = lkk;
                sInvDiag[k]      = 1.0 / lkk;
            }
        }
        __syncthreads();
        if(!s_chol_ok)
            break;
        const double inv_lkk = sInvDiag[k];
        for(int i = k + 1 + tid; i < n; i += blockDim.x)
            sL[i * n + k] *= inv_lkk;
        __syncthreads();

        const int m = n - 1 - k;
        const int mm = m * m;
        for(int idx = tid; idx < mm; idx += blockDim.x)
        {
            const int di = idx / m;
            const int dj = idx - di * m;
            if(dj <= di)
            {
                const int i = k + 1 + di;
                const int j = k + 1 + dj;
                sL[i * n + j] -= sL[i * n + k] * sL[j * n + k];
            }
        }
        __syncthreads();
    }

    if(s_chol_ok)
    {
        // Parallel right-looking forward substitution L y = b (zero FP64 divisions!).
        if(tid < n)
            sy[tid] = sb[tid];
        __syncthreads();
        for(int k = 0; k < n; ++k)
        {
            const double yk = sy[k] * sInvDiag[k];
            if(tid == 0)
                sy[k] = yk;
            for(int i = k + 1 + tid; i < n; i += blockDim.x)
                sy[i] -= sL[i * n + k] * yk;
            __syncthreads();
        }
        // Parallel right-looking back substitution L^T x = y (zero FP64 divisions!).
        if(tid < n)
            sx[tid] = sy[tid];
        __syncthreads();
        for(int k = n - 1; k >= 0; --k)
        {
            const double xk = sx[k] * sInvDiag[k];
            if(tid == 0)
                sx[k] = xk;
            for(int i = tid; i < k; i += blockDim.x)
                sx[i] -= sL[k * n + i] * xk;
            __syncthreads();
        }
    }
    else
    {
        // Safety fallback for semi-definite/singular small systems: in-SMEM Jacobi-PCG on sA.
        __shared__ double sr[MAX_N];
        __shared__ double sp[MAX_N];
        __shared__ double sAp[MAX_N];
        __shared__ double sDinv[MAX_N];
        if(tid < n)
        {
            const double diag = sA[tid * n + tid];
            sDinv[tid] = (isfinite(diag) && fabs(diag) > 1e-30) ? (1.0 / diag) : 0.0;
            sr[tid]    = sb[tid];
            sp[tid]    = sr[tid] * sDinv[tid];
            sx[tid]    = 0.0;
        }
        __syncthreads();
        if(tid == 0)
        {
            double rz0 = 0.0;
            for(int i = 0; i < n; ++i) rz0 += sr[i] * sp[i];
            double rz = rz0;
            if(isfinite(rz0) && fabs(rz0) > 0.0)
            {
                const double tol = 1e-10 * fabs(rz0);
                for(int it = 0; it < 96; ++it)
                {
                    double pAp = 0.0;
                    for(int i = 0; i < n; ++i)
                    {
                        double acc = 0.0;
                        for(int j = 0; j < n; ++j)
                            acc += sA[i * n + j] * sp[j];
                        sAp[i] = acc;
                        pAp += sp[i] * acc;
                    }
                    if(!isfinite(pAp) || pAp <= 0.0)
                        break;
                    const double alpha = rz / pAp;
                    double rz_new = 0.0;
                    for(int i = 0; i < n; ++i)
                    {
                        sx[i] += alpha * sp[i];
                        sr[i] -= alpha * sAp[i];
                        const double zi = sr[i] * sDinv[i];
                        sy[i] = zi;
                        rz_new += sr[i] * zi;
                    }
                    if(!isfinite(rz_new) || fabs(rz_new) <= tol || rz == 0.0)
                        break;
                    const double beta = rz_new / rz;
                    rz = rz_new;
                    for(int i = 0; i < n; ++i)
                        sp[i] = sy[i] + beta * sp[i];
                }
            }
        }
        __syncthreads();
    }

    if(tid < n)
        x_out[tid] = sx[tid];
}

bool GlobalLinearSystem::try_solve_small_direct_cholesky(SizeT& out_iter)
{
    static const bool s_disabled = [] {
        const char* e = std::getenv("STIFF_NO_SMALL_DIRECT_CHOL");
        return (e && e[0] && e[0] != '0')
            || std::getenv("STIFF_SPMV_DET") != nullptr
            || std::getenv("STIFF_DIAG_BINNED_GRAD") != nullptr
            || std::getenv("STIFF_AUDIT_ABDPRE") != nullptr
            || std::getenv("STIFF_PCG_SPLIT") != nullptr
            || std::getenv("STIFF_KSUM") != nullptr;
    }();
    if(s_disabled || m_s4_active || m_live_dof_request > 0 || !gipc_global_triplet)
        return false;
    const int n_raw = gipc_global_triplet->global_triplet_offset;
    if(n_raw <= 0)
        return false;

    auto gradient_provider_count = m_inner_subsystems.size();
    if(gradient_provider_count == 0)
        return false;
    m_rhs_count_per_subsystem.resize(gradient_provider_count);
    m_rhs_offset_per_subsystem.resize(gradient_provider_count);
    for(auto& subsystem : m_subsystems)
        subsystem->report_subsystem_info();
    for(auto& gp : m_inner_subsystems)
    {
        auto i                       = gp->gid();
        m_rhs_count_per_subsystem[i] = gp->right_hand_side_dof();
    }
    std::exclusive_scan(m_rhs_count_per_subsystem.begin(),
                        m_rhs_count_per_subsystem.end(),
                        m_rhs_offset_per_subsystem.begin(),
                        0);
    for(auto& gp : m_inner_subsystems)
    {
        auto i = gp->gid();
        gp->dof_offset(m_rhs_offset_per_subsystem[i]);
    }
    const SizeT total_rhs_count =
        m_rhs_offset_per_subsystem.back() + m_rhs_count_per_subsystem.back();
    if(total_rhs_count < 12 || total_rhs_count > 48 || (total_rhs_count % 3) != 0)
        return false;

    m_b.resize(total_rhs_count);
    m_x.resize(total_rhs_count);
    auto rhs_view = m_b.view();
    for(auto& subsystem : m_subsystems)
        subsystem->do_assemble(rhs_view);

    SizeT prev_pending = flush_pending_iters();
    const int n_dof = static_cast<int>(total_rhs_count);
    double*   pre_A = nullptr;
    if(n_raw > 256)
    {
        if(m_small_dense_A.size() < 48 * 48)
        {
            m_small_dense_A.resize(48 * 48);
            CUDA_SAFE_CALL(cudaMemsetAsync(
                m_small_dense_A.data(), 0, 48 * 48 * sizeof(double), cudaStreamPerThread));
        }
        const int sbn = std::min(32, (n_raw + 255) / 256);
        _scatter_small_dense_A_k<<<sbn, 256, (size_t)n_dof * n_dof * sizeof(double), cudaStreamPerThread>>>(
            m_small_dense_A.data(),
            gipc_global_triplet->block_values(),
            gipc_global_triplet->block_row_indices(),
            gipc_global_triplet->block_col_indices(),
            n_raw,
            n_dof);
        pre_A = m_small_dense_A.data();
    }
    _solve_small_direct_cholesky_k<<<1, 128, 0, cudaStreamPerThread>>>(
        m_x.view().data(),
        m_b.view().data(),
        pre_A,
        gipc_global_triplet->block_values(),
        gipc_global_triplet->block_row_indices(),
        gipc_global_triplet->block_col_indices(),
        n_raw,
        n_dof);
    distribute_solution();
    out_iter = prev_pending + 1;
    return true;
}

gipc::SizeT GlobalLinearSystem::solve_linear_system()
{
    SizeT chol_iter = 0;
    if(try_solve_small_direct_cholesky(chol_iter))
        return chol_iter;

    cudaEvent_t sp_a = nullptr, sp_b = nullptr, sp_c = nullptr;
    if(pcg_split_on())
    {
        cudaEventCreate(&sp_a); cudaEventCreate(&sp_b); cudaEventCreate(&sp_c);
        cudaEventRecord(sp_a, cudaStreamPerThread);
    }
    bool success = build_linear_system();
    if(sp_a) cudaEventRecord(sp_b, cudaStreamPerThread);
    if(!success)
    {
        if(sp_a) { cudaEventDestroy(sp_a); cudaEventDestroy(sp_b); cudaEventDestroy(sp_c); }
        return 0;
    }
    MUDA_ASSERT(m_solver, "Solver is null, call create_solver() to setup a solver.");
    // [S4] RHS-zero for masked envs (correctness of per-env masking)
    if(m_s4_active && m_s4_dof_to_group && m_b.size() > 0)
    {
        int n = (int)m_b.size(), bs = 256, gn = (n + bs - 1) / bs;
        _s4_zero_masked_rhs<<<gn, bs>>>(m_b.view().data(), m_s4_active,
                                        m_s4_dof_to_group, n, m_s4_ng);
    }
    const SizeT n_full = m_b.size();
    const SizeT n_live = live_prefix_for_solve(n_full);
    // [v0.9.3] Enable graph-invariant device-count SpMV on fast single-world solves
    static const bool s_no_devcount = (std::getenv("STIFF_NO_SPMV_DEVCOUNT") != nullptr)
                                   || (std::getenv("STIFF_SPMV_DET") != nullptr);
    const bool use_devcount = !s_no_devcount && !n_live && !m_s4_active && gipc_global_triplet != nullptr;
    m_spmv.enable_dev_count(use_devcount);
    if(use_devcount)
    {
        if(gipc_global_triplet->m_dev_bcoo_counts_valid && gipc_global_triplet->d_unique_key_number)
            m_spmv.set_dev_triplet_count_ptr(gipc_global_triplet->d_unique_key_number,
                                             gipc_global_triplet->m_raw_triplet_length);
        else
            m_spmv.set_dev_triplet_count(gipc_global_triplet->h_unique_key_number);
    }
    SizeT       iter   = 0;
    if(n_live && getenv("STIFF_PCG_LIVE_VERIFY"))
    {
        // the verification keeps the live-prefix result; its iteration count is
        // the one reported (printed alongside the full-length count)
        iter = verify_live_solve(n_live, n_full);
    }
    else if(n_live)
    {
        begin_live_solve(n_live);
        iter = m_solver->solve(m_x, m_b);
        end_live_solve();
    }
    else
        iter = m_solver->solve(m_x, m_b);
    if(sp_a)
    {
        cudaEventRecord(sp_c, cudaStreamPerThread);
        cudaEventSynchronize(sp_c);
        float ab = 0, bc = 0;
        cudaEventElapsedTime(&ab, sp_a, sp_b);
        cudaEventElapsedTime(&bc, sp_b, sp_c);
        g_pcg_build_ms += ab;
        g_pcg_solve_ms += bc;
        g_pcg_solves += 1;
        cudaEventDestroy(sp_a); cudaEventDestroy(sp_b); cudaEventDestroy(sp_c);
    }
    distribute_solution();
    return iter;
}

bool GlobalLinearSystem::try_get_small_abd_pcg(SizeT                   total_dofs,
                                               const Eigen::Matrix3d*& vals,
                                               const int*&             rows,
                                               const int*&             cols,
                                               int&                    n_trip,
                                               const int*&             d_n_trip,
                                               const Matrix12x12*&     inv_diag,
                                               const double*&          coupled_inv) const
{
    d_n_trip = nullptr;
    if(m_s4_active || m_spmv_live_blocks > 0 || !gipc_global_triplet)
        return false;
    if(total_dofs < 12 || total_dofs > 288)
        return false;
    bool found = false;
    for(const auto& p : m_local_preconditioners)
    {
        int n_bodies = 0;
        if(p->get_small_abd_ptrs(n_bodies, inv_diag, coupled_inv)
           && (SizeT)n_bodies * 12 == total_dofs
           && p->m_subsystem->dof_offset()[0] == 0)
        {
            found = true;
            break;
        }
    }
    if(!found)
        return false;
    vals = gipc_global_triplet->block_values();
    rows = gipc_global_triplet->block_row_indices();
    cols = gipc_global_triplet->block_col_indices();
    if(gipc_global_triplet->m_dev_bcoo_counts_valid && gipc_global_triplet->d_unique_key_number)
    {
        d_n_trip = gipc_global_triplet->d_unique_key_number;
        n_trip   = gipc_global_triplet->m_raw_triplet_length;
    }
    else
    {
        n_trip = (m_spmv_triplets >= 0) ? m_spmv_triplets : gipc_global_triplet->h_unique_key_number;
    }
    return n_trip > 0 && n_trip <= 1536;
}

bool GlobalLinearSystem::try_get_coop_pcg(SizeT total_dofs, CoopPcgDesc& out) const
{
    out = CoopPcgDesc{};
    if(m_s4_active || m_spmv_live_blocks > 0 || !gipc_global_triplet || total_dofs < 12 || (total_dofs % 3) != 0)
        return false;
    out.total_dofs = (int)total_dofs;
    out.vals       = gipc_global_triplet->block_values();
    out.rows       = gipc_global_triplet->block_row_indices();
    out.cols       = gipc_global_triplet->block_col_indices();
    if(gipc_global_triplet->m_dev_bcoo_counts_valid && gipc_global_triplet->d_unique_key_number)
    {
        out.d_n_trip     = gipc_global_triplet->d_unique_key_number;
        out.n_trip_bound = gipc_global_triplet->m_raw_triplet_length;
        out.n_trip       = out.n_trip_bound;
    }
    else
    {
        out.n_trip       = (m_spmv_triplets >= 0) ? m_spmv_triplets : gipc_global_triplet->h_unique_key_number;
        out.n_trip_bound = out.n_trip;
    }
    if(!out.vals || !out.rows || !out.cols || out.n_trip <= 0)
        return false;

    SizeT local_covered = 0;
    for(const auto& p : m_local_preconditioners)
    {
        if(!p || !p->m_subsystem)
            continue;
        const SizeT sub_dofs = p->m_subsystem->right_hand_side_dof();
        if(sub_dofs == 0)
            continue;
        int n_bodies = 0;
        const Matrix12x12* invd = nullptr;
        const double*      cinv = nullptr;
        if(p->get_small_abd_ptrs(n_bodies, invd, cinv))
        {
            if(out.abd_bodies > 0 || (SizeT)n_bodies * 12 != sub_dofs)
                return false;
            out.abd_dof_offset  = (int)p->m_subsystem->dof_offset()[0];
            out.abd_bodies      = n_bodies;
            out.abd_inv_diag    = invd;
            out.abd_coupled_inv = cinv;
            local_covered += sub_dofs;
        }
        else if(p->get_mas_coop_ptrs(out))
        {
            if((SizeT)out.mas_total_nodes * 3 != sub_dofs)
                return false;
            local_covered += sub_dofs;
        }
        else
        {
            return false;
        }
    }

    if(local_covered < total_dofs)
    {
        if(!m_global_preconditioner
           || !m_global_preconditioner->get_diag3_ptrs(out.diag_inv3, out.diag_blocks)
           || (SizeT)out.diag_blocks * 3 < total_dofs)
            return false;
        out.has_diag_tail = true;
    }
    return true;
}

gipc::SizeT GlobalLinearSystem::flush_pending_iters()
{
    return m_solver ? m_solver->flush_pending_iters() : 0;
}

Json GlobalLinearSystem::as_json() const
{
    Json j;
    j["solver"]     = typeid(*m_solver).name();
    j["subsystems"] = Json::array();
    for(auto& s : m_subsystems)
    {
        j["subsystems"].push_back(s->as_json());
    }
    j["preconditioners"] = Json::array();
    for(auto& p : m_local_preconditioners)
    {
        j["preconditioners"].push_back(p->as_json());
    }
    return j;
}

bool GlobalLinearSystem::local_preconditioners_cover_all(SizeT total_dofs) const
{
    if(m_global_preconditioner)
        return false;
    SizeT covered = 0;
    for(const auto& p : m_local_preconditioners)
    {
        const SizeT off = static_cast<SizeT>(p->m_subsystem->dof_offset()[0]);
        const SizeT cnt = p->m_subsystem->right_hand_side_dof();
        if(off != covered)
            return false;
        covered += cnt;
    }
    return covered == total_dofs;
}

bool GlobalLinearSystem::can_arm_precond_scalar_dot(SizeT total_dofs) const
{
    if(m_global_preconditioner)
    {
        if(!m_global_preconditioner->scalar_dot_capable())
            return false;
        for(const auto& p : m_local_preconditioners)
            if(!p->scalar_dot_capable())
                return false;
        return true;
    }
    if(!local_preconditioners_cover_all(total_dofs))
        return false;
    for(const auto& p : m_local_preconditioners)
        if(!p->scalar_dot_capable())
            return false;
    return true;
}

bool GlobalLinearSystem::arm_precond_scalar_dot(double* partials, SizeT total_dofs)
{
    if(!can_arm_precond_scalar_dot(total_dofs))
        return false;
    if(m_global_preconditioner)
    {
        m_global_preconditioner->arm_scalar_dot(partials, false);
        for(auto& p : m_local_preconditioners)
            p->arm_scalar_dot(partials, true);
        return true;
    }
    for(auto& p : m_local_preconditioners)
        p->arm_scalar_dot(partials, false);
    return true;
}

uint64_t GlobalLinearSystem::pcg_graph_signature() const
{
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    if(gipc_global_triplet)
    {
        const int n_trip = (m_spmv_triplets >= 0) ? m_spmv_triplets
                                                  : gipc_global_triplet->h_unique_key_number;
        mix((uint64_t)(uintptr_t)gipc_global_triplet->block_values());
        mix((uint64_t)(uintptr_t)gipc_global_triplet->block_row_indices());
        mix((uint64_t)(uintptr_t)gipc_global_triplet->block_col_indices());
        if(!m_spmv.dev_count_enabled())
            mix((uint64_t)n_trip);
        else
            mix(0x504d56444556434eULL ^ (uint64_t)m_spmv.fixed_grid());
    }
    mix((uint64_t)m_spmv_live_blocks);
    mix((uint64_t)(uintptr_t)m_s4_active);
    mix((uint64_t)(uintptr_t)m_s4_dof_to_group);
    mix((uint64_t)m_s4_ng);
    mix(m_global_preconditioner ? m_global_preconditioner->graph_hash() : 0ULL);
    for(const auto& p : m_local_preconditioners)
        mix(p->graph_hash());
    return h;
}

void GlobalLinearSystem::apply_preconditioner(muda::DenseVectorView<Float>  z,
                                              muda::CDenseVectorView<Float> r)
{
    // first apply global preconditioner
    if(m_global_preconditioner)
        m_global_preconditioner->do_apply(r, z);
    else if(!local_preconditioners_cover_all(r.size()))  // if no global preconditioner and locals don't partition r, use identity
    {
        // BufferView::copy_from() creates a temporary BufferLaunch and calls
        // wait(), which is illegal during CUDA Graph capture. Keep the identity
        // stage ordered on the project's per-thread default stream without a
        // host synchronization point.
        MUDA_ASSERT(z.size() == r.size(),
                    "Identity preconditioner input/output size mismatch.");
        CUDA_SAFE_CALL(cudaMemcpyAsync(z.data(),
                                       r.data(),
                                       r.size() * sizeof(Float),
                                       cudaMemcpyDeviceToDevice,
                                       cudaStreamPerThread));
    }

    // then apply local preconditioners
    // it's user's choice to rewrite or reuse the global preconditioner
    for(auto& p : m_local_preconditioners)
        p->do_apply(r, z);
}



void GlobalLinearSystem::convert_new()
{
    // [P1-dyn / 9c2da9c] safety net for the dynamic (non-hybrid) triplet buffer:
    // ensure it holds the converter's [length:2*length) scratch/output region and the
    // hash scratch holds `length`. length here is EXACT (= assembled
    // global_triplet_offset), so this guarantees the converter never overflows.
    // [audit lens-A fix] guarded preserve API instead of the bare
    // resize+reserve pair: on a growth where length itself already exceeded
    // the capacity, resize_triplets() would have silently DESTROYED the live
    // matrix (free->malloc) — reachable in hybrid mode, which skips the
    // [P1-dyn] frame-start bound grow. The guarded call throws loudly instead.
    // No-op when the buffer is already large -> byte-for-byte unchanged.
    {
        auto*           gt     = gipc_global_triplet;
        const long long length = gt->global_triplet_offset;
        if(length >= 1)
        {
            gt->ensure_capacity_preserve((size_t)length, (size_t)(2LL * length));
            if(gt->global_external_max_capcity < length)
            {
                gt->resize_collision_hash_size((size_t)((long long)length * 13 / 10));
                gt->global_external_max_capcity = (int)((long long)length * 13 / 10);
            }
        }
    }
    static const bool s_no_dev_bcoo = [] {
        const char* e = std::getenv("STIFF_NO_DEV_BCOO_SYNC");
        return (e && e[0] && e[0] != '0')
            || std::getenv("STIFF_SPMV_DET") != nullptr
            || std::getenv("STIFF_DIAG_BINNED_GRAD") != nullptr
            || std::getenv("STIFF_CONV_BINNED") != nullptr
            || std::getenv("STIFF_NO_CONV_WARP") != nullptr
            || std::getenv("STIFF_AUDIT_ABDPRE") != nullptr
            || std::getenv("STIFF_KSUM") != nullptr
            || std::getenv("STIFF_MAS_DUMP") != nullptr
            || std::getenv("STIFF_NO_MAS_DIRECT") != nullptr
            || std::getenv("STIFF_PCG_LIVE_VERIFY") != nullptr;
    }();
    int fem_block_off = -1;
    for(const auto& p : m_local_preconditioners)
    {
        if(p && p->preconditioner_id == 1 && p->m_subsystem && p->m_subsystem->right_hand_side_dof() > 0)
        {
            fem_block_off = p->get_offset();
            break;
        }
    }
    const bool can_dev_bcoo = !s_no_dev_bcoo
                           && !m_s4_active
                           && live_prefix_for_solve(m_b.size()) == 0
                           && gipc_global_triplet->global_triplet_offset >= 1;
    m_converter.convert(*gipc_global_triplet,
                        0,
                        gipc_global_triplet->global_triplet_offset,
                        gipc_global_triplet->global_triplet_offset,
                        std::max(gipc_global_triplet->block_rows(),
                                 gipc_global_triplet->block_cols()),
                        /*sync_host_count=*/!can_dev_bcoo,
                        fem_block_off);
//#ifndef SymGH
//    m_converter.ge2sym(*gipc_global_triplet);
//#endif
}



void GlobalLinearSystem::spmv(Float                         a,
                              muda::CDenseVectorView<Float> x,
                              Float                         b,
                              muda::DenseVectorView<Float>  y)
{

    // [live-prefix PCG] during a live solve only the warp-rounded prefix of the sorted
    // unique triplets can touch a live row; the kernel zeroes any dead-row/column term.
    const int n_trip = (m_spmv_triplets >= 0) ? m_spmv_triplets
                                              : gipc_global_triplet->h_unique_key_number;
    m_spmv.warp_reduce_sym_spmv(a,
                                gipc_global_triplet->block_values(),
                                gipc_global_triplet->block_row_indices(),
                                gipc_global_triplet->block_col_indices(),
                                n_trip,
                                x,
                                b,
                                y,
                                m_s4_active,        // [S4] skip masked envs' triplets
                                m_s4_dof_to_group,
                                m_s4_ng,
                                m_spmv_live_blocks);
}
}  // namespace gipc
