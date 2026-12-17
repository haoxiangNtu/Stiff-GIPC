#include <cooperative_groups.h>
#include <cstdlib>
#include <abd_system/abd_system.h>
#include <gipc/utils/symbol_cache.h>  // [nv-port 6]
#include <muda/launch.h>
#include <muda/ext/eigen/evd.h>
#include <muda/ext/eigen/atomic.h>
#include <muda/ext/eigen/inverse.h>
#include <gipc/utils/cuda_vec_to_eigen.h>
#include <abd_system/abd_energy.h>
#include <abd_system/abd_joint_constraint.h>
#include <abd_system/abd_driving_joint.h>
#include <gipc/utils/math.h>
#include <gipc/utils/timer.h>
#include "cuda_tools/cuda_tools.h"
#include <linear_system/utils/binned_reduce.cuh>
// [multi-env determinism 4.3] device globals for the ABD binned accumulators (set via
// cudaMemcpyToSymbol from ABDSystem::m_abd_* before assembly; -rdc on). cal_q_tilde.cu uses
// g_abd_wrenchbin via extern. The assembly kernels' atomic_add → bin_add* into these.
__device__ double* g_abd_sysbin    = nullptr;
__device__ double* g_abd_hessbin   = nullptr;
__device__ double* g_abd_wrenchbin = nullptr;
__device__ double* g_abd_sys_direct  = nullptr;
__device__ double* g_abd_hess_direct = nullptr;
#include <fstream>
#include <vector>
// [audit 2026-10-09] ABD preconditioner blocks before inversion + mass seeds (STIFF_AUDIT_ABDPRE)
#include <vector>
std::vector<double> g_audit_abd_P, g_audit_abd_M;
int g_audit_abd_nb = 0;

namespace gipc
{
static inline bool abd_strict_binned()
{
    static const bool v = (std::getenv("STIFF_SPMV_DET") != nullptr)
                       || (std::getenv("STIFF_DIAG_BINNED_GRAD") != nullptr);
    return v;
}

template <class V>
__device__ __forceinline__ void abd_sys_add12_off(int off, const V& v)
{
    if(g_abd_sys_direct)
    {
#pragma unroll
        for(int c = 0; c < 12; ++c)
            atomicAdd(&g_abd_sys_direct[off + c], v(c));
        return;
    }
    bin_add12_off(g_abd_sysbin, off, v);
}

template <class M>
__device__ __forceinline__ void abd_hess_add144(int body, const M& H)
{
    if(g_abd_hess_direct)
    {
        double* dst = g_abd_hess_direct + (size_t)body * 144;
#pragma unroll
        for(int j = 0; j < 12; ++j)
#pragma unroll
            for(int i = 0; i < 12; ++i)
                atomicAdd(&dst[j * 12 + i], H(i, j));
        return;
    }
    bin_add144(g_abd_hessbin, body, H);
}

// [4.3] combine binned accumulators back into the ABD buffers (+= onto the body-func init).
__global__ void _abd_sysbin_combine_k(double* g, const double* bin, int n)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if(d >= n) return;
    g[d] += binned_combine(bin + (size_t)d * BINNED_K);
}
__global__ void _abd_hessbin_combine_k(Matrix12x12* H, const double* bin, int nb)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if(b >= nb) return;
    for(int i = 0; i < 12; ++i)
        for(int j = 0; j < 12; ++j)
            H[b](i, j) += binned_combine(bin + ((size_t)b * 144 + i * 12 + j) * BINNED_K);
}
void ABDSystem::_abd_binned_open(ABDSimData& sim_data)
{
    int N = sim_data.abd_fem_count_info().abd_body_num;
    if(N < 1) return;
    if(!abd_strict_binned())
    {
        double* sys_ptr  = system_gradient.buffer_view().data();
        double* hess_ptr = reinterpret_cast<double*>(abd_body_hessian.data());
        gipc_to_symbol_cached(g_abd_sys_direct, &sys_ptr, sizeof(double*));
        gipc_to_symbol_cached(g_abd_hess_direct, &hess_ptr, sizeof(double*));
        return;
    }
    double* null_ptr = nullptr;
    gipc_to_symbol_cached(g_abd_sys_direct, &null_ptr, sizeof(double*));
    gipc_to_symbol_cached(g_abd_hess_direct, &null_ptr, sizeof(double*));
    size_t sg = (size_t)N * 12 * BINNED_K, hb = (size_t)N * 144 * BINNED_K;
    if(sg > m_abd_sysbin_cap)
    { if(m_abd_sysbin) cudaFree(m_abd_sysbin); cudaMalloc((void**)&m_abd_sysbin, sg * sizeof(double)); m_abd_sysbin_cap = sg; }
    if(hb > m_abd_hessbin_cap)
    { if(m_abd_hessbin) cudaFree(m_abd_hessbin); cudaMalloc((void**)&m_abd_hessbin, hb * sizeof(double)); m_abd_hessbin_cap = hb; }
    cudaMemsetAsync(m_abd_sysbin, 0, sg * sizeof(double));
    cudaMemsetAsync(m_abd_hessbin, 0, hb * sizeof(double));
    gipc_to_symbol_cached(g_abd_sysbin, &m_abd_sysbin, sizeof(double*));
    gipc_to_symbol_cached(g_abd_hessbin, &m_abd_hessbin, sizeof(double*));
}
void ABDSystem::_abd_binned_close(ABDSimData& sim_data)
{
    int N = sim_data.abd_fem_count_info().abd_body_num;
    if(N < 1 || !abd_strict_binned()) return;
    { int n = N * 12;
      muda::ParallelFor(256).apply(n,
          [g = system_gradient.viewer(), bin = m_abd_sysbin] __device__(int d) mutable
          { g(d) += binned_combine(bin + (size_t)d * BINNED_K); }); }
    { int bs = 256, gs = (N + bs - 1) / bs;
      if(gs > 0)  // [zero-ABD guard] gridDim=0 launch = cudaErrorInvalidConfiguration
      _abd_hessbin_combine_k<<<gs, bs>>>(abd_body_hessian.data(), m_abd_hessbin, N); }
}
void ABDSystem::couple_bin_open(int n_dofs)
{
    if(n_dofs < 1) return;
    if(!abd_strict_binned())
    {
        double* sys_ptr = system_gradient.buffer_view().data();
        gipc_to_symbol_cached(g_abd_sys_direct, &sys_ptr, sizeof(double*));
        return;
    }
    double* null_ptr = nullptr;
    gipc_to_symbol_cached(g_abd_sys_direct, &null_ptr, sizeof(double*));
    size_t sg = (size_t)n_dofs * BINNED_K;
    if(sg > m_abd_sysbin_cap)
    { if(m_abd_sysbin) cudaFree(m_abd_sysbin); cudaMalloc((void**)&m_abd_sysbin, sg * sizeof(double)); m_abd_sysbin_cap = sg; }
    cudaMemsetAsync(m_abd_sysbin, 0, sg * sizeof(double));
    gipc_to_symbol_cached(g_abd_sysbin, &m_abd_sysbin, sizeof(double*));
}
void ABDSystem::couple_bin_close(int n_dofs)
{
    if(n_dofs < 1 || !abd_strict_binned()) return;
    muda::ParallelFor(256).apply(n_dofs,
        [g = system_gradient.viewer(), bin = m_abd_sysbin] __device__(int d) mutable
        { g(d) += binned_combine(bin + (size_t)d * BINNED_K); });
}

struct DrivingCtrlPacked  { Float target_angle;    Float strength_ratio; Float ext_torque; };
struct PrisCtrlPacked     { Float target_distance; Float strength_ratio; Float ext_force; };

//template <int ROWS, int COLS>
__device__ inline void write_triplet_cv(Eigen::Matrix3d* triplet_value,
                                        int*             row_ids,
                                        int*             col_ids,
                                        unsigned int*    node_index,
                                        const Eigen::Matrix<double, 12, 12>& input,
                                        const int& offset)
{
    int rown = 4;
    int coln = 4;
    int kk    = 0;
    for(int ii = 0; ii < rown; ii++)
    {
        for(int jj = ii; jj < coln; jj++)
        {
            row_ids[offset + kk]       = node_index[ii];
            col_ids[offset + kk]       = node_index[jj];
            triplet_value[offset + kk] = input.block<3, 3>(ii * 3, jj * 3);
            kk++;
        }
    }
}




template <int ROWS, int COLS>
__device__ inline void write_triplet_cv2(Eigen::Matrix3d* triplet_value,
                                         int*             row_ids,
                                         int*             col_ids,
                                         unsigned int*    node_index_rows,
                                         unsigned int*    node_index_cols,
                                         const Eigen::Matrix<double, ROWS, COLS>& input,
                                         const int& offset)
{
    int rown = ROWS / 3;
    int coln = COLS / 3;
    for(int ii = 0; ii < rown; ii++)
    {
        for(int jj = 0; jj < coln; jj++)
        {
            int kk  = ii * coln + jj;
            int row = node_index_rows[ii];
            int col = node_index_cols[jj];


            if(row <= col)
            {
                row_ids[offset + kk]       = row;
                col_ids[offset + kk]       = col;
                triplet_value[offset + kk] = input.block<3, 3>(ii * 3, jj * 3);
            }
            else
            {
                row_ids[offset + kk]       = col;
                col_ids[offset + kk]       = row;
                triplet_value[offset + kk].setZero();
            }
        }
    }
}


__device__ inline void write_cross_body_triplet_cv2(
    Eigen::Matrix3d* triplet_value,
    int*             row_ids,
    int*             col_ids,
    int              body_i,
    int              body_j,
    const Matrix12x12& input,
    const int&        offset)
{
    int          output_body_i = body_i;
    int          output_body_j = body_j;
    Matrix12x12  output         = input;

    if(body_i == body_j)
    {
        Matrix12x12 input_transpose = input.transpose();
        output += input_transpose;
    }
    else if(body_i > body_j)
    {
        output_body_i = body_j;
        output_body_j = body_i;
        output         = input.transpose();
    }

    unsigned int output_base_i = static_cast<unsigned int>(output_body_i * 4);
    unsigned int output_base_j = static_cast<unsigned int>(output_body_j * 4);
    unsigned int index_row[4] = {
        output_base_i, output_base_i + 1, output_base_i + 2, output_base_i + 3};
    unsigned int index_col[4] = {
        output_base_j, output_base_j + 1, output_base_j + 2, output_base_j + 3};

    write_triplet_cv2<12, 12>(
        triplet_value, row_ids, col_ids, index_row, index_col, output, offset);
}


template <typename T>
__global__ inline void moveMemory_0(T* data, int output_start, int input_start, int length)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= length)
        return;
    data[output_start + idx] = data[input_start + idx];
}



__global__ void write_barrier_hessian(//muda::TripletMatrixViewer<double, 12> tripletViewer,
                                      Eigen::Matrix3d*        triplet,
                                      int*              rows,
                                      int*              cols,
                                      ABDJacobi*        abd_J,
                                      const int*          body_id,
                                      const BodyBoundaryType* is_fixed,
                                      int               start_input,
                                      int               start_output,
                                      int               number)
{
    int vI = blockIdx.x * blockDim.x + threadIdx.x;
    if(vI >= number)
        return;

    auto H = triplet[vI + start_input];
    auto i = rows[vI + start_input];
    auto j = cols[vI + start_input];
    auto body_id_i = body_id[i];
    auto body_id_j = body_id[j];

    int output_body_i = body_id_i;
    int output_body_j = body_id_j;
    int offset = vI * 16 + start_output;

    if(output_body_i > output_body_j)
    {
        int temp = output_body_i;
        output_body_i = output_body_j;
        output_body_j = temp;
    }

    unsigned int output_base_i = static_cast<unsigned int>(output_body_i * 4);
    unsigned int output_base_j = static_cast<unsigned int>(output_body_j * 4);
    unsigned int index_row[4] = {
        output_base_i, output_base_i + 1, output_base_i + 2, output_base_i + 3};

    unsigned int index_col[4] = {
        output_base_j, output_base_j + 1, output_base_j + 2, output_base_j + 3};

    if(is_fixed[body_id_i] == BodyBoundaryType::Fixed
       || is_fixed[body_id_j] == BodyBoundaryType::Fixed)
    {
        Matrix12x12 zero12 = Matrix12x12::Zero();
        write_triplet_cv2<12, 12>(triplet, rows, cols, index_row, index_col, zero12, offset);
    }
    else
    {
        auto ABD_H = ABDJacobi::JT_H_J(abd_J[i].T(), H, abd_J[j]);
        Matrix12x12 ABD_H_transpose = ABD_H.transpose();
        if(body_id_i == body_id_j)
        {
            if(i == j)
                ABD_H = (ABD_H + ABD_H_transpose) * 0.5;
            else
                ABD_H += ABD_H_transpose;
        }
        else if(body_id_i > body_id_j)
        {
            ABD_H = ABD_H_transpose;
        }
        write_triplet_cv2<12, 12>(triplet, rows, cols, index_row, index_col, ABD_H, offset);
    }

}



__global__ void write_abd_body_hessian(
    Matrix12x12* matrix_input, Matrix3x3* triplet, int* row, int* col, int number)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= number)
        return;
    int          offset   = idx * 10;
    unsigned int index[4] = {idx * 4, idx * 4 + 1, idx * 4 + 2, idx * 4 + 3};
    write_triplet_cv(triplet, row, col, index, matrix_input[idx], offset);
}

// [v0.9.5] Exact closed-form 3x3 block (ii, jj) of J(x)^T * H * J(y) (matches ABDJacobi::JT_H_J
// bit-for-bit without forming a 12x12 temporary).
__device__ __forceinline__ void _accum_jt_h_j_block3x3(const Vector3&         x,
                                                       const Eigen::Matrix3d& H,
                                                       const Vector3&         y,
                                                       int                    ii,
                                                       int                    jj,
                                                       double                 scale,
                                                       double                 m[9])
{
    if(ii == 0 && jj == 0)
    {
        m[0] += scale * H(0, 0); m[1] += scale * H(0, 1); m[2] += scale * H(0, 2);
        m[3] += scale * H(1, 0); m[4] += scale * H(1, 1); m[5] += scale * H(1, 2);
        m[6] += scale * H(2, 0); m[7] += scale * H(2, 1); m[8] += scale * H(2, 2);
    }
    else if(ii == 0)
    {
        const int    c  = jj - 1;
        const double h0 = scale * H(0, c);
        const double h1 = scale * H(1, c);
        const double h2 = scale * H(2, c);
        const double y0 = y(0), y1 = y(1), y2 = y(2);
        m[0] += h0 * y0; m[1] += h0 * y1; m[2] += h0 * y2;
        m[3] += h1 * y0; m[4] += h1 * y1; m[5] += h1 * y2;
        m[6] += h2 * y0; m[7] += h2 * y1; m[8] += h2 * y2;
    }
    else if(jj == 0)
    {
        const int    r  = ii - 1;
        const double h0 = scale * H(r, 0);
        const double h1 = scale * H(r, 1);
        const double h2 = scale * H(r, 2);
        const double x0 = x(0), x1 = x(1), x2 = x(2);
        m[0] += x0 * h0; m[1] += x0 * h1; m[2] += x0 * h2;
        m[3] += x1 * h0; m[4] += x1 * h1; m[5] += x1 * h2;
        m[6] += x2 * h0; m[7] += x2 * h1; m[8] += x2 * h2;
    }
    else
    {
        const double s  = scale * H(ii - 1, jj - 1);
        const double x0 = s * x(0), x1 = s * x(1), x2 = s * x(2);
        const double y0 = y(0), y1 = y(1), y2 = y(2);
        m[0] += x0 * y0; m[1] += x0 * y1; m[2] += x0 * y2;
        m[3] += x1 * y0; m[4] += x1 * y1; m[5] += x1 * y2;
        m[6] += x2 * y0; m[7] += x2 * y1; m[8] += x2 * y2;
    }
}

// [v0.9.5] Zero-atomic single-kernel direct small-ABD (N <= 4, n <= 48) contact projection +
// body-Hessian fusion. Launches U = nb3*(nb3+1)/2 blocks (1 block per unique upper-triangular
// 3x3 block (rb, cb)); each thread accumulates 9 register doubles and reduces via warp shuffle,
// writing directly to global_triplets[0..U-1]. Eliminates converter3x3 RadixSort + D2H sync,
// write_barrier_hessian, write_abd_body_hessian, D2D memcpys, and ALL FP64 SMEM atomics!
__global__ void _fuse_small_abd_hessian_k(const Eigen::Matrix3d* __restrict__  in_vals,
                                          const int* __restrict__              in_rows,
                                          const int* __restrict__              in_cols,
                                          const ABDJacobi* __restrict__        abd_J,
                                          const int* __restrict__              body_id,
                                          const BodyBoundaryType* __restrict__ is_fixed,
                                          const Matrix12x12* __restrict__      body_hessian,
                                          int                                  start_input,
                                          int                                  raw_c,
                                          int                                  nb3,
                                          Eigen::Matrix3d* __restrict__        out_vals,
                                          int* __restrict__                    out_rows,
                                          int* __restrict__                    out_cols)
{
    const int u = blockIdx.x;
    int rb = 0;
    int rem = u;
    while(rem >= nb3 - rb)
    {
        rem -= (nb3 - rb);
        ++rb;
    }
    const int cb  = rb + rem;
    const int obi = rb >> 2;
    const int obj = cb >> 2;
    const int ii  = rb & 3;
    const int jj  = cb & 3;

    double m[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if(raw_c > 0 && is_fixed[obi] != BodyBoundaryType::Fixed
       && is_fixed[obj] != BodyBoundaryType::Fixed)
    {
        for(int vI = threadIdx.x; vI < raw_c; vI += blockDim.x)
        {
            const int i  = in_rows[start_input + vI];
            const int j  = in_cols[start_input + vI];
            const int bi = body_id[i];
            const int bj = body_id[j];
            const int lo = (bi <= bj) ? bi : bj;
            const int hi = (bi <= bj) ? bj : bi;
            if(lo != obi || hi != obj)
                continue;

            const Eigen::Matrix3d H = in_vals[start_input + vI];
            const Vector3         x = abd_J[i].x_bar();
            const Vector3         y = abd_J[j].x_bar();
            if(bi == bj)
            {
                if(i == j)
                {
                    _accum_jt_h_j_block3x3(x, H, x, ii, jj, 0.5, m);
                    _accum_jt_h_j_block3x3(x, H.transpose(), x, ii, jj, 0.5, m);
                }
                else
                {
                    _accum_jt_h_j_block3x3(x, H, y, ii, jj, 1.0, m);
                    _accum_jt_h_j_block3x3(y, H.transpose(), x, ii, jj, 1.0, m);
                }
            }
            else if(bi < bj)
            {
                _accum_jt_h_j_block3x3(x, H, y, ii, jj, 1.0, m);
            }
            else
            {
                _accum_jt_h_j_block3x3(y, H.transpose(), x, ii, jj, 1.0, m);
            }
        }
    }

    // Warp + block reduction of the 9 register doubles (zero atomics!)
    __shared__ double s_red[4][9];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for(int c = 0; c < 9; ++c)
    {
        double v = m[c];
        for(int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if(lane == 0)
            s_red[wid][c] = v;
    }
    __syncthreads();

    if(threadIdx.x == 0)
    {
        const int nwarps = blockDim.x >> 5;
        Eigen::Matrix3d M;
#pragma unroll
        for(int c = 0; c < 9; ++c)
        {
            double s = 0.0;
            for(int w = 0; w < nwarps; ++w)
                s += s_red[w][c];
            M(c / 3, c % 3) = s;
        }
        if(obi == obj)
            M += body_hessian[obi].block<3, 3>(ii * 3, jj * 3);
        out_vals[u] = M;
        out_rows[u] = rb;
        out_cols[u] = cb;
    }
}


void ABDSystem::setup_abd_system_gradient_hessian(ABDSimData& sim_data,
                                                  GIPCTripletMatrix& global_triplets,
                                                  muda::CBufferView<double3> vertex_barrier_gradient,
                                                  int fem_reserved_triplets,
                                                  bool preconverted_abd_contacts)
{
    _cal_abd_body_gradient_and_hessian(sim_data);
    _abd_binned_open(sim_data);
    _cal_abd_joint_gradient_and_hessian(sim_data);
    _cal_abd_revolute_driving_gradient_and_hessian(sim_data);
    _cal_abd_prismatic_gradient_and_hessian(sim_data);
    _cal_abd_prismatic_driving_gradient_and_hessian(sim_data);
    _cal_abd_magnetic_gradient_and_hessian(sim_data);
    _cal_abd_stitch_gradient_and_hessian(sim_data);
    _cal_abd_system_barrier_gradient(sim_data, vertex_barrier_gradient);
    _abd_binned_close(sim_data);
    _setup_abd_system_hessian(sim_data, global_triplets, fem_reserved_triplets, preconverted_abd_contacts);
}

void ABDSystem::setup_abd_non_contact_gradient(ABDSimData& sim_data)
{
    _cal_abd_body_gradient_and_hessian(sim_data);
    _abd_binned_open(sim_data);   // [4.3] zero binned accumulators + bind globals (after per-body init)
    _cal_abd_joint_gradient_and_hessian(sim_data);
    _cal_abd_revolute_driving_gradient_and_hessian(sim_data);
    _cal_abd_prismatic_gradient_and_hessian(sim_data);
    _cal_abd_prismatic_driving_gradient_and_hessian(sim_data);
    _cal_abd_magnetic_gradient_and_hessian(sim_data);
    _cal_abd_stitch_gradient_and_hessian(sim_data);
    _abd_binned_close(sim_data);  // [4.3] combine binned coupling gradient/Hessian into ABD buffers
}

void ABDSystem::add_abd_contact_gradient(
    ABDSimData& sim_data, muda::CBufferView<double3> vertex_contact_gradient)
{
    _abd_binned_open(sim_data);
    _cal_abd_system_barrier_gradient(sim_data, vertex_contact_gradient);
    _abd_binned_close(sim_data);
}

void ABDSystem::setup_abd_system_gradient_hessian(ABDSimData& sim_data,
                                                  GIPCTripletMatrix& global_triplets,
                                                  muda::CBufferView<Vector3> vertex_barrier_gradient,
                                                  int fem_reserved_triplets,
                                                  bool preconverted_abd_contacts)
{
    _cal_abd_body_gradient_and_hessian(sim_data);
    _abd_binned_open(sim_data);   // [4.3] zero binned accumulators + bind globals (after per-body init)
    _cal_abd_joint_gradient_and_hessian(sim_data);
    _cal_abd_revolute_driving_gradient_and_hessian(sim_data);
    _cal_abd_prismatic_gradient_and_hessian(sim_data);
    _cal_abd_prismatic_driving_gradient_and_hessian(sim_data);
    _cal_abd_magnetic_gradient_and_hessian(sim_data);
    _cal_abd_stitch_gradient_and_hessian(sim_data);
    _cal_abd_system_barrier_gradient(sim_data, vertex_barrier_gradient);
    _abd_binned_close(sim_data);  // [4.3] combine binned coupling gradient/Hessian into ABD buffers
    _setup_abd_system_hessian(sim_data, global_triplets, fem_reserved_triplets, preconverted_abd_contacts);
}

int ABDSystem::preconvert_abd_contacts_and_reserve(ABDSimData& sim_data,
                                                   GIPCTripletMatrix& global_triplets,
                                                   int fem_reserved_triplets)
{
    if(global_triplets.abd_abd_contact_num)
    {
        const int abd_vert_bound = static_cast<int>(
            sim_data.abd_fem_count_info().abd_point_offset
            + sim_data.abd_fem_count_info().abd_point_num);
        converter3x3.convert(global_triplets,
                             global_triplets.h_abd_abd_contact_start_id,
                             global_triplets.abd_abd_contact_num,
                             global_triplets.global_collision_triplet_offset,
                             abd_vert_bound);
    }
    else
    {
        global_triplets.h_unique_key_number = 0;
    }
    global_triplets.abd_abd_contact_num = global_triplets.h_unique_key_number;
    const int abd_body_count = (int)sim_data.abd_fem_count_info().abd_body_num;
    const int new_triplet_offset =
        global_triplets.fem_fem_contact_num + global_triplets.abd_fem_contact_num * 4
        + (global_triplets.abd_abd_contact_num * 16 + abd_body_count * 10
           + m_num_joints * 16 + m_num_revolute_driving * 16
           + m_num_prismatic * 16 + m_num_prismatic_driving * 16
           + m_num_mag_body_pairs * 16
           + m_stitch_count * 4);
    const size_t need = 2ull * static_cast<size_t>(new_triplet_offset)
                      + static_cast<size_t>(std::max(0, fem_reserved_triplets)) + 65536ull;
    if(global_triplets.triplet_capacity() < need)
        global_triplets.reserve_triplets(need);
    return new_triplet_offset;
}

void ABDSystem::setup_abd_system_gradient_hessian(ABDSimData& sim_data,
                                                  int*        fbtype,
                                                  muda::CBufferView<double3> vertex_barrier_gradient,
                                                  GIPCTripletMatrix& global_triplets,
                                                  int fem_reserved_triplets,
                                                  bool preconverted_abd_contacts)
{
    fem_boundary_type = fbtype;
    setup_abd_system_gradient_hessian(
        sim_data, global_triplets, vertex_barrier_gradient, fem_reserved_triplets, preconverted_abd_contacts);

    static const bool s_need_conv2 = [] {
        const char* leg = std::getenv("STIFF_ABD_PRECOND_LEGACY");
        const bool is_leg = (leg && leg[0] && leg[0] != '0');
        return is_leg
            || (std::getenv("STIFF_SPMV_DET") != nullptr)
            || (std::getenv("STIFF_DIAG_BINNED_GRAD") != nullptr)
            || (std::getenv("STIFF_CONV_BINNED") != nullptr)
            || (std::getenv("STIFF_ABD_FORCE_CONV2") != nullptr);
    }();
    if(s_need_conv2 && fem_reserved_triplets == 0)
    {
        converter3x3.convert(global_triplets,
                             global_triplets.h_abd_abd_contact_start_id,
                             global_triplets.abd_abd_contact_num,
                             global_triplets.global_collision_triplet_offset);
        global_triplets.global_collision_triplet_offset =
            global_triplets.global_collision_triplet_offset
            - global_triplets.abd_abd_contact_num + global_triplets.h_unique_key_number;
        global_triplets.global_triplet_offset = global_triplets.global_collision_triplet_offset;
        global_triplets.abd_abd_contact_num = global_triplets.h_unique_key_number;
    }
}


// [v0.9.3] Exact analytical 3x3 SVD PSD projection for ABD orthogonal shape energy
// E(M) = ||M^T M - I||_F^2 (M has columns a1, a2, a3 from q.segment<9>(3)).
// Exact 9 eigenvalues of d^2E/dvec(M)^2 in SVD frame M = U diag(s) V^T:
//   diag i:      12*s_i^2 - 4,                    Q = u_i v_i^T
//   sym  (i,j):  4*(s_i^2 + s_j^2 + s_i*s_j - 1), Q = (u_i v_j^T + u_j v_i^T)/sqrt(2)
//   skew (i,j):  4*(s_i^2 + s_j^2 - s_i*s_j - 1), Q = (u_i v_j^T - u_j v_i^T)/sqrt(2)
// Verified max rel err 8.66e-15 vs 9x9 EVD; uses 0 local stack & ~30-50x faster.
__device__ __host__ __forceinline__ void make_pd_ortho_shape(const Vector12& q,
                                                             Float           kvt2,
                                                             Matrix9x9&      shape_H)
{
    shape_H = shape_energy_hessian(q);

    const Vector3 a0 = q.segment<3>(3);
    const Vector3 a1 = q.segment<3>(6);
    const Vector3 a2 = q.segment<3>(9);

    // Symmetric C = M^T M (upper entries)
    double c00 = a0.dot(a0), c11 = a1.dot(a1), c22 = a2.dot(a2);
    double c01 = a0.dot(a1), c02 = a0.dot(a2), c12 = a1.dot(a2);

    // V = I (columns v0, v1, v2)
    double V[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    double C[3][3] = {{c00, c01, c02}, {c01, c11, c12}, {c02, c12, c22}};

    const double trace_scale = (c00 + c11 + c22) * 1e-15 + 1e-30;
    for(int sweep = 0; sweep < 12; ++sweep)
    {
        double off = fabs(C[0][1]) + fabs(C[0][2]) + fabs(C[1][2]);
        if(off <= trace_scale)
            break;
        const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
        for(int p = 0; p < 3; ++p)
        {
            const int i = pairs[p][0];
            const int j = pairs[p][1];
            const double aij = C[i][j];
            if(fabs(aij) <= trace_scale * 0.1)
                continue;
            const double tau = (C[j][j] - C[i][i]) / (2.0 * aij);
            const double t   = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                            : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            const double cs  = 1.0 / sqrt(1.0 + t * t);
            const double sn  = t * cs;
            const int    k   = 3 - i - j;
            const double cii = C[i][i], cjj = C[j][j];
            C[i][i] = cs * cs * cii - 2.0 * sn * cs * aij + sn * sn * cjj;
            C[j][j] = sn * sn * cii + 2.0 * sn * cs * aij + cs * cs * cjj;
            C[i][j] = C[j][i] = 0.0;
            const double cik = C[i][k], cjk = C[j][k];
            C[i][k] = C[k][i] = cs * cik - sn * cjk;
            C[j][k] = C[k][j] = sn * cik + cs * cjk;
            for(int r = 0; r < 3; ++r)
            {
                const double vir = V[r][i], vjr = V[r][j];
                V[r][i] = cs * vir - sn * vjr;
                V[r][j] = sn * vir + cs * vjr;
            }
        }
    }

    // Sort eigenvalues descending so singular basis completion is always well-conditioned
    int ord[3] = {0, 1, 2};
    double d[3] = {C[0][0] > 0.0 ? C[0][0] : 0.0,
                   C[1][1] > 0.0 ? C[1][1] : 0.0,
                   C[2][2] > 0.0 ? C[2][2] : 0.0};
    if(d[ord[0]] < d[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    if(d[ord[1]] < d[ord[2]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
    if(d[ord[0]] < d[ord[1]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }

    double s2[3] = {d[ord[0]], d[ord[1]], d[ord[2]]};
    double s[3]  = {sqrt(s2[0]), sqrt(s2[1]), sqrt(s2[2])};

    const double ld0 = 12.0 * s2[0] - 4.0;
    const double ld1 = 12.0 * s2[1] - 4.0;
    const double ld2 = 12.0 * s2[2] - 4.0;
    const double lp01 = 4.0 * (s2[0] + s2[1] + s[0] * s[1] - 1.0);
    const double lm01 = 4.0 * (s2[0] + s2[1] - s[0] * s[1] - 1.0);
    const double lp02 = 4.0 * (s2[0] + s2[2] + s[0] * s[2] - 1.0);
    const double lm02 = 4.0 * (s2[0] + s2[2] - s[0] * s[2] - 1.0);
    const double lp12 = 4.0 * (s2[1] + s2[2] + s[1] * s[2] - 1.0);
    const double lm12 = 4.0 * (s2[1] + s2[2] - s[1] * s[2] - 1.0);

    // Fast path: already PSD (common for near-orthogonal / stretched rigid bodies)
    if(ld0 >= 0.0 && ld1 >= 0.0 && ld2 >= 0.0
       && lp01 >= 0.0 && lm01 >= 0.0
       && lp02 >= 0.0 && lm02 >= 0.0
       && lp12 >= 0.0 && lm12 >= 0.0)
    {
        shape_H *= kvt2;
        return;
    }

    // Build orthonormal V_sorted and U = M * V_sorted * Sigma^{-1}
    Vector3 v[3];
    for(int k = 0; k < 3; ++k)
    {
        int c = ord[k];
        v[k]  = Vector3(V[0][c], V[1][c], V[2][c]);
    }
    Vector3 u[3];
    auto mulM = [&](const Vector3& x) -> Vector3 {
        return a0 * x(0) + a1 * x(1) + a2 * x(2);
    };
    if(s[0] > 1e-12)
        u[0] = mulM(v[0]) / s[0];
    else
        u[0] = Vector3(1.0, 0.0, 0.0);

    if(s[1] > 1e-12)
    {
        u[1] = mulM(v[1]) / s[1];
        u[1] -= u[0].dot(u[1]) * u[0];
        double n1 = u[1].norm();
        if(n1 > 1e-12) u[1] /= n1;
        else { Vector3 ref = fabs(u[0](0)) < 0.9 ? Vector3(1,0,0) : Vector3(0,1,0); u[1] = u[0].cross(ref).normalized(); }
    }
    else
    {
        Vector3 ref = fabs(u[0](0)) < 0.9 ? Vector3(1,0,0) : Vector3(0,1,0);
        u[1] = u[0].cross(ref).normalized();
    }

    if(s[2] > 1e-12)
    {
        u[2] = mulM(v[2]) / s[2];
        u[2] -= u[0].dot(u[2]) * u[0] + u[1].dot(u[2]) * u[1];
        double n2 = u[2].norm();
        if(n2 > 1e-12) u[2] /= n2;
        else u[2] = u[0].cross(u[1]);
    }
    else
    {
        u[2] = u[0].cross(u[1]);
    }

    auto add_rank1 = [&](double scale, const double w[9]) {
        for(int c = 0; c < 9; ++c)
        {
            const double sc = scale * w[c];
            for(int r = 0; r < 9; ++r)
                shape_H(r, c) += sc * w[r];
        }
    };

    const double lds[3] = {ld0, ld1, ld2};
    for(int i = 0; i < 3; ++i)
    {
        if(lds[i] < 0.0)
        {
            double w[9];
            for(int c = 0; c < 3; ++c)
                for(int r = 0; r < 3; ++r)
                    w[c * 3 + r] = u[i](r) * v[i](c);
            add_rank1(-lds[i], w);
        }
    }

    const double inv_s2 = 0.70710678118654752440;
    const int    pi[3]  = {0, 0, 1};
    const int    pj[3]  = {1, 2, 2};
    const double lps[3] = {lp01, lp02, lp12};
    const double lms[3] = {lm01, lm02, lm12};
    for(int p = 0; p < 3; ++p)
    {
        const int i = pi[p], j = pj[p];
        if(lps[p] < 0.0)
        {
            double w[9];
            for(int c = 0; c < 3; ++c)
                for(int r = 0; r < 3; ++r)
                    w[c * 3 + r] = (u[i](r) * v[j](c) + u[j](r) * v[i](c)) * inv_s2;
            add_rank1(-lps[p], w);
        }
        if(lms[p] < 0.0)
        {
            double w[9];
            for(int c = 0; c < 3; ++c)
                for(int r = 0; r < 3; ++r)
                    w[c * 3 + r] = (u[i](r) * v[j](c) - u[j](r) * v[i](c)) * inv_s2;
            add_rank1(-lms[p], w);
        }
    }
    shape_H *= kvt2;
}


void ABDSystem::_cal_abd_body_gradient_and_hessian(ABDSimData& sim_data)
{
    gipc::Timer timer("_cal_abd_body_gradient_and_hessian");
    using namespace muda;
    auto& abd       = sim_data.device;
    auto  N         = sim_data.abd_fem_count_info().abd_body_num;
    auto  parameter = parms;
    abd_body_hessian.resize(N);
    abd_gradient.resize(N);
    system_gradient.resize(N * 12);

    auto boundary_type = sim_data.body_id_to_boundary_type();

    ParallelFor(abd_small_block())
        .kernel_name(__FUNCTION__)
        .apply(N,
               [boundary_type = boundary_type.cviewer().name("btype"),
                qs            = abd.body_id_to_q.cviewer().name("q"),
                q_tildes = abd.body_id_to_q_tilde.cviewer().name("affine_q_tilde"),
                q_prev    = abd.body_id_to_q_prev.cviewer().name("q_prev"),
                Ms        = abd.body_id_to_abd_mass.cviewer().name("M"),
                volumes   = abd.body_id_to_volume.cviewer().name("volumes"),
                gradients = abd_gradient.viewer().name("abd_gradient"),
                system_gradient = system_gradient.viewer().name("system_gradient"),
                body_hessian = abd_body_hessian.viewer().name("shape_hessian"),
                kappa        = parameter.kappa,
                dt           = parameter.dt,
                body_motor_data  = sim_data.body_motor_params(),
                motor_speed  = parms.motor_speed,
                motor_strength = parms.motor_strength] __device__(int i) mutable
               {
                   if(boundary_type(i) == BodyBoundaryType::Fixed)
                   {
                       gradients(i) = Vector12::Zero();
                       system_gradient.segment<12>(i * 12).as_eigen().setZero();
                       body_hessian(i) = Ms(i).to_mat();
                       // body_hessian(i) = Matrix12x12::Zero();
                   }
                   else
                   {
                       Matrix12x12 H = Matrix12x12::Zero();
                       Vector12    G = Vector12::Zero();

                       const auto& q       = qs(i);
                       const auto& q_tilde = q_tildes(i);
                       const auto& M       = Ms(i);

                       {  // kinetic energy
                           Vector12 dq               = (q - q_tilde);
                           Vector12 kinetic_gradient = M * dq;
                           H                         = M.to_mat();
                           G                         = kinetic_gradient;
                       }

                       {  // shape energy
                           const auto& volume = volumes(i);
                           auto        kvt2   = kappa * volume * dt * dt;
                           Vector9 shape_gradient = kvt2 * shape_energy_gradient(q);

                           Matrix9x9 shape_H;
                           make_pd_ortho_shape(q, kvt2, shape_H);
                           H.block<9, 9>(3, 3) += shape_H;
                           G.segment<9>(3) += shape_gradient;
                       }

                       if(boundary_type(i) == BodyBoundaryType::Animated)
                       {
                           // Soft drive with ABSOLUTE target:
                           // body_motor_params = [target_x, target_y, target_z, strength, 0]
                           Vector3 aim_pos = q_tilde.segment<3>(0);
                           double  anim_strength = 1e6;
                           if(body_motor_data)
                           {
                               aim_pos(0) = body_motor_data[i * 5 + 0];
                               aim_pos(1) = body_motor_data[i * 5 + 1];
                               aim_pos(2) = body_motor_data[i * 5 + 2];
                               double st = body_motor_data[i * 5 + 3];
                               if(st > 0.0) anim_strength = st;
                           }
                           Vector12 q_aim;
                           q_aim.segment<3>(0) = aim_pos;
                           q_aim(3) = 1.0; q_aim(4) = 0.0; q_aim(5) = 0.0;
                           q_aim(6) = 0.0; q_aim(7) = 1.0; q_aim(8) = 0.0;
                           q_aim(9) = 0.0; q_aim(10) = 0.0; q_aim(11) = 1.0;
                           Vector12 dq = q - q_aim;
                           G += anim_strength * dq;
                           for(int k = 0; k < 12; ++k)
                               H(k, k) += anim_strength;
                       }
                       else if(boundary_type(i) == BodyBoundaryType::Motor)
                       {
                           // Read per-body motor params: [axis_x, axis_y, axis_z, speed, strength]
                           Vector3 rot_axis = Vector3::UnitX();
                           double  body_speed    = motor_speed;
                           double  body_strength = motor_strength;
                           if(body_motor_data)
                           {
                               double ax = body_motor_data[i * 5 + 0];
                               double ay = body_motor_data[i * 5 + 1];
                               double az = body_motor_data[i * 5 + 2];
                               double sp = body_motor_data[i * 5 + 3];
                               double st = body_motor_data[i * 5 + 4];
                               double len = sqrt(ax * ax + ay * ay + az * az);
                               if(len > 1e-10)
                                   rot_axis = Vector3{ax, ay, az} / len;
                               if(sp > 0.0)
                                   body_speed = sp;
                               if(st > 0.0)
                                   body_strength = st;
                           }
                           const auto      theta = body_speed * dt;
                           const Matrix3x3 Rt    = Eigen::AngleAxisd(theta, rot_axis).toRotationMatrix().transpose();
                           Vector3 qp1 = (Rt * q_tilde.segment<3>(3)).normalized();
                           Vector3 qp2 = (Rt * q_tilde.segment<3>(6)).normalized();
                           Vector3 qp3 = (Rt * q_tilde.segment<3>(9)).normalized();
                           Vector3 dq1 = q.segment<3>(3) - qp1;
                           Vector3 dq2 = q.segment<3>(6) - qp2;
                           Vector3 dq3 = q.segment<3>(9) - qp3;
                           const Matrix3x3 sD = body_strength * M.cref_mxx();
                           G.segment<3>(3) += sD * dq1;
                           G.segment<3>(6) += sD * dq2;
                           G.segment<3>(9) += sD * dq3;
                           H.block<3, 3>(3, 3) += sD;
                           H.block<3, 3>(6, 6) += sD;
                           H.block<3, 3>(9, 9) += sD;
                       }

                       gradients(i)                                   = G;
                       system_gradient.segment<12>(i * 12).as_eigen() = G;
                       body_hessian(i)                                = H;
                   }
               });
}


template <typename GradT>
__global__ void _cal_abd_barrier_grad_warp_k(const int* __restrict__              unique_point_id_to_body_id,
                                             const GradT* __restrict__            gradient,
                                             Vector12* __restrict__               affine_gradient,
                                             const BodyBoundaryType* __restrict__ is_fixed,
                                             const ABDJacobi* __restrict__        J,
                                             int                                  n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    int       bid  = -1;
    double    gx = 0.0, gy = 0.0, gz = 0.0;
    bool      active = false;
    if(i < n)
    {
        const int b = unique_point_id_to_body_id[i];
        if(is_fixed[b] != BodyBoundaryType::Fixed)
        {
            if constexpr(std::is_same_v<GradT, double3>)
            {
                const double3 g = gradient[i];
                gx = g.x; gy = g.y; gz = g.z;
            }
            else
            {
                const Vector3 g = gradient[i];
                gx = g(0); gy = g(1); gz = g(2);
            }
            if(gx != 0.0 || gy != 0.0 || gz != 0.0)
            {
                bid    = b;
                active = true;
            }
        }
    }
    const unsigned int amask = __ballot_sync(0xffffffffu, active);
    if(amask == 0u || !active)
        return;

    const Vector12 G = J[i].T() * Vector3{gx, gy, gz};
    double acc[12];
#pragma unroll
    for(int c = 0; c < 12; ++c)
        acc[c] = G(c);

    // Coalesce active lanes sharing the same body_id inside the warp before atomicAdd.
    const unsigned int peer_mask = __match_any_sync(amask, bid);
    const int          leader    = __ffs(peer_mask) - 1;
    unsigned int       m         = peer_mask;
    while(m != 0u)
    {
        const int src = __ffs(m) - 1;
        m &= (m - 1u);
        if(src == leader)
            continue;
#pragma unroll
        for(int c = 0; c < 12; ++c)
        {
            const double v = __shfl_sync(peer_mask, acc[c], src);
            if(lane == leader)
                acc[c] += v;
        }
    }
    if(lane == leader)
    {
        Vector12 sumG;
#pragma unroll
        for(int c = 0; c < 12; ++c)
            sumG(c) = acc[c];
        muda::eigen::atomic_add(affine_gradient[bid], sumG);
        abd_sys_add12_off(bid * 12, sumG);
    }
}

void ABDSystem::_cal_abd_system_barrier_gradient(ABDSimData& sim_data,
                                                 muda::CBufferView<double3> vertex_barrier_gradient)
{
    gipc::Timer timer("_cal_abd_system_barrier_gradient");
    using namespace muda;
    auto& abd                = sim_data.device;
    auto  body_id            = sim_data.unique_point_id_to_body_id();
    auto  body_id_is_fixed   = sim_data.body_id_to_boundary_type();
    const int n              = static_cast<int>(vertex_barrier_gradient.size());
    if(n <= 0)
        return;

    static const bool s_use_warp_opt = [] {
        const char* e = std::getenv("STIFF_NO_ABD_GRAD_OPT");
        return !(e && e[0] && e[0] != '0')
            && (std::getenv("STIFF_SPMV_DET") == nullptr)
            && (std::getenv("STIFF_DIAG_BINNED_GRAD") == nullptr);
    }();
    if(s_use_warp_opt)
    {
        constexpr int tn = 256;
        const int     bn = (n + tn - 1) / tn;
        _cal_abd_barrier_grad_warp_k<double3><<<bn, tn, 0, cudaStreamPerThread>>>(
            body_id.data(),
            vertex_barrier_gradient.data(),
            abd_gradient.data(),
            body_id_is_fixed.data(),
            abd.unique_point_id_to_J.data(),
            n);
        return;
    }

    // Barrier Part (legacy/strict fallback)
    ParallelFor(256)
        .kernel_name(__FUNCTION__)
        .apply(vertex_barrier_gradient.size(),
               [unique_point_id_to_body_id = body_id.cviewer().name("unique_point_id_to_body_id"),
                gradient = vertex_barrier_gradient.cviewer().name("gradient"),
                affine_gradient = abd_gradient.viewer().name("abd_gradient"),
                system_gradient = system_gradient.viewer().name("system_gradient"),
                is_fixed = body_id_is_fixed.cviewer().name("is_fixed"),
                J = abd.unique_point_id_to_J.cviewer().name("J")] __device__(int i) mutable
               {
                   auto  body_id = unique_point_id_to_body_id(i);
                   auto& dst     = affine_gradient(body_id);
                   auto& g       = gradient(i);

                   if(is_fixed(body_id) == BodyBoundaryType::Fixed)
                       return;

                   Vector12 G = J(i).T() * Vector3{g.x, g.y, g.z};
                   eigen::atomic_add(dst, G);
                   abd_sys_add12_off(body_id * 12, G);
               });
}

void ABDSystem::_cal_abd_system_barrier_gradient(ABDSimData& sim_data,
                                                 muda::CBufferView<Vector3> vertex_barrier_gradient)
{
    using namespace muda;
    auto& abd                = sim_data.device;
    auto  body_id            = sim_data.unique_point_id_to_body_id();
    auto  body_id_is_fixed   = sim_data.body_id_to_boundary_type();
    const int n              = static_cast<int>(vertex_barrier_gradient.size());
    if(n <= 0)
        return;

    static const bool s_use_warp_opt = [] {
        const char* e = std::getenv("STIFF_NO_ABD_GRAD_OPT");
        return !(e && e[0] && e[0] != '0')
            && (std::getenv("STIFF_SPMV_DET") == nullptr)
            && (std::getenv("STIFF_DIAG_BINNED_GRAD") == nullptr);
    }();
    if(s_use_warp_opt)
    {
        constexpr int tn = 256;
        const int     bn = (n + tn - 1) / tn;
        _cal_abd_barrier_grad_warp_k<Vector3><<<bn, tn, 0, cudaStreamPerThread>>>(
            body_id.data(),
            vertex_barrier_gradient.data(),
            abd_gradient.data(),
            body_id_is_fixed.data(),
            abd.unique_point_id_to_J.data(),
            n);
        return;
    }

    // Barrier Part
    ParallelFor(256)
        .kernel_name(__FUNCTION__)
        .apply(vertex_barrier_gradient.size(),
               [unique_point_id_to_body_id = body_id.cviewer().name("unique_point_id_to_body_id"),
                gradient = vertex_barrier_gradient.cviewer().name("gradient"),
                affine_gradient = abd_gradient.viewer().name("abd_gradient"),
                system_gradient = system_gradient.viewer().name("system_gradient"),
                J = abd.unique_point_id_to_J.cviewer().name("J"),
                is_fixed = body_id_is_fixed.cviewer().name("is_fixed")] __device__(int i) mutable
               {
                   auto  body_id = unique_point_id_to_body_id(i);
                   auto& dst     = affine_gradient(body_id);
                   auto& g       = gradient(i);


                   if(is_fixed(body_id) == BodyBoundaryType::Fixed)
                       return;

                   Vector12 G = J(i).T() * g;

                   eigen::atomic_add(dst, G);
                   abd_sys_add12_off(body_id * 12, G);
               });
}

void ABDSystem::_setup_abd_system_hessian(ABDSimData& sim_data,
                                          GIPCTripletMatrix& global_triplets,
                                          int fem_reserved_triplets,
                                          bool preconverted_abd_contacts)
{
    gipc::Timer timer("_setup_abd_system_hessian");
    using namespace muda;

    auto abd_body_count = sim_data.abd_fem_count_info().abd_body_num;
    static const bool s_no_small_abd_proj = [] {
        const char* e1 = std::getenv("STIFF_NO_SMALL_ABD_PROJ");
        const char* e2 = std::getenv("STIFF_NO_SMALL_DIRECT_CHOL");
        const char* e3 = std::getenv("STIFF_ABD_PRECOND_LEGACY");
        return (e1 && e1[0] && e1[0] != '0')
            || (e2 && e2[0] && e2[0] != '0')
            || (e3 && e3[0] && e3[0] != '0')
            || (std::getenv("STIFF_SPMV_DET") != nullptr)
            || (std::getenv("STIFF_DIAG_BINNED_GRAD") != nullptr)
            || (std::getenv("STIFF_AUDIT_ABDPRE") != nullptr)
            || (std::getenv("STIFF_CONV_BINNED") != nullptr);
    }();
    if(!s_no_small_abd_proj && !preconverted_abd_contacts
       && abd_body_count >= 1 && abd_body_count <= 4
       && global_triplets.fem_fem_contact_num == 0
       && global_triplets.abd_fem_contact_num == 0
       && fem_reserved_triplets == 0
       && m_num_joints == 0 && m_num_revolute_driving == 0
       && m_num_prismatic == 0 && m_num_prismatic_driving == 0
       && m_num_mag_body_pairs == 0
       && m_stitch_count == 0)
    {
        const int nb    = static_cast<int>(abd_body_count);
        const int nb3   = nb * 4;
        const int U     = nb3 * (nb3 + 1) / 2;
        const int raw_c = global_triplets.abd_abd_contact_num;
        // Write to [scratch_out .. scratch_out + U) first only if input range [start_in .. start_in + raw_c)
        // overlaps [0 .. U); copy U tiny blocks back if needed. In practice start_in == 0 when raw_c > 0,
        // so write at scratch_out = raw_c + 16 (disjoint from input!) and copy U <= 136 blocks, OR
        // write straight to 0 when raw_c == 0!
        const int start_in = global_triplets.h_abd_abd_contact_start_id;
        const int out_off  = (raw_c > 0) ? (start_in + raw_c + 16) : 0;
        const size_t need  = static_cast<size_t>(out_off + U) + 64ull;
        if(global_triplets.triplet_capacity() < need)
            global_triplets.reserve_triplets(need);
        const int tn = (raw_c > 32) ? 128 : 32;
        _fuse_small_abd_hessian_k<<<U, tn, 0, cudaStreamPerThread>>>(
            global_triplets.block_values(),
            global_triplets.block_row_indices(),
            global_triplets.block_col_indices(),
            sim_data.device.unique_point_id_to_J.viewer().data(),
            sim_data.unique_point_id_to_body_id().viewer().data(),
            sim_data.body_id_to_boundary_type().viewer().data(),
            abd_body_hessian.viewer().data(),
            start_in,
            raw_c,
            nb3,
            global_triplets.block_values() + out_off,
            global_triplets.block_row_indices() + out_off,
            global_triplets.block_col_indices() + out_off);
        if(out_off > 0)
        {
            CUDA_SAFE_CALL(cudaMemcpyAsync(
                global_triplets.block_values(),
                global_triplets.block_values() + out_off,
                (size_t)U * sizeof(Eigen::Matrix3d),
                cudaMemcpyDeviceToDevice,
                cudaStreamPerThread));
            CUDA_SAFE_CALL(cudaMemcpyAsync(
                global_triplets.block_row_indices(),
                global_triplets.block_row_indices() + out_off,
                (size_t)U * sizeof(int),
                cudaMemcpyDeviceToDevice,
                cudaStreamPerThread));
            CUDA_SAFE_CALL(cudaMemcpyAsync(
                global_triplets.block_col_indices(),
                global_triplets.block_col_indices() + out_off,
                (size_t)U * sizeof(int),
                cudaMemcpyDeviceToDevice,
                cudaStreamPerThread));
        }
        global_triplets.h_abd_abd_contact_start_id      = 0;
        global_triplets.abd_abd_contact_num             = U;
        global_triplets.global_collision_triplet_offset = U;
        global_triplets.global_triplet_offset           = U;
        return;
    }

    int bcooNum = 0;
    if(preconverted_abd_contacts)
    {
        bcooNum = global_triplets.abd_abd_contact_num;
    }
    else
    {
        if(global_triplets.abd_abd_contact_num)
        {
            const int abd_vert_bound = static_cast<int>(
                sim_data.abd_fem_count_info().abd_point_offset
                + sim_data.abd_fem_count_info().abd_point_num);
            converter3x3.convert(global_triplets,
                                 global_triplets.h_abd_abd_contact_start_id,
                                 global_triplets.abd_abd_contact_num,
                                 global_triplets.global_collision_triplet_offset,
                                 abd_vert_bound);
        }
        else
        {
            global_triplets.h_unique_key_number = 0;
        }
        bcooNum = global_triplets.h_unique_key_number;
        global_triplets.abd_abd_contact_num = bcooNum;
    }

    auto body_id_is_fixed = sim_data.body_id_to_boundary_type();

    auto unique_point_id_to_body_id = sim_data.unique_point_id_to_body_id();
    auto body_hessian_size          = abd_body_count;

    int joint_triplet_blocks = m_num_joints * 16;
    int revolute_driving_triplet_blocks = m_num_revolute_driving * 16;
    int prismatic_triplet_blocks = m_num_prismatic * 16;
    int prismatic_driving_triplet_blocks = m_num_prismatic_driving * 16;
    int mag_triplet_blocks = m_num_mag_body_pairs * 16;
    int stitch_triplet_blocks = m_stitch_count * 4;
    int new_triplet_offset =
        global_triplets.fem_fem_contact_num + global_triplets.abd_fem_contact_num * 4
        + (global_triplets.abd_abd_contact_num * 16 + abd_body_count * 10
           + joint_triplet_blocks + revolute_driving_triplet_blocks
           + prismatic_triplet_blocks + prismatic_driving_triplet_blocks
           + mag_triplet_blocks
           + stitch_triplet_blocks);
    const int scratch_offset = new_triplet_offset + std::max(0, fem_reserved_triplets);

    int h_abd_fem_contact_start_id = global_triplets.fem_fem_contact_num;
    int h_abd_abd_contact_start_id =
        h_abd_fem_contact_start_id + global_triplets.abd_fem_contact_num * 4;


    int write_offset = 0;

    if(getenv("STIFF_TRIPLET_DBG"))
        printf("[triplet-dbg] cap=%zu  ff=%d abdfem=%d abdabd=%d  abd_bodies=%d "
               "stitch=%d joints=%d  new_off=%d scratch_off=%d abd_abd_start=%d  first_write=%d\n",
               global_triplets.triplet_capacity(),
               global_triplets.fem_fem_contact_num, global_triplets.abd_fem_contact_num,
               global_triplets.abd_abd_contact_num, (int)abd_body_count,
               m_stitch_count, m_num_joints, new_triplet_offset, scratch_offset,
               h_abd_abd_contact_start_id,
               h_abd_abd_contact_start_id + scratch_offset + write_offset);

    if(!preconverted_abd_contacts)
    {
        const size_t need = static_cast<size_t>(scratch_offset)
                          + static_cast<size_t>(new_triplet_offset) + 65536ull;
        if(global_triplets.triplet_capacity() < need)
            global_triplets.reserve_triplets(need);
    }


    int number    = body_hessian_size;
    int threadNum = 256;

    LaunchCudaKernal_default(
        body_hessian_size,
        threadNum,
        0,
        write_abd_body_hessian,
        abd_body_hessian.viewer().data(),
        global_triplets.block_values(h_abd_abd_contact_start_id + scratch_offset + write_offset),
        global_triplets.block_row_indices(h_abd_abd_contact_start_id
                                          + scratch_offset + write_offset),
        global_triplets.block_col_indices(h_abd_abd_contact_start_id
                                          + scratch_offset + write_offset),
        (int)body_hessian_size);
    if(bcooNum)
    {
        {

        gipc::Timer timer("barrier_hessian");
        auto abd_J = sim_data.device.unique_point_id_to_J.viewer().data();
        auto is_fixed     = body_id_is_fixed.viewer().data();
        auto my_triplet   = global_triplets.block_values();
        auto my_rows      = global_triplets.block_row_indices();
        auto my_cols      = global_triplets.block_col_indices();
        auto body_id      = unique_point_id_to_body_id.viewer().data();
        int  start_input  = global_triplets.h_abd_abd_contact_start_id;
        int  start_output = scratch_offset + h_abd_abd_contact_start_id
                           + write_offset + 10 * body_hessian_size;

        LaunchCudaKernal_default(bcooNum,
                                 threadNum,
                                 0,
                                 write_barrier_hessian,
                                 my_triplet,
                                 my_rows,
                                 my_cols,
                                 abd_J,
                                 body_id,
                                 is_fixed,
                                 start_input,
                                 start_output,
                                 bcooNum);
        }
    }

    if(global_triplets.abd_fem_contact_num)
    {
        auto fem_point_offset = sim_data.abd_fem_count_info().abd_point_num;
        auto fem_count        = sim_data.abd_fem_count_info().fem_point_num;
        auto femb_type =
            muda::CBufferView<int>(fem_boundary_type, fem_point_offset, fem_count);

        ParallelFor()
            .kernel_name(__FUNCTION__)
            .apply(global_triplets.abd_fem_contact_num,
                   [point_to_body = unique_point_id_to_body_id.cviewer().name("body_id"),
                    btype = femb_type.cviewer().name("boundary_type"),
                    Js = sim_data.device.unique_point_id_to_J.cviewer().name("Js"),
                    triplet_out = global_triplets.block_values() + scratch_offset,
                    row_out = global_triplets.block_row_indices() + scratch_offset,
                    col_out = global_triplets.block_col_indices() + scratch_offset,
                    abd_fem_contact = global_triplets.block_values()
                                      + global_triplets.h_abd_fem_contact_start_id,

                    abd_fem_rows = global_triplets.block_row_indices()
                                   + global_triplets.h_abd_fem_contact_start_id,
                    abd_fem_cols = global_triplets.block_col_indices()
                                   + global_triplets.h_abd_fem_contact_start_id,
                    h_abd_fem_contact_start_id,
                    is_fixed = body_id_is_fixed.cviewer().name("is_fixed"),
                    abd_body_count,
                    fem_point_offset] __device__(int I) mutable
                   {
                       // 1. process upper : ABD-FEM
                       {
                           auto abd_fem_H3x3 = abd_fem_contact[I];
                           auto i_abd = abd_fem_rows[I];  // global point id
                           auto j_fem = abd_fem_cols[I];  // global point id

                           auto local_fem_point_id = j_fem - fem_point_offset;

                           auto body_id = point_to_body(i_abd);  // global body id

                           auto local_abd_point_id = i_abd;  // - abd_point_offset;
                           gipc::ABDJacobi J = Js(local_abd_point_id);
                           gipc::Matrix12x3 H = J.to_mat().transpose() * abd_fem_H3x3;
                           if(btype(local_fem_point_id) != 0
                              || is_fixed(body_id) == BodyBoundaryType::Fixed)
                           {
                               H.setZero();
                           }
                           for(int i = 0; i < 4; ++i)
                           {
                               triplet_out[h_abd_fem_contact_start_id + I * 4 + i] =
                                   H.block<3, 3>(i * 3, 0);
                               row_out[h_abd_fem_contact_start_id + I * 4 + i] =
                                   body_id * 4 + i;

                               col_out[h_abd_fem_contact_start_id + I * 4 + i] =
                                   abd_body_count * 4 + local_fem_point_id;
                           }
                       }
                   });
    }

    global_triplets.h_abd_abd_contact_start_id = h_abd_abd_contact_start_id;
    global_triplets.abd_abd_contact_num =
        16 * global_triplets.abd_abd_contact_num + abd_body_count * 10
        + joint_triplet_blocks + revolute_driving_triplet_blocks
        + prismatic_triplet_blocks + prismatic_driving_triplet_blocks
        + mag_triplet_blocks
        + stitch_triplet_blocks;

    // Write joint cross-body Hessian triplets
    if(m_num_joints > 0)
    {
        int joint_output_start = scratch_offset + h_abd_abd_contact_start_id
                                 + write_offset + 10 * body_hessian_size;
        if(bcooNum > 0)
            joint_output_start += 16 * bcooNum;

        ParallelFor(abd_small_block())
            .kernel_name("write_joint_cross_hessian")
            .apply(m_num_joints,
                   [joints        = m_joint_data.cviewer().name("joint_data"),
                    cross_hessian = m_joint_cross_hessian.cviewer().name("joint_cross_hessian"),
                    triplet_out   = global_triplets.block_values(),
                    row_out       = global_triplets.block_row_indices(),
                    col_out       = global_triplets.block_col_indices(),
                    joint_output_start] __device__(int j) mutable
                   {
                       auto& joint = joints(j);
                       int   pid   = joint.parent_body_id;
                       int   cid   = joint.child_body_id;

                       auto H_pc = cross_hessian(j);

                       int offset = joint_output_start + j * 16;
                       write_cross_body_triplet_cv2(
                           triplet_out, row_out, col_out, pid, cid, H_pc, offset);
                   });
    }

    // Write revolute driving cross-body Hessian triplets
    if(m_num_revolute_driving > 0)
    {
        int drv_output_start = scratch_offset + h_abd_abd_contact_start_id
                               + write_offset + 10 * body_hessian_size;
        if(bcooNum > 0)
            drv_output_start += 16 * bcooNum;
        drv_output_start += joint_triplet_blocks;  // after joint cross-hessians

        ParallelFor(abd_small_block())
            .kernel_name("write_revolute_driving_cross_hessian")
            .apply(m_num_revolute_driving,
                   [drvs          = m_revolute_driving_data.cviewer().name("drv_data"),
                    cross_hessian = m_revolute_driving_cross_hessian.cviewer().name("drv_cross_hessian"),
                    triplet_out   = global_triplets.block_values(),
                    row_out       = global_triplets.block_row_indices(),
                    col_out       = global_triplets.block_col_indices(),
                    drv_output_start] __device__(int j) mutable
                   {
                       auto& drv = drvs(j);
                       int   pid = drv.parent_body_id;
                       int   cid = drv.child_body_id;

                       auto H_pc = cross_hessian(j);

                       int offset = drv_output_start + j * 16;
                       write_cross_body_triplet_cv2(
                           triplet_out, row_out, col_out, pid, cid, H_pc, offset);
                   });
    }

    // Write prismatic constraint cross-body Hessian triplets
    if(m_num_prismatic > 0)
    {
        int pris_output_start = scratch_offset + h_abd_abd_contact_start_id
                                + write_offset + 10 * body_hessian_size;
        if(bcooNum > 0)
            pris_output_start += 16 * bcooNum;
        pris_output_start += joint_triplet_blocks;
        pris_output_start += revolute_driving_triplet_blocks;

        ParallelFor(abd_small_block())
            .kernel_name("write_prismatic_cross_hessian")
            .apply(m_num_prismatic,
                   [prisms        = m_prismatic_data.cviewer().name("prism_data"),
                    cross_hessian = m_prismatic_cross_hessian.cviewer().name("pris_cross_hessian"),
                    triplet_out   = global_triplets.block_values(),
                    row_out       = global_triplets.block_row_indices(),
                    col_out       = global_triplets.block_col_indices(),
                    pris_output_start] __device__(int j) mutable
                   {
                       auto& pj  = prisms(j);
                       int   pid = pj.parent_body_id;
                       int   cid = pj.child_body_id;

                       auto H_pc = cross_hessian(j);

                       int offset = pris_output_start + j * 16;
                       write_cross_body_triplet_cv2(
                           triplet_out, row_out, col_out, pid, cid, H_pc, offset);
                   });
    }

    // Write prismatic driving cross-body Hessian triplets
    if(m_num_prismatic_driving > 0)
    {
        int pris_drv_output_start = scratch_offset + h_abd_abd_contact_start_id
                                    + write_offset + 10 * body_hessian_size;
        if(bcooNum > 0)
            pris_drv_output_start += 16 * bcooNum;
        pris_drv_output_start += joint_triplet_blocks;
        pris_drv_output_start += revolute_driving_triplet_blocks;
        pris_drv_output_start += prismatic_triplet_blocks;

        ParallelFor(abd_small_block())
            .kernel_name("write_prismatic_driving_cross_hessian")
            .apply(m_num_prismatic_driving,
                   [drvs          = m_prismatic_driving_data.cviewer().name("pris_drv_data"),
                    cross_hessian = m_prismatic_driving_cross_hessian.cviewer().name("pris_drv_cross_hessian"),
                    triplet_out   = global_triplets.block_values(),
                    row_out       = global_triplets.block_row_indices(),
                    col_out       = global_triplets.block_col_indices(),
                    pris_drv_output_start] __device__(int j) mutable
                   {
                       auto& drv = drvs(j);
                       int   pid = drv.parent_body_id;
                       int   cid = drv.child_body_id;

                       auto H_pc = cross_hessian(j);

                       int offset = pris_drv_output_start + j * 16;
                       write_cross_body_triplet_cv2(
                           triplet_out, row_out, col_out, pid, cid, H_pc, offset);
                   });
    }

    // Write permanent-magnet movable-movable cross-body Hessian triplets
    if(m_num_mag_body_pairs > 0)
    {
        int mag_output_start = scratch_offset + h_abd_abd_contact_start_id
                               + write_offset + 10 * body_hessian_size;
        if(bcooNum > 0)
            mag_output_start += 16 * bcooNum;
        mag_output_start += joint_triplet_blocks;
        mag_output_start += revolute_driving_triplet_blocks;
        mag_output_start += prismatic_triplet_blocks;
        mag_output_start += prismatic_driving_triplet_blocks;

        ParallelFor(abd_small_block())
            .kernel_name("write_mag_cross_hessian")
            .apply(m_num_mag_body_pairs,
                   [body_pairs    = m_mag_body_pairs.cviewer().name("mag_body_pairs"),
                    cross_hessian = m_mag_cross_hessian.cviewer().name("mag_cross_hessian"),
                    triplet_out   = global_triplets.block_values(),
                    row_out       = global_triplets.block_row_indices(),
                    col_out       = global_triplets.block_col_indices(),
                    mag_output_start] __device__(int j) mutable
                   {
                       const auto& bp = body_pairs(j);
                       const auto  H_ab = cross_hessian(j);
                       const int   offset = mag_output_start + j * 16;
                       write_cross_body_triplet_cv2(
                           triplet_out, row_out, col_out, bp.body_a, bp.body_b, H_ab, offset);
                   });
    }

    // Write bilateral stitch spring ABD-FEM cross-Hessian triplets
    if(m_stitch_count > 0 && m_d_stitch_paired_vertex)
    {
        auto fem_point_offset = sim_data.abd_fem_count_info().abd_point_num;
        auto abd_pt_offset    = sim_data.abd_fem_count_info().abd_point_offset;
        int stitch_output_start = scratch_offset + h_abd_abd_contact_start_id
                                  + write_offset + 10 * body_hessian_size;
        if(bcooNum > 0)
            stitch_output_start += 16 * bcooNum;
        stitch_output_start += joint_triplet_blocks;
        stitch_output_start += revolute_driving_triplet_blocks;
        stitch_output_start += prismatic_triplet_blocks;
        stitch_output_start += prismatic_driving_triplet_blocks;
        stitch_output_start += mag_triplet_blocks;

        ParallelFor(abd_small_block())
            .kernel_name("write_stitch_cross_hessian")
            .apply(m_stitch_count,
                   [stitch_paired_vertex = m_d_stitch_paired_vertex,
                    stitch_abd_body_id   = m_d_stitch_abd_body_id,
                    stitch_fem_vertex_id = m_d_stitch_fem_vertex_id,
                    Js                   = sim_data.device.unique_point_id_to_J.cviewer().name("Js"),
                    is_fixed  = body_id_is_fixed.cviewer().name("is_fixed"),
                    triplet_out = global_triplets.block_values(),
                    row_out     = global_triplets.block_row_indices(),
                    col_out     = global_triplets.block_col_indices(),
                    abd_body_count,
                    fem_point_offset,
                    abd_pt_offset,
                    motionRate     = m_stitch_motion_rate,
                    rate           = m_stitch_rate,
                    stitch_output_start] __device__(int i) mutable
                   {
                       int abd_point_id = stitch_paired_vertex[i];
                       if(abd_point_id < 0)
                       {
                           // Not a stitch spring — zero out the 4 reserved blocks
                           int offset = stitch_output_start + i * 4;
                           for(int b = 0; b < 4; ++b)
                           {
                               triplet_out[offset + b].setZero();
                               row_out[offset + b] = 0;
                               col_out[offset + b] = 0;
                           }
                           return;
                       }

                       int body_id = stitch_abd_body_id[i];
                       double k = motionRate * rate * rate;

                       // J^T: 12x3 matrix
                       int local_abd_point_id = abd_point_id - static_cast<int>(abd_pt_offset);
                       gipc::ABDJacobi J = Js(local_abd_point_id);
                       gipc::Matrix3x12 Jmat = J.to_mat();

                       // Cross-Hessian = -k * J^T (12x3)
                       // Written as 4 blocks of 3x3: H_block[b] = -k * Jmat^T rows [3b..3b+2]
                       uint32_t fem_vid = stitch_fem_vertex_id[i];
                       int local_fem_id = static_cast<int>(fem_vid) - static_cast<int>(fem_point_offset);
                       int col_idx = abd_body_count * 4 + local_fem_id;

                       bool is_zero = (is_fixed(body_id) == BodyBoundaryType::Fixed);

                       int offset = stitch_output_start + i * 4;
                       for(int b = 0; b < 4; ++b)
                       {
                           if(is_zero)
                           {
                               triplet_out[offset + b].setZero();
                           }
                           else
                           {
                               // Block (b, 0) of J^T: rows [3b..3b+2], cols [0..2]
                               // J^T = Jmat^T, so J^T[3b+r][c] = Jmat[c][3b+r]
                               Eigen::Matrix3d block;
                               for(int r = 0; r < 3; ++r)
                                   for(int c = 0; c < 3; ++c)
                                       block(r, c) = -k * Jmat(c, b * 3 + r);
                               triplet_out[offset + b] = block;
                           }
                           row_out[offset + b] = body_id * 4 + b;
                           col_out[offset + b] = col_idx;
                       }
                   });
    }


    global_triplets.global_collision_triplet_offset = new_triplet_offset;
    global_triplets.global_triplet_offset = global_triplets.global_collision_triplet_offset;

    const size_t copy_blocks = static_cast<size_t>(new_triplet_offset - global_triplets.fem_fem_contact_num);
    if(copy_blocks > 0)
    {
        CUDA_SAFE_CALL(cudaMemcpyAsync(
            global_triplets.block_values() + global_triplets.fem_fem_contact_num,
            global_triplets.block_values() + scratch_offset + global_triplets.fem_fem_contact_num,
            copy_blocks * sizeof(Eigen::Matrix3d),
            cudaMemcpyDeviceToDevice));
        CUDA_SAFE_CALL(cudaMemcpyAsync(
            global_triplets.block_col_indices() + global_triplets.fem_fem_contact_num,
            global_triplets.block_col_indices() + scratch_offset + global_triplets.fem_fem_contact_num,
            copy_blocks * sizeof(int),
            cudaMemcpyDeviceToDevice));
        CUDA_SAFE_CALL(cudaMemcpyAsync(
            global_triplets.block_row_indices() + global_triplets.fem_fem_contact_num,
            global_triplets.block_row_indices() + scratch_offset + global_triplets.fem_fem_contact_num,
            copy_blocks * sizeof(int),
            cudaMemcpyDeviceToDevice));
    }
}

// ============================================================================
// Joint Constraint Gradient & Hessian
// ============================================================================

// [v0.9.5 PR3] Zero-stack 144-thread block kernel for constant-Hessian ABD joints
// (libuipc 12766c14 Part 4: cache constant joint Hessians & spread across threads).
__global__ void _build_abd_joint_hess_cache_k(const JointConstraintGPUData* __restrict__ joints,
                                              int                                         num_joints,
                                              Float                                       kappa_fallback,
                                              Matrix12x12* __restrict__                   cache_pp,
                                              Matrix12x12* __restrict__                   cache_cc,
                                              Matrix12x12* __restrict__                   cache_pc)
{
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if(j >= num_joints)
        return;
    Matrix12x12 H_pp, H_cc, H_pc;
    joint_constraint_hessian(joints[j], kappa_fallback, H_pp, H_cc, H_pc);
    cache_pp[j] = H_pp;
    cache_cc[j] = H_cc;
    cache_pc[j] = H_pc;
}

__global__ void _cal_abd_joint_block_k(const JointConstraintGPUData* __restrict__ joints,
                                       const Vector12* __restrict__               qs,
                                       Vector12* __restrict__                     affine_gradient,
                                       Matrix12x12* __restrict__                  cross_hessian,
                                       const Matrix12x12* __restrict__            cache_pp,
                                       const Matrix12x12* __restrict__            cache_cc,
                                       const Matrix12x12* __restrict__            cache_pc,
                                       const BodyBoundaryType* __restrict__       is_fixed,
                                       Float                                      kappa_fallback)
{
    const int j   = blockIdx.x;
    const int tid = threadIdx.x;  // 0..143

    __shared__ int    s_pid, s_cid, s_pfix, s_cfix;
    __shared__ double s_gp[12], s_gc[12];
    if(tid == 0)
    {
        const JointConstraintGPUData& joint = joints[j];
        const int pid = joint.parent_body_id;
        const int cid = joint.child_body_id;
        s_pid  = pid;
        s_cid  = cid;
        s_pfix = (is_fixed[pid] == BodyBoundaryType::Fixed) ? 1 : 0;
        s_cfix = (is_fixed[cid] == BodyBoundaryType::Fixed) ? 1 : 0;
        Vector12 gp, gc;
        joint_constraint_gradient(joint, qs[pid], qs[cid], kappa_fallback, gp, gc);
#pragma unroll
        for(int k = 0; k < 12; ++k)
        {
            s_gp[k] = gp(k);
            s_gc[k] = gc(k);
        }
    }
    __syncthreads();

    const int  pid   = s_pid;
    const int  cid   = s_cid;
    const bool p_fix = (s_pfix != 0);
    const bool c_fix = (s_cfix != 0);

    if(tid < 12)
    {
        if(!p_fix)
        {
            atomicAdd(&affine_gradient[pid](tid), s_gp[tid]);
            atomicAdd(&g_abd_sys_direct[pid * 12 + tid], s_gp[tid]);
        }
        if(!c_fix)
        {
            atomicAdd(&affine_gradient[cid](tid), s_gc[tid]);
            atomicAdd(&g_abd_sys_direct[cid * 12 + tid], s_gc[tid]);
        }
    }
    if(tid < 144)
    {
        if(!p_fix)
        {
            const double v = reinterpret_cast<const double*>(&cache_pp[j])[tid];
            if(v != 0.0)
                atomicAdd(&g_abd_hess_direct[(size_t)pid * 144 + tid], v);
        }
        if(!c_fix)
        {
            const double v = reinterpret_cast<const double*>(&cache_cc[j])[tid];
            if(v != 0.0)
                atomicAdd(&g_abd_hess_direct[(size_t)cid * 144 + tid], v);
        }
        reinterpret_cast<double*>(&cross_hessian[j])[tid] =
            (p_fix || c_fix) ? 0.0 : reinterpret_cast<const double*>(&cache_pc[j])[tid];
    }
}

void ABDSystem::_cal_abd_joint_gradient_and_hessian(ABDSimData& sim_data)
{
    if(m_num_joints == 0)
        return;

    gipc::Timer timer("_cal_abd_joint_gradient_and_hessian");
    using namespace muda;

    auto& abd = sim_data.device;
    auto  kappa_fallback = parms.joint_strength_ratio;  // fallback (per-joint kappa takes priority)
    auto  body_id_is_fixed = sim_data.body_id_to_boundary_type();

    m_joint_cross_hessian.resize(m_num_joints);

    static const bool s_no_block_joint = [] {
        const char* e = std::getenv("STIFF_NO_ABD_BLOCK_JOINT");
        return e && e[0] && e[0] != '0';
    }();
    if(!s_no_block_joint && !abd_strict_binned())
    {
        if(m_joint_hess_cached_num != m_num_joints || m_joint_hess_cached_kappa != kappa_fallback)
        {
            m_joint_hess_cache_pp.resize(m_num_joints);
            m_joint_hess_cache_cc.resize(m_num_joints);
            m_joint_hess_cache_pc.resize(m_num_joints);
            const int tn = 32;
            const int bn = (m_num_joints + tn - 1) / tn;
            _build_abd_joint_hess_cache_k<<<bn, tn, 0, cudaStreamPerThread>>>(
                m_joint_data.data(), m_num_joints, kappa_fallback,
                m_joint_hess_cache_pp.data(), m_joint_hess_cache_cc.data(),
                m_joint_hess_cache_pc.data());
            m_joint_hess_cached_num   = m_num_joints;
            m_joint_hess_cached_kappa = kappa_fallback;
        }
        _cal_abd_joint_block_k<<<m_num_joints, 144, 0, cudaStreamPerThread>>>(
            m_joint_data.data(),
            abd.body_id_to_q.data(),
            abd_gradient.data(),
            m_joint_cross_hessian.data(),
            m_joint_hess_cache_pp.data(),
            m_joint_hess_cache_cc.data(),
            m_joint_hess_cache_pc.data(),
            body_id_is_fixed.data(),
            kappa_fallback);
        return;
    }

    ParallelFor(256)
        .kernel_name(__FUNCTION__)
        .apply(m_num_joints,
               [joints          = m_joint_data.cviewer().name("joint_data"),
                qs              = abd.body_id_to_q.cviewer().name("qs"),
                affine_gradient = abd_gradient.viewer().name("abd_gradient"),
                system_gradient = system_gradient.viewer().name("system_gradient"),
                body_hessian    = abd_body_hessian.viewer().name("abd_body_hessian"),
                cross_hessian   = m_joint_cross_hessian.viewer().name("joint_cross_hessian"),
                is_fixed        = body_id_is_fixed.cviewer().name("is_fixed"),
                kappa_fallback] __device__(int j) mutable
               {
                   auto& joint = joints(j);
                   int   pid   = joint.parent_body_id;
                   int   cid   = joint.child_body_id;

                   auto& q_parent = qs(pid);
                   auto& q_child  = qs(cid);

                   bool parent_fixed = (is_fixed(pid) == BodyBoundaryType::Fixed);
                   bool child_fixed  = (is_fixed(cid) == BodyBoundaryType::Fixed);

                   Vector12 grad_parent, grad_child;
                   joint_constraint_gradient(joint, q_parent, q_child, kappa_fallback,
                                             grad_parent, grad_child);

                   Matrix12x12 H_pp, H_cc, H_pc;
                   joint_constraint_hessian(joint, kappa_fallback, H_pp, H_cc, H_pc);

                   // Add gradient to parent body (skip if fixed)
                   if(!parent_fixed)
                   {
                       eigen::atomic_add(affine_gradient(pid), grad_parent);
                       abd_sys_add12_off(pid * 12, grad_parent);
                       // Add self-body Hessian
                       abd_hess_add144(pid, H_pp);
                   }

                   // Add gradient to child body (skip if fixed)
                   if(!child_fixed)
                   {
                       eigen::atomic_add(affine_gradient(cid), grad_child);
                       abd_sys_add12_off(cid * 12, grad_child);
                       // Add self-body Hessian
                       abd_hess_add144(cid, H_cc);
                   }

                   // Store cross-body Hessian for triplet writing
                   // If either body is fixed, zero out the cross term
                   if(parent_fixed || child_fixed)
                       cross_hessian(j) = Matrix12x12::Zero();
                   else
                       cross_hessian(j) = H_pc;
               });
}


// ============================================================================
// Joint Constraint Initialization
// ============================================================================

void ABDSystem::init_joint_constraints(
    ABDSimData& sim_data,
    const std::vector<JointConstraintHostInfo>& host_joints)
{
    m_num_joints = static_cast<int>(host_joints.size());
    if(m_num_joints == 0)
        return;

    auto& abd = sim_data.device;

    // Build host-side GPU data: world-space positions for now
    std::vector<JointConstraintGPUData> host_gpu_data(m_num_joints);

    for(int j = 0; j < m_num_joints; j++)
    {
        auto& hj     = host_joints[j];
        auto& gj     = host_gpu_data[j];
        gj.parent_body_id = hj.parent_body_id;
        gj.child_body_id  = hj.child_body_id;
        gj.num_points     = hj.num_points;
        gj.kappa      = 0.0;

        for(int k = 0; k < kMaxJointConstraintPoints; k++)
        {
            if(k < hj.num_points)
            {
                gj.parent_xbar[k] = Vector3(hj.world_anchor[k].x(),
                                              hj.world_anchor[k].y(),
                                              hj.world_anchor[k].z());
                gj.child_xbar[k]  = gj.parent_xbar[k];
                gj.point_weight[k] = static_cast<Float>(hj.point_weight[k]);
            }
            else
            {
                gj.parent_xbar[k] = Vector3::Zero();
                gj.child_xbar[k]  = Vector3::Zero();
                gj.point_weight[k] = 0.0;
            }
        }

        gj.has_direction_constraint = hj.has_direction_constraint ? 1 : 0;
        if(hj.has_direction_constraint)
        {
            // Store world-space directions temporarily; converted to material below
            gj.parent_t_bar = Vector3(hj.world_tangent.x(), hj.world_tangent.y(), hj.world_tangent.z());
            gj.child_t_bar  = gj.parent_t_bar;
            gj.parent_n_bar = Vector3(hj.world_normal.x(), hj.world_normal.y(), hj.world_normal.z());
            gj.child_n_bar  = gj.parent_n_bar;
            gj.parent_b_bar = Vector3(hj.world_bitangent.x(), hj.world_bitangent.y(), hj.world_bitangent.z());
            gj.child_b_bar  = gj.parent_b_bar;
        }
        else
        {
            gj.parent_t_bar = gj.child_t_bar = Vector3::Zero();
            gj.parent_n_bar = gj.child_n_bar = Vector3::Zero();
            gj.parent_b_bar = gj.child_b_bar = Vector3::Zero();
        }
    }

    m_joint_data.resize(m_num_joints);
    m_joint_data.view().copy_from(host_gpu_data.data());
    invalidate_joint_hess_cache();
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    // Convert world-space positions to material coordinates and compute
    // mass-based stiffness: kappa = strength_ratio * (m_parent + m_child).
    // Matches rbs-uipc: joint energies have NO dt² factor — they act as stiff
    // penalty terms relative to kinetic energy in the IP formulation.
    using namespace muda;
    Float sr  = parms.joint_strength_ratio;

    ParallelFor(256)
        .kernel_name("convert_joint_world_to_material")
        .apply(m_num_joints,
               [joints    = m_joint_data.viewer().name("joint_data"),
                qs        = abd.body_id_to_q.cviewer().name("qs"),
                masses    = body_mass.cviewer().name("body_mass"),
                sr] __device__(int j) mutable
               {
                   auto& joint = joints(j);
                   int   pid   = joint.parent_body_id;
                   int   cid   = joint.child_body_id;

                   Float mass_sum = masses(pid) + masses(cid);
                   joint.kappa = sr * mass_sum;

                   Vector3 p_parent = qs(pid).segment<3>(0);
                   Vector3 p_child  = qs(cid).segment<3>(0);

                   Matrix3x3 A_parent;
                   A_parent.row(0) = qs(pid).segment<3>(3).transpose();
                   A_parent.row(1) = qs(pid).segment<3>(6).transpose();
                   A_parent.row(2) = qs(pid).segment<3>(9).transpose();

                   Matrix3x3 A_child;
                   A_child.row(0) = qs(cid).segment<3>(3).transpose();
                   A_child.row(1) = qs(cid).segment<3>(6).transpose();
                   A_child.row(2) = qs(cid).segment<3>(9).transpose();

                   Matrix3x3 A_parent_inv = eigen::inverse(A_parent);
                   Matrix3x3 A_child_inv  = eigen::inverse(A_child);

                   for(int k = 0; k < joint.num_points; k++)
                   {
                       Vector3 world_pos = joint.parent_xbar[k];
                       joint.parent_xbar[k] = A_parent_inv * (world_pos - p_parent);
                       joint.child_xbar[k]  = A_child_inv * (world_pos - p_child);
                   }

                   if(joint.has_direction_constraint)
                   {
                       // Direction vectors: d_bar = A_inv * d_world (rotation only)
                       joint.parent_t_bar = A_parent_inv * joint.parent_t_bar;
                       joint.child_t_bar  = A_child_inv  * joint.child_t_bar;
                       joint.parent_n_bar = A_parent_inv * joint.parent_n_bar;
                       joint.child_n_bar  = A_child_inv  * joint.child_n_bar;
                       joint.parent_b_bar = A_parent_inv * joint.parent_b_bar;
                       joint.child_b_bar  = A_child_inv  * joint.child_b_bar;
                   }
               });

    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    // Log computed stiffness for the first joint
    if(m_num_joints > 0)
    {
        std::vector<JointConstraintGPUData> dbg(1);
        m_joint_data.view().subview(0, 1).copy_to(dbg.data());
        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        std::cout << "[ABDSystem] Initialized " << m_num_joints << " joint constraints "
                  << "(strength_ratio=" << sr
                  << ", kappa[0]=" << dbg[0].kappa << ")." << std::endl;
    }
}


// ============================================================================
// Revolute Driving Joint Initialization
// ============================================================================

void ABDSystem::init_revolute_driving(
    ABDSimData& sim_data,
    const std::vector<JointAngleControlInfo>& controls,
    const std::vector<JointConstraintHostInfo>& host_joints)
{
    m_num_revolute_driving = static_cast<int>(controls.size());
    if(m_num_revolute_driving == 0)
        return;

    auto& abd = sim_data.device;

    std::vector<RevoluteDrivingGPUData> host_data(m_num_revolute_driving);

    for(int i = 0; i < m_num_revolute_driving; i++)
    {
        auto& ctrl = controls[i];
        auto& drv  = host_data[i];

        int ji = ctrl.constraint_index;
        if(ji < 0 || ji >= static_cast<int>(host_joints.size()))
            continue;

        auto& hj = host_joints[ji];
        drv.parent_body_id = hj.parent_body_id;
        drv.child_body_id  = hj.child_body_id;

        Eigen::Vector3d axis = ctrl.axis_dir.normalized();
        Eigen::Vector3d n    = ctrl.n_dir.normalized();
        Eigen::Vector3d m    = axis.cross(n).normalized();

        drv.p_bar  = Vector3(n.x(), n.y(), n.z());
        drv.pN_bar = Vector3(m.x(), m.y(), m.z());
        drv.q_bar  = Vector3(n.x(), n.y(), n.z());
        drv.qN_bar = Vector3(m.x(), m.y(), m.z());

        drv.stiffness              = 0.0;  // computed on GPU using body masses
        drv.initial_angle_offset   = static_cast<Float>(ctrl.initial_angle_offset);
        drv.target_angle           = static_cast<Float>(ctrl.target_angle - ctrl.initial_angle_offset);
        drv.ext_torque             = static_cast<Float>(ctrl.ext_torque);  // [force-control]
        // [joint limit FIX] the ctrl's URDF/API limits were NEVER copied into
        // the GPU driving data — drv.lower/upper stayed at their +-1e30 "none"
        // defaults, so the limit penalty could never fire (a limited passive
        // hinge swung straight through its bounds; regression
        // test_passive_revolute case B). Same relative frame as target_angle:
        // shift by initial_angle_offset.
        drv.lower_limit = static_cast<Float>(ctrl.lower_limit - ctrl.initial_angle_offset);
        drv.upper_limit = static_cast<Float>(ctrl.upper_limit - ctrl.initial_angle_offset);
        // [audit v0.8.5.1] the runtime angle is atan2-based, range (-pi, pi].
        // A REAL limit (not the +-1e30 "none" sentinel) shifted outside that
        // range by a large initial_angle_offset can never fire — warn loudly at
        // init instead of silently disabling one side of the limit.
        {
            const double kPi = 3.14159265358979323846;
            const bool real_lo = std::abs(ctrl.lower_limit) < 1e29;
            const bool real_up = std::abs(ctrl.upper_limit) < 1e29;
            if((real_lo && drv.lower_limit < -kPi) || (real_up && drv.upper_limit > kPi))
                fprintf(stderr,
                        "[revolute-limit][WARN] joint %d: limit(s) shifted by "
                        "initial_angle_offset=%.6f land outside the atan2 angle "
                        "range (-pi, pi]: lower=%.6f upper=%.6f — the out-of-range "
                        "side(s) can NEVER trigger. Re-express the limits relative "
                        "to the initial pose.\n",
                        ji, ctrl.initial_angle_offset,
                        (double)drv.lower_limit, (double)drv.upper_limit);
        }
    }

    m_revolute_driving_data.resize(m_num_revolute_driving);
    m_revolute_driving_data.view().copy_from(host_data.data());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    // Compute mass-based stiffness and convert directions to material space on GPU.
    // K = strength_ratio * ctrl.strength_ratio * (m_parent + m_child)
    // Matches rbs-uipc: kappa = strength_ratio * (m_i + m_j), NO dt² factor.
    // Joint energies are intentionally NOT scaled by dt² so they act as very
    // stiff penalty terms relative to kinetic energy in the IP formulation.
    using namespace muda;
    Float sr  = parms.revolute_driving_strength_ratio;
    Float lsr = parms.joint_limit_strength_ratio;  // [joint limit] mass-scaled penalty stiffness

    // Upload per-joint strength ratios to a temp buffer
    std::vector<Float> host_ctrl_sr(m_num_revolute_driving, 1.0);
    for(int i = 0; i < m_num_revolute_driving && i < static_cast<int>(controls.size()); i++)
        host_ctrl_sr[i] = static_cast<Float>(controls[i].strength_ratio);

    muda::DeviceBuffer<Float> d_ctrl_sr(m_num_revolute_driving);
    d_ctrl_sr.view().copy_from(host_ctrl_sr.data());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    ParallelFor(256)
        .kernel_name("init_driving_stiffness_and_material_dirs")
        .apply(m_num_revolute_driving,
               [drvs     = m_revolute_driving_data.viewer().name("revolute_driving"),
                qs       = abd.body_id_to_q.cviewer().name("qs"),
                masses   = body_mass.cviewer().name("body_mass"),
                ctrl_sr  = d_ctrl_sr.cviewer().name("ctrl_sr"),
                sr, lsr] __device__(int i) mutable
               {
                   auto& drv = drvs(i);
                   int pid = drv.parent_body_id;
                   int cid = drv.child_body_id;

                   Float mass_sum = masses(pid) + masses(cid);
                   drv.stiffness = sr * ctrl_sr(i) * mass_sum;
                   drv.limit_stiffness = lsr * mass_sum;  // [joint limit] mass-scaled penalty

                   Matrix3x3 A_parent;
                   A_parent.row(0) = qs(pid).segment<3>(3).transpose();
                   A_parent.row(1) = qs(pid).segment<3>(6).transpose();
                   A_parent.row(2) = qs(pid).segment<3>(9).transpose();

                   Matrix3x3 A_child;
                   A_child.row(0) = qs(cid).segment<3>(3).transpose();
                   A_child.row(1) = qs(cid).segment<3>(6).transpose();
                   A_child.row(2) = qs(cid).segment<3>(9).transpose();

                   Matrix3x3 A_parent_inv = eigen::inverse(A_parent);
                   Matrix3x3 A_child_inv  = eigen::inverse(A_child);

                   drv.p_bar  = (A_parent_inv * drv.p_bar).normalized();
                   drv.pN_bar = (A_parent_inv * drv.pN_bar).normalized();
                   drv.q_bar  = (A_child_inv  * drv.q_bar).normalized();
                   drv.qN_bar = (A_child_inv  * drv.qN_bar).normalized();
               });

    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    if(m_num_revolute_driving > 0)
    {
        std::vector<RevoluteDrivingGPUData> dbg(1);
        m_revolute_driving_data.view().subview(0, 1).copy_to(dbg.data());
        CUDA_SAFE_CALL(cudaDeviceSynchronize());
        std::cout << "[ABDSystem] Initialized " << m_num_revolute_driving
                  << " revolute driving joints (strength_ratio=" << sr
                  << ", K[0]=" << dbg[0].stiffness << ")." << std::endl;
    }
}


// ============================================================================
// Update Revolute Driving Targets (per frame from UI)
// ============================================================================

void ABDSystem::update_revolute_driving_targets(
    ABDSimData& sim_data,
    const std::vector<JointAngleControlInfo>& controls,
    double substep_ratio)
{
    if(controls.empty() || m_num_revolute_driving == 0)
        return;

    using namespace muda;
    auto& abd = sim_data.device;
    int n = m_num_revolute_driving;

    std::vector<DrivingCtrlPacked> host_ctrl(n);
    for(int i = 0; i < n && i < static_cast<int>(controls.size()); i++)
    {
        host_ctrl[i].target_angle   = static_cast<Float>(controls[i].target_angle);
        host_ctrl[i].strength_ratio = static_cast<Float>(controls[i].strength_ratio);
        host_ctrl[i].ext_torque     = static_cast<Float>(controls[i].ext_torque);  // [force-control]
    }

    muda::DeviceBuffer<DrivingCtrlPacked> d_ctrl(n);
    d_ctrl.view().copy_from(host_ctrl.data());

    Float kMaxStepPerFrame = parms.max_revolute_step_per_frame;
    Float sr = parms.revolute_driving_strength_ratio;

    ParallelFor(256)
        .kernel_name("update_revolute_driving_targets_gpu")
        .apply(n,
               [drvs    = m_revolute_driving_data.viewer().name("revolute_driving"),
                q_prev  = abd.body_id_to_q_prev.cviewer().name("q_prev"),
                masses  = body_mass.cviewer().name("body_mass"),
                ctrls   = d_ctrl.cviewer().name("ctrls"),
                sr, kMaxStepPerFrame,
                ratio = static_cast<Float>(substep_ratio)] __device__(int i) mutable
               {
                   auto& drv = drvs(i);
                   int pid = drv.parent_body_id;
                   int cid = drv.child_body_id;

                   const auto& q1 = q_prev(pid);
                   const auto& q2 = q_prev(cid);

                   Matrix3x3 A1, A2;
                   A1.row(0) = q1.segment<3>(3).transpose();
                   A1.row(1) = q1.segment<3>(6).transpose();
                   A1.row(2) = q1.segment<3>(9).transpose();
                   A2.row(0) = q2.segment<3>(3).transpose();
                   A2.row(1) = q2.segment<3>(6).transpose();
                   A2.row(2) = q2.segment<3>(9).transpose();

                   Vector3 p  = A1 * drv.p_bar;
                   Vector3 pN = A1 * drv.pN_bar;
                   Vector3 q  = A2 * drv.q_bar;
                   Vector3 qN = A2 * drv.qN_bar;

                   Float cos_prev = Float(0.5) * (p.dot(q) + pN.dot(qN));
                   Float sin_prev = Float(0.5) * (q.dot(pN) - qN.dot(p));
                   Float theta_prev = atan2(sin_prev, cos_prev);

                   Float desired_goal = ctrls(i).target_angle - drv.initial_angle_offset;
                   Float diff = desired_goal - theta_prev;
                   const Float TWO_PI = Float(2.0 * 3.14159265358979323846);
                   diff = diff - TWO_PI * round(diff / TWO_PI);
                   diff = (diff >  kMaxStepPerFrame) ?  kMaxStepPerFrame :
                          (diff < -kMaxStepPerFrame) ? -kMaxStepPerFrame : diff;

                   drv.target_angle = theta_prev + diff * ratio;  // [drive-substep]

                   Float mass_sum = masses(pid) + masses(cid);
                   drv.stiffness = sr * ctrls(i).strength_ratio * mass_sum;
                   drv.ext_torque = ctrls(i).ext_torque;  // [force-control] live sync

                   // [limit lagged active-set] once-per-frame state machine on
                   // theta_prev (last frame's CONVERGED angle):
                   //   engage  : theta actually crossed a bound;
                   //   release : the converged angle sits back INSIDE the bound
                   //             — with a two-sided frame spring that can only
                   //             happen when the spring ended up PULLING the
                   //             joint toward the bound (multiplier sign test:
                   //             a one-sided limit must never pull). A pressed
                   //             joint converges slightly OUTSIDE the bound
                   //             (depth ~ torque/K_lim), so it stays engaged
                   //             with no flip-flop.
                   if(drv.limit_stiffness > Float(0))
                   {
                       if(drv.limit_active == 0)
                       {
                           if(theta_prev < drv.lower_limit)      drv.limit_active = -1;
                           else if(theta_prev > drv.upper_limit) drv.limit_active = +1;
                       }
                       else if(drv.limit_active < 0)
                       {
                           if(theta_prev > drv.lower_limit) drv.limit_active = 0;
                       }
                       else
                       {
                           if(theta_prev < drv.upper_limit) drv.limit_active = 0;
                       }
                   }
               });
}


// ============================================================================
// Revolute Driving Energy
// ============================================================================

extern void abd_reduce_sum_to_slot(const Float* in, int n, Float* out, cudaStream_t stream);

Float ABDSystem::cal_abd_revolute_driving_energy(ABDSimData& sim_data,
                                                  bool copy_to_host,
                                                  cudaStream_t stream,
                                                  Float* direct_out)
{
    using namespace muda;
    if(m_num_revolute_driving == 0)
        return 0;

    auto& abd = sim_data.device;
    if((int)m_revolute_driving_energy_per.size() != m_num_revolute_driving)
        m_revolute_driving_energy_per.resize(m_num_revolute_driving);

    ParallelFor(abd_small_block(), stream)
        .kernel_name("cal_revolute_driving_energy")
        .apply(m_num_revolute_driving,
               [energies = m_revolute_driving_energy_per.viewer().name("energies"),
                drvs     = m_revolute_driving_data.cviewer().name("drvs"),
                qs       = abd.body_id_to_q.cviewer().name("qs")] __device__(int i) mutable
               {
                   auto& drv = drvs(i);
                   energies(i) = revolute_driving_energy(drv, qs(drv.parent_body_id),
                                                              qs(drv.child_body_id))
                                 // [joint limit FIX] the one-sided limit energy
                                 // was implemented but NEVER wired in — add it
                                 // so limits act (incl. passive joints, whose
                                 // driving term is zero).
                                 + revolute_limit_energy(drv, qs(drv.parent_body_id),
                                                              qs(drv.child_body_id));
               });

    if(direct_out != nullptr)
    {
        abd_reduce_sum_to_slot(m_revolute_driving_energy_per.data(), m_num_revolute_driving, direct_out, stream);
        return 0.0;
    }
    muda::DeviceReduce().Sum(
        m_revolute_driving_energy_per.data(), m_revolute_driving_energy.data(),
        m_num_revolute_driving);

    return copy_to_host ? Float(m_revolute_driving_energy) : 0.0;
}


// ============================================================================
// Revolute Driving Gradient & Hessian
// ============================================================================

// [v0.9.5 PR3] Zero-stack 144-thread block kernel for ABD revolute driving + limit Hessian.
// Eliminates 6,912 B of local Matrix12x12 stack spill and 144 serial atomicAdds per joint.
__device__ __forceinline__ void _revolute_driving_rank2_vecs(
    const RevoluteDrivingGPUData& drv,
    const Vector12&               q1,
    const Vector12&               q2,
    double                        ds1[12],
    double                        ds2[12],
    double                        dc1[12],
    double                        dc2[12])
{
    const Matrix3x3 A1 = extract_A(q1);
    const Matrix3x3 A2 = extract_A(q2);
    const Vector3   p  = A1 * drv.p_bar;
    const Vector3   pN = A1 * drv.pN_bar;
    const Vector3   q  = A2 * drv.q_bar;
    const Vector3   qN = A2 * drv.qN_bar;

    const Float cos_tgt = cos(drv.target_angle);
    const Float sin_tgt = sin(drv.target_angle);

    const Vector3 ds_dp  = -0.5 * (cos_tgt * qN + sin_tgt * q);
    const Vector3 ds_dpN =  0.5 * (cos_tgt * q  - sin_tgt * qN);
    const Vector3 ds_dq  =  0.5 * (cos_tgt * pN - sin_tgt * p);
    const Vector3 ds_dqN = -0.5 * (cos_tgt * p  + sin_tgt * pN);

    const Vector3 dc_dp  =  ds_dpN;
    const Vector3 dc_dpN = -ds_dp;
    const Vector3 dc_dq  = -ds_dqN;
    const Vector3 dc_dqN =  ds_dq;

    auto pack = [](const Vector3& xb1, const Vector3& g1,
                   const Vector3& xb2, const Vector3& g2, double out[12]) {
        out[0]  = 0.0; out[1] = 0.0; out[2] = 0.0;
        out[3]  = xb1(0) * g1(0) + xb2(0) * g2(0);
        out[4]  = xb1(1) * g1(0) + xb2(1) * g2(0);
        out[5]  = xb1(2) * g1(0) + xb2(2) * g2(0);
        out[6]  = xb1(0) * g1(1) + xb2(0) * g2(1);
        out[7]  = xb1(1) * g1(1) + xb2(1) * g2(1);
        out[8]  = xb1(2) * g1(1) + xb2(2) * g2(1);
        out[9]  = xb1(0) * g1(2) + xb2(0) * g2(2);
        out[10] = xb1(1) * g1(2) + xb2(1) * g2(2);
        out[11] = xb1(2) * g1(2) + xb2(2) * g2(2);
    };
    pack(drv.p_bar, ds_dp, drv.pN_bar, ds_dpN, ds1);
    pack(drv.q_bar, ds_dq, drv.qN_bar, ds_dqN, ds2);
    pack(drv.p_bar, dc_dp, drv.pN_bar, dc_dpN, dc1);
    pack(drv.q_bar, dc_dq, drv.qN_bar, dc_dqN, dc2);
}

__global__ void _cal_abd_revolute_driving_block_k(
    const RevoluteDrivingGPUData* __restrict__ drvs,
    const Vector12* __restrict__               qs,
    Vector12* __restrict__                     affine_gradient,
    Matrix12x12* __restrict__                  cross_hessian,
    const BodyBoundaryType* __restrict__       is_fixed)
{
    const int i   = blockIdx.x;
    const int tid = threadIdx.x;  // 0..143

    __shared__ int    s_pid, s_cid, s_pfix, s_cfix, s_has_lim;
    __shared__ double s_K, s_lK;
    __shared__ double s_g1[12], s_g2[12];
    __shared__ double s_ds1[12], s_ds2[12], s_dc1[12], s_dc2[12];
    __shared__ double s_lds1[12], s_lds2[12], s_ldc1[12], s_ldc2[12];

    if(tid == 0)
    {
        const RevoluteDrivingGPUData drv = drvs[i];
        const int pid = drv.parent_body_id;
        const int cid = drv.child_body_id;
        s_pid  = pid;
        s_cid  = cid;
        s_pfix = (is_fixed[pid] == BodyBoundaryType::Fixed) ? 1 : 0;
        s_cfix = (is_fixed[cid] == BodyBoundaryType::Fixed) ? 1 : 0;
        s_K    = drv.stiffness;

        const Vector12 q1 = qs[pid];
        const Vector12 q2 = qs[cid];
        Vector12 g1, g2;
        revolute_driving_gradient(drv, q1, q2, g1, g2);
        _revolute_driving_rank2_vecs(drv, q1, q2, s_ds1, s_ds2, s_dc1, s_dc2);

        if(drv.limit_stiffness > Float(0) && drv.limit_active != 0)
        {
            s_has_lim = 1;
            RevoluteDrivingGPUData d = drv;
            d.target_angle = (drv.limit_active < 0) ? drv.lower_limit : drv.upper_limit;
            d.stiffness    = drv.limit_stiffness;
            d.ext_torque   = Float(0);
            s_lK           = d.stiffness;
            Vector12 lg1, lg2;
            revolute_driving_gradient(d, q1, q2, lg1, lg2);
            g1 += lg1;
            g2 += lg2;
            _revolute_driving_rank2_vecs(d, q1, q2, s_lds1, s_lds2, s_ldc1, s_ldc2);
        }
        else
        {
            s_has_lim = 0;
            s_lK      = 0.0;
        }
#pragma unroll
        for(int k = 0; k < 12; ++k)
        {
            s_g1[k] = g1(k);
            s_g2[k] = g2(k);
        }
    }
    __syncthreads();

    const int  pid   = s_pid;
    const int  cid   = s_cid;
    const bool p_fix = (s_pfix != 0);
    const bool c_fix = (s_cfix != 0);

    if(tid < 12)
    {
        if(!p_fix)
        {
            atomicAdd(&affine_gradient[pid](tid), s_g1[tid]);
            atomicAdd(&g_abd_sys_direct[pid * 12 + tid], s_g1[tid]);
        }
        if(!c_fix)
        {
            atomicAdd(&affine_gradient[cid](tid), s_g2[tid]);
            atomicAdd(&g_abd_sys_direct[cid * 12 + tid], s_g2[tid]);
        }
    }
    if(tid < 144)
    {
        constexpr double beta = 0.02;
        const int        r    = tid % 12;  // Eigen column-major: tid = c * 12 + r
        const int        c    = tid / 12;
        const double     K    = s_K;
        const bool       has_lim = (s_has_lim != 0);
        const double     lK      = s_lK;

        if(!p_fix)
        {
            double h11 = K * (s_ds1[r] * s_ds1[c] + beta * s_dc1[r] * s_dc1[c]);
            if(has_lim)
                h11 += lK * (s_lds1[r] * s_lds1[c] + beta * s_ldc1[r] * s_ldc1[c]);
            if(h11 != 0.0)
                atomicAdd(&g_abd_hess_direct[(size_t)pid * 144 + tid], h11);
        }
        if(!c_fix)
        {
            double h22 = K * (s_ds2[r] * s_ds2[c] + beta * s_dc2[r] * s_dc2[c]);
            if(has_lim)
                h22 += lK * (s_lds2[r] * s_lds2[c] + beta * s_ldc2[r] * s_ldc2[c]);
            if(h22 != 0.0)
                atomicAdd(&g_abd_hess_direct[(size_t)cid * 144 + tid], h22);
        }
        double h12 = 0.0;
        if(!p_fix && !c_fix)
        {
            h12 = K * (s_ds1[r] * s_ds2[c] + beta * s_dc1[r] * s_dc2[c]);
            if(has_lim)
                h12 += lK * (s_lds1[r] * s_lds2[c] + beta * s_ldc1[r] * s_ldc2[c]);
        }
        reinterpret_cast<double*>(&cross_hessian[i])[tid] = h12;
    }
}

void ABDSystem::_cal_abd_revolute_driving_gradient_and_hessian(ABDSimData& sim_data)
{
    if(m_num_revolute_driving == 0)
        return;

    using namespace muda;
    auto& abd = sim_data.device;
    auto  body_id_is_fixed = sim_data.body_id_to_boundary_type();

    m_revolute_driving_cross_hessian.resize(m_num_revolute_driving);

    static const bool s_no_block_joint = [] {
        const char* e = std::getenv("STIFF_NO_ABD_BLOCK_JOINT");
        return e && e[0] && e[0] != '0';
    }();
    if(!s_no_block_joint && !abd_strict_binned())
    {
        _cal_abd_revolute_driving_block_k<<<m_num_revolute_driving, 144, 0, cudaStreamPerThread>>>(
            m_revolute_driving_data.data(),
            abd.body_id_to_q.data(),
            abd_gradient.data(),
            m_revolute_driving_cross_hessian.data(),
            body_id_is_fixed.data());
        return;
    }

    ParallelFor(abd_small_block())
        .kernel_name("cal_revolute_driving_grad_hess")
        .apply(m_num_revolute_driving,
               [drvs            = m_revolute_driving_data.cviewer().name("drvs"),
                qs               = abd.body_id_to_q.cviewer().name("qs"),
                affine_gradient  = abd_gradient.viewer().name("abd_gradient"),
                sys_gradient     = system_gradient.viewer().name("system_gradient"),
                body_hessian     = abd_body_hessian.viewer().name("abd_body_hessian"),
                cross_hessian    = m_revolute_driving_cross_hessian.viewer().name("drv_cross_hessian"),
                is_fixed         = body_id_is_fixed.cviewer().name("is_fixed")] __device__(int i) mutable
               {
                   auto& drv = drvs(i);
                   int pid = drv.parent_body_id;
                   int cid = drv.child_body_id;

                   auto& q1 = qs(pid);
                   auto& q2 = qs(cid);

                   bool p_fixed = (is_fixed(pid) == BodyBoundaryType::Fixed);
                   bool c_fixed = (is_fixed(cid) == BodyBoundaryType::Fixed);

                   Vector12 grad1, grad2;
                   revolute_driving_gradient(drv, q1, q2, grad1, grad2);

                   Matrix12x12 H_11, H_22, H_12;
                   revolute_driving_hessian(drv, q1, q2, H_11, H_22, H_12);

                   // [joint limit FIX] wire one-sided limit only when active
                   if(drv.limit_stiffness > Float(0) && drv.limit_active != 0)
                   {
                       Vector12    lg1, lg2;
                       Matrix12x12 lH11, lH22, lH12;
                       revolute_limit_gradient_hessian(drv, q1, q2, lg1, lg2,
                                                       lH11, lH22, lH12);
                       grad1 += lg1; grad2 += lg2;
                       H_11 += lH11; H_22 += lH22; H_12 += lH12;
                   }

                   if(!p_fixed)
                   {
                       eigen::atomic_add(affine_gradient(pid), grad1);
                       abd_sys_add12_off(pid * 12, grad1);
                       abd_hess_add144(pid, H_11);
                   }

                   if(!c_fixed)
                   {
                       eigen::atomic_add(affine_gradient(cid), grad2);
                       abd_sys_add12_off(cid * 12, grad2);
                       abd_hess_add144(cid, H_22);
                   }

                   if(p_fixed || c_fixed)
                       cross_hessian(i) = Matrix12x12::Zero();
                   else
                       cross_hessian(i) = H_12;
               });
}


// ============================================================================
// Prismatic Joint Constraint Initialization
// ============================================================================

void ABDSystem::init_prismatic_constraints(
    ABDSimData& sim_data,
    const std::vector<PrismaticJointHostInfo>& host_prismatic)
{
    m_num_prismatic = static_cast<int>(host_prismatic.size());
    if(m_num_prismatic == 0)
        return;

    auto& abd = sim_data.device;

    std::vector<PrismaticJointGPUData> host_gpu(m_num_prismatic);

    for(int i = 0; i < m_num_prismatic; i++)
    {
        auto& hp = host_prismatic[i];
        auto& gp = host_gpu[i];

        gp.parent_body_id = hp.parent_body_id;
        gp.child_body_id  = hp.child_body_id;

        gp.Cp_bar = Vector3(hp.world_center.x(), hp.world_center.y(), hp.world_center.z());
        gp.Cq_bar = gp.Cp_bar;

        Eigen::Vector3d t = hp.world_axis.normalized();
        Eigen::Vector3d n = hp.world_normal.normalized();
        Eigen::Vector3d b = hp.world_bitangent.normalized();

        gp.tp_bar = Vector3(t.x(), t.y(), t.z());
        gp.tq_bar = gp.tp_bar;
        gp.np_bar = Vector3(n.x(), n.y(), n.z());
        gp.nq_bar = gp.np_bar;
        gp.bp_bar = Vector3(b.x(), b.y(), b.z());
        gp.bq_bar = gp.bp_bar;
    }

    m_prismatic_data.resize(m_num_prismatic);
    m_prismatic_data.view().copy_from(host_gpu.data());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    Float sr = parms.prismatic_strength_ratio;

    using namespace muda;
    ParallelFor(256)
        .kernel_name("init_prismatic_constraints_material")
        .apply(m_num_prismatic,
               [prisms = m_prismatic_data.viewer().name("prismatic_data"),
                qs     = abd.body_id_to_q.cviewer().name("qs"),
                masses = body_mass.cviewer().name("body_mass"),
                sr] __device__(int i) mutable
               {
                   auto& pj = prisms(i);
                   int pid = pj.parent_body_id;
                   int cid = pj.child_body_id;

                   Matrix3x3 Ap, Ac;
                   Ap.row(0) = qs(pid).segment<3>(3).transpose();
                   Ap.row(1) = qs(pid).segment<3>(6).transpose();
                   Ap.row(2) = qs(pid).segment<3>(9).transpose();
                   Ac.row(0) = qs(cid).segment<3>(3).transpose();
                   Ac.row(1) = qs(cid).segment<3>(6).transpose();
                   Ac.row(2) = qs(cid).segment<3>(9).transpose();

                   Matrix3x3 Ap_inv = eigen::inverse(Ap);
                   Matrix3x3 Ac_inv = eigen::inverse(Ac);

                   Vector3 pp = qs(pid).segment<3>(0);
                   Vector3 pc = qs(cid).segment<3>(0);

                   pj.Cp_bar = Ap_inv * (pj.Cp_bar - pp);
                   pj.Cq_bar = Ac_inv * (pj.Cq_bar - pc);

                   pj.tp_bar = (Ap_inv * pj.tp_bar).normalized();
                   pj.tq_bar = (Ac_inv * pj.tq_bar).normalized();
                   pj.np_bar = (Ap_inv * pj.np_bar).normalized();
                   pj.nq_bar = (Ac_inv * pj.nq_bar).normalized();
                   pj.bp_bar = (Ap_inv * pj.bp_bar).normalized();
                   pj.bq_bar = (Ac_inv * pj.bq_bar).normalized();
               });
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    std::cout << "[ABDSystem] Initialized " << m_num_prismatic
              << " prismatic joint constraints (strength_ratio=" << sr << ")." << std::endl;
}


// ============================================================================
// Prismatic Joint Constraint Energy
// ============================================================================

Float ABDSystem::cal_abd_prismatic_energy(ABDSimData& sim_data, bool copy_to_host,
                                          cudaStream_t stream, Float* direct_out)
{
    using namespace muda;
    if(m_num_prismatic == 0)
        return 0;

    auto& abd = sim_data.device;
    Float kappa = parms.prismatic_strength_ratio;
    if((int)m_prismatic_energy_per.size() != m_num_prismatic)
        m_prismatic_energy_per.resize(m_num_prismatic);

    ParallelFor(abd_small_block(), stream)
        .kernel_name("cal_prismatic_energy")
        .apply(m_num_prismatic,
               [energies = m_prismatic_energy_per.viewer().name("energies"),
                prisms   = m_prismatic_data.cviewer().name("prisms"),
                qs       = abd.body_id_to_q.cviewer().name("qs"),
                masses   = body_mass.cviewer().name("body_mass"),
                kappa] __device__(int i) mutable
               {
                   auto& pj = prisms(i);
                   Float K = kappa * (masses(pj.parent_body_id) + masses(pj.child_body_id));
                   energies(i) = prismatic_constraint_energy(pj, qs(pj.parent_body_id),
                                                                  qs(pj.child_body_id), K);
               });

    if(direct_out != nullptr)
    {
        abd_reduce_sum_to_slot(m_prismatic_energy_per.data(), m_num_prismatic, direct_out, stream);
        return 0.0;
    }
    muda::DeviceReduce().Sum(
        m_prismatic_energy_per.data(), m_prismatic_energy.data(), m_num_prismatic);

    return copy_to_host ? Float(m_prismatic_energy) : 0.0;
}


// ============================================================================
// Prismatic Joint Constraint Gradient & Hessian
// ============================================================================

void ABDSystem::_cal_abd_prismatic_gradient_and_hessian(ABDSimData& sim_data)
{
    if(m_num_prismatic == 0)
        return;

    using namespace muda;
    auto& abd = sim_data.device;
    auto  body_id_is_fixed = sim_data.body_id_to_boundary_type();
    Float kappa = parms.prismatic_strength_ratio;

    m_prismatic_cross_hessian.resize(m_num_prismatic);

    ParallelFor(256)
        .kernel_name("cal_prismatic_grad_hess")
        .apply(m_num_prismatic,
               [prisms          = m_prismatic_data.cviewer().name("prisms"),
                qs              = abd.body_id_to_q.cviewer().name("qs"),
                affine_gradient = abd_gradient.viewer().name("abd_gradient"),
                sys_gradient    = system_gradient.viewer().name("system_gradient"),
                body_hessian    = abd_body_hessian.viewer().name("abd_body_hessian"),
                cross_hessian   = m_prismatic_cross_hessian.viewer().name("pris_cross_hessian"),
                is_fixed        = body_id_is_fixed.cviewer().name("is_fixed"),
                masses          = body_mass.cviewer().name("body_mass"),
                kappa] __device__(int i) mutable
               {
                   auto& pj = prisms(i);
                   int pid = pj.parent_body_id;
                   int cid = pj.child_body_id;

                   Float K = kappa * (masses(pid) + masses(cid));

                   auto& q1 = qs(pid);
                   auto& q2 = qs(cid);

                   bool p_fixed = (is_fixed(pid) == BodyBoundaryType::Fixed);
                   bool c_fixed = (is_fixed(cid) == BodyBoundaryType::Fixed);

                   Vector12 grad1, grad2;
                   Matrix12x12 H_pp, H_qq, H_pq;
                   prismatic_constraint_gradient_hessian(pj, q1, q2, K,
                                                         grad1, grad2, H_pp, H_qq, H_pq);

                   if(!p_fixed)
                   {
                       eigen::atomic_add(affine_gradient(pid), grad1);
                       abd_sys_add12_off(pid * 12, grad1);
                       abd_hess_add144(pid, H_pp);
                   }

                   if(!c_fixed)
                   {
                       eigen::atomic_add(affine_gradient(cid), grad2);
                       abd_sys_add12_off(cid * 12, grad2);
                       abd_hess_add144(cid, H_qq);
                   }

                   if(p_fixed || c_fixed)
                       cross_hessian(i) = Matrix12x12::Zero();
                   else
                       cross_hessian(i) = H_pq;
               });
}


// ============================================================================
// Prismatic Driving Joint Initialization
// ============================================================================

void ABDSystem::init_prismatic_driving(
    ABDSimData& sim_data,
    const std::vector<PrismaticDrivingControlInfo>& controls,
    const std::vector<PrismaticJointHostInfo>& host_prismatic)
{
    m_num_prismatic_driving = static_cast<int>(controls.size());
    if(m_num_prismatic_driving == 0)
        return;

    auto& abd = sim_data.device;

    std::vector<PrismaticDrivingGPUData> host_data(m_num_prismatic_driving);

    for(int i = 0; i < m_num_prismatic_driving; i++)
    {
        auto& ctrl = controls[i];
        auto& drv  = host_data[i];

        int pi = ctrl.prismatic_constraint_index;
        if(pi < 0 || pi >= static_cast<int>(host_prismatic.size()))
            continue;

        auto& hp = host_prismatic[pi];
        drv.parent_body_id = hp.parent_body_id;
        drv.child_body_id  = hp.child_body_id;

        Eigen::Vector3d c = hp.world_center;
        Eigen::Vector3d t = hp.world_axis.normalized();

        drv.Cp_bar = Vector3(c.x(), c.y(), c.z());
        drv.Cq_bar = drv.Cp_bar;
        drv.tq_bar = Vector3(t.x(), t.y(), t.z());
        // [force-control] parent material axis starts as the same world axis;
        // the kernel below maps it into parent material frame.
        drv.tp_bar = Vector3(t.x(), t.y(), t.z());

        drv.stiffness       = 0.0;
        drv.target_distance = static_cast<Float>(ctrl.target_distance);
        drv.ext_force       = static_cast<Float>(ctrl.ext_force);
    }

    m_prismatic_driving_data.resize(m_num_prismatic_driving);
    m_prismatic_driving_data.view().copy_from(host_data.data());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    Float sr = parms.prismatic_driving_strength_ratio;
    Float lsr = parms.joint_limit_strength_ratio;  // [joint limit] mass-scaled penalty stiffness

    std::vector<Float> host_ctrl_sr(m_num_prismatic_driving, 1.0);
    for(int i = 0; i < m_num_prismatic_driving && i < static_cast<int>(controls.size()); i++)
        host_ctrl_sr[i] = static_cast<Float>(controls[i].strength_ratio);

    muda::DeviceBuffer<Float> d_ctrl_sr(m_num_prismatic_driving);
    d_ctrl_sr.view().copy_from(host_ctrl_sr.data());
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    using namespace muda;
    ParallelFor(256)
        .kernel_name("init_prismatic_driving_material")
        .apply(m_num_prismatic_driving,
               [drvs     = m_prismatic_driving_data.viewer().name("prismatic_driving"),
                qs       = abd.body_id_to_q.cviewer().name("qs"),
                masses   = body_mass.cviewer().name("body_mass"),
                ctrl_sr  = d_ctrl_sr.cviewer().name("ctrl_sr"),
                sr, lsr] __device__(int i) mutable
               {
                   auto& drv = drvs(i);
                   int pid = drv.parent_body_id;
                   int cid = drv.child_body_id;

                   Float mass_sum = masses(pid) + masses(cid);
                   drv.stiffness = sr * ctrl_sr(i) * mass_sum;
                   drv.pen_limit_stiffness = lsr * mass_sum;  // [joint limit] mass-scaled penalty

                   Matrix3x3 Ap, Ac;
                   Ap.row(0) = qs(pid).segment<3>(3).transpose();
                   Ap.row(1) = qs(pid).segment<3>(6).transpose();
                   Ap.row(2) = qs(pid).segment<3>(9).transpose();
                   Ac.row(0) = qs(cid).segment<3>(3).transpose();
                   Ac.row(1) = qs(cid).segment<3>(6).transpose();
                   Ac.row(2) = qs(cid).segment<3>(9).transpose();

                   Matrix3x3 Ap_inv = eigen::inverse(Ap);
                   Matrix3x3 Ac_inv = eigen::inverse(Ac);

                   Vector3 pp = qs(pid).segment<3>(0);
                   Vector3 pc = qs(cid).segment<3>(0);

                   drv.Cp_bar = Ap_inv * (drv.Cp_bar - pp);
                   drv.Cq_bar = Ac_inv * (drv.Cq_bar - pc);
                   drv.tq_bar = (Ac_inv * drv.tq_bar).normalized();
                   // [force-control] parent material axis (per-body tangent)
                   drv.tp_bar = (Ap_inv * drv.tp_bar).normalized();
               });
    CUDA_SAFE_CALL(cudaDeviceSynchronize());

    std::cout << "[ABDSystem] Initialized " << m_num_prismatic_driving
              << " prismatic driving joints (strength_ratio=" << sr << ")." << std::endl;
}


// ============================================================================
// Update Prismatic Driving Targets (per frame from UI)
// ============================================================================

void ABDSystem::update_prismatic_driving_targets(
    ABDSimData& sim_data,
    const std::vector<PrismaticDrivingControlInfo>& controls,
    double substep_ratio)
{
    if(controls.empty() || m_num_prismatic_driving == 0)
        return;

    using namespace muda;
    auto& abd = sim_data.device;
    int n = m_num_prismatic_driving;

    std::vector<PrisCtrlPacked> host_ctrl(n);
    for(int i = 0; i < n && i < static_cast<int>(controls.size()); i++)
    {
        host_ctrl[i].target_distance = static_cast<Float>(controls[i].target_distance);
        host_ctrl[i].strength_ratio  = static_cast<Float>(controls[i].strength_ratio);
        host_ctrl[i].ext_force       = static_cast<Float>(controls[i].ext_force);
    }

    muda::DeviceBuffer<PrisCtrlPacked> d_ctrl(n);
    d_ctrl.view().copy_from(host_ctrl.data());

    Float kMaxStepPerFrame = parms.max_prismatic_step_per_frame;
    Float sr = parms.prismatic_driving_strength_ratio;

    ParallelFor(256)
        .kernel_name("update_prismatic_driving_targets_gpu")
        .apply(n,
               [drvs    = m_prismatic_driving_data.viewer().name("prismatic_driving"),
                q_prev  = abd.body_id_to_q_prev.cviewer().name("q_prev"),
                masses  = body_mass.cviewer().name("body_mass"),
                ctrls   = d_ctrl.cviewer().name("ctrls"),
                sr, kMaxStepPerFrame,
                ratio = static_cast<Float>(substep_ratio)] __device__(int i) mutable
               {
                   auto& drv = drvs(i);
                   int pid = drv.parent_body_id;
                   int cid = drv.child_body_id;

                   const auto& q1 = q_prev(pid);
                   const auto& q2 = q_prev(cid);

                   Vector3 Cp = ABDJacobi(drv.Cp_bar) * q1;
                   Vector3 Cq = ABDJacobi(drv.Cq_bar) * q2;
                   Matrix3x3 Aq;
                   Aq.row(0) = q2.segment<3>(3).transpose();
                   Aq.row(1) = q2.segment<3>(6).transpose();
                   Aq.row(2) = q2.segment<3>(9).transpose();
                   Vector3 tq = Aq * drv.tq_bar;

                   Float d_prev = (Cq - Cp).dot(tq);

                   Float desired_goal = ctrls(i).target_distance;
                   Float diff = desired_goal - d_prev;
                   diff = (diff >  kMaxStepPerFrame) ?  kMaxStepPerFrame :
                          (diff < -kMaxStepPerFrame) ? -kMaxStepPerFrame : diff;

                   drv.target_distance = d_prev + diff * ratio;  // [drive-substep]

                   Float mass_sum = masses(pid) + masses(cid);
                   drv.stiffness = sr * ctrls(i).strength_ratio * mass_sum;
                   // [force-control] sync external prismatic force each step
                   drv.ext_force = ctrls(i).ext_force;
               });
}


// ============================================================================
// Prismatic Driving Energy
// ============================================================================

Float ABDSystem::cal_abd_prismatic_driving_energy(ABDSimData& sim_data,
                                                   bool copy_to_host,
                                                   cudaStream_t stream,
                                                   Float* direct_out)
{
    using namespace muda;
    if(m_num_prismatic_driving == 0)
        return 0;

    auto& abd = sim_data.device;
    if((int)m_prismatic_driving_energy_per.size() != m_num_prismatic_driving)
        m_prismatic_driving_energy_per.resize(m_num_prismatic_driving);

    ParallelFor(abd_small_block(), stream)
        .kernel_name("cal_prismatic_driving_energy")
        .apply(m_num_prismatic_driving,
               [energies = m_prismatic_driving_energy_per.viewer().name("energies"),
                drvs     = m_prismatic_driving_data.cviewer().name("drvs"),
                qs       = abd.body_id_to_q.cviewer().name("qs")] __device__(int i) mutable
               {
                   auto& drv = drvs(i);
                   energies(i) = prismatic_driving_energy(drv, qs(drv.parent_body_id),
                                                               qs(drv.child_body_id));
               });

    if(direct_out != nullptr)
    {
        abd_reduce_sum_to_slot(m_prismatic_driving_energy_per.data(), m_num_prismatic_driving, direct_out, stream);
        return 0.0;
    }
    muda::DeviceReduce().Sum(
        m_prismatic_driving_energy_per.data(), m_prismatic_driving_energy.data(),
        m_num_prismatic_driving);

    return copy_to_host ? Float(m_prismatic_driving_energy) : 0.0;
}


// ============================================================================
// Prismatic Driving Gradient & Hessian
// ============================================================================

void ABDSystem::_cal_abd_prismatic_driving_gradient_and_hessian(ABDSimData& sim_data)
{
    if(m_num_prismatic_driving == 0)
        return;

    using namespace muda;
    auto& abd = sim_data.device;
    auto  body_id_is_fixed = sim_data.body_id_to_boundary_type();

    m_prismatic_driving_cross_hessian.resize(m_num_prismatic_driving);

    ParallelFor(256)
        .kernel_name("cal_prismatic_driving_grad_hess")
        .apply(m_num_prismatic_driving,
               [drvs            = m_prismatic_driving_data.cviewer().name("drvs"),
                qs              = abd.body_id_to_q.cviewer().name("qs"),
                affine_gradient = abd_gradient.viewer().name("abd_gradient"),
                sys_gradient    = system_gradient.viewer().name("system_gradient"),
                body_hessian    = abd_body_hessian.viewer().name("abd_body_hessian"),
                cross_hessian   = m_prismatic_driving_cross_hessian.viewer().name("pris_drv_cross_hessian"),
                is_fixed        = body_id_is_fixed.cviewer().name("is_fixed")] __device__(int i) mutable
               {
                   auto& drv = drvs(i);
                   int pid = drv.parent_body_id;
                   int cid = drv.child_body_id;

                   auto& q1 = qs(pid);
                   auto& q2 = qs(cid);

                   bool p_fixed = (is_fixed(pid) == BodyBoundaryType::Fixed);
                   bool c_fixed = (is_fixed(cid) == BodyBoundaryType::Fixed);

                   Vector12 grad1, grad2;
                   Matrix12x12 H_pp, H_qq, H_pq;
                   prismatic_driving_gradient_hessian(drv, q1, q2,
                                                      grad1, grad2, H_pp, H_qq, H_pq);

                   if(!p_fixed)
                   {
                       eigen::atomic_add(affine_gradient(pid), grad1);
                       abd_sys_add12_off(pid * 12, grad1);
                       abd_hess_add144(pid, H_pp);
                   }

                   if(!c_fixed)
                   {
                       eigen::atomic_add(affine_gradient(cid), grad2);
                       abd_sys_add12_off(cid * 12, grad2);
                       abd_hess_add144(cid, H_qq);
                   }

                   if(p_fixed || c_fixed)
                       cross_hessian(i) = Matrix12x12::Zero();
                   else
                       cross_hessian(i) = H_pq;
               });
}


__global__ __launch_bounds__(32) void _invert_abd_12x12_warp_k(Matrix12x12* precond, int count)
{
    __shared__ double sAug[12][25];

    const int lane = threadIdx.x & 31;
    const int body = blockIdx.x;
    if(body >= count)
        return;

    double* P = reinterpret_cast<double*>(&precond[body]);
    for(int idx = lane; idx < 144; idx += 32)
    {
        const int c = idx / 12;
        const int r = idx % 12;
        sAug[r][c]      = P[idx];
        sAug[r][12 + c] = (r == c) ? 1.0 : 0.0;
    }
    __syncwarp();

    for(int k = 0; k < 12; ++k)
    {
        double my_abs = (lane >= k && lane < 12) ? fabs(sAug[lane][k]) : -1.0;
        int    my_row = lane;
#pragma unroll
        for(int off = 16; off > 0; off >>= 1)
        {
            double o_abs = __shfl_xor_sync(0xffffffffu, my_abs, off);
            int    o_row = __shfl_xor_sync(0xffffffffu, my_row, off);
            if(o_abs > my_abs || (o_abs == my_abs && o_row < my_row))
            {
                my_abs = o_abs;
                my_row = o_row;
            }
        }
        const int piv = my_row;
        if(piv != k)
        {
            if(lane < 24)
            {
                double tmp      = sAug[k][lane];
                sAug[k][lane]   = sAug[piv][lane];
                sAug[piv][lane] = tmp;
            }
            __syncwarp();
        }

        const double piv_val = sAug[k][k];
        const double inv_piv = (fabs(piv_val) > 1e-300) ? (1.0 / piv_val) : 0.0;
        if(lane < 24)
            sAug[k][lane] *= inv_piv;
        __syncwarp();

        const int ncols = 23 - k;
        const int total = 11 * ncols;
        for(int t = lane; t < total; t += 32)
        {
            const int rr = t / ncols;
            const int r  = (rr < k) ? rr : (rr + 1);
            const int c  = (k + 1) + (t % ncols);
            sAug[r][c] -= sAug[r][k] * sAug[k][c];
        }
        __syncwarp();
    }

    for(int idx = lane; idx < 144; idx += 32)
    {
        const int c = idx / 12;
        const int r = idx % 12;
        P[idx] = sAug[r][12 + c];
    }
}

// ============================================================================
// [v0.9.3] Exact Coupled ABD Block-12x12 Sparse-Bitmask Gauss-Jordan Inverse
// Computes P_inv = H_ABD^{-1} (row-major D x D, D = 12*N, N <= 64) in a single
// cooperative kernel with 64-bit block sparsity bitmasks and parallel row-k
// scaling (~220 us for N=15, ~750 us for N=40, 1e-15 accuracy, 0 host sync).
// In ABDPreconditioner::apply(), z = P_inv * r runs as a 1-warp-per-row DGEMV
// across all SMs in ~2.9-3.9 us per PCG iteration (35-115x faster than serial
// triangular solve) with 100% CUDA Graph capture support.
// ============================================================================
static __global__ void _scatter_abd_coupled_sym_full_k(const Eigen::Matrix3d* triplet,
                                                       const int*             rows,
                                                       const int*             cols,
                                                       int                    n_trip,
                                                       int                    n_abd_blocks,
                                                       int                    D,
                                                       double* __restrict__   A)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if(idx >= n_trip)
        return;
    const int row = rows[idx];
    const int col = cols[idx];
    if(row < 0 || col < 0 || row >= n_abd_blocks || col >= n_abd_blocks)
        return;
    const Eigen::Matrix3d H = triplet[idx];
    const int r0 = row * 3;
    const int c0 = col * 3;
    if(row == col)
    {
        for(int a = 0; a < 3; ++a)
            for(int c = 0; c < 3; ++c)
            {
                const double v = (a == c) ? H(a, c) : 0.5 * (H(a, c) + H(c, a));
                if(v != 0.0)
                    atomicAdd(&A[(size_t)(r0 + a) * D + (c0 + c)], v);
            }
    }
    else
    {
        for(int a = 0; a < 3; ++a)
            for(int c = 0; c < 3; ++c)
            {
                const double v = H(a, c);
                if(v != 0.0)
                {
                    atomicAdd(&A[(size_t)(r0 + a) * D + (c0 + c)], v);
                    atomicAdd(&A[(size_t)(c0 + c) * D + (r0 + a)], v);
                }
            }
    }
}

static __device__ __forceinline__ void _invert_12x12_blk_smem(double* __restrict__ A,
                                                              int                  D,
                                                              int                  k,
                                                              double* __restrict__ sP)
{
    __shared__ double sA[12][12];
    __shared__ int    piv_row;
    __shared__ double piv_inv;
    const int tid = threadIdx.x;
    if(tid < 144)
    {
        const int r    = tid / 12;
        const int c    = tid % 12;
        sA[r][c]       = A[(size_t)(k * 12 + r) * D + (k * 12 + c)];
        sP[r * 12 + c] = (r == c) ? 1.0 : 0.0;
    }
    __syncthreads();
    for(int p = 0; p < 12; ++p)
    {
        if(tid == 0)
        {
            int    best  = p;
            double bestv = fabs(sA[p][p]);
            for(int r = p + 1; r < 12; ++r)
            {
                double v = fabs(sA[r][p]);
                if(v > bestv) { bestv = v; best = r; }
            }
            piv_row = best;
            piv_inv = (bestv > 1e-18 && isfinite(bestv)) ? (1.0 / sA[best][p]) : 0.0;
        }
        __syncthreads();
        if(piv_row != p && tid < 12)
        {
            double t = sA[p][tid]; sA[p][tid] = sA[piv_row][tid]; sA[piv_row][tid] = t;
            t = sP[p * 12 + tid]; sP[p * 12 + tid] = sP[piv_row * 12 + tid]; sP[piv_row * 12 + tid] = t;
        }
        __syncthreads();
        if(tid < 12)
        {
            const double inv = piv_inv;
            sA[p][tid] *= inv;
            sP[p * 12 + tid] *= inv;
        }
        __syncthreads();
        if(tid < 144)
        {
            const int r = tid / 12;
            const int c = tid % 12;
            if(r != p)
            {
                const double f = sA[r][p];
                sA[r][c]       = fma(-f, sA[p][c], sA[r][c]);
                sP[r * 12 + c] = fma(-f, sP[p * 12 + c], sP[r * 12 + c]);
            }
        }
        __syncthreads();
    }
}

static __global__ void _blk12_gj_sparse_coop_k(double* __restrict__             A,
                                               double* __restrict__             B,
                                               double* __restrict__             P_buf,
                                               unsigned long long* __restrict__ masks,
                                               int                              N)
{
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    const int  D       = N * 12;
    const int  blk     = blockIdx.x;  // [0, N)
    const int  tid     = threadIdx.x;
    const int  r       = tid / 12;
    const int  c       = tid % 12;
    const bool act     = (tid < 144);

    unsigned long long* maskA = masks;
    unsigned long long* maskB = masks + 64;

    __shared__ double             sP[144];
    __shared__ double             sF[144];
    __shared__ double             sK[144];
    __shared__ unsigned long long s_mA;

    if(tid == 0)
        s_mA = 0ULL;
    __syncthreads();
    for(int jb = 0; jb < N; ++jb)
    {
        if(act)
        {
            B[(size_t)(blk * 12 + r) * D + (jb * 12 + c)] = (blk == jb && r == c) ? 1.0 : 0.0;
            const double v = A[(size_t)(blk * 12 + r) * D + (jb * 12 + c)];
            if(v != 0.0)
                atomicOr(&s_mA, 1ULL << jb);
        }
    }
    __syncthreads();
    if(tid == 0)
    {
        maskA[blk] = s_mA;
        maskB[blk] = 1ULL << blk;
    }
    grid.sync();

    for(int k = 0; k < N; ++k)
    {
        // Step 1: block k inverts 12x12 pivot block A_{kk} -> P_buf
        if(blk == k)
        {
            _invert_12x12_blk_smem(A, D, k, sP);
            if(act)
                P_buf[tid] = sP[tid];
        }
        grid.sync();

        // Step 2: ALL N blocks scale row k columns in parallel (jb = blk)!
        {
            const unsigned long long kA = maskA[k] & (k < 63 ? (~0ULL << (k + 1)) : 0ULL);
            const unsigned long long kB = maskB[k];
            const bool doA = (blk > k) && ((kA & (1ULL << blk)) != 0ULL);
            const bool doB = (blk <= k) && ((kB & (1ULL << blk)) != 0ULL);
            if(doA || doB)
            {
                if(act)
                    sP[tid] = P_buf[tid];
                if(doA)
                {
                    if(act)
                        sK[tid] = A[(size_t)(k * 12 + r) * D + (blk * 12 + c)];
                    __syncthreads();
                    if(act)
                    {
                        double acc = 0.0;
#pragma unroll
                        for(int m = 0; m < 12; ++m)
                            acc = fma(sP[r * 12 + m], sK[m * 12 + c], acc);
                        A[(size_t)(k * 12 + r) * D + (blk * 12 + c)] = acc;
                    }
                    __syncthreads();
                }
                if(doB)
                {
                    if(act)
                        sK[tid] = B[(size_t)(k * 12 + r) * D + (blk * 12 + c)];
                    __syncthreads();
                    if(act)
                    {
                        double acc = 0.0;
#pragma unroll
                        for(int m = 0; m < 12; ++m)
                            acc = fma(sP[r * 12 + m], sK[m * 12 + c], acc);
                        B[(size_t)(k * 12 + r) * D + (blk * 12 + c)] = acc;
                    }
                    __syncthreads();
                }
            }
        }
        grid.sync();

        // Step 3: all blocks blk != k with bit k set eliminate column k
        if(blk != k)
        {
            const unsigned long long myA = maskA[blk];
            if(myA & (1ULL << k))
            {
                if(act)
                    sF[tid] = A[(size_t)(blk * 12 + r) * D + (k * 12 + c)];
                __syncthreads();
                const unsigned long long kA = maskA[k] & (k < 63 ? (~0ULL << (k + 1)) : 0ULL);
                const unsigned long long kB = maskB[k];
                unsigned long long       mA = kA;
                while(mA)
                {
                    const int jb = __ffsll((long long)mA) - 1;
                    mA &= mA - 1;
                    if(act)
                        sK[tid] = A[(size_t)(k * 12 + r) * D + (jb * 12 + c)];
                    __syncthreads();
                    if(act)
                    {
                        double acc = A[(size_t)(blk * 12 + r) * D + (jb * 12 + c)];
#pragma unroll
                        for(int m = 0; m < 12; ++m)
                            acc = fma(-sF[r * 12 + m], sK[m * 12 + c], acc);
                        A[(size_t)(blk * 12 + r) * D + (jb * 12 + c)] = acc;
                    }
                    __syncthreads();
                }
                unsigned long long mB = kB;
                while(mB)
                {
                    const int jb = __ffsll((long long)mB) - 1;
                    mB &= mB - 1;
                    if(act)
                        sK[tid] = B[(size_t)(k * 12 + r) * D + (jb * 12 + c)];
                    __syncthreads();
                    if(act)
                    {
                        double acc = B[(size_t)(blk * 12 + r) * D + (jb * 12 + c)];
#pragma unroll
                        for(int m = 0; m < 12; ++m)
                            acc = fma(-sF[r * 12 + m], sK[m * 12 + c], acc);
                        B[(size_t)(blk * 12 + r) * D + (jb * 12 + c)] = acc;
                    }
                    __syncthreads();
                }
                if(tid == 0)
                {
                    maskA[blk] = (myA & ~(1ULL << k)) | kA;
                    maskB[blk] |= kB;
                }
            }
        }
        grid.sync();
    }
}

void ABDSystem::_cal_abd_system_preconditioner(ABDSimData&  sim_data,
                                               cudaStream_t invert_stream,
                                               cudaEvent_t  fork_event)
{
    using namespace muda;
    auto& abd                        = sim_data.device;
    auto  unique_point_id_to_body_id = sim_data.unique_point_id_to_body_id();
    auto  body_hessian_size = sim_data.abd_fem_count_info().abd_body_num;

    // [v0.9.3] Coupled ABD block-Cholesky preconditioner: captures all off-diagonal
    // joint & ABD-ABD contact Hessians for articulated robot chains (N <= 64 -> D <= 768).
    static const int s_coupled_env = [] {
        const char* v = std::getenv("STIFF_ABD_COUPLED_PRECOND");
        return v ? std::atoi(v) : 1;
    }();
    static const bool s_spmv_det = (std::getenv("STIFF_SPMV_DET") != nullptr);
    const bool has_abd_joints =
        (m_num_joints + m_num_revolute_driving + m_num_prismatic
         + m_num_prismatic_driving + m_num_mag_body_pairs) > 0;
    const auto& cinfo       = sim_data.abd_fem_count_info();
    const bool  is_pure_abd = (cinfo.fem_body_num == 0 && cinfo.fem_tet_num == 0 && cinfo.fem_tri_num == 0);
    const bool  want_coupled =
        (s_coupled_env > 0)
        && (is_pure_abd || s_coupled_env >= 2)
        && !s_spmv_det
        && !std::getenv("STIFF_ABD_PRECOND_LEGACY")
        && !std::getenv("STIFF_AUDIT_ABDPRE")
        && body_hessian_size >= 2
        && body_hessian_size <= 64
        && (has_abd_joints || s_coupled_env >= 2)
        && global_triplet->abd_abd_contact_num > 0;

    // Check cooperative launch grid limit once
    static const int s_max_coop_N = [] {
        int dev = 0, num_sms = 0, bpsm = 0, coop_ok = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        if(!coop_ok)
            return 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, _blk12_gj_sparse_coop_k, 160, 0);
        int cap = bpsm * num_sms;
        return cap > 64 ? 64 : cap;
    }();
    if(want_coupled && (int)body_hessian_size <= s_max_coop_N)
    {
        int       N = (int)body_hessian_size;
        const int D = N * 12;
        if((int)m_abd_coupled_A.size() < D * D)
            m_abd_coupled_A.resize((size_t)D * D);
        if((int)m_abd_coupled_inv.size() < D * D)
            m_abd_coupled_inv.resize((size_t)D * D);
        if(m_abd_coupled_Pbuf.size() < 144)
            m_abd_coupled_Pbuf.resize(144);
        if(m_abd_coupled_masks.size() < 128)
            m_abd_coupled_masks.resize(128);
        CUDA_SAFE_CALL(cudaMemsetAsync(m_abd_coupled_A.data(),
                                       0,
                                       (size_t)D * D * sizeof(double),
                                       cudaStreamPerThread));
        const int n_trip  = (int)global_triplet->abd_abd_contact_num;
        auto      triplet = global_triplet->block_values(global_triplet->h_abd_abd_contact_start_id);
        auto      rows    = global_triplet->block_row_indices(global_triplet->h_abd_abd_contact_start_id);
        auto      cols    = global_triplet->block_col_indices(global_triplet->h_abd_abd_contact_start_id);
        const int grid    = (n_trip + 255) / 256;
        _scatter_abd_coupled_sym_full_k<<<grid, 256, 0, cudaStreamPerThread>>>(
            triplet, rows, cols, n_trip, N * 4, D, m_abd_coupled_A.data());
        double*             pA = m_abd_coupled_A.data();
        double*             pB = m_abd_coupled_inv.data();
        double*             pP = m_abd_coupled_Pbuf.data();
        unsigned long long* pM = m_abd_coupled_masks.data();
        void*               args[] = {&pA, &pB, &pP, &pM, &N};
        cudaStream_t inv_s = invert_stream ? invert_stream : cudaStreamPerThread;
        if(invert_stream && fork_event)
        {
            CUDA_SAFE_CALL(cudaEventRecord(fork_event, cudaStreamPerThread));
            CUDA_SAFE_CALL(cudaStreamWaitEvent(invert_stream, fork_event, 0));
        }
        CUDA_SAFE_CALL(cudaLaunchCooperativeKernel(
            (void*)_blk12_gj_sparse_coop_k, dim3(N), dim3(160), args, 0, inv_s));
        m_abd_coupled_active = true;
        m_abd_coupled_dim    = D;
        return;
    }
    m_abd_coupled_active = false;
    m_abd_coupled_dim    = 0;

    abd_system_diag_preconditioner.resize(body_hessian_size);
    // Zero-init: a body with no block in the accumulated range would otherwise
    // keep stale memory and a later inverse(P(i)) would propagate NaN.
    if(body_hessian_size > 0)
        cudaMemsetAsync(abd_system_diag_preconditioner.data(),
                        0,
                        (size_t)body_hessian_size * sizeof(Matrix12x12));
    // STIFF_ABD_PRECOND_LEGACY=1 restores the old scatter below (assignment
    // instead of accumulation) for A/B.
    static const bool s_legacy = [] {
        const char* v = getenv("STIFF_ABD_PRECOND_LEGACY");
        return v && v[0] && v[0] != '0';
    }();
    const bool legacy = s_legacy;  // locals are capturable by device lambdas
    // [audit 2026-10-09 fix] No mass seed on the accumulate path. The range
    // accumulated below starts at h_abd_abd_contact_start_id and (after
    // _setup_abd_system_hessian) holds the per-body 12x12 Hessian blocks of
    // EVERY body (kinetic M + shape + joints; exactly M for Fixed bodies)
    // before the contact blocks, so seeding P with M counted the mass twice:
    // measured P - A = M for all 20 lab-scene bodies (free props 7-9 % off,
    // Fixed bodies 2M). The legacy assignment path keeps the seed because it
    // overwrites sub-blocks instead of adding to them.
    // Measured effect of the exact block (lab stage 4, no liquid): physics
    // identical, Newton counts identical, PCG iterations/Newton +13-15 % in
    // the grasp and lift windows (unchanged elsewhere), +2 % wall time — the
    // extra M acted as a (undocumented, scene-dependent) stiffening of the
    // block preconditioner. STIFF_ABD_PRECOND_MSEED=1 keeps that extra M on
    // the accumulate path for A/B on other scenes.
    static const bool s_mseed = [] {
        const char* v = getenv("STIFF_ABD_PRECOND_MSEED");
        return v && v[0] && v[0] != '0';
    }();
    if(legacy || s_mseed)
    {
        using namespace muda;
        auto Ms = sim_data.device.body_id_to_abd_mass.cviewer().name("M");
        ParallelFor(abd_small_block())
            .kernel_name("seed_preconditioner_with_mass")
            .apply(body_hessian_size,
                   [P = abd_system_diag_preconditioner.viewer().name("P"),
                    Ms] __device__(int i) mutable
                   { P(i) = Ms(i).to_mat(); });
    }
    auto triplet = global_triplet->block_values(global_triplet->h_abd_abd_contact_start_id);
    auto rows = global_triplet->block_row_indices(global_triplet->h_abd_abd_contact_start_id);
    auto cols = global_triplet->block_col_indices(global_triplet->h_abd_abd_contact_start_id);
    {
        // [kick root-cause fix] The old scatter ASSIGNED (=) each contact
        // triplet's 3x3 into the body block: (a) it WIPED the dyadic-mass seed
        // (the kinetic regularization) from every touched sub-block, and
        // (b) duplicate triplets targeting the same sub-block (one per contact
        // pair — the common case) raced and all but one were lost. Under
        // ground contact a light body's preconditioner block degenerated to a
        // rank-deficient contact-only matrix, so inverse(P) EXPLODED along the
        // soft rotation mode — the very amplifier behind the "resting rigid
        // body flip/kick" pathology (libuipc's abd_diag_preconditioner, which
        // accumulates the full block, is immune; validated 0.075 vs 16.65 m/s
        // on the same pusher-vs-toy scene). Fix: ACCUMULATE onto the mass seed
        // with atomics. (The old racy assignment was already order-
        // nondeterministic, so this does not regress determinism.)
        // STIFF_ABD_PRECOND_LEGACY=1 restores the old behavior for A/B (see above).
        ParallelFor(256)
            .kernel_name(__FUNCTION__)
            .apply(global_triplet->abd_abd_contact_num,
                   [P = abd_system_diag_preconditioner.viewer().name("P"),
                    triplet, rows, cols, legacy] __device__(int i) mutable
                   {
                       auto row = rows[i];
                       auto H   = triplet[i];
                       auto col = cols[i];
                       if(row / 4 != col / 4)
                           return;
                       if(legacy)
                       {
                           P(row / 4).block<3, 3>((row % 4) * 3, (col % 4) * 3) = H;
                           if(row != col)
                               P(row / 4).block<3, 3>((col % 4) * 3, (row % 4) * 3) =
                                   H.transpose();
                           return;
                       }
                       const int b  = row / 4;
                       const int r0 = (row % 4) * 3;
                       const int c0 = (col % 4) * 3;
                       for(int a = 0; a < 3; ++a)
                           for(int c = 0; c < 3; ++c)
                           {
                               atomicAdd(&P(b)(r0 + a, c0 + c), H(a, c));
                               if(row != col)
                                   atomicAdd(&P(b)(c0 + c, r0 + a), H(a, c));
                           }
                   });
        int count = sim_data.abd_fem_count_info().abd_body_num;
        // [audit 2026-10-09] STIFF_AUDIT_ABDPRE=1: keep the 12x12 blocks before inversion and
        // the mass seeds, so GlobalLinearSystem can compare them with the assembled matrix.
        if(getenv("STIFF_AUDIT_ABDPRE") && count > 0)
        {
            g_audit_abd_nb = count;
            g_audit_abd_P.resize((size_t)count * 144);
            g_audit_abd_M.resize((size_t)count * 144);
            CUDA_SAFE_CALL(cudaMemcpy(g_audit_abd_P.data(), abd_system_diag_preconditioner.data(),
                                      (size_t)count * 144 * sizeof(double), cudaMemcpyDeviceToHost));
            muda::DeviceBuffer<Matrix12x12> Mtmp(count);
            ParallelFor(abd_small_block())
                .apply(count,
                       [Ms = sim_data.device.body_id_to_abd_mass.cviewer().name("M"),
                        out = Mtmp.viewer().name("out")] __device__(int i) mutable
                       { out(i) = Ms(i).to_mat(); });
            CUDA_SAFE_CALL(cudaMemcpy(g_audit_abd_M.data(), Mtmp.data(),
                                      (size_t)count * 144 * sizeof(double), cudaMemcpyDeviceToHost));
        }
        static const bool s_inv_serial = (std::getenv("STIFF_ABD_INV_SERIAL") != nullptr);
        if(s_inv_serial)
        {
            ParallelFor(abd_small_block())
                .kernel_name(__FUNCTION__)
                .apply(count,
                       [P = abd_system_diag_preconditioner.viewer().name("P")] __device__(int i) mutable
                       {
                           auto H = P(i);
                           P(i)   = inverse(H);
                       });
        }
        else if(count > 0)
        {
            cudaStream_t inv_s = invert_stream ? invert_stream : cudaStreamPerThread;
            if(invert_stream && fork_event)
            {
                CUDA_SAFE_CALL(cudaEventRecord(fork_event, cudaStreamPerThread));
                CUDA_SAFE_CALL(cudaStreamWaitEvent(invert_stream, fork_event, 0));
            }
            _invert_abd_12x12_warp_k<<<count, 32, 0, inv_s>>>(
                abd_system_diag_preconditioner.data(), count);
        }
    }
}

// ============================================================================
// Bilateral stitch spring: ABD-side gradient and Hessian
//
// Energy: E = 0.5 * k * |x_fem - J*q - r|^2
// where x_fem = vertex position of FEM point, J*q = ABD vertex position,
// r = rest offset, k = motionRate * rate^2.
//
// ABD gradient: dE/dq = -k * J^T * d   where d = x_fem - J*q - r
// ABD Hessian:  d2E/dq2 = k * J^T * J  (12x12, positive semi-definite)
// ============================================================================
void ABDSystem::_cal_abd_stitch_gradient_and_hessian(ABDSimData& sim_data)
{
    using namespace muda;
    if(m_stitch_count <= 0 || !m_d_stitch_paired_vertex)
        return;

    auto& abd = sim_data.device;
    auto  abd_body_count = sim_data.abd_fem_count_info().abd_body_num;
    auto  abd_point_offset = sim_data.abd_fem_count_info().abd_point_offset;
    auto  body_id_is_fixed = sim_data.body_id_to_boundary_type();

    ParallelFor(256)
        .kernel_name("abd_stitch_gradient_hessian")
        .apply(m_stitch_count,
               [stitch_paired_vertex = m_d_stitch_paired_vertex,
                stitch_rest_offset   = m_d_stitch_rest_offset,
                stitch_abd_body_id   = m_d_stitch_abd_body_id,
                stitch_fem_vertex_id = m_d_stitch_fem_vertex_id,
                all_vertexes         = m_d_all_vertexes,
                Js             = abd.unique_point_id_to_J.cviewer().name("Js"),
                qs             = abd.body_id_to_q.cviewer().name("q"),
                abd_gradient   = abd_gradient.viewer().name("abd_gradient"),
                sys_gradient   = system_gradient.viewer().name("system_gradient"),
                body_hessian   = abd_body_hessian.viewer().name("body_hessian"),
                is_fixed       = body_id_is_fixed.cviewer().name("is_fixed"),
                motionRate     = m_stitch_motion_rate,
                rate           = m_stitch_rate,
                abd_point_offset] __device__(int i) mutable
               {
                   int abd_point_id = stitch_paired_vertex[i];
                   if(abd_point_id < 0)
                       return;  // not a stitch spring

                   int body_id = stitch_abd_body_id[i];
                   if(is_fixed(body_id) == BodyBoundaryType::Fixed)
                       return;

                   double k = motionRate * rate * rate;

                   // Get current positions
                   uint32_t fem_vid = stitch_fem_vertex_id[i];
                   Vector3 x_fem{all_vertexes[fem_vid].x,
                                 all_vertexes[fem_vid].y,
                                 all_vertexes[fem_vid].z};

                   // Compute ABD position: x_abd = J * q
                   int local_abd_point_id = abd_point_id - static_cast<int>(abd_point_offset);
                   gipc::ABDJacobi J = Js(local_abd_point_id);
                   const auto& q = qs(body_id);
                   Vector3 x_abd = J.point_x(q);

                   // Rest offset
                   Vector3 r{stitch_rest_offset[i].x,
                             stitch_rest_offset[i].y,
                             stitch_rest_offset[i].z};

                   // d = x_fem - x_abd - r
                   Vector3 d = x_fem - x_abd - r;

                   // ABD gradient: -k * J^T * d
                   Vector12 G = -(k) * (J.T() * d);
                   eigen::atomic_add(abd_gradient(body_id), G);
                   abd_sys_add12_off(body_id * 12, G);

                   // ABD Hessian: k * J^T * J (12x12)
                   Matrix3x3 kI = k * Matrix3x3::Identity();
                   Matrix12x12 H = gipc::ABDJacobi::JT_H_J(J.T(), kI, J);
                   abd_hess_add144(body_id, H);
               });
}

}  // namespace gipc
