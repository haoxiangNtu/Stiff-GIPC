#include <linear_system/linear_system/i_preconditioner.h>
#include <linear_system/linear_system/linear_subsystem.h>
#include <linear_system/linear_system/global_linear_system.h>
#include <muda/cub/device/device_select.h>

namespace gipc
{
IPreconditioner::~IPreconditioner() {}

Json IPreconditioner::as_json() const
{
    Json j;
    j["type"] = typeid(*this).name();
    return j;
}

muda::LinearSystemContext& IPreconditioner::ctx() const
{
    return m_system->m_context;
}

LocalPreconditioner::LocalPreconditioner(DiagonalSubsystem& subsystem)
    : m_subsystem(&subsystem)
{
}

int LocalPreconditioner::get_offset() const
{
    return m_subsystem->m_dof_offset / 3;
}

uint32_t* LocalPreconditioner::calculate_subsystem_bcoo_indices(int& number) const
{
    const int n_blocks = m_subsystem ? (m_subsystem->m_right_hand_side_dof / 3) : 0;
    if(n_blocks <= 0)
    {
        number = 0;
        return nullptr;  // Empty subsystem (e.g. pure-ABD): zero kernels, zero sync
    }
    auto offset = m_subsystem->m_dof_offset / 3;
    auto end    = offset + n_blocks;
    // Pure-FEM fast path: subsystem owns 100% of [0, block_rows), so every unique
    // BCOO triplet belongs to this subsystem with identity index I -> return nullptr.
    if(offset == 0 && end == m_system->gipc_global_triplet->block_rows())
    {
        number = m_system->gipc_global_triplet->h_unique_key_number;
        return nullptr;
    }

    auto index_input  = m_system->gipc_global_triplet->block_index();
    auto index_output = m_system->gipc_global_triplet->block_sort_index();
    auto flags        = m_system->gipc_global_triplet->block_temp_buffer();
    muda::ParallelFor()
        .kernel_name(__FUNCTION__)
        .apply(m_system->gipc_global_triplet->h_unique_key_number,
               [rows   = m_system->gipc_global_triplet->block_row_indices(),
                cols   = m_system->gipc_global_triplet->block_col_indices(),
                offset = offset,
                end    = end,
                indices_input = index_input,
                flags] __device__(int I) mutable
               {
                   //auto&& [i, j, H] = bcoo(I);
                   auto i = rows[I];
                   auto j = cols[I];
                   auto in_range = [&](int m) { return m >= offset && m < end; };
                   bool valid       = in_range(i) && in_range(j);
                   indices_input[I] = I;  // -I for invalid
                   flags[I]         = valid ? 1 : 0;
               });

    muda::DeviceSelect().Flagged(
        index_input,
        flags,
        index_output,
        m_system->gipc_global_triplet->d_assembly_scratch_count,
        m_system->gipc_global_triplet->h_unique_key_number);

    static thread_local int*        s_h_cnt = nullptr;
    static thread_local cudaEvent_t s_evt   = nullptr;
    if(!s_h_cnt)
    {
        CUDA_SAFE_CALL(cudaHostAlloc((void**)&s_h_cnt, sizeof(int), cudaHostAllocDefault));
        CUDA_SAFE_CALL(cudaEventCreateWithFlags(&s_evt, cudaEventDisableTiming));
    }
    CUDA_SAFE_CALL(cudaMemcpyAsync(s_h_cnt,
                                   m_system->gipc_global_triplet->d_assembly_scratch_count,
                                   sizeof(int),
                                   cudaMemcpyDeviceToHost,
                                   cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaEventRecord(s_evt, cudaStreamPerThread));
    CUDA_SAFE_CALL(cudaEventSynchronize(s_evt));
    number = *s_h_cnt;
    return index_output;
}

Eigen::Matrix3d* LocalPreconditioner::system_bcoo_matrix() const
{
    return m_system->gipc_global_triplet->block_values();
}

int* LocalPreconditioner::system_bcoo_rows() const
{
    return m_system->gipc_global_triplet->block_row_indices();
}

int* LocalPreconditioner::system_bcoo_cols() const
{
    return m_system->gipc_global_triplet->block_col_indices();
}

void LocalPreconditioner::do_apply(muda::CDenseVectorView<Float> r,
                                   muda::DenseVectorView<Float>  z)
{
    auto dof_offset = m_subsystem->dof_offset()[0];
    auto dof_count  = m_subsystem->right_hand_side_dof();

    apply(r.subview(dof_offset, dof_count), z.subview(dof_offset, dof_count));
}

void LocalPreconditioner::do_assemble(GIPCTripletMatrix& global_triplets)
{
    assemble();
}



void GlobalPreconditioner::do_apply(muda::CDenseVectorView<Float> r,
                                    muda::DenseVectorView<Float>  z)
{
    apply(r, z);
}

void GlobalPreconditioner::do_assemble(GIPCTripletMatrix& global_triplets)
{
    assemble(global_triplets);
}

}  // namespace gipc