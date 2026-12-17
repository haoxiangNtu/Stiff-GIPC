//
// device_fem_data.cu
// GIPC
//
// created by Kemeng Huang on 2022/12/01
// Copyright (c) 2024 Kemeng Huang. All rights reserved.
//

#include "device_fem_data.cuh"
#include "cuda_tools/cuda_tools.h"


void device_TetraData::Malloc_DEVICE_MEM(const int& vertex_num,
                                         const int& tetradedra_num,
                                         const int& triangle_num,
                                         const int& softNum,
                                         const int& tri_edgeNum,
                                         const int& bodyNum)
{
    m_vertex_num   = vertex_num;
    int maxNumbers = vertex_num > tetradedra_num ? vertex_num : tetradedra_num;
    CUDA_SAFE_CALL(cudaMalloc((void**)&vertexes, vertex_num * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&o_vertexes, vertex_num * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&velocities, vertex_num * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&rest_vertexes, vertex_num * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&temp_double3Mem, vertex_num * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&xTilta, vertex_num * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&fb, vertex_num * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&totalForce, vertex_num * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&shape_grads, vertex_num * sizeof(double3)));

    CUDA_SAFE_CALL(cudaMalloc((void**)&tetrahedras, tetradedra_num * sizeof(uint4)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&tempTetrahedras, tetradedra_num * sizeof(uint4)));


    CUDA_SAFE_CALL(cudaMalloc((void**)&tri_edges, tri_edgeNum * sizeof(uint2)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&tri_edge_adj_vertex, tri_edgeNum * sizeof(uint2)));

#ifdef USE_QUADRATIC_BENDING
    CUDA_SAFE_CALL(cudaMalloc((void**)&quad_bending_Q, tri_edgeNum * sizeof(Eigen::Matrix4d)));
#endif
    if(tri_edgeNum > 0)
    {
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_hinge_rest_info, tri_edgeNum * sizeof(double3)));
        CUDA_SAFE_CALL(cudaMemset(d_hinge_rest_info, 0, tri_edgeNum * sizeof(double3)));
    }
    CUDA_SAFE_CALL(cudaMalloc((void**)&bend_theta_p, std::max<size_t>(1, tri_edgeNum) * sizeof(double)));
    CUDA_SAFE_CALL(cudaMemset(bend_theta_p, 0, std::max<size_t>(1, tri_edgeNum) * sizeof(double)));

    CUDA_SAFE_CALL(cudaMalloc((void**)&volum, tetradedra_num * sizeof(double)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&tet_plastic, std::max<size_t>(1, tetradedra_num) * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMemset(tet_plastic, 0, std::max<size_t>(1, tetradedra_num) * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&masses, vertex_num * sizeof(double)));

    CUDA_SAFE_CALL(cudaMalloc((void**)&lengthRate, tetradedra_num * sizeof(double)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&volumeRate, tetradedra_num * sizeof(double)));

    CUDA_SAFE_CALL(cudaMalloc((void**)&apply_gravity, vertex_num * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&tempDouble, maxNumbers * sizeof(double)));

    CUDA_SAFE_CALL(cudaMalloc((void**)&BoundaryType, vertex_num * sizeof(int)));

    CUDA_SAFE_CALL(cudaMemset(BoundaryType, 0, vertex_num * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&DmInverses,
                              tetradedra_num * sizeof(__GEIGEN__::Matrix3x3d)));

    m_soft_num = softNum;
    CUDA_SAFE_CALL(cudaMalloc((void**)&targetIndex, softNum * sizeof(uint32_t)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&targetVert, softNum * sizeof(double3)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&triDmInverses,
                              triangle_num * sizeof(__GEIGEN__::Matrix2x2d)));

    CUDA_SAFE_CALL(cudaMalloc((void**)&area, triangle_num * sizeof(double)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&triangles, triangle_num * sizeof(uint4)));

    
    CUDA_SAFE_CALL(cudaMalloc((void**)&body_id_to_boundary_type, bodyNum * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&point_id_to_body_id, vertex_num * sizeof(int)));
    CUDA_SAFE_CALL(cudaMalloc((void**)&tet_id_to_body_id, tetradedra_num * sizeof(int)));
    // Per-body motor params: 5 doubles per body [axis_x, axis_y, axis_z, speed, strength]
    CUDA_SAFE_CALL(cudaMalloc((void**)&body_motor_params, bodyNum * 5 * sizeof(double)));
    CUDA_SAFE_CALL(cudaMemset(body_motor_params, 0, bodyNum * 5 * sizeof(double)));

    // Collision exclusion matrix: NxN flat array (default = all zeros = no exclusions)
    collision_body_num = bodyNum;
    if(bodyNum > 0)
    {
        CUDA_SAFE_CALL(cudaMalloc((void**)&collision_skip_matrix, bodyNum * bodyNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemset(collision_skip_matrix, 0, bodyNum * bodyNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&ground_skip_body, bodyNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemset(ground_skip_body, 0, bodyNum * sizeof(int)));
        // [multi-FEM-bodyid] per-body FEM flag table
        CUDA_SAFE_CALL(cudaMalloc((void**)&body_id_to_is_fem, bodyNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemset(body_id_to_is_fem, 0, bodyNum * sizeof(int)));
        // [multi-env P2a] group id substrate (default -1 = wildcard)
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_body_to_group, bodyNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemset(d_body_to_group, 0xFF, bodyNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_point_to_group, vertex_num * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemset(d_point_to_group, 0xFF, vertex_num * sizeof(int)));
    }

    // Stitch spring GPU arrays (bilateral coupling)
    if(softNum > 0)
    {
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_stitch_paired_vertex, softNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_stitch_rest_offset, softNum * sizeof(double3)));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_stitch_abd_body_id, softNum * sizeof(int)));
        // -1 means "no stitch partner"; prevents garbage from triggering stitch logic
        CUDA_SAFE_CALL(cudaMemset(d_stitch_paired_vertex, 0xFF, softNum * sizeof(int)));
        CUDA_SAFE_CALL(cudaMemset(d_stitch_rest_offset, 0, softNum * sizeof(double3)));
        CUDA_SAFE_CALL(cudaMemset(d_stitch_abd_body_id, 0xFF, softNum * sizeof(int)));
    }
}

device_TetraData::~device_TetraData()
{
    FREE_DEVICE_MEM();
}

void device_TetraData::FREE_DEVICE_MEM()
{
    CUDA_SAFE_CALL(cudaFree(vertexes));
    CUDA_SAFE_CALL(cudaFree(o_vertexes));
    CUDA_SAFE_CALL(cudaFree(temp_double3Mem));
    CUDA_SAFE_CALL(cudaFree(velocities));
    CUDA_SAFE_CALL(cudaFree(rest_vertexes));
    CUDA_SAFE_CALL(cudaFree(xTilta));
    CUDA_SAFE_CALL(cudaFree(fb));
    CUDA_SAFE_CALL(cudaFree(apply_gravity));
    CUDA_SAFE_CALL(cudaFree(shape_grads));
    CUDA_SAFE_CALL(cudaFree(tetrahedras));
    CUDA_SAFE_CALL(cudaFree(tempTetrahedras));
    CUDA_SAFE_CALL(cudaFree(volum));
    CUDA_SAFE_CALL(cudaFree(tet_plastic));
    CUDA_SAFE_CALL(cudaFree(masses));
    CUDA_SAFE_CALL(cudaFree(lengthRate));
    CUDA_SAFE_CALL(cudaFree(volumeRate));
    CUDA_SAFE_CALL(cudaFree(DmInverses));
    CUDA_SAFE_CALL(cudaFree(tempDouble));
    CUDA_SAFE_CALL(cudaFree(BoundaryType));

    CUDA_SAFE_CALL(cudaFree(totalForce));
    CUDA_SAFE_CALL(cudaFree(targetIndex));
    CUDA_SAFE_CALL(cudaFree(targetVert));
    CUDA_SAFE_CALL(cudaFree(triDmInverses));
    CUDA_SAFE_CALL(cudaFree(area));
    CUDA_SAFE_CALL(cudaFree(triangles));

    CUDA_SAFE_CALL(cudaFree(tri_edges));
    CUDA_SAFE_CALL(cudaFree(tri_edge_adj_vertex));

#ifdef USE_QUADRATIC_BENDING
    CUDA_SAFE_CALL(cudaFree(quad_bending_Q));
#endif
    if(d_hinge_rest_info)
    {
        CUDA_SAFE_CALL(cudaFree(d_hinge_rest_info));
        d_hinge_rest_info = nullptr;
    }
    CUDA_SAFE_CALL(cudaFree(bend_theta_p));

    CUDA_SAFE_CALL(cudaFree(body_id_to_boundary_type));
    CUDA_SAFE_CALL(cudaFree(point_id_to_body_id));
    CUDA_SAFE_CALL(cudaFree(tet_id_to_body_id));
    CUDA_SAFE_CALL(cudaFree(body_motor_params));
    CUDA_SAFE_CALL(cudaFree(collision_skip_matrix));
    CUDA_SAFE_CALL(cudaFree(ground_skip_body));
    CUDA_SAFE_CALL(cudaFree(bvh_active_face_idx));
    CUDA_SAFE_CALL(cudaFree(bvh_active_edge_idx));

    // Stitch spring GPU arrays
    CUDA_SAFE_CALL(cudaFree(d_stitch_paired_vertex));
    CUDA_SAFE_CALL(cudaFree(d_stitch_rest_offset));
    CUDA_SAFE_CALL(cudaFree(d_stitch_abd_body_id));
    if(d_soft_gather_scratch)
    {
        CUDA_SAFE_CALL(cudaFree(d_soft_gather_scratch));
        d_soft_gather_scratch = nullptr;
        m_soft_gather_cap     = 0;
    }

    // [Hybrid mesh] per-tet ABD body assignment.
    CUDA_SAFE_CALL(cudaFree(d_tet_to_abd_body));
}

__global__ void _updateSoftTargets_k(double3*        targetVert,
                                     const double3*  vertexes,
                                     const uint32_t* targetIndex,
                                     const int*      stitch_paired,
                                     const double3*  stitch_offset,
                                     int             n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n)
        return;
    if(stitch_paired && stitch_paired[i] >= 0)
    {
        double3 p = vertexes[stitch_paired[i]];
        double3 o = stitch_offset[i];
        targetVert[i] = make_double3(p.x + o.x, p.y + o.y, p.z + o.z);
    }
    else
    {
        targetVert[i] = vertexes[targetIndex[i]];
    }
}

__global__ void _gatherSoftVerts_k(double3*        out_verts,
                                   const double3*  vertexes,
                                   const uint32_t* targetIndex,
                                   const int*      stitch_paired,
                                   int             n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n)
        return;
    int v = (stitch_paired && stitch_paired[i] >= 0) ? stitch_paired[i] : static_cast<int>(targetIndex[i]);
    out_verts[i] = vertexes[v];
}

void device_TetraData::update_soft_constraint_target_position(int step_id, double ipc_dt)
{
    // Call pre-step functor to update body_motor_params if set
    if(pre_step_functor && m_body_count > 0)
    {
        pre_step_functor(step_id, ipc_dt, body_motor_params, m_body_count);
    }

    if(m_soft_num < 1)
        return;

    if(update_soft_constraint_functor == nullptr)
    {
        const int bs = 256, gs = (m_soft_num + bs - 1) / bs;
        _updateSoftTargets_k<<<gs, bs>>>(targetVert,
                                         vertexes,
                                         targetIndex,
                                         d_stitch_paired_vertex,
                                         d_stitch_rest_offset,
                                         m_soft_num);
        return;
    }

    if(m_soft_num > m_soft_gather_cap)
    {
        if(d_soft_gather_scratch)
            CUDA_SAFE_CALL(cudaFree(d_soft_gather_scratch));
        CUDA_SAFE_CALL(cudaMalloc((void**)&d_soft_gather_scratch, (size_t)m_soft_num * sizeof(double3)));
        m_soft_gather_cap = m_soft_num;
    }
    const int bs = 256, gs = (m_soft_num + bs - 1) / bs;
    _gatherSoftVerts_k<<<gs, bs>>>(
        d_soft_gather_scratch, vertexes, targetIndex, d_stitch_paired_vertex, m_soft_num);

    std::vector<double3> gathered(m_soft_num);
    CUDA_SAFE_CALL(cudaMemcpy(
        gathered.data(), d_soft_gather_scratch, (size_t)m_soft_num * sizeof(double3), cudaMemcpyDeviceToHost));

    for(int i = 0; i < m_soft_num; i++)
    {
        if(!stitch_paired_vertex.empty() && stitch_paired_vertex[i] >= 0)
        {
            auto abd_pos = gathered[i];
            auto off     = stitch_rest_offset[i];
            host_target_vertices[i] = make_double3(
                abd_pos.x + off.x, abd_pos.y + off.y, abd_pos.z + off.z);
        }
        else
        {
            host_target_vertices[i] = update_soft_constraint_functor(gathered[i], step_id, ipc_dt);
        }
    }

    CUDA_SAFE_CALL(cudaMemcpyAsync(targetVert,
                                   host_target_vertices.data(),
                                   (size_t)m_soft_num * sizeof(double3),
                                   cudaMemcpyHostToDevice));
}
