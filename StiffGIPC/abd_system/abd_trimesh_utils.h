#pragma once
#include <gipc/type_define.h>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace gipc
{

// ---------------------------------------------------------------------------
// Surface-integral utilities for ABD bodies backed by closed triangle meshes.
// Uses the Divergence theorem to compute volume, dyadic mass, and gravity
// force directly from surface triangles — no tetrahedralization needed.
// Ported from rbs-uipc (compute_mesh_volume.cpp, compute_dyadic_mass.cpp,
// compute_body_force.cpp).
//
// All surface integrals are evaluated in vertex-centroid-shifted coordinates
// p' = p - c0 (and mapped back by parallel-axis identities when world-frame
// moments are requested). For any closed mesh (sum N_i = 0) this is
// algebraically identical to world-origin integration while eliminating O(|c0|^3)
// catastrophic cancellation; for slightly open / non-manifold meshes it makes
// volume, COM, and inertia translation-invariant instead of blowing up with
// world offset.
// ---------------------------------------------------------------------------

/// Compute the enclosed volume of a closed triangle mesh using the
/// scalar-triple-product formula (Divergence theorem):
///   V = (1/6) * sum_i  p0'_i . (p1'_i x p2'_i),  p' = p - c0
///
/// Optional `orient` (libuipc-style): per-triangle in {-1, 0, +1}.
/// Negative values flip the contribution sign, equivalent to swapping
/// two of the triangle's vertices but without mutating topology. Pass
/// nullptr or empty vector to use face winding as-is.
inline double compute_trimesh_volume(
    const std::vector<Eigen::Vector3d>& vertices,
    const std::vector<Eigen::Vector3i>& triangles,
    const std::vector<int>*             orient = nullptr)
{
    if(vertices.empty() || triangles.empty())
        return 0.0;
    Eigen::Vector3d c0 = Eigen::Vector3d::Zero();
    for(const auto& v : vertices)
        c0 += v;
    c0 /= static_cast<double>(vertices.size());

    const bool has_orient = orient && orient->size() == triangles.size();
    double volume = 0.0;
    for(size_t i = 0; i < triangles.size(); i++)
    {
        const auto& tri = triangles[i];
        const Eigen::Vector3d p0 = vertices[tri[0]] - c0;
        const Eigen::Vector3d p1 = vertices[tri[1]] - c0;
        const Eigen::Vector3d p2 = vertices[tri[2]] - c0;
        const double s  = (has_orient && (*orient)[i] < 0) ? -1.0 : 1.0;
        volume += s * p0.cross(p1).dot(p2) / 6.0;
    }
    return volume;
}

/// Internal helper: evaluate Divergence-theorem dyadic moments in coordinates
/// shifted by `origin` (i.e. p' = p - origin).
inline void compute_trimesh_dyadic_mass_shifted(
    const std::vector<Eigen::Vector3d>& vertices,
    const std::vector<Eigen::Vector3i>& triangles,
    double                              density,
    const Eigen::Vector3d&              origin,
    double&                             out_m,
    Eigen::Vector3d&                    out_m_x_bar,
    Eigen::Matrix3d&                    out_m_x_bar_x_bar,
    const std::vector<int>*             orient = nullptr)
{
    out_m = 0.0;
    out_m_x_bar.setZero();
    out_m_x_bar_x_bar.setZero();

    const bool has_orient = orient && orient->size() == triangles.size();
    for(size_t i = 0; i < triangles.size(); i++)
    {
        const auto& tri = triangles[i];
        const Eigen::Vector3d p0 = vertices[tri[0]] - origin;
        const Eigen::Vector3d p1 = vertices[tri[1]] - origin;
        const Eigen::Vector3d p2 = vertices[tri[2]] - origin;

        Eigen::Vector3d N = (p1 - p0).cross(p2 - p0);
        if(has_orient && (*orient)[i] < 0)
            N = -N;  // libuipc-style: flip integration sign without mutating topology

        // Mass: m += rho * p0 . N / 6
        out_m += density * p0.dot(N) / 6.0;

        // First moment: m_x_bar(a) += (rho/2) * N(a) * Q_first(a)
        // where Q_first(a) = (1/12) * sum_{i<=j} p_i(a)*p_j(a)
        {
            auto Q = [&](int a) -> double
            {
                double V = 0.0;
                V += p0(a) * p0(a) / 12.0;
                V += p0(a) * p1(a) / 12.0;
                V += p0(a) * p2(a) / 12.0;
                V += p1(a) * p1(a) / 12.0;
                V += p1(a) * p2(a) / 12.0;
                V += p2(a) * p2(a) / 12.0;
                return density / 2.0 * N(a) * V;
            };
            for(int a = 0; a < 3; a++)
                out_m_x_bar(a) += Q(a);
        }

        // Second moment diagonal: m_x_bar_x_bar(a,a) += (rho/3) * N(a) * Q_diag(a)
        {
            auto Q = [&](int a) -> double
            {
                double p0a = p0(a), p1a = p1(a), p2a = p2(a);
                double p0a2 = p0a * p0a, p1a2 = p1a * p1a, p2a2 = p2a * p2a;
                double V = 0.0;
                V += p0a2 * p0a / 20.0;
                V += p0a2 * p1a / 20.0;
                V += p0a2 * p2a / 20.0;
                V += p0a * p1a2 / 20.0;
                V += p0a * p1a * p2a / 20.0;
                V += p0a * p2a2 / 20.0;
                V += p1a2 * p1a / 20.0;
                V += p1a2 * p2a / 20.0;
                V += p1a * p2a2 / 20.0;
                V += p2a2 * p2a / 20.0;
                return density / 3.0 * N(a) * V;
            };
            for(int a = 0; a < 3; a++)
                out_m_x_bar_x_bar(a, a) += Q(a);
        }

        // Second moment off-diagonal: m_x_bar_x_bar(a,b) += (rho/2) * N(a) * Q_off(a,b)
        {
            auto Q = [&](int a, int b) -> double
            {
                double p0a = p0(a), p1a = p1(a), p2a = p2(a);
                double p0b = p0(b), p1b = p1(b), p2b = p2(b);
                double p0a2 = p0a * p0a, p1a2 = p1a * p1a, p2a2 = p2a * p2a;
                double V = 0.0;
                V += p0a2 * p0b / 20.0;
                V += p0a2 * p1b / 60.0;
                V += p0a2 * p2b / 60.0;
                V += p0a * p0b * p1a / 30.0;
                V += p0a * p0b * p2a / 30.0;
                V += p0a * p1a * p1b / 30.0;
                V += p0a * p1a * p2b / 60.0;
                V += p0a * p1b * p2a / 60.0;
                V += p0a * p2a * p2b / 30.0;
                V += p0b * p1a2 / 60.0;
                V += p0b * p1a * p2a / 60.0;
                V += p0b * p2a2 / 60.0;
                V += p1a2 * p1b / 20.0;
                V += p1a2 * p2b / 60.0;
                V += p1a * p1b * p2a / 30.0;
                V += p1a * p2a * p2b / 30.0;
                V += p1b * p2a2 / 60.0;
                V += p2a2 * p2b / 20.0;
                return density / 2.0 * N(a) * V;
            };
            out_m_x_bar_x_bar(0, 1) += Q(0, 1);
            out_m_x_bar_x_bar(0, 2) += Q(0, 2);
            out_m_x_bar_x_bar(1, 2) += Q(1, 2);
        }

        // Symmetric fill
        out_m_x_bar_x_bar(1, 0) = out_m_x_bar_x_bar(0, 1);
        out_m_x_bar_x_bar(2, 0) = out_m_x_bar_x_bar(0, 2);
        out_m_x_bar_x_bar(2, 1) = out_m_x_bar_x_bar(1, 2);
    }
}

/// Compute dyadic mass quantities (m, m*x_bar, m*x_bar*x_bar^T) for a closed
/// triangle mesh body using Divergence theorem surface integrals.
/// Evaluates in centroid-shifted coordinates and transforms back to world
/// origin via exact parallel-axis identities.
inline void compute_trimesh_dyadic_mass(
    const std::vector<Eigen::Vector3d>& vertices,
    const std::vector<Eigen::Vector3i>& triangles,
    double                              density,
    double&                             out_m,
    Eigen::Vector3d&                    out_m_x_bar,
    Eigen::Matrix3d&                    out_m_x_bar_x_bar,
    const std::vector<int>*             orient = nullptr)
{
    if(vertices.empty() || triangles.empty())
    {
        out_m = 0.0;
        out_m_x_bar.setZero();
        out_m_x_bar_x_bar.setZero();
        return;
    }
    Eigen::Vector3d c0 = Eigen::Vector3d::Zero();
    for(const auto& v : vertices)
        c0 += v;
    c0 /= static_cast<double>(vertices.size());

    double          m_rel   = 0.0;
    Eigen::Vector3d mx_rel  = Eigen::Vector3d::Zero();
    Eigen::Matrix3d mxx_rel = Eigen::Matrix3d::Zero();
    compute_trimesh_dyadic_mass_shifted(
        vertices, triangles, density, c0, m_rel, mx_rel, mxx_rel, orient);

    out_m             = m_rel;
    out_m_x_bar       = mx_rel + m_rel * c0;
    out_m_x_bar_x_bar = mxx_rel + c0 * mx_rel.transpose()
                        + mx_rel * c0.transpose()
                        + m_rel * (c0 * c0.transpose());
}

/// Consistent, strictly-SPD centered mass/inertia summary for an ABD surface
/// mesh body. Shared by vertex-mass, mass-center, and body-override passes so
/// all three see identical volume, mass, COM, and positive-definite inertia.
struct SurfaceMeshCenteredMoments
{
    double          signed_volume         = 0.0;
    double          abs_volume            = 0.0;
    double          mass                  = 0.0;
    double          effective_density     = 0.0;
    Eigen::Vector3d center                = Eigen::Vector3d::Zero();
    Eigen::Matrix3d m_xx_centered         = Eigen::Matrix3d::Zero();
    double          diag_sq               = 1e-12;
    bool            reversed_winding      = false;
    bool            used_surface_fallback = false;
    bool            clamped_eigenvalues   = false;
    double          raw_min_eig           = 0.0;
    double          raw_trace             = 0.0;
};

inline SurfaceMeshCenteredMoments compute_trimesh_centered_moments(
    const std::vector<Eigen::Vector3d>& vertices,
    const std::vector<Eigen::Vector3i>& triangles,
    double                              density,
    const std::vector<int>*             orient            = nullptr,
    bool                                has_mass_override = false,
    double                              mass_override     = 0.0)
{
    if(vertices.empty())
        throw std::runtime_error("[StiffGIPC] ABD surface mesh has no vertices");

    SurfaceMeshCenteredMoments res;

    // 1. Vertex centroid & AABB
    Eigen::Vector3d v_min = vertices[0];
    Eigen::Vector3d v_max = vertices[0];
    Eigen::Vector3d c0    = Eigen::Vector3d::Zero();
    for(const auto& v : vertices)
    {
        v_min = v_min.cwiseMin(v);
        v_max = v_max.cwiseMax(v);
        c0 += v;
    }
    c0 /= static_cast<double>(vertices.size());
    res.diag_sq              = std::max((v_max - v_min).squaredNorm(), 1e-12);
    const double bbox_margin = 1e-6 * std::sqrt(res.diag_sq) + 1e-9;

    // 2. Centroid-shifted unit-density Divergence-theorem moments
    double          v_signed = 0.0;
    Eigen::Vector3d v_x      = Eigen::Vector3d::Zero();
    Eigen::Matrix3d v_xx     = Eigen::Matrix3d::Zero();
    compute_trimesh_dyadic_mass_shifted(
        vertices, triangles, 1.0, c0, v_signed, v_x, v_xx, orient);

    res.signed_volume = v_signed;
    double v_pos      = v_signed;
    if(v_pos < 0.0)
    {
        res.reversed_winding = true;
        v_pos                = -v_pos;
        v_x                  = -v_x;
        v_xx                 = -v_xx;
    }

    // 3. Resolve volume & mass
    auto compute_surface_area = [&]() -> double
    {
        double area = 0.0;
        for(const auto& tri : triangles)
        {
            const auto& p0 = vertices[tri[0]];
            const auto& p1 = vertices[tri[1]];
            const auto& p2 = vertices[tri[2]];
            area += 0.5 * (p1 - p0).cross(p2 - p0).norm();
        }
        return area;
    };

    const bool vol_ok = (v_pos > 0.0) && std::isfinite(v_pos) && v_x.allFinite()
                        && v_xx.allFinite();
    if(has_mass_override)
    {
        if(!(mass_override > 0.0) || !std::isfinite(mass_override))
            throw std::runtime_error(
                "[StiffGIPC] ABD surface mass override must be finite and positive");
        res.mass = mass_override;
        if(vol_ok)
        {
            res.abs_volume        = v_pos;
            res.effective_density = res.mass / v_pos;
        }
        else
        {
            const double area     = compute_surface_area();
            const double bbox_vol = (v_max - v_min).prod();
            res.abs_volume        = std::max({area * 1e-3, 0.5 * bbox_vol, 1e-12});
            res.effective_density = res.mass / res.abs_volume;
            res.used_surface_fallback = true;
        }
    }
    else
    {
        if(!(density > 0.0) || !std::isfinite(density))
            throw std::runtime_error(
                "[StiffGIPC] ABD surface density must be finite and positive");
        res.effective_density = density;
        if(vol_ok)
        {
            res.abs_volume = v_pos;
            res.mass       = v_pos * density;
        }
        else
        {
            const double area     = compute_surface_area();
            const double bbox_vol = (v_max - v_min).prod();
            res.abs_volume        = std::max({area * 1e-3, 0.5 * bbox_vol, 1e-12});
            res.mass              = res.abs_volume * density;
            res.used_surface_fallback = true;
        }
    }

    // 4. Evaluate Divergence-theorem COM & centered second moment (no c0 cancellation)
    if(!res.used_surface_fallback)
    {
        const Eigen::Vector3d rel_c = v_x / v_pos;
        res.center                  = c0 + rel_c;
        res.m_xx_centered           = res.effective_density
                            * (v_xx - (1.0 / v_pos) * (v_x * v_x.transpose()));
        res.m_xx_centered = 0.5 * (res.m_xx_centered + res.m_xx_centered.transpose());
        res.raw_trace     = res.m_xx_centered.trace();

        const bool com_in_bbox =
            res.center.allFinite()
            && (res.center.array() >= (v_min.array() - bbox_margin)).all()
            && (res.center.array() <= (v_max.array() + bbox_margin)).all();

        bool spd_ok = false;
        if(com_in_bbox && res.m_xx_centered.allFinite())
        {
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(res.m_xx_centered);
            if(es.info() == Eigen::Success)
            {
                const double lmin = es.eigenvalues().minCoeff();
                const double lmax = es.eigenvalues().maxCoeff();
                res.raw_min_eig   = lmin;
                spd_ok            = std::isfinite(lmin) && std::isfinite(lmax)
                         && (lmax > 0.0) && (lmin > 1e-12 * lmax);
            }
        }
        if(!com_in_bbox || !spd_ok)
            res.used_surface_fallback = true;
    }

    // 5. Winding-independent area-weighted surface fallback for open / non-manifold
    //    / planar meshes so COM is inside the convex hull and M_xx is strictly SPD.
    if(res.used_surface_fallback)
    {
        double          total_area  = 0.0;
        Eigen::Vector3d area_center = Eigen::Vector3d::Zero();
        for(const auto& tri : triangles)
        {
            const auto& p0 = vertices[tri[0]];
            const auto& p1 = vertices[tri[1]];
            const auto& p2 = vertices[tri[2]];
            const double A = 0.5 * (p1 - p0).cross(p2 - p0).norm();
            total_area += A;
            area_center += A * ((p0 + p1 + p2) / 3.0);
        }
        res.center = (total_area > 0.0) ? (area_center / total_area) : c0;

        Eigen::Matrix3d M_surf = Eigen::Matrix3d::Zero();
        if(total_area > 0.0)
        {
            for(const auto& tri : triangles)
            {
                const Eigen::Vector3d q0 = vertices[tri[0]] - res.center;
                const Eigen::Vector3d q1 = vertices[tri[1]] - res.center;
                const Eigen::Vector3d q2 = vertices[tri[2]] - res.center;
                const double A           = 0.5 * (q1 - q0).cross(q2 - q0).norm();
                const Eigen::Vector3d qs = q0 + q1 + q2;
                M_surf += (res.mass * A / (12.0 * total_area))
                          * (q0 * q0.transpose() + q1 * q1.transpose()
                             + q2 * q2.transpose() + qs * qs.transpose());
            }
        }
        else
        {
            const double w = res.mass / static_cast<double>(vertices.size());
            for(const auto& v : vertices)
            {
                const Eigen::Vector3d q = v - res.center;
                M_surf += w * (q * q.transpose());
            }
        }
        res.m_xx_centered = 0.5 * (M_surf + M_surf.transpose());

        // Guarantee strict positive-definiteness (even for coplanar/flat meshes)
        // so M_mat = diag(m I, M_xx, M_xx, M_xx) is NEVER singular on inversion.
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es_fb(res.m_xx_centered);
        const double lmax_fb   = (es_fb.info() == Eigen::Success)
                                     ? std::max(es_fb.eigenvalues().maxCoeff(), 0.0)
                                     : 0.0;
        const double eig_floor = std::max(1e-6 * lmax_fb, 1e-12 * res.mass * res.diag_sq);
        if(es_fb.info() != Eigen::Success)
        {
            res.m_xx_centered       = eig_floor * Eigen::Matrix3d::Identity();
            res.clamped_eigenvalues = true;
        }
        else if(es_fb.eigenvalues().minCoeff() < eig_floor)
        {
            Eigen::Vector3d ev = es_fb.eigenvalues().cwiseMax(eig_floor);
            res.m_xx_centered  = es_fb.eigenvectors() * ev.asDiagonal()
                                * es_fb.eigenvectors().transpose();
            res.m_xx_centered       = 0.5 * (res.m_xx_centered + res.m_xx_centered.transpose());
            res.clamped_eigenvalues = true;
        }
    }

    return res;
}

/// Compute the ABD generalized gravity force for a closed triangle mesh
/// using Divergence theorem surface integrals.
///
/// Returns a Vector12:
///   [0:3]  = translational force  (= m * g)
///   [3:6]  = row-1 affine force   (= g_x * m_x_bar_col)
///   [6:9]  = row-2 affine force   (= g_y * m_x_bar_col)
///   [9:12] = row-3 affine force   (= g_z * m_x_bar_col)
inline Vector12 compute_trimesh_body_force(
    const std::vector<Eigen::Vector3d>& vertices,
    const std::vector<Eigen::Vector3i>& triangles,
    const Eigen::Vector3d&              gravity,
    const std::vector<int>*             orient = nullptr)
{
    Vector12 body_force = Vector12::Zero();

    const bool has_orient = orient && orient->size() == triangles.size();
    for(size_t i = 0; i < triangles.size(); i++)
    {
        const auto& tri = triangles[i];
        const auto& p0  = vertices[tri[0]];
        const auto& p1  = vertices[tri[1]];
        const auto& p2  = vertices[tri[2]];

        Eigen::Vector3d N = (p1 - p0).cross(p2 - p0);
        if(has_orient && (*orient)[i] < 0)
            N = -N;
        double V = p0.dot(N) / 6.0;

        auto Q_p = [&](int a) -> double
        {
            double val = 0.0;
            val += p0(a) * p0(a) / 12.0;
            val += p0(a) * p1(a) / 12.0;
            val += p0(a) * p2(a) / 12.0;
            val += p1(a) * p1(a) / 12.0;
            val += p1(a) * p2(a) / 12.0;
            val += p2(a) * p2(a) / 12.0;
            return 0.5 * N(a) * val;
        };

        Eigen::Vector3d Qs(Q_p(0), Q_p(1), Q_p(2));

        body_force.segment<3>(0) += gravity * V;
        body_force.segment<3>(3) += gravity.x() * Qs;
        body_force.segment<3>(6) += gravity.y() * Qs;
        body_force.segment<3>(9) += gravity.z() * Qs;
    }

    return body_force;
}

/// Normalize the signed mass moments of a consistently inward-wound closed
/// surface. Reversing every triangle flips all divergence-theorem integrals,
/// but does not change the represented physical body.
inline bool normalize_trimesh_dyadic_mass_orientation(
    double&          mass,
    Eigen::Vector3d& mass_first_moment,
    Eigen::Matrix3d& mass_second_moment)
{
    if(mass >= 0.0)
        return false;

    mass               = -mass;
    mass_first_moment  = -mass_first_moment;
    mass_second_moment = -mass_second_moment;
    return true;
}

}  // namespace gipc
