

#include "stella_vslam/optimize/local_bundle_adjuster_extended_plane.h"
#include <memory>
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/data/marker.h"
#include "stella_vslam/data/map_database.h"
#include "stella_vslam/marker_model/base.h"
#include "stella_vslam/optimize/local_bundle_adjuster_g2o.h"
#include "stella_vslam/optimize/terminate_action.h"
#include "stella_vslam/optimize/internal/landmark_vertex_container.h"
#include "stella_vslam/optimize/internal/marker_vertex_container.h"
#include "stella_vslam/optimize/internal/se3/shot_vertex_container.h"
#include "stella_vslam/optimize/internal/se3/reproj_edge_wrapper.h"
#include "stella_vslam/util/converter.h"

#include <unordered_map>

#include <Eigen/StdVector>
#include <g2o/core/solver.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/types/sba/types_six_dof_expmap.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>
#include <g2o/solvers/dense/linear_solver_dense.h>
#include <g2o/solvers/csparse/linear_solver_csparse.h>
#include <g2o/core/optimization_algorithm_levenberg.h>

#include <spdlog/spdlog.h>

// FW: 3D Plane using spherical coordinate
#include "stella_vslam/data/landmark_plane.h"
#include "stella_vslam/optimize/internal/Plane3D.h"
#include "stella_vslam/optimize/internal/landmark_vertex_plane.h"
#include "stella_vslam/optimize/internal/landmark_vertex_plane_container.h"
#include "stella_vslam/optimize/internal/extended/point2plane_distance_edge_wrapper.h"

namespace stella_vslam {
namespace optimize {

local_bundle_adjuster_extended_plane::local_bundle_adjuster_extended_plane(data::map_database *map_db,
                                                                            const unsigned int num_first_iter,
                                                                            const unsigned int num_second_iter)
    : _map_db(map_db),
        num_first_iter_(num_first_iter),
        num_second_iter_(num_second_iter) {}

void local_bundle_adjuster_extended_plane::optimize(data::map_database* map_db,
                                                    const std::shared_ptr<stella_vslam::data::keyframe>& curr_keyfrm, bool* const force_stop_flag) const {
    // FW: the local BA optimizer only happens when a keyframe is detected and inserted into the map
    //  both 3D point and keyframe will be optimized (called in mapping_module::mapping_with_new_keyframe())

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ------------------------------------------[1] Aggregate local/fixed keyframes and local landmarks-------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    // find local keyframes of the current keyframe
    std::unordered_map<unsigned int, std::shared_ptr<data::keyframe>> local_keyfrms;
    bool has_scale = false;
    local_keyfrms[curr_keyfrm->id_] = curr_keyfrm;
    const auto curr_covisibilities = curr_keyfrm->graph_node_->get_covisibilities();

    // Aggregate local keyframes
    // loop though all the keyframes which have co-visibility -> observe common 3D points
    for (const auto& local_keyfrm : curr_covisibilities) {
        if (!local_keyfrm) {
            continue;
        }
        if (local_keyfrm->will_be_erased()) {
            continue;
        }
        if (local_keyfrm->graph_node_->is_spanning_root()) {
            continue;
        }

        local_keyfrms[local_keyfrm->id_] = local_keyfrm;
        if (local_keyfrm->camera_->setup_type_ != camera::setup_type_t::Monocular) {
            has_scale = true;
        }
    }

    // optimize local landmarks seen in local keyframes
    std::unordered_map<unsigned int, std::shared_ptr<data::landmark>> local_lms;

    // FW: Aggregate 3D planes
    std::unordered_map<unsigned int, data::Plane *> local_planes;
    std::unordered_map<unsigned int, Vec4_t> local_planes_function;

    // Aggregate local landmarks
    // loop through all the local keyframes to find local landmarks
    for (const auto& local_keyfrm : local_keyfrms) {
        const auto landmarks = local_keyfrm.second->get_landmarks();
        for (const auto& local_lm : landmarks) {
            if (!local_lm) {
                continue;
            }
            if (local_lm->will_be_erased()) {
                continue;
            }

            // Avoid duplication
            if (local_lms.count(local_lm->id_)) {
                continue;
            }

            local_lms[local_lm->id_] = local_lm;

            // FW: Aggregate 3D planes
            if (!local_lm->get_Owning_Plane())
            {
                continue;
            }

            auto plane = local_lm->get_Owning_Plane();
            if (plane->is_valid() && !plane->need_refinement())
            {
                if (local_planes.count(plane->_id))
                {
                    continue;
                }

                local_planes[plane->_id] = plane;

                // save plane parameters
                Vec3_t n = plane->get_normal();
                double d = plane->get_offset();
                Vec4_t plane_function{n(0), n(1), n(2), d};
                local_planes_function[plane->_id] = plane_function;
            }
        }
    }

    // "fixed" keyframes: keyframes which observe local landmarks but which are NOT in local keyframes
    // those keyframe will be included in optimization, but the pose will not be updated
    std::unordered_map<unsigned int, std::shared_ptr<data::keyframe>> fixed_keyfrms;

    // Aggregate fixed keyframes
    // loop through all the local landmarks we found before to find more (fixed) keyframe
    for (const auto& local_lm : local_lms) {
        const auto observations = local_lm.second->get_observations();
        for (const auto& obs : observations) {
            const auto fixed_keyfrm = obs.first.lock();
            if (!fixed_keyfrm) {
                continue;
            }
            if (fixed_keyfrm->will_be_erased()) {
                continue;
            }

            // Do not add if it's in the local keyframes
            if (local_keyfrms.count(fixed_keyfrm->id_)) {
                continue;
            }

            // Avoid duplication
            if (fixed_keyfrms.count(fixed_keyfrm->id_)) {
                continue;
            }

            fixed_keyfrms[fixed_keyfrm->id_] = fixed_keyfrm;
        }
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // -------------------------------------------------------[2] Build optimizer------------------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    // The solver type defines the method to solve the matrix inverse and the structure of the sparse matrix.
    // define solver type, such as linear solver, here use Csparse library as the backend solver
    
    std::unique_ptr<g2o::BlockSolverBase> block_solver;
    auto linear_solver = g2o::make_unique<g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>>();
    block_solver = g2o::make_unique<g2o::BlockSolver_6_3>(std::move(linear_solver));
    auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));

    g2o::SparseOptimizer optimizer;
    auto terminateAction = new terminate_action;
    terminateAction->setGainThreshold(1e-3);
    optimizer.addPostIterationAction(terminateAction);
    optimizer.setAlgorithm(algorithm);
    optimizer.setVerbose(false);

    if (force_stop_flag) {
        optimizer.setForceStopFlag(force_stop_flag);
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ---------------------------------------[3] Convert keyframe to g2o vertex and set to optimizer----------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    // shot vertex container, just a vector saves all the vertex
    auto vtx_id_offset = std::make_shared<unsigned int>(0);
    internal::se3::shot_vertex_container keyfrm_vtx_container(vtx_id_offset, local_keyfrms.size() + fixed_keyfrms.size());
    // Save the converted keyframes
    std::unordered_map<unsigned int, std::shared_ptr<data::keyframe>> all_keyfrms;

    // Set the local keyframes to the optimizer
    for (const auto& id_local_keyfrm_pair : local_keyfrms) {
        const auto& local_keyfrm = id_local_keyfrm_pair.second;

        all_keyfrms.emplace(id_local_keyfrm_pair);
        auto keyfrm_vtx = keyfrm_vtx_container.create_vertex(local_keyfrm, false);
        optimizer.addVertex(keyfrm_vtx);
    }

    // Set the fixed keyframes to the optimizer
    for (const auto& id_fixed_keyfrm_pair : fixed_keyfrms) {
        const auto& fixed_keyfrm = id_fixed_keyfrm_pair.second;

        all_keyfrms.emplace(id_fixed_keyfrm_pair);
        auto keyfrm_vtx = keyfrm_vtx_container.create_vertex(fixed_keyfrm, true);
        optimizer.addVertex(keyfrm_vtx);
    }
    
    // --------------------------------------------------------------------------------------------------------------------------------------
    // ------------------------------------------------[4] Connect keyframe and landmark vertex with reprojection edge-----------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    // landmark vertex container
    internal::landmark_vertex_container lm_vtx_container(vtx_id_offset, local_lms.size());

    // Container of the reprojection edges
    using reproj_edge_wrapper = internal::se3::reproj_edge_wrapper<data::keyframe>;
    std::vector<reproj_edge_wrapper> reproj_edge_wraps;
    reproj_edge_wraps.reserve(all_keyfrms.size() * local_lms.size());

    // Chi-squared value with significance level of 5%
    // Two degree-of-freedom (n=2)
    constexpr float chi_sq_2D = 5.99146;
    const float sqrt_chi_sq_2D = std::sqrt(chi_sq_2D);
    // Three degree-of-freedom (n=3)
    constexpr float chi_sq_3D = 7.81473;
    const float sqrt_chi_sq_3D = std::sqrt(chi_sq_3D);

    for (const auto& id_local_lm_pair : local_lms) {
        const auto local_lm = id_local_lm_pair.second;
        const auto observations = local_lm->get_observations();
        if (observations.empty()) {
            spdlog::warn("empty observation");
            continue;
        }

        // Convert the landmark to the g2o vertex, then set to the optimizer
        auto lm_vtx = lm_vtx_container.create_vertex(local_lm, false);
        optimizer.addVertex(lm_vtx);

        for (const auto& obs : observations) {
            const auto keyfrm = obs.first.lock();
            auto idx = obs.second;
            if (!keyfrm) {
                continue;
            }
            if (keyfrm->will_be_erased()) {
                continue;
            }
            if (!keyfrm_vtx_container.contain(keyfrm)) {
                continue;
            }

            const auto keyfrm_vtx = keyfrm_vtx_container.get_vertex(keyfrm);
            const auto& undist_keypt = keyfrm->frm_obs_.undist_keypts_.at(idx);
            const float x_right = keyfrm->frm_obs_.stereo_x_right_.empty() ? -1.0f : keyfrm->frm_obs_.stereo_x_right_.at(idx);
            const float inv_sigma_sq = keyfrm->orb_params_->inv_level_sigma_sq_.at(undist_keypt.octave);
            const auto sqrt_chi_sq = (keyfrm->camera_->setup_type_ == camera::setup_type_t::Monocular)
                                         ? sqrt_chi_sq_2D
                                         : sqrt_chi_sq_3D;
            // auto reproj_edge_wrap = reproj_edge_wrapper(keyfrm, keyfrm_vtx, local_lm, lm_vtx,
            //                                             idx, undist_keypt.pt.x, undist_keypt.pt.y, x_right,
            //                                             inv_sigma_sq, sqrt_chi_sq);
            // reproj_edge_wraps.push_back(reproj_edge_wrap);
            reproj_edge_wraps.emplace_back(keyfrm, keyfrm_vtx, local_lm, lm_vtx,
                                            idx, undist_keypt.pt.x, undist_keypt.pt.y, x_right,
                                            inv_sigma_sq, sqrt_chi_sq
                                        );
            optimizer.addEdge(reproj_edge_wraps.back().edge_);
        }
    }

    // FW: connect 3D plane and landmark
    std::vector<optimize::internal::extended::point2plane_edge_wrapper> point2plane_edge_wraps;
    point2plane_edge_wraps.reserve(local_lms.size() * local_planes.size());
    for (auto &id_local_lm_pair : local_lms)
    {
        auto local_lm = id_local_lm_pair.second;

        // get landmark g2o vertex
        auto lm_vtx = lm_vtx_container.get_vertex(local_lm);

        // add point-plane edge
        if (!local_lm->get_Owning_Plane())
        {
            continue;
        }

        const auto plane = local_lm->get_Owning_Plane();

        if (!plane->is_valid())
        {
            continue;
        }

        if (!local_planes.count(plane->_id))
        {
            continue;
        }

        // create error edge between
        Vec4_t plane_function = local_planes_function[plane->_id];
        auto point2plane_edge_wrap = optimize::internal::extended::point2plane_edge_wrapper(local_lm.get(), lm_vtx,
                                                                                        plane_function);

        // aggregate edges
        point2plane_edge_wraps.push_back(point2plane_edge_wrap);
        optimizer.addEdge(point2plane_edge_wrap.edge_);
    }

    spdlog::info("point2plane_edge_wraps: {}", point2plane_edge_wraps.size());

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ---------------------------------------------------- [5] Run the first optimization---------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    if (force_stop_flag && *force_stop_flag) {
        return;
    }

    optimizer.initializeOptimization();
    optimizer.optimize(num_first_iter_);

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ---------------------------------------------------[6] Remove outliers and run a second optimization----------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------
    bool run_robust_BA = true;

    if (force_stop_flag && *force_stop_flag) {
        run_robust_BA = false;
    }

    if (run_robust_BA) {
        for (auto& reproj_edge_wrap : reproj_edge_wraps) {
            auto edge = reproj_edge_wrap.edge_;

            const auto& local_lm = reproj_edge_wrap.lm_;
            if (local_lm->will_be_erased()) {
                continue;
            }

            if (reproj_edge_wrap.is_monocular_) {
                if (chi_sq_2D < edge->chi2() || !reproj_edge_wrap.depth_is_positive()) {
                    reproj_edge_wrap.set_as_outlier();
                }
            }
            else {
                if (chi_sq_3D < edge->chi2() || !reproj_edge_wrap.depth_is_positive()) {
                    reproj_edge_wrap.set_as_outlier();
                }
            }

            edge->setRobustKernel(nullptr);
        }

        optimizer.initializeOptimization();
        optimizer.optimize(num_second_iter_);
    }

    delete terminateAction;

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ---------------------------------------------[7] Aggregate outliers-------------------------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    std::vector<std::pair<std::shared_ptr<data::keyframe>, std::shared_ptr<data::landmark>>> outlier_observations;
    outlier_observations.reserve(reproj_edge_wraps.size());

    for (auto& reproj_edge_wrap : reproj_edge_wraps) {
        auto edge = reproj_edge_wrap.edge_;

        const auto& local_lm = reproj_edge_wrap.lm_;
        if (local_lm->will_be_erased()) {
            continue;
        }

        if (reproj_edge_wrap.is_monocular_) {
            if (chi_sq_2D < edge->chi2() || !reproj_edge_wrap.depth_is_positive()) {
                outlier_observations.emplace_back(std::make_pair(reproj_edge_wrap.shot_, reproj_edge_wrap.lm_));
            }
        }
        else {
            if (chi_sq_3D < edge->chi2() || !reproj_edge_wrap.depth_is_positive()) {
                outlier_observations.emplace_back(std::make_pair(reproj_edge_wrap.shot_, reproj_edge_wrap.lm_));
            }
        }
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // --------------------------------------------------[8] Update information--------------------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    {
        std::lock_guard<std::mutex> lock(data::map_database::mtx_database_);

        for (const auto& outlier_obs : outlier_observations) {
            const auto& keyfrm = outlier_obs.first;
            const auto& lm = outlier_obs.second;
            keyfrm->erase_landmark(lm);
            lm->erase_observation(map_db, keyfrm);
            if (!lm->will_be_erased()) {
                lm->compute_descriptor();
                lm->update_mean_normal_and_obs_scale_variance();
            }
        }

        for (const auto& id_local_keyfrm_pair : local_keyfrms) {
            const auto& local_keyfrm = id_local_keyfrm_pair.second;

            auto keyfrm_vtx = keyfrm_vtx_container.get_vertex(local_keyfrm);
            local_keyfrm->set_pose_cw(keyfrm_vtx->estimate());
        }

        for (const auto& id_local_lm_pair : local_lms) {
            const auto& local_lm = id_local_lm_pair.second;
            if (local_lm->will_be_erased()) {
                continue;
            }

            auto lm_vtx = lm_vtx_container.get_vertex(local_lm);
            local_lm->set_pos_in_world(lm_vtx->estimate());
            local_lm->update_mean_normal_and_obs_scale_variance();
        }
    }
}

} // namespace optimize
} // namespace stella_vslam
