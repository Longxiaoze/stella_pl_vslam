#include "stella_vslam/optimize/local_bundle_adjuster_extended_line.h"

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

// FW: 3D Line using Plücker coordinates, and orthonormal representation (4DOF minimal representation)
#include "stella_vslam/data/landmark_line.h"
#include "stella_vslam/optimize/internal/line3d.h"
#include "stella_vslam/optimize/internal/landmark_vertex_line3d.h"
#include "stella_vslam/optimize/internal/landmark_vertex_container_line3d.h"

#include <system_error>
#include <thread>
#include <atomic>
#include <fstream>
#include <string>
#include <sstream>

namespace stella_vslam {
namespace optimize {
namespace {
std::atomic_bool g_line_ba_enabled{true};

int get_current_thread_count() {
    std::ifstream status_stream("/proc/self/status");
    std::string line;
    while (std::getline(status_stream, line)) {
        if (line.rfind("Threads:", 0) == 0) {
            std::istringstream iss(line.substr(8));
            int value = -1;
            iss >> value;
            return value;
        }
    }
    return -1;
}

bool test_thread_creation(const char* stage_label) {
    try {
        std::thread dummy([]() {});
        dummy.join();
        spdlog::debug("local_bundle_adjuster_extended_line::test_thread_creation({}) success (thread_count={})",
                      stage_label, get_current_thread_count());
        return true;
    }
    catch (const std::system_error& e) {
        const int thread_cnt = get_current_thread_count();
        spdlog::error("local_bundle_adjuster_extended_line::{} failed to spawn diagnostic thread: code={} message={} (thread_count={})",
                      stage_label, e.code().value(), e.what(), thread_cnt);
        return false;
    }
}
} // namespace

local_bundle_adjuster_extended_line::local_bundle_adjuster_extended_line(data::map_database *map_db,
                                                                            const unsigned int num_first_iter,
                                                                            const unsigned int num_second_iter)
    : _map_db(map_db),
        num_first_iter_(num_first_iter),
        num_second_iter_(num_second_iter) {}

bool local_bundle_adjuster_extended_line::is_enabled() {
    return g_line_ba_enabled.load(std::memory_order_relaxed);
}

void local_bundle_adjuster_extended_line::optimize(data::map_database* map_db,
                                                   const std::shared_ptr<stella_vslam::data::keyframe>& curr_keyfrm, bool* const force_stop_flag) const {
    // FW: the local BA optimizer only happens when a keyframe is detected and inserted into the map
    //  both 3D point and keyframe will be optimized (called in mapping_module::mapping_with_new_keyframe())

    spdlog::info("local_bundle_adjuster_extended_line::optimize start (curr_keyfrm_id={}, map_db_ptr={}, force_stop_flag_ptr={}, force_stop_flag_value={})",
                 curr_keyfrm ? static_cast<int>(curr_keyfrm->id_) : -1,
                 static_cast<void*>(map_db),
                 static_cast<void*>(force_stop_flag),
                 force_stop_flag ? *force_stop_flag : false);

    if (!g_line_ba_enabled.load(std::memory_order_relaxed)) {
        // spdlog::warn("local_bundle_adjuster_extended_line::optimize skipped because line BA was disabled after a previous failure");
        if (force_stop_flag) {
            *force_stop_flag = true;
        }
        return;
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ------------------------------------------[1] Aggregate local/fixed keyframes and local landmarks-------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    // find local keyframes of the current keyframe
     // id <-> keyframe*

    std::unordered_map<unsigned int, std::shared_ptr<data::keyframe>> local_keyfrms;
    bool has_scale = false;
    local_keyfrms[curr_keyfrm->id_] = curr_keyfrm;
    // std::vector<keyframe *>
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

        local_keyfrms[local_keyfrm->id_] = local_keyfrm;
        if (local_keyfrm->camera_->setup_type_ != camera::setup_type_t::Monocular) {
            has_scale = true;
        }
    }

    // optimize local landmarks seen in local keyframes
    std::unordered_map<unsigned int, std::shared_ptr<data::landmark>> local_lms;

    // FW:
    std::unordered_map<unsigned int, data::Line *> local_lms_line; // id <-> 3D line*

    // Aggregate local landmarks (both points and lines)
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
        }
    

        // FW: Aggregate 3D lines
        const auto landmarks_line = local_keyfrm.second->get_landmarks_line();
        for (auto local_lm_line : landmarks_line) {
            if (!local_lm_line) {
                continue;
            }
            if (local_lm_line->will_be_erased())
            {
                continue;
            }

            // Avoid duplication
            if (local_lms_line.count(local_lm_line->_id))
            {
                // if count = 1
                continue;
            }
            local_lms_line[local_lm_line->_id] = local_lm_line;
        }
    }

    // “fixed” keyframes: 观测到 local landmarks 但不属于 local keyframes 的那部分
    // 这些 keyframe 会参与优化，但它们的位姿不更新
    std::unordered_map<unsigned int, std::shared_ptr<data::keyframe>> fixed_keyfrms;

    // —— Aggregate fixed keyframes via local landmarks —— 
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

    // —— Aggregate fixed keyframes via local lines —— 
    // for (auto local_lm_line : local_lms_line) {
    //     const auto observations = local_lm_line.second->get_observations(); // std::map<keyframe *, unsigned int>

    //     for (auto &obs : observations) {
    //         auto fixed_keyfrm = obs.first;
    //         if (!fixed_keyfrm) {
    //             continue;
    //         }
    //         if (fixed_keyfrm->will_be_erased()) {
    //             continue;
    //         }

    //         // Do not add if it belongs to local keyframes
    //         if (local_keyfrms.count(fixed_keyfrm->id_)) {
    //             continue;
    //         }

    //         // Avoid duplication
    //         if (fixed_keyfrms.count(fixed_keyfrm->id_)) {
    //             continue;
    //         }

    //         auto fixed_kf_sp = fixed_keyfrm->shared_from_this();
    //         fixed_keyfrms[fixed_kf_sp->id_] = fixed_kf_sp;
    //     }
    // }
    for (auto local_lm_line : local_lms_line) {
        const auto observations = local_lm_line.second->get_observations(); // std::map<keyframe *, unsigned int>

        for (auto &obs : observations) {
            auto fixed_keyfrm_raw = obs.first; // 这是可能无效的裸指针
            if (!fixed_keyfrm_raw) {
                continue;
            }
            if (fixed_keyfrm_raw->will_be_erased()) {
                continue;
            }

            // 如果它属于局部关键帧，则不添加
            if (local_keyfrms.count(fixed_keyfrm_raw->id_)) {
                continue;
            }

            // 避免重复添加
            if (fixed_keyfrms.count(fixed_keyfrm_raw->id_)) {
                continue;
            }

            // =================================================================
            //                 最终修复方案从此开始
            // =================================================================
            //
            // 之前的危险代码:
            // auto fixed_kf_sp = fixed_keyfrm->shared_from_this();
            // fixed_keyfrms[fixed_kf_sp->id_] = fixed_kf_sp;
            //
            // 安全的替代方案:
            // 使用从 map_database 中提供的 get_keyframe 函数进行安全查找。
            // 这里的 `map_db` 是传入 optimize 函数的参数。
            std::shared_ptr<data::keyframe> fixed_kf_sp = map_db->get_keyframe(fixed_keyfrm_raw->id_);

            if (fixed_kf_sp) {
                // 仅当关键帧仍然有效且存在于数据库中时才添加
                fixed_keyfrms[fixed_kf_sp->id_] = fixed_kf_sp;
            }
            // =================================================================
            //                  最终修复方案到此结束
            // =================================================================
        }
    }

    spdlog::info("local_bundle_adjuster_extended_line::optimize collected sets (local_keyframes={}, fixed_keyframes={}, local_point_landmarks={}, local_line_landmarks={})",
                 local_keyfrms.size(), fixed_keyfrms.size(), local_lms.size(), local_lms_line.size());

    if (local_lms_line.empty()) {
        spdlog::info("local_bundle_adjuster_extended_line::optimize skip: no line landmarks available");
        if (force_stop_flag) {
            *force_stop_flag = true;
        }
        return;
    }

    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [1] Aggregate local/fixed keyframes and local landmarks");
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // -------------------------------------------------------[2] Build optimizer------------------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    std::unique_ptr<g2o::BlockSolverBase> block_solver;
    // This graph mixes 6-DoF shot vertices, 3-DoF point vertices, and 4-DoF
    // orthonormal Pluecker-line vertices.  BlockSolver_6_3 assumes every
    // marginalized landmark block is 3D and accesses a 4D line block with an
    // invalid stride.  Use the dynamic block solver for the mixed graph.
    auto linear_solver = g2o::make_unique<g2o::LinearSolverEigen<g2o::BlockSolverX::PoseMatrixType>>();
    block_solver = g2o::make_unique<g2o::BlockSolverX>(std::move(linear_solver));
    auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));

    g2o::SparseOptimizer optimizer;
    auto terminateAction = std::make_unique<terminate_action>();
    terminateAction->setGainThreshold(1e-3);
    optimizer.addPostIterationAction(terminateAction.get());
    optimizer.setAlgorithm(algorithm);

    if (force_stop_flag) {
        optimizer.setForceStopFlag(force_stop_flag);
    }


    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [2] Build optimizer");
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ---------------------------------------[3] Convert keyframe to g2o vertex and set to optimizer----------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    // Container of the shot vertices
    auto vtx_id_offset = std::make_shared<unsigned int>(0);
    internal::se3::shot_vertex_container keyfrm_vtx_container(vtx_id_offset, local_keyfrms.size() + fixed_keyfrms.size());
    // Save the converted keyframes
    std::unordered_map<unsigned int, std::shared_ptr<data::keyframe>> all_keyfrms;

    // Set the local keyframes to the optimizer
    for (const auto& id_local_keyfrm_pair : local_keyfrms) {
        const auto& local_keyfrm = id_local_keyfrm_pair.second;

        all_keyfrms.emplace(id_local_keyfrm_pair);
        auto keyfrm_vtx = keyfrm_vtx_container.create_vertex(local_keyfrm, false);
        // optimizer.addVertex(keyfrm_vtx);
        if (!optimizer.vertex(keyfrm_vtx->id())) {
            // std::cout << "Add keyframe vertex1: " << keyfrm_vtx->id() << std::endl;
            optimizer.addVertex(keyfrm_vtx);
        }
        
    }

    // Set the fixed keyframes to the optimizer
    for (const auto& id_fixed_keyfrm_pair : fixed_keyfrms) {
        const auto& fixed_keyfrm = id_fixed_keyfrm_pair.second;

        all_keyfrms.emplace(id_fixed_keyfrm_pair);
        auto keyfrm_vtx = keyfrm_vtx_container.create_vertex(fixed_keyfrm, true);
        // optimizer.addVertex(keyfrm_vtx);
        if (!optimizer.vertex(keyfrm_vtx->id())) {
            // std::cout << "Add keyframe vertex2: " << keyfrm_vtx->id() << std::endl;
            optimizer.addVertex(keyfrm_vtx);
        }
    }

    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [3] Convert keyframe to g2o vertex and set to optimizer");
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // --------------------------------------[4] Connect keyframe and landmark vertex with reprojection edge-----------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    // Container of the landmark vertices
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
        // optimizer.addVertex(lm_vtx);
        if (!optimizer.vertex(lm_vtx->id())) {
            // std::cout << "Add landmark vertex: " << lm_vtx->id() << std::endl;
            optimizer.addVertex(lm_vtx);
        }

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

            const auto keyfrm_vtx = keyfrm_vtx_container.get_vertex(keyfrm->id_); // keyframe vertex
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
            // optimizer.addEdge(reproj_edge_wrap.edge_);
            // 关键修改：直接在容器内原位构造，避免临时对象与拷贝
            reproj_edge_wraps.emplace_back(
                keyfrm, keyfrm_vtx, local_lm, lm_vtx,
                idx, undist_keypt.pt.x, undist_keypt.pt.y, x_right,
                inv_sigma_sq, sqrt_chi_sq
            );

            // 立刻将刚刚构造的 edge 指针加入优化器
            optimizer.addEdge(reproj_edge_wraps.back().edge_);
        }
    }

    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [4.1] reprojection edge (standard)");
    }

    // FW:
    // [4.2] add 3D line as vertex, and edge with keyframe
    stella_vslam::optimize::internal::landmark_vertex_container_line3d line3d_vtx_container(lm_vtx_container.get_max_vertex_id() + 1, local_lms_line.size());
    std::vector<reproj_edge_wrapper> reproj_edge_wraps_for_line3d;
    reproj_edge_wraps_for_line3d.reserve(all_keyfrms.size() * local_lms_line.size());

    if (!local_lms_line.empty())
    {
        for (auto &id_local_lm_line_pair : local_lms_line)
        {
            auto local_lm_line = id_local_lm_line_pair.second;

            if (!local_lm_line || local_lm_line->will_be_erased())
            {
                continue;
            }

            // convert landmark to g2o vertex and set to optimizer
            auto line3d_vtx = line3d_vtx_container.create_vertex(local_lm_line->_id, local_lm_line->get_PlueckerCoord(), false);
            // optimizer.addVertex(line3d_vtx);
            if (!optimizer.vertex(line3d_vtx->id())) {
                optimizer.addVertex(line3d_vtx);
            }

            // add edge between 3D line and keyframe
            const auto observations = local_lm_line->get_observations();
            if (observations.empty())
            {
                continue;
            }

            for (const auto &obs : observations)
            {
                auto keyfrm = obs.first;
                auto idx = obs.second; // keyline's id
                if (!keyfrm)
                {
                    continue;
                }
                if (keyfrm->will_be_erased())
                {
                    continue;
                }

                const auto keyfrm_vtx = keyfrm_vtx_container.get_vertex(keyfrm->id_); // keyframe vertex
                const auto &keyline = keyfrm->_keylsd.at(idx);                   // undistorted keyline
                const float inv_sigma_sq = keyfrm->_inv_level_sigma_sq_lsd.at(keyline.octave);
                const auto sqrt_chi_sq = sqrt_chi_sq_2D;

                // create reprojection_error edge between keyframe vertex and 3D line vertex
                // auto line_reproj_edge = reproj_edge_wrapper(keyfrm, keyfrm_vtx, line3d_vtx, idx,
                //                                             keyline.getStartPoint(), keyline.getEndPoint(),
                //                                             inv_sigma_sq, sqrt_chi_sq);

                // // aggregate edges
                // reproj_edge_wraps_for_line3d.push_back(line_reproj_edge);
                // optimizer.addEdge(line_reproj_edge.edge_);
                // 关键修复：原位构造（禁止拷贝）
                reproj_edge_wraps_for_line3d.emplace_back(
                    keyfrm, keyfrm_vtx, line3d_vtx, idx,
                    keyline.getStartPoint(), keyline.getEndPoint(),
                    inv_sigma_sq, sqrt_chi_sq
                );
                optimizer.addEdge(reproj_edge_wraps_for_line3d.back().edge_);

            }
        }
    }

    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [4.2] reprojection edge (keyframe-line)");
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ---------------------------------------------------- [5] Run the first optimization---------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    if (force_stop_flag && *force_stop_flag) {
        return;
    }

    const auto num_vertices = optimizer.vertices().size();
    const auto num_edges = optimizer.edges().size();
    const int thread_count_before = get_current_thread_count();
    const auto hw_threads = std::thread::hardware_concurrency();
    unsigned int safe_thread_limit = 32;
    if (hw_threads > 0) {
        const unsigned int hw_threads_u = hw_threads;
        safe_thread_limit = std::max(hw_threads_u + 4, (hw_threads_u * 3) / 2);
    }
    const bool below_thread_threshold = thread_count_before < static_cast<int>(safe_thread_limit);
    spdlog::info("local_bundle_adjuster_extended_line::optimize graph assembled (vertices={}, edges={}, thread_count={}, hw_threads={})",
                 num_vertices, num_edges, thread_count_before, hw_threads);
    if (num_vertices == 0 || num_edges == 0) {
        spdlog::debug("-- LocalBA with line -- skip optimization (vertices: {}, edges: {})", num_vertices, num_edges);
        return;
    }

    if (!below_thread_threshold) {
        spdlog::warn("local_bundle_adjuster_extended_line::optimize skip: thread count {} exceeds safe limit {} (hw_threads={})",
                     thread_count_before, safe_thread_limit, hw_threads);
        if (force_stop_flag) {
            *force_stop_flag = true;
        }
        g_line_ba_enabled.store(false, std::memory_order_relaxed);
        return;
    }

    spdlog::info("local_bundle_adjuster_extended_line::optimize launching g2o (initial_force_stop={}, thread_count={}, hw_threads={})",
                 force_stop_flag ? *force_stop_flag : false, thread_count_before, hw_threads);

    const bool can_spawn_thread_before_first = test_thread_creation("pre_first_optimize");
    if (!can_spawn_thread_before_first) {
        g_line_ba_enabled.store(false, std::memory_order_relaxed);
        if (force_stop_flag) {
            *force_stop_flag = true;
        }
        spdlog::warn("local_bundle_adjuster_extended_line::optimize aborting before first optimize due to thread creation failure");
        return;
    }

    optimizer.initializeOptimization();
    bool first_optimize_failed = false;
    try {
        optimizer.optimize(num_first_iter_);
    }
    catch (const std::system_error& e) {
        spdlog::error("local_bundle_adjuster_extended_line::optimize first optimize std::system_error (code={} message={}) local_keyframes={} fixed_keyframes={} point_lms={} line_lms={} thread_count={}",
                      e.code().value(), e.what(), local_keyfrms.size(), fixed_keyfrms.size(), local_lms.size(), local_lms_line.size(), get_current_thread_count());
        first_optimize_failed = true;
    }
    catch (const std::exception& e) {
        spdlog::error("local_bundle_adjuster_extended_line::optimize first optimize exception: {} local_keyframes={} fixed_keyframes={} point_lms={} line_lms={} thread_count={}",
                      e.what(), local_keyfrms.size(), fixed_keyfrms.size(), local_lms.size(), local_lms_line.size(), get_current_thread_count());
        first_optimize_failed = true;
    }
    catch (...) {
        spdlog::error("local_bundle_adjuster_extended_line::optimize first optimize unknown exception local_keyframes={} fixed_keyframes={} point_lms={} line_lms={} thread_count={}",
                      local_keyfrms.size(), fixed_keyfrms.size(), local_lms.size(), local_lms_line.size(), get_current_thread_count());
        first_optimize_failed = true;
    }

    if (first_optimize_failed) {
        g_line_ba_enabled.store(false, std::memory_order_relaxed);
        if (force_stop_flag) {
            *force_stop_flag = true;
        }
        spdlog::warn("local_bundle_adjuster_extended_line::optimize aborting after first optimize failure");
        return;
    }
    spdlog::info("local_bundle_adjuster_extended_line::optimize first optimize finished");
    spdlog::debug("local_bundle_adjuster_extended_line::optimize post first optimize thread_count={}", get_current_thread_count());
    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [5] Run the first optimization");
    }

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

        // FW: remove 3D line outliers
        if (!reproj_edge_wraps_for_line3d.empty())
        {
            for (auto &line_reproj_edge : reproj_edge_wraps_for_line3d)
            {
                auto edge = line_reproj_edge.edge_;
                auto local_lm_line = line_reproj_edge._lm_line;
                if (local_lm_line->will_be_erased())
                {
                    continue;
                }

                if (chi_sq_2D < edge->chi2() || !line_reproj_edge.depth_is_positive_via_endpoints_trimming())
                {
                    line_reproj_edge.set_as_outlier();
                }

                edge->setRobustKernel(nullptr);
            }
        }

        // run the second BA, after removing outliers from the graph
        const bool can_spawn_thread_before_second = test_thread_creation("pre_second_optimize");
        if (!can_spawn_thread_before_second) {
            g_line_ba_enabled.store(false, std::memory_order_relaxed);
            if (force_stop_flag) {
                *force_stop_flag = true;
            }
            spdlog::warn("local_bundle_adjuster_extended_line::optimize aborting before second optimize due to thread creation failure");
            return;
        }
        optimizer.initializeOptimization();
        bool second_optimize_failed = false;
        try {
            optimizer.optimize(num_second_iter_);
        }
        catch (const std::system_error& e) {
            spdlog::error("local_bundle_adjuster_extended_line::optimize second optimize std::system_error (code={} message={}) local_keyframes={} fixed_keyframes={} point_lms={} line_lms={} thread_count={}",
                          e.code().value(), e.what(), local_keyfrms.size(), fixed_keyfrms.size(), local_lms.size(), local_lms_line.size(), get_current_thread_count());
            second_optimize_failed = true;
        }
        catch (const std::exception& e) {
            spdlog::error("local_bundle_adjuster_extended_line::optimize second optimize exception: {} local_keyframes={} fixed_keyframes={} point_lms={} line_lms={} thread_count={}",
                          e.what(), local_keyfrms.size(), fixed_keyfrms.size(), local_lms.size(), local_lms_line.size(), get_current_thread_count());
            second_optimize_failed = true;
        }
        catch (...) {
            spdlog::error("local_bundle_adjuster_extended_line::optimize second optimize unknown exception local_keyframes={} fixed_keyframes={} point_lms={} line_lms={} thread_count={}",
                          local_keyfrms.size(), fixed_keyfrms.size(), local_lms.size(), local_lms_line.size(), get_current_thread_count());
            second_optimize_failed = true;
        }

        if (second_optimize_failed) {
            g_line_ba_enabled.store(false, std::memory_order_relaxed);
            if (force_stop_flag) {
                *force_stop_flag = true;
            }
            spdlog::warn("local_bundle_adjuster_extended_line::optimize aborting after second optimize failure");
            return;
        }
        spdlog::info("local_bundle_adjuster_extended_line::optimize second optimize finished");
        spdlog::debug("local_bundle_adjuster_extended_line::optimize post second optimize thread_count={}", get_current_thread_count());
    }

    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [6] Run the second optimization");
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ---------------------------------------------[7] Aggregate outliers-------------------------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    std::vector<std::pair<std::shared_ptr<data::keyframe>, std::shared_ptr<data::landmark>>> outlier_observations;
    outlier_observations.reserve(reproj_edge_wraps.size());

    // FW:
    std::vector<std::pair<std::shared_ptr<data::keyframe>, data::Line *>> outlier_observations_line;
    outlier_observations_line.reserve(reproj_edge_wraps_for_line3d.size());

    // point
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

    // FW: aggregate 3D line outliers
    if (!reproj_edge_wraps_for_line3d.empty())
    {
        for (auto &line_reproj_edge : reproj_edge_wraps_for_line3d)
        {
            auto edge = line_reproj_edge.edge_;

            auto local_lm_line = line_reproj_edge._lm_line;
            if (local_lm_line->will_be_erased())
            {
                continue;
            }

            if (chi_sq_2D < edge->chi2() || !line_reproj_edge.depth_is_positive_via_endpoints_trimming())
            {
                outlier_observations_line.emplace_back(line_reproj_edge.shot_, line_reproj_edge._lm_line);
            }
        }
    }

    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [7] Aggregate outliers");
    }

    // 8. Update the information
    {
        // lock the map database
        std::lock_guard<std::mutex> lock(data::map_database::mtx_database_);

        // remove outlier landmark from keyframe, and remove the link between landmark to keyframe
        if (!outlier_observations.empty()) {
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
        }

        if (_setVerbose)
        {
            spdlog::info("-- LocalBA with line -- [8.1] remove 3D point observation");
        }

        // FW: remove 3D line observation
        if (!outlier_observations_line.empty())
        {
            for (auto &outlier_obs_line : outlier_observations_line)
            {
                auto keyfrm_sp = outlier_obs_line.first;
                auto lm_line = outlier_obs_line.second;
                keyfrm_sp->erase_landmark_line(lm_line);
                // erase_observation expects a raw keyframe*, so use .get()
                lm_line->erase_observation(keyfrm_sp.get());
            }
        }

        if (_setVerbose)
        {
            spdlog::info("-- LocalBA with line -- [8.2] remove 3D line observation");
        }

        // Update pose of local keyframe
        for (const auto& id_local_keyfrm_pair : local_keyfrms) {
            const auto& local_keyfrm = id_local_keyfrm_pair.second;

            auto keyfrm_vtx = keyfrm_vtx_container.get_vertex(local_keyfrm);
            local_keyfrm->set_pose_cw(keyfrm_vtx->estimate());
        }

        // Update 3D position of landmark
        for (const auto& id_local_lm_pair : local_lms) {
            const auto& local_lm = id_local_lm_pair.second;
            if (local_lm->will_be_erased()) {
                continue;
            }

            auto lm_vtx = lm_vtx_container.get_vertex(local_lm);
            local_lm->set_pos_in_world(lm_vtx->estimate());
            local_lm->update_mean_normal_and_obs_scale_variance();
        }

        // FW: Update the position of 3D line
        if (!local_lms_line.empty())
        {
            for (auto id_local_lm_line_pair : local_lms_line)
            {
                auto local_lm_line = id_local_lm_line_pair.second;

                auto line3d_vtx = line3d_vtx_container.get_vertex(local_lm_line->_id);
                auto pos_w_pluecker = line3d_vtx->estimate(); // Vec6_t: Plücker coordinates

                // update Plücker coordinates, for optimization
                local_lm_line->set_PlueckerCoord_without_update_endpoints(pos_w_pluecker);

                // update endpoints, only for map visualization: endpoints trimming
                Vec6_t updated_pose_w;
                if (endpoint_trimming(local_lm_line, pos_w_pluecker, updated_pose_w))
                {
                    local_lm_line->set_pos_in_world_without_update_pluecker(updated_pose_w);
                    local_lm_line->update_information();
                }
                else
                {
                    local_lm_line->prepare_for_erasing(); //  outlier found by trimming
                }
            }
        }
    }

    if (_setVerbose)
    {
        spdlog::info("-- LocalBA with line -- [8] Update information");
        spdlog::info("");
    }
    
    // [8.3] Stop double free: hand over edge_ ownership to optimizer
    for (auto& w : reproj_edge_wraps) {
        w.edge_ = nullptr;            // 点的边
    }
    for (auto& w : reproj_edge_wraps_for_line3d) {
        w.edge_ = nullptr;            // 线的边
    }

    spdlog::info("local_bundle_adjuster_extended_line::optimize completed (curr_keyfrm_id={}, local_keyframes={}, fixed_keyframes={}, point_lms={}, line_lms={}, removed_point_outliers={}, removed_line_outliers={}, force_stop_flag_ptr={}, force_stop_flag_value={})",
                 curr_keyfrm ? static_cast<int>(curr_keyfrm->id_) : -1,
                 local_keyfrms.size(),
                 fixed_keyfrms.size(),
                 local_lms.size(),
                 local_lms_line.size(),
                 outlier_observations.size(),
                 outlier_observations_line.size(),
                 static_cast<void*>(force_stop_flag),
                 force_stop_flag ? *force_stop_flag : false);
}

bool local_bundle_adjuster_extended_line::endpoint_trimming(data::Line *local_lm_line,
                                                            const Vec6_t &plucker_coord,
                                                            Vec6_t &updated_pose_w) const
{
    // FW:
    // references:
    // "Elaborate Monocular Point and Line SLAM with Robust Initialization", ICCV'19
    // "Building a 3-D line-based map using stereo SLAM", IEEE Transactions on Robotics'15

    auto ref_kf = local_lm_line->get_ref_keyframe();
    int idx = local_lm_line->get_index_in_keyframe(ref_kf);

    if (idx == -1)
    {
        return false;
    }

    // [1] get endpoints from the detected line segment
    auto keyline = ref_kf->_keylsd.at(idx);
    auto sp = keyline.getStartPoint();
    auto ep = keyline.getEndPoint();

    // [2] get the line function of re-projected 3D line
    auto camera = static_cast<camera::perspective *>(ref_kf->camera_);
    Mat44_t cam_pose_wc = ref_kf->get_pose_cw();

    const Mat33_t rot_cw = cam_pose_wc.block<3, 3>(0, 0);
    const Vec3_t trans_cw = cam_pose_wc.block<3, 1>(0, 3);

    Mat66_t transformation_line_cw = Eigen::Matrix<double, 6, 6>::Zero();
    transformation_line_cw.block<3, 3>(0, 0) = rot_cw;
    transformation_line_cw.block<3, 3>(3, 3) = rot_cw;
    transformation_line_cw.block<3, 3>(0, 3) = skew(trans_cw) * rot_cw;

    Mat33_t _K;
    _K << camera->fy_, 0.0, 0.0,
        0.0, camera->fx_, 0.0,
        -camera->fy_ * camera->cx_, -camera->fx_ * camera->cy_, camera->fx_ * camera->fy_;

    Vec3_t reproj_line_function;
    reproj_line_function = _K * (transformation_line_cw * plucker_coord).block<3, 1>(0, 0);

    double l1 = reproj_line_function(0);
    double l2 = reproj_line_function(1);
    double l3 = reproj_line_function(2);

    // [3] calculate closet point on the re-projected line
    double x_sp_closet = -(sp.y - (l2 / l1) * sp.x + (l3 / l2)) * ((l1 * l2) / (l1 * l1 + l2 * l2));
    double y_sp_closet = -(l1 / l2) * x_sp_closet - (l3 / l2);

    double x_ep_closet = -(ep.y - (l2 / l1) * ep.x + (l3 / l2)) * ((l1 * l2) / (l1 * l1 + l2 * l2));
    double y_ep_closet = -(l1 / l2) * x_ep_closet - (l3 / l2);

    // [4] calculate another point
    double x_0sp = 0;
    double y_0sp = sp.y - (l2 / l1) * sp.x;

    double x_0ep = 0;
    double y_0ep = ep.y - (l2 / l1) * ep.x;

    // [5] calculate 3D plane
    Mat34_t P;
    Mat34_t rotation_translation_combined = Eigen::Matrix<double, 3, 4>::Zero();
    rotation_translation_combined.block<3, 3>(0, 0) = rot_cw;
    rotation_translation_combined.block<3, 1>(0, 3) = trans_cw;
    P = camera->eigen_cam_matrix_ * rotation_translation_combined;

    Vec3_t point2d_sp_closet{x_sp_closet, y_sp_closet, 1.0};
    Vec3_t point2d_0sp{x_0sp, y_0sp, 1.0};
    Vec3_t line_temp_sp = point2d_sp_closet.cross(point2d_0sp);
    Vec4_t plane3d_temp_sp = P.transpose() * line_temp_sp;

    Vec3_t point2d_ep_closet{x_ep_closet, y_ep_closet, 1.0};
    Vec3_t point2d_0ep{x_0ep, y_0ep, 1.0};
    Vec3_t line_temp_ep = point2d_ep_closet.cross(point2d_0ep);
    Vec4_t plane3d_temp_ep = P.transpose() * line_temp_ep;

    // [6] calculate intersection of the 3D plane and 3d line
    Mat44_t line3d_pluecker_matrix = Eigen::Matrix<double, 4, 4>::Zero();
    Vec3_t m = plucker_coord.head<3>();
    Vec3_t d = plucker_coord.tail<3>();
    line3d_pluecker_matrix.block<3, 3>(0, 0) = g2o::skew(m);
    line3d_pluecker_matrix.block<3, 1>(0, 3) = d;
    line3d_pluecker_matrix.block<1, 3>(3, 0) = -d.transpose();

    Vec4_t intersect_endpoint_sp, intersect_endpoint_ep;
    intersect_endpoint_sp = line3d_pluecker_matrix * plane3d_temp_sp;
    intersect_endpoint_ep = line3d_pluecker_matrix * plane3d_temp_ep;

    updated_pose_w << intersect_endpoint_sp(0) / intersect_endpoint_sp(3),
        intersect_endpoint_sp(1) / intersect_endpoint_sp(3),
        intersect_endpoint_sp(2) / intersect_endpoint_sp(3),
        intersect_endpoint_ep(0) / intersect_endpoint_ep(3),
        intersect_endpoint_ep(1) / intersect_endpoint_ep(3),
        intersect_endpoint_ep(2) / intersect_endpoint_ep(3);

    // Debug:
    double distance_of_change_sp = (updated_pose_w.head<3>() - local_lm_line->get_pos_in_world().head<3>()).norm() / ref_kf->compute_median_depth(true);
    double distance_of_change_ep = (updated_pose_w.tail<3>() - local_lm_line->get_pos_in_world().tail<3>()).norm() / ref_kf->compute_median_depth(true);

    // FW: an elegant way of outlier filtering :)
    if (distance_of_change_sp > 0.1 || distance_of_change_ep > 0.1)
    {
        // spdlog::info("distance of change, sp: {}", distance_of_change_sp);
        // spdlog::info("distance of change, ep: {}", distance_of_change_ep);
        // std::cout << std::endl;

        return false; // change is too big, considered as outlier
    }

    return true;
}

} // namespace optimize
} // namespace stella_vslam
