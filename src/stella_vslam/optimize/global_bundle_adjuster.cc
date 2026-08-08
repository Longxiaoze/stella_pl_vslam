#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/data/marker.h"
#include "stella_vslam/data/map_database.h"
#include "stella_vslam/marker_model/base.h"
#include "stella_vslam/optimize/global_bundle_adjuster.h"
#include "stella_vslam/optimize/terminate_action.h"
#include "stella_vslam/optimize/internal/landmark_vertex_container.h"
#include "stella_vslam/optimize/internal/marker_vertex_container.h"
#include "stella_vslam/optimize/internal/se3/shot_vertex_container.h"
#include "stella_vslam/optimize/internal/se3/reproj_edge_wrapper.h"
#include "stella_vslam/util/converter.h"

#include <g2o/core/solver.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/types/sba/types_six_dof_expmap.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>
#include <g2o/solvers/csparse/linear_solver_csparse.h>
#include <g2o/core/optimization_algorithm_levenberg.h>

#include <spdlog/spdlog.h>

// FW:
#include "stella_vslam/data/landmark_line.h"
#include "stella_vslam/optimize/internal/line3d.h"
#include "stella_vslam/optimize/internal/landmark_vertex_line3d.h"
#include "stella_vslam/optimize/internal/landmark_vertex_container_line3d.h"

namespace stella_vslam {
namespace optimize {

void optimize_impl(data::map_database* map_db,
                   g2o::SparseOptimizer& optimizer,
                   const std::vector<std::shared_ptr<data::keyframe>>& keyfrms,
                   const std::vector<std::shared_ptr<data::landmark>>& lms,
                   const std::vector<std::shared_ptr<data::marker>>& markers,
                   std::vector<bool>& is_optimized_lm,
                   internal::se3::shot_vertex_container& keyfrm_vtx_container,
                   internal::landmark_vertex_container& lm_vtx_container,
                   internal::marker_vertex_container& marker_vtx_container,
                   unsigned int num_iter,
                   bool use_huber_kernel,
                   bool* const force_stop_flag) {
    
    // FW:
    auto lms_line = map_db->get_all_landmarks_line();
    std::vector<bool> is_optimized_lm_line(lms_line.size(), true);
    // 2. Construct an optimizer

    std::unique_ptr<g2o::BlockSolverBase> block_solver;
    auto linear_solver = g2o::make_unique<g2o::LinearSolverCSparse<g2o::BlockSolver_6_3::PoseMatrixType>>();
    block_solver = g2o::make_unique<g2o::BlockSolver_6_3>(std::move(linear_solver));
    auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));

    optimizer.setAlgorithm(algorithm);

    if (force_stop_flag) {
        optimizer.setForceStopFlag(force_stop_flag);
    }

    // 3. Convert each of the keyframe to the g2o vertex, then set it to the optimizer

    // Set the keyframes to the optimizer
    for (const auto& keyfrm : keyfrms) {
        if (!keyfrm) {
            continue;
        }
        if (keyfrm->will_be_erased()) {
            continue;
        }

        auto keyfrm_vtx = keyfrm_vtx_container.create_vertex(keyfrm, keyfrm->graph_node_->is_spanning_root());
        optimizer.addVertex(keyfrm_vtx);
    }

    // 4. Connect the vertices of the keyframe and the landmark by using reprojection edge

    // Container of the reprojection edges
    using reproj_edge_wrapper = internal::se3::reproj_edge_wrapper<data::keyframe>;
    std::vector<reproj_edge_wrapper> reproj_edge_wraps;
    reproj_edge_wraps.reserve(10 * lms.size());

    // Chi-squared value with significance level of 5%
    // Two degree-of-freedom (n=2)
    constexpr float chi_sq_2D = 5.99146;
    const float sqrt_chi_sq_2D = std::sqrt(chi_sq_2D);
    // Three degree-of-freedom (n=3)
    constexpr float chi_sq_3D = 7.81473;
    const float sqrt_chi_sq_3D = std::sqrt(chi_sq_3D);

    for (unsigned int i = 0; i < lms.size(); ++i) {
        const auto& lm = lms.at(i);
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }
        // Convert the landmark to the g2o vertex, then set it to the optimizer
        auto lm_vtx = lm_vtx_container.create_vertex(lm, false);
        optimizer.addVertex(lm_vtx);

        unsigned int num_edges = 0;
        const auto observations = lm->get_observations();
        for (const auto& obs : observations) {
            auto keyfrm = obs.first.lock();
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
            // auto reproj_edge_wrap = reproj_edge_wrapper(keyfrm, keyfrm_vtx, lm, lm_vtx,
            //                                             idx, undist_keypt.pt.x, undist_keypt.pt.y, x_right,
            //                                             inv_sigma_sq, sqrt_chi_sq, use_huber_kernel);
            // reproj_edge_wraps.push_back(reproj_edge_wrap);
            reproj_edge_wraps.emplace_back(
                keyfrm, keyfrm_vtx, lm, lm_vtx,
                idx, undist_keypt.pt.x, undist_keypt.pt.y, x_right,
                inv_sigma_sq, sqrt_chi_sq, use_huber_kernel
            );
            optimizer.addEdge(reproj_edge_wraps.back().edge_);
            ++num_edges;
        }

        if (num_edges == 0) {
            optimizer.removeVertex(lm_vtx);
            is_optimized_lm.at(i) = false;
        }
    }

    // FW: add 3D line as vertex, and edge with keyframe
    // plp: add 3D line as vertex, and edge with keyframe
    internal::landmark_vertex_container_line3d line3d_vtx_contrainer(lm_vtx_container.get_max_vertex_id() + 1, lms_line.size());
    std::vector<reproj_edge_wrapper> reproj_edge_wraps_for_line3d;
    reproj_edge_wraps_for_line3d.reserve(10*  lms_line.size());
    if (map_db->_b_use_line_tracking && !lms_line.empty()) {
        for (unsigned int i = 0; i < lms_line.size(); ++i) {
            auto lm_line = lms_line.at(i);
            if (!lm_line || lm_line->will_be_erased()) {
                continue;
            }

            // 1. 创建 3D 线的顶点
            auto line3d_vtx = line3d_vtx_contrainer.create_vertex(lm_line, false);
            optimizer.addVertex(line3d_vtx);

            unsigned int num_edges = 0;
            const auto observations = lm_line->get_observations();
            for (const auto& obs : observations) {
                // 2. 取出原始指针和观测索引
                data::keyframe* raw_kf = obs.first;
                unsigned int idx      = obs.second;
                if (!raw_kf || raw_kf->will_be_erased()) {
                    continue;
                }

                // 3. 在 keyfrms 向量里找到对应的 shared_ptr
                std::shared_ptr<data::keyframe> keyfrm_shared;
                for (const auto& kf : keyfrms) {
                    if (kf.get() == raw_kf) {
                        keyfrm_shared = kf;
                        break;
                    }
                }
                if (!keyfrm_shared) {
                    continue;
                }

                // 4. 用 shared_ptr 调用 keyframe 容器 API
                if (!keyfrm_vtx_container.contain(keyfrm_shared)) {
                    continue;
                }
                auto keyfrm_vtx = keyfrm_vtx_container.get_vertex(keyfrm_shared);

                // 5. 准备重投影的数据
                const auto& keyline     = raw_kf->_keylsd.at(idx);
                const float inv_sigma_sq = raw_kf->_inv_level_sigma_sq_lsd.at(keyline.octave);
                const auto  sqrt_chi_sq  = sqrt_chi_sq_2D;

                // 6. 构造并添加重投影边 —— 第一个参数仍然是原始指针 raw_kf
                // auto line_reproj_edge = reproj_edge_wrapper(
                //     raw_kf, keyfrm_vtx, line3d_vtx, idx,
                //     keyline.getStartPoint(), keyline.getEndPoint(),
                //     inv_sigma_sq, sqrt_chi_sq
                // );
                // reproj_edge_wraps_for_line3d.push_back(line_reproj_edge);
                // optimizer.addEdge(line_reproj_edge.edge_);
                reproj_edge_wraps_for_line3d.emplace_back(
                    raw_kf, keyfrm_vtx, line3d_vtx, idx,
                    keyline.getStartPoint(), keyline.getEndPoint(),
                    inv_sigma_sq, sqrt_chi_sq, use_huber_kernel
                );
                optimizer.addEdge(reproj_edge_wraps_for_line3d.back().edge_);

                ++num_edges;
            }

            if (num_edges == 0) {
                optimizer.removeVertex(line3d_vtx);
                is_optimized_lm_line.at(i) = false;
            }
        }
    }
    // for stella vslam 0.3.11
    else {
        // Connect marker vertices
        for (unsigned int marker_idx = 0; marker_idx < markers.size(); ++marker_idx) {
            auto mkr = markers.at(marker_idx);
            if (!mkr) {
                continue;
            }

            // Convert the corners to the g2o vertex, then set it to the optimizer
            auto corner_vertices = marker_vtx_container.create_vertices(mkr, true);
            for (unsigned int corner_idx = 0; corner_idx < corner_vertices.size(); ++corner_idx) {
                const auto corner_vtx = corner_vertices[corner_idx];
                optimizer.addVertex(corner_vtx);

                for (const auto& keyfrm : mkr->observations_) {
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
                    const auto& mkr_2d = keyfrm->markers_2d_.at(mkr->id_);
                    const auto& undist_pt = mkr_2d.undist_corners_.at(corner_idx);
                    const float x_right = -1.0;
                    const float inv_sigma_sq = 1.0;
                    // auto reproj_edge_wrap = reproj_edge_wrapper(keyfrm, keyfrm_vtx, nullptr, corner_vtx,
                    //                                             0, undist_pt.x, undist_pt.y, x_right,
                    //                                             inv_sigma_sq, 0.0, false);
                    // reproj_edge_wraps.push_back(reproj_edge_wrap);
                    // optimizer.addEdge(reproj_edge_wrap.edge_);
                    // 原位构造（禁止拷贝），marker 角点一般不使用 Huber（维持原行为）
                    reproj_edge_wraps.emplace_back(
                        keyfrm, keyfrm_vtx, nullptr, corner_vtx,
                        0, undist_pt.x, undist_pt.y, x_right,
                        inv_sigma_sq, 0.0, false
                    );
                    optimizer.addEdge(reproj_edge_wraps.back().edge_);
                }
            }
        }
    }

    // 5. Perform optimization

    optimizer.initializeOptimization();
    optimizer.optimize(num_iter);

    if (force_stop_flag && *force_stop_flag) {
        return;
    }
}

global_bundle_adjuster::global_bundle_adjuster(data::map_database* map_db, const unsigned int num_iter, const bool use_huber_kernel)
    : map_db_(map_db), num_iter_(num_iter), use_huber_kernel_(use_huber_kernel) {}

void global_bundle_adjuster::optimize_for_initialization(data::map_database* map_db,
                                                         const std::vector<std::shared_ptr<data::keyframe>>& keyfrms,
                                                         const std::vector<std::shared_ptr<data::landmark>>& lms,
                                                         const std::vector<std::shared_ptr<data::marker>>& markers,
                                                         bool* const force_stop_flag) const {
    std::vector<bool> is_optimized_lm(lms.size(), true);
    auto lms_line = map_db->get_all_landmarks_line();
    std::vector<bool> is_optimized_lm_line(lms_line.size(), true);

    auto vtx_id_offset = std::make_shared<unsigned int>(0);
    // Container of the shot vertices
    internal::se3::shot_vertex_container keyfrm_vtx_container(vtx_id_offset, keyfrms.size());
    // Container of the landmark vertices
    internal::landmark_vertex_container lm_vtx_container(vtx_id_offset, lms.size());
    // Container of the landmark vertices
    internal::marker_vertex_container marker_vtx_container(vtx_id_offset, markers.size());

    g2o::SparseOptimizer optimizer;

    optimize_impl(map_db_,optimizer, keyfrms, lms, markers, is_optimized_lm, keyfrm_vtx_container, lm_vtx_container, marker_vtx_container,
                  num_iter_, use_huber_kernel_, force_stop_flag);

    if (force_stop_flag && *force_stop_flag) {
        return;
    }

    // Extract the result

    for (auto keyfrm : keyfrms) {
        if (keyfrm->will_be_erased()) {
            continue;
        }
        auto keyfrm_vtx = keyfrm_vtx_container.get_vertex(keyfrm);
        const auto cam_pose_cw = util::converter::to_eigen_mat(keyfrm_vtx->estimate());

        keyfrm->set_pose_cw(cam_pose_cw);
    }

    for (unsigned int i = 0; i < lms.size(); ++i) {
        if (!is_optimized_lm.at(i)) {
            continue;
        }

        const auto& lm = lms.at(i);
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }

        auto lm_vtx = lm_vtx_container.get_vertex(lm);
        const Vec3_t pos_w = lm_vtx->estimate();
    }

    // FW:
    // plp:
    internal::landmark_vertex_container_line3d line3d_vtx_contrainer(lm_vtx_container.get_max_vertex_id() + 1, lms_line.size());
    if (map_db_->_b_use_line_tracking && !lms_line.empty())
    {
        for (unsigned int i = 0; i < lms_line.size(); ++i)
        {
            if (!is_optimized_lm_line.at(i))
            {
                continue;
            }

            auto lm_line = lms_line.at(i);
            if (!lm_line)
            {
                continue;
            }
            if (lm_line->will_be_erased())
            {
                continue;
            }

            auto lm_line_vtx = line3d_vtx_contrainer.get_vertex(lm_line);
            Vec6_t pos_w_pluecker = lm_line_vtx->estimate();

            if (lm_line->_loop_BA_identifier == 0)
            {
                lm_line->set_PlueckerCoord_without_update_endpoints(pos_w_pluecker);

                // endpoint trimming via its reference keyframe
                Vec6_t updated_pose_w;
                if (endpoint_trimming(lm_line, pos_w_pluecker, updated_pose_w))
                {
                    lm_line->set_pos_in_world_without_update_pluecker(updated_pose_w);
                    lm_line->update_information();
                }
                else
                {
                    lm_line->prepare_for_erasing(); //  outlier found by trimming
                }
            }
            else
            {
                lm_line->_pos_w_after_global_BA = pos_w_pluecker;
                lm_line->_loop_BA_identifier = 1;
            }
        }
    }
}

// FW:
// plp: endpoint trimming
bool global_bundle_adjuster::endpoint_trimming(data::Line* local_lm_line,
                                                const Vec6_t& plucker_coord,
                                                Vec6_t& updated_pose_w) const
{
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
    auto camera = static_cast<camera::perspective* >(ref_kf->camera_);
    Mat44_t cam_pose_wc = ref_kf->get_pose_cw();

    const Mat33_t rot_cw = cam_pose_wc.block<3, 3>(0, 0);
    const Vec3_t trans_cw = cam_pose_wc.block<3, 1>(0, 3);

    Mat66_t transformation_line_cw = Eigen::Matrix<double, 6, 6>::Zero();
    transformation_line_cw.block<3, 3>(0, 0) = rot_cw;
    transformation_line_cw.block<3, 3>(3, 3) = rot_cw;
    transformation_line_cw.block<3, 3>(0, 3) = skew(trans_cw)*  rot_cw;

    Mat33_t _K;
    _K << camera->fy_, 0.0, 0.0,
        0.0, camera->fx_, 0.0,
        -camera->fy_*  camera->cx_, -camera->fx_*  camera->cy_, camera->fx_*  camera->fy_;

    Vec3_t reproj_line_function;
    reproj_line_function = _K*  (transformation_line_cw*  plucker_coord).block<3, 1>(0, 0);

    double l1 = reproj_line_function(0);
    double l2 = reproj_line_function(1);
    double l3 = reproj_line_function(2);

    // [3] calculate closet point on the re-projected line
    double x_sp_closet = -(sp.y - (l2 / l1)*  sp.x + (l3 / l2))*  ((l1*  l2) / (l1*  l1 + l2*  l2));
    double y_sp_closet = -(l1 / l2)*  x_sp_closet - (l3 / l2);

    double x_ep_closet = -(ep.y - (l2 / l1)*  ep.x + (l3 / l2))*  ((l1*  l2) / (l1*  l1 + l2*  l2));
    double y_ep_closet = -(l1 / l2)*  x_ep_closet - (l3 / l2);

    // [4] calculate another point
    double x_0sp = 0;
    double y_0sp = sp.y - (l2 / l1)*  sp.x;

    double x_0ep = 0;
    double y_0ep = ep.y - (l2 / l1)*  ep.x;

    // [5] calculate 3D plane
    Mat34_t P;
    Mat34_t rotation_translation_combined = Eigen::Matrix<double, 3, 4>::Zero();
    rotation_translation_combined.block<3, 3>(0, 0) = rot_cw;
    rotation_translation_combined.block<3, 1>(0, 3) = trans_cw;
    P = camera->eigen_cam_matrix_*  rotation_translation_combined;

    Vec3_t point2d_sp_closet{x_sp_closet, y_sp_closet, 1.0};
    Vec3_t point2d_0sp{x_0sp, y_0sp, 1.0};
    Vec3_t line_temp_sp = point2d_sp_closet.cross(point2d_0sp);
    Vec4_t plane3d_temp_sp = P.transpose()*  line_temp_sp;

    Vec3_t point2d_ep_closet{x_ep_closet, y_ep_closet, 1.0};
    Vec3_t point2d_0ep{x_0ep, y_0ep, 1.0};
    Vec3_t line_temp_ep = point2d_ep_closet.cross(point2d_0ep);
    Vec4_t plane3d_temp_ep = P.transpose()*  line_temp_ep;

    // [6] calculate intersection of the 3D plane and 3d line
    Mat44_t line3d_pluecker_matrix = Eigen::Matrix<double, 4, 4>::Zero();
    Vec3_t m = plucker_coord.head<3>();
    Vec3_t d = plucker_coord.tail<3>();
    line3d_pluecker_matrix.block<3, 3>(0, 0) = g2o::skew(m);
    line3d_pluecker_matrix.block<3, 1>(0, 3) = d;
    line3d_pluecker_matrix.block<1, 3>(3, 0) = -d.transpose();

    Vec4_t intersect_endpoint_sp, intersect_endpoint_ep;
    intersect_endpoint_sp = line3d_pluecker_matrix*  plane3d_temp_sp;
    intersect_endpoint_ep = line3d_pluecker_matrix*  plane3d_temp_ep;

    updated_pose_w << intersect_endpoint_sp(0) / intersect_endpoint_sp(3),
        intersect_endpoint_sp(1) / intersect_endpoint_sp(3),
        intersect_endpoint_sp(2) / intersect_endpoint_sp(3),
        intersect_endpoint_ep(0) / intersect_endpoint_ep(3),
        intersect_endpoint_ep(1) / intersect_endpoint_ep(3),
        intersect_endpoint_ep(2) / intersect_endpoint_ep(3);

    // check positive depth
    Vec4_t pos_w_sp;
    pos_w_sp << intersect_endpoint_sp(0) / intersect_endpoint_sp(3),
        intersect_endpoint_sp(1) / intersect_endpoint_sp(3),
        intersect_endpoint_sp(2) / intersect_endpoint_sp(3),
        1.0;

    Vec4_t pos_w_ep;
    pos_w_ep << intersect_endpoint_ep(0) / intersect_endpoint_ep(3),
        intersect_endpoint_ep(1) / intersect_endpoint_ep(3),
        intersect_endpoint_ep(2) / intersect_endpoint_ep(3),
        1.0;

    Vec3_t pos_c_sp = rotation_translation_combined*  pos_w_sp;
    Vec3_t pos_c_ep = rotation_translation_combined*  pos_w_ep;

    return 0 < pos_c_sp(2) && 0 < pos_c_ep(2);
}

bool global_bundle_adjuster::optimize(const std::vector<std::shared_ptr<data::keyframe>>& keyfrms,
                                      std::unordered_set<unsigned int>& optimized_keyfrm_ids,
                                      std::unordered_set<unsigned int>& optimized_landmark_ids,
                                      eigen_alloc_unord_map<unsigned int, Vec3_t>& lm_to_pos_w_after_global_BA,
                                      eigen_alloc_unord_map<unsigned int, Mat44_t>& keyfrm_to_pose_cw_after_global_BA,
                                      bool* const force_stop_flag) const {
    std::unordered_set<unsigned int> already_found_landmark_ids;
    std::vector<std::shared_ptr<data::landmark>> lms;
    for (const auto& keyfrm : keyfrms) {
        for (const auto& lm : keyfrm->get_landmarks()) {
            if (!lm) {
                continue;
            }
            if (lm->will_be_erased()) {
                continue;
            }
            if (already_found_landmark_ids.count(lm->id_)) {
                continue;
            }

            already_found_landmark_ids.insert(lm->id_);
            lms.push_back(lm);
        }
    }

    std::unordered_set<unsigned int> already_found_marker_ids;
    std::vector<std::shared_ptr<data::marker>> markers;
    for (const auto& keyfrm : keyfrms) {
        for (const auto& mkr : keyfrm->get_markers()) {
            if (!mkr) {
                continue;
            }
            if (already_found_marker_ids.count(mkr->id_)) {
                continue;
            }

            already_found_marker_ids.insert(mkr->id_);
            markers.push_back(mkr);
        }
    }

    std::vector<bool> is_optimized_lm(lms.size(), true);

    auto vtx_id_offset = std::make_shared<unsigned int>(0);
    // Container of the shot vertices
    internal::se3::shot_vertex_container keyfrm_vtx_container(vtx_id_offset, keyfrms.size());
    // Container of the landmark vertices
    internal::landmark_vertex_container lm_vtx_container(vtx_id_offset, lms.size());
    // Container of the landmark vertices
    internal::marker_vertex_container marker_vtx_container(vtx_id_offset, markers.size());

    g2o::SparseOptimizer optimizer;
    auto terminateAction = new terminate_action;
    terminateAction->setGainThreshold(1e-3);
    optimizer.addPostIterationAction(terminateAction);

    optimize_impl(map_db_, optimizer, keyfrms, lms, markers, is_optimized_lm, keyfrm_vtx_container, lm_vtx_container, marker_vtx_container,
                  num_iter_, use_huber_kernel_, force_stop_flag);

    if (force_stop_flag && *force_stop_flag && !terminateAction->stopped_by_terminate_action_) {
        return false;
    }

    delete terminateAction;

    // Extract the result

    for (auto keyfrm : keyfrms) {
        if (keyfrm->will_be_erased()) {
            continue;
        }
        auto keyfrm_vtx = keyfrm_vtx_container.get_vertex(keyfrm);
        const auto cam_pose_cw = util::converter::to_eigen_mat(keyfrm_vtx->estimate());

        keyfrm_to_pose_cw_after_global_BA[keyfrm->id_] = cam_pose_cw;
        optimized_keyfrm_ids.insert(keyfrm->id_);
    }

    for (unsigned int i = 0; i < lms.size(); ++i) {
        if (!is_optimized_lm.at(i)) {
            continue;
        }

        const auto& lm = lms.at(i);
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }

        auto lm_vtx = lm_vtx_container.get_vertex(lm);
        const Vec3_t pos_w = lm_vtx->estimate();

        lm_to_pos_w_after_global_BA[lm->id_] = pos_w;
        optimized_landmark_ids.insert(lm->id_);
    }

    return true;
}

} // namespace optimize
} // namespace stella_vslam
