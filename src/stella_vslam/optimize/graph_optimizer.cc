#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/data/map_database.h"
#include "stella_vslam/optimize/graph_optimizer.h"
#include "stella_vslam/optimize/internal/sim3/shot_vertex.h"
#include "stella_vslam/optimize/internal/sim3/graph_opt_edge.h"
#include "stella_vslam/util/converter.h"
#include "stella_vslam/optimize/terminate_action.h"
#include <Eigen/StdVector>
#include <g2o/core/solver.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/solvers/csparse/linear_solver_csparse.h>
#include <g2o/core/optimization_algorithm_levenberg.h>

#include "stella_vslam/data/landmark_line.h"
#include <g2o/core/sparse_optimizer_terminate_action.h>

namespace stella_vslam {
namespace optimize {

graph_optimizer::graph_optimizer(const bool fix_scale)
    : fix_scale_(fix_scale) {}

void graph_optimizer::optimize(data::map_database* map_db_,
                               const std::shared_ptr<data::keyframe>& loop_keyfrm, const std::shared_ptr<data::keyframe>& curr_keyfrm,
                               const module::keyframe_Sim3_pairs_t& non_corrected_Sim3s,
                               const module::keyframe_Sim3_pairs_t& pre_corrected_Sim3s,
                               const std::map<std::shared_ptr<data::keyframe>, std::set<std::shared_ptr<data::keyframe>>>& loop_connections,
                               std::unordered_map<unsigned int, unsigned int>& found_lm_to_ref_keyfrm_id) const {
    // 1. Construct an optimizer

    auto linear_solver = g2o::make_unique<g2o::LinearSolverCSparse<g2o::BlockSolver_7_3::PoseMatrixType>>();
    auto block_solver = g2o::make_unique<g2o::BlockSolver_7_3>(std::move(linear_solver));
    auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));

    g2o::SparseOptimizer optimizer;
    auto terminateAction = new terminate_action;
    terminateAction->setGainThreshold(1e-3);
    optimizer.addPostIterationAction(terminateAction);
    optimizer.setAlgorithm(algorithm);

    // 2. Add vertices

    const auto all_keyfrms = curr_keyfrm->graph_node_->get_keyframes_from_root();
    std::unordered_set<unsigned int> already_found_landmark_ids;
    std::vector<std::shared_ptr<data::landmark>> all_lms;
    for (const auto& keyfrm : all_keyfrms) {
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
            all_lms.push_back(lm);
        }
    }

    // FW:
    const auto all_lms_line = map_db_->get_all_landmarks_line();
    std::unordered_map<unsigned int, data::keyframe*> keyframes;


    // Transform the pre-modified poses of all the keyframes to Sim3, and save them
    eigen_alloc_unord_map<unsigned int, g2o::Sim3> Sim3s_cw;
    // Save the added vertices
    std::unordered_map<unsigned int, internal::sim3::shot_vertex*> vertices;

    constexpr int min_num_shared_lms = 100;

    for (auto keyfrm : all_keyfrms) {
        if (keyfrm->will_be_erased()) {
            continue;
        }
        auto keyfrm_vtx = new internal::sim3::shot_vertex();

        const auto id = keyfrm->id_;

        // BEFORE optimization, check if the poses have been already modified
        const auto iter = pre_corrected_Sim3s.find(keyfrm);
        if (iter != pre_corrected_Sim3s.end()) {
            // BEFORE optimization, set the already-modified poses for verices
            Sim3s_cw[id] = iter->second;
            keyfrm_vtx->setEstimate(iter->second);
        }
        else {
            // Transform an unmodified pose to Sim3, and set it for a vertex
            const Mat33_t rot_cw = keyfrm->get_rot_cw();
            const Vec3_t trans_cw = keyfrm->get_trans_cw();
            const g2o::Sim3 Sim3_cw(rot_cw, trans_cw, 1.0);

            Sim3s_cw[id] = Sim3_cw;
            keyfrm_vtx->setEstimate(Sim3_cw);
        }

        // Fix the loop keyframe or root keyframe
        if (*keyfrm == *loop_keyfrm || keyfrm->graph_node_->is_spanning_root()) {
            keyfrm_vtx->setFixed(true);
        }

        // Set the vertex to the optimizer
        keyfrm_vtx->setId(id);
        keyfrm_vtx->fix_scale_ = fix_scale_;

        optimizer.addVertex(keyfrm_vtx);
        vertices[id] = keyfrm_vtx;
        // FW: used for debugging, correction of 3D lines
        keyframes[id] = keyfrm.get();
    }

    // 3. Add edges

    // Save keyframe pairs which the edge is inserted between
    std::set<std::pair<unsigned int, unsigned int>> inserted_edge_pairs;

    // Function to add a constraint edge
    const auto insert_edge =
        [&optimizer, &vertices, &inserted_edge_pairs](unsigned int id1, unsigned int id2, const g2o::Sim3& Sim3_21) {
            auto edge = new internal::sim3::graph_opt_edge();
            edge->setVertex(0, vertices.at(id1));
            edge->setVertex(1, vertices.at(id2));
            edge->setMeasurement(Sim3_21);

            edge->information() = MatRC_t<7, 7>::Identity();

            optimizer.addEdge(edge);
            inserted_edge_pairs.insert(std::make_pair(std::min(id1, id2), std::max(id1, id2)));
    };

    // // Add loop edges only over the number of shared landmarks threshold
    // FW: this is the first type of edge
    // plp: this is the first type of edge
    // these are the "new" edges due to map point match/correction from loop closure
    for (const auto& loop_connection : loop_connections) {
        auto keyfrm = loop_connection.first;
        const auto& connected_keyfrms = loop_connection.second;

        const auto id1 = keyfrm->id_;
        const g2o::Sim3& Sim3_1w = Sim3s_cw.at(id1);
        const g2o::Sim3 Sim3_w1 = Sim3_1w.inverse();

        for (auto connected_keyfrm : connected_keyfrms) {
            const auto id2 = connected_keyfrm->id_;

            // Except the current vs loop edges,
            // Add the loop edges only over the minimum number of shared landmarks threshold
            if (!(id1 == curr_keyfrm->id_ && id2 == loop_keyfrm->id_)
                && keyfrm->graph_node_->get_num_shared_landmarks(connected_keyfrm) < min_num_shared_lms) {
                continue;
            }

            // Compute the relative camera pose
            const g2o::Sim3& Sim3_2w = Sim3s_cw.at(id2);
            const g2o::Sim3 Sim3_21 = Sim3_2w * Sim3_w1;

            // Add a constraint edge
            insert_edge(id1, id2, Sim3_21);
        }
    }

    // Add non-loop-connected edges
    for (auto keyfrm : all_keyfrms) {
        // Select one pose of the keyframe pair
        const auto id1 = keyfrm->id_;

        // Use only non-modified poses in the covisibility information
        // (Both camera poses should be non-modified in order to compute the relative pose correctly)
        const auto iter1 = non_corrected_Sim3s.find(keyfrm);
        const g2o::Sim3 Sim3_w1 = ((iter1 != non_corrected_Sim3s.end()) ? iter1->second : Sim3s_cw.at(id1)).inverse();
        
        // FW: this is the second type of edge
        // plp: this is the second type of edge
        // from spanning tree, parent node, which is the keyframe has the highest covisibility
        auto parent_node = keyfrm->graph_node_->get_spanning_parent();
        if (parent_node) {
            const auto id2 = parent_node->id_;

            // Avoid duplication
            if (id1 <= id2) {
                continue;
            }

            // Use only non-modified poses in the covisibility information
            // (Both camera poses should be nop-modified in order to compute the relative pose correctly)
            const auto iter2 = non_corrected_Sim3s.find(parent_node);
            const g2o::Sim3& Sim3_2w = (iter2 != non_corrected_Sim3s.end()) ? iter2->second : Sim3s_cw.at(id2);

            // Compute the relative camera pose
            const g2o::Sim3 Sim3_21 = Sim3_2w * Sim3_w1;

            // Add a constraint edge
            insert_edge(id1, id2, Sim3_21);
        }

        // Add all the loop edges with any number of shared landmarks
        // FW: this is the third type of edge
        // the edge between the current keyframe and the closed-loop matching keyframe
        const auto loop_edges = keyfrm->graph_node_->get_loop_edges();
        for (auto connected_keyfrm : loop_edges) {
            const auto id2 = connected_keyfrm->id_;

            // Avoid duplication
            if (id1 <= id2) {
                continue;
            }

            // Use only non-modified poses in the covisibility information
            // (Both camera poses should be nop-modified in order to compute the relative pose correctly)
            const auto iter2 = non_corrected_Sim3s.find(connected_keyfrm);
            const g2o::Sim3& Sim3_2w = (iter2 != non_corrected_Sim3s.end()) ? iter2->second : Sim3s_cw.at(id2);

            // Compute the relative camera pose
            const g2o::Sim3 Sim3_21 = Sim3_2w * Sim3_w1;

            // Add a constraint edge
            insert_edge(id1, id2, Sim3_21);
        }

        // Add the covisibility information over the minimum number of shared landmarks threshold
        // FW: fourth type of edge
        // keyframes with a common points more than 100
        const auto connected_keyfrms = keyfrm->graph_node_->get_covisibilities_over_min_num_shared_lms(min_num_shared_lms);
        for (auto connected_keyfrm : connected_keyfrms) {
            // null check
            if (!connected_keyfrm || !parent_node) {
                continue;
            }
            // Exclude parent-child edges because they've been already inserted
            if (*connected_keyfrm == *parent_node
                || keyfrm->graph_node_->has_spanning_child(connected_keyfrm)) {
                continue;
            }
            // Exclude any edges associated to the loop because they've been already inserted
            if (static_cast<bool>(loop_edges.count(connected_keyfrm))) {
                continue;
            }

            if (connected_keyfrm->will_be_erased()) {
                continue;
            }

            const auto id2 = connected_keyfrm->id_;

            // Avoid duplication
            if (id1 <= id2) {
                continue;
            }
            if (static_cast<bool>(inserted_edge_pairs.count(std::make_pair(std::min(id1, id2), std::max(id1, id2))))) {
                continue;
            }

            // Use only non-modified poses in the covisibility information
            // (Both camera poses should be nop-modified in order to compute the relative pose correctly)
            const auto iter2 = non_corrected_Sim3s.find(connected_keyfrm);
            const g2o::Sim3& Sim3_2w = (iter2 != non_corrected_Sim3s.end()) ? iter2->second : Sim3s_cw.at(id2);

            // Compute the relative camera pose
            const g2o::Sim3 Sim3_21 = Sim3_2w * Sim3_w1;

            // Add a constraint edge
            insert_edge(id1, id2, Sim3_21);
        }
    }

    // 4. Perform a pose graph optimization

    optimizer.initializeOptimization();
    optimizer.optimize(50);

    delete terminateAction;

    // 5. Update the camera poses and point-cloud

    {
        std::lock_guard<std::mutex> lock(data::map_database::mtx_database_);

        // For modification of a point-cloud, save the post-modified poses of all the keyframes
        std::unordered_map<unsigned int, g2o::Sim3> corrected_Sim3s_wc;

        for (auto keyfrm : all_keyfrms) {
            const auto id = keyfrm->id_;

            auto keyfrm_vtx = static_cast<internal::sim3::shot_vertex*>(optimizer.vertex(id));

            const g2o::Sim3& corrected_Sim3_cw = keyfrm_vtx->estimate();
            const float s = corrected_Sim3_cw.scale();
            const Mat33_t rot_cw = corrected_Sim3_cw.rotation().toRotationMatrix();
            const Vec3_t trans_cw = corrected_Sim3_cw.translation() / s;

            const Mat44_t cam_pose_cw = util::converter::to_eigen_pose(rot_cw, trans_cw);
            keyfrm->set_pose_cw(cam_pose_cw);

            corrected_Sim3s_wc[id] = corrected_Sim3_cw.inverse();
        }

        // Update the point-cloud
        for (const auto& lm : all_lms) {
            if (lm->will_be_erased()) {
                continue;
            }

            const auto id = (found_lm_to_ref_keyfrm_id.count(lm->id_))
                                ? found_lm_to_ref_keyfrm_id.at(lm->id_)
                                : lm->get_ref_keyframe()->id_;

            const g2o::Sim3& Sim3_cw = Sim3s_cw.at(id);
            const g2o::Sim3& corrected_Sim3_wc = corrected_Sim3s_wc.at(id);

            const Vec3_t pos_w = lm->get_pos_in_world();
            const Vec3_t corrected_pos_w = corrected_Sim3_wc.map(Sim3_cw.map(pos_w));

            lm->set_pos_in_world(corrected_pos_w);
            lm->update_mean_normal_and_obs_scale_variance();
        }

        // FW: correct position of line cloud
        // plp: correct position of line cloud
        if (map_db_->_b_use_line_tracking && !all_lms_line.empty())
        {
            for (auto lm_line : all_lms_line)
            {
                if (lm_line->will_be_erased())
                {
                    continue;
                }

                if (!lm_line->get_ref_keyframe())
                {
                    lm_line->prepare_for_erasing();
                    continue;
                }

                if (!keyframes.count(lm_line->get_ref_keyframe()->id_))
                {
                    // spdlog::warn("to_json: 3D line's ref_keyframe not found");
                    lm_line->prepare_for_erasing();
                    continue;
                }

                const auto id = (lm_line->_loop_fusion_identifier == curr_keyfrm->id_)
                                    ? lm_line->_ref_keyfrm_id_in_loop_fusion
                                    : lm_line->get_ref_keyframe()->id_;

                const ::g2o::Sim3& Sim3_cw = Sim3s_cw.at(id);
                const ::g2o::Sim3& corrected_Sim3_wc = corrected_Sim3s_wc.at(id);

                // construct "Sim3_cw" for the pluecker coordinates
                double scale_cw = Sim3_cw.scale();
                Mat33_t rot_cw = Sim3_cw.rotation().toRotationMatrix();
                Vec3_t trans_cw = Sim3_cw.translation();

                Mat66_t Sim3_cw_pluecker = Eigen::Matrix<double, 6, 6>::Zero();
                Sim3_cw_pluecker.block<3, 3>(0, 0) = scale_cw * rot_cw;
                Sim3_cw_pluecker.block<3, 3>(3, 3) = rot_cw;
                Sim3_cw_pluecker.block<3, 3>(0, 3) = skew(trans_cw) * rot_cw;

                // construct "corrected_Sim3_wc" for the pluecker coordinates
                double scale_wc = corrected_Sim3_wc.scale();
                Mat33_t rot_wc = corrected_Sim3_wc.rotation().toRotationMatrix();
                Vec3_t trans_wc = corrected_Sim3_wc.translation();

                Mat66_t corrected_Sim3_wc_pluecker = Eigen::Matrix<double, 6, 6>::Zero();
                corrected_Sim3_wc_pluecker.block<3, 3>(0, 0) = scale_wc * rot_wc;
                corrected_Sim3_wc_pluecker.block<3, 3>(3, 3) = rot_wc;
                corrected_Sim3_wc_pluecker.block<3, 3>(0, 3) = skew(trans_wc) * rot_wc;

                const Vec6_t pos_w = lm_line->get_PlueckerCoord();
                Vec6_t corrected_pos_w = corrected_Sim3_wc_pluecker * Sim3_cw_pluecker * pos_w;

                lm_line->set_PlueckerCoord_without_update_endpoints(corrected_pos_w);

                // endpoints trimming via its reference keyframe
                Vec6_t updated_pose_w_endpoints;
                if (endpoint_trimming(lm_line, corrected_pos_w, updated_pose_w_endpoints))
                {
                    lm_line->set_pos_in_world_without_update_pluecker(updated_pose_w_endpoints);
                    lm_line->update_information();
                }
                else
                {
                    lm_line->prepare_for_erasing();
                }
            }
        }
    }
}

// FW:
// plp: endpoint trimming
bool graph_optimizer::endpoint_trimming(data::Line *local_lm_line,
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
    auto camera = static_cast<camera::perspective*>(ref_kf->camera_);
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

    Vec3_t pos_c_sp = rotation_translation_combined * pos_w_sp;
    Vec3_t pos_c_ep = rotation_translation_combined * pos_w_ep;

    return 0 < pos_c_sp(2) && 0 < pos_c_ep(2);
}

} // namespace optimize
} // namespace stella_vslam
