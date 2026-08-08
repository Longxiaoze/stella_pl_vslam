#include "stella_vslam/mapping_module.h"
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/data/map_database.h"
#include "stella_vslam/module/loop_bundle_adjuster.h"
#include "stella_vslam/optimize/global_bundle_adjuster.h"

#include <thread>

#include <spdlog/spdlog.h>

namespace stella_vslam {
namespace module {

loop_bundle_adjuster::loop_bundle_adjuster(data::map_database* map_db, const unsigned int num_iter)
    : map_db_(map_db), num_iter_(num_iter) {}

void loop_bundle_adjuster::set_mapping_module(mapping_module* mapper) {
    mapper_ = mapper;
}

void loop_bundle_adjuster::abort() {
    std::lock_guard<std::mutex> lock(mtx_thread_);
    abort_loop_BA_ = true;
}

bool loop_bundle_adjuster::is_running() const {
    std::lock_guard<std::mutex> lock(mtx_thread_);
    return loop_BA_is_running_;
}

void loop_bundle_adjuster::optimize(const std::shared_ptr<data::keyframe>& curr_keyfrm) {
    const unsigned int identifier = curr_keyfrm->id_;
    spdlog::info("start loop bundle adjustment");

    {
        std::lock_guard<std::mutex> lock(mtx_thread_);
        loop_BA_is_running_ = true;
        abort_loop_BA_ = false;
    }

    std::unordered_set<unsigned int> optimized_keyfrm_ids;
    std::unordered_set<unsigned int> optimized_landmark_ids;
    eigen_alloc_unord_map<unsigned int, Vec3_t> lm_to_pos_w_after_global_BA;
    eigen_alloc_unord_map<unsigned int, Mat44_t> keyfrm_to_pose_cw_after_global_BA;
    const auto global_BA = optimize::global_bundle_adjuster(map_db_, num_iter_, false);
    bool ok = global_BA.optimize(curr_keyfrm->graph_node_->get_keyframes_from_root(),
                                 optimized_keyfrm_ids, optimized_landmark_ids,
                                 lm_to_pos_w_after_global_BA,
                                 keyfrm_to_pose_cw_after_global_BA, &abort_loop_BA_);

    // // FW: global BA with point and line  todo !!!!!!!!!!!!!!!!!!!!!!!!
    // const auto global_bundle_adjuster = optimize::global_bundle_adjuster(map_db_, num_iter_, false);
    // global_bundle_adjuster.optimize(identifier, &abort_loop_BA_);

    {
        std::lock_guard<std::mutex> lock1(mtx_thread_);

        // if the loop BA was aborted, cannot update the map
        if (!ok) {
            spdlog::info("abort loop bundle adjustment");
            loop_BA_is_running_ = false;
            abort_loop_BA_ = false;
            return;
        }

        spdlog::info("finish loop bundle adjustment");
        spdlog::info("updating the map with pose propagation");

        // stop mapping module
        auto future_pause = mapper_->async_pause();
        spdlog::debug("loop_bundle_adjuster::optimize: wait for mapper_->async_pause");
        future_pause.get();

        std::lock_guard<std::mutex> lock2(data::map_database::mtx_database_);

        spdlog::debug("update the camera pose along the spanning tree from the root");
        eigen_alloc_unord_map<unsigned int, Mat44_t> keyfrm_to_cam_pose_cw_before_BA;
        std::list<std::shared_ptr<data::keyframe>> keyfrms_to_check;
        keyfrms_to_check.push_back(curr_keyfrm->graph_node_->get_spanning_root());
        while (!keyfrms_to_check.empty()) {
            auto parent = keyfrms_to_check.front();
            const Mat44_t cam_pose_wp = parent->get_pose_wc();

            const auto children = parent->graph_node_->get_spanning_children();
            for (auto child : children) {
                if (!optimized_keyfrm_ids.count(child->id_)) {
                    // if `child` is NOT optimized by the loop BA
                    // propagate the pose correction from the spanning parent

                    // parent->child
                    const Mat44_t cam_pose_cp = child->get_pose_cw() * cam_pose_wp;
                    // world->child AFTER correction = parent->child * world->parent AFTER correction
                    keyfrm_to_pose_cw_after_global_BA[child->id_] = cam_pose_cp * keyfrm_to_pose_cw_after_global_BA.at(parent->id_);
                    // check as `child` has been corrected
                    optimized_keyfrm_ids.insert(child->id_);
                }

                // need updating
                keyfrms_to_check.push_back(child);
            }

            // temporally store the camera pose BEFORE correction (for correction of landmark positions)
            keyfrm_to_cam_pose_cw_before_BA[parent->id_] = parent->get_pose_cw();
            // update the camera pose
            parent->set_pose_cw(keyfrm_to_pose_cw_after_global_BA.at(parent->id_));
            // finish updating
            keyfrms_to_check.pop_front();
        }

        spdlog::debug("update the positions of the landmarks");
        auto keyfrms = curr_keyfrm->graph_node_->get_keyframes_from_root();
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

        for (const auto& lm : lms) {
            if (lm->will_be_erased()) {
                continue;
            }

            if (optimized_landmark_ids.count(lm->id_)) {
                // if `lm` is optimized by the loop BA

                // update with the optimized position
                lm->set_pos_in_world(lm_to_pos_w_after_global_BA.at(lm->id_));
            }
            else {
                // if `lm` is NOT optimized by the loop BA

                // correct the position according to the move of the camera pose of the reference keyframe
                auto ref_keyfrm = lm->get_ref_keyframe();

                assert(optimized_keyfrm_ids.count(ref_keyfrm->id_));

                // convert the position to the camera-reference using the camera pose BEFORE the correction
                const Mat44_t pose_cw_before_BA = keyfrm_to_cam_pose_cw_before_BA.at(ref_keyfrm->id_);
                const Mat33_t rot_cw_before_BA = pose_cw_before_BA.block<3, 3>(0, 0);
                const Vec3_t trans_cw_before_BA = pose_cw_before_BA.block<3, 1>(0, 3);
                const Vec3_t pos_c = rot_cw_before_BA * lm->get_pos_in_world() + trans_cw_before_BA;

                // convert the position to the world-reference using the camera pose AFTER the correction
                const Mat44_t cam_pose_wc = ref_keyfrm->get_pose_wc();
                const Mat33_t rot_wc = cam_pose_wc.block<3, 3>(0, 0);
                const Vec3_t trans_wc = cam_pose_wc.block<3, 1>(0, 3);
                lm->set_pos_in_world(rot_wc * pos_c + trans_wc);
            }
            lm->update_mean_normal_and_obs_scale_variance();
        }

        // FW:
        // update the positions of the line cloud
        const auto landmarks_line = map_db_->get_all_landmarks_line();
        if (map_db_->_b_use_line_tracking && !landmarks_line.empty())
        {
            for (auto lm_line : landmarks_line)
            {
                if (lm_line->will_be_erased())
                {
                    continue;
                }

                if (lm_line->_loop_BA_identifier == identifier)
                {
                    // if `lm` is optimized by the loop BA

                    // update with the optimized position
                    lm_line->set_PlueckerCoord_without_update_endpoints(lm_line->_pos_w_after_global_BA);

                    // endpoint trimming via its reference keyframe
                    Vec6_t updated_pose_w;
                    if (endpoint_trimming(lm_line, lm_line->_pos_w_after_global_BA, updated_pose_w))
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
                    // if `lm` is NOT optimized by the loop BA

                    // correct the position according to the move of the camera pose of the reference keyframe
                    auto ref_keyfrm = lm_line->get_ref_keyframe();

                    assert(ref_keyfrm->loop_BA_identifier_ == identifier);

                    // convert the position to the camera-reference using the camera pose BEFORE the correction
                    const Mat44_t pose_cw_before_BA = keyfrm_to_cam_pose_cw_before_BA.at(ref_keyfrm->id_);
                    const Mat33_t rot_cw_before_BA = pose_cw_before_BA.block<3, 3>(0, 0);
                    const Vec3_t trans_cw_before_BA = pose_cw_before_BA.block<3, 1>(0, 3);

                    Mat66_t transformation_line_cw = Eigen::Matrix<double, 6, 6>::Zero();
                    transformation_line_cw.block<3, 3>(0, 0) = rot_cw_before_BA;
                    transformation_line_cw.block<3, 3>(3, 3) = rot_cw_before_BA;
                    transformation_line_cw.block<3, 3>(0, 3) = skew(trans_cw_before_BA) * rot_cw_before_BA;
                    const Vec6_t pos_c_pluecker = transformation_line_cw * lm_line->get_PlueckerCoord();

                    // convert the position to the world-reference using the camera pose AFTER the correction
                    const Mat44_t cam_pose_wc = ref_keyfrm->get_pose_wc();
                    const Mat33_t rot_wc = cam_pose_wc.block<3, 3>(0, 0);
                    const Vec3_t trans_wc = cam_pose_wc.block<3, 1>(0, 3);

                    Mat66_t transformation_line_wc = Eigen::Matrix<double, 6, 6>::Zero();
                    transformation_line_wc.block<3, 3>(0, 0) = rot_wc;
                    transformation_line_wc.block<3, 3>(3, 3) = rot_wc;
                    transformation_line_wc.block<3, 3>(0, 3) = skew(trans_wc) * rot_wc;
                    Vec6_t pos_w_pluecker = transformation_line_wc * pos_c_pluecker;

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
            }
        }

        mapper_->resume();
        loop_BA_is_running_ = false;

        spdlog::info("updated the map");
    }
}

// FW:
bool loop_bundle_adjuster::endpoint_trimming(data::Line* local_lm_line,
                                                const Vec6_t &plucker_coord,
                                                Vec6_t &updated_pose_w) const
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

} // namespace module
} // namespace stella_vslam
