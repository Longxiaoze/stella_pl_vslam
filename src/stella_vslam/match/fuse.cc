#include "stella_vslam/match/fuse.h"
#include "stella_vslam/camera/base.h"
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/data/landmark_line.h"

#include <vector>
#include <unordered_set>

#include <spdlog/spdlog.h>

namespace stella_vslam {
namespace match {
using data::Line;
using data::keyframe;
using data::landmark;

// 本函数将其夹取到 [0, sfs.size()-1]，若表为空则退化为 1.0。
static inline float safe_scaled_margin(const data::keyframe* kf,
                                       int pred_scale_level,
                                       float margin) {
    if (!kf || !kf->orb_params_) {
        spdlog::warn("fuse: keyframe or orb_params is null; use raw margin.");
        return margin;
    }
    const auto& sfs = kf->orb_params_->scale_factors_;
    if (sfs.empty()) {
        return margin;
    }
    int lvl = pred_scale_level;
    if (lvl < 0 || lvl >= static_cast<int>(sfs.size())) {
        // spdlog::warn("fuse: pred_scale_level={} out of [0, {}), clamp.", lvl, sfs.size());
        lvl = std::min(std::max(lvl, 0), static_cast<int>(sfs.size()) - 1);
    }
    return margin * sfs[static_cast<size_t>(lvl)];
}

template<typename T>
unsigned int fuse::detect_duplication(const std::shared_ptr<data::keyframe>& keyfrm,
                                      const Mat33_t& rot_cw,
                                      const Vec3_t& trans_cw,
                                      const T& landmarks_to_check,
                                      const float margin,
                                      std::unordered_map<std::shared_ptr<data::landmark>, std::shared_ptr<data::landmark>>& duplicated_lms_in_keyfrm,
                                      std::unordered_map<unsigned int, std::shared_ptr<data::landmark>>& new_connections,
                                      bool do_reprojection_matching) const {
    const Vec3_t trans_wc = -rot_cw.transpose() * trans_cw;
    unsigned int num_fused = 0;
    std::unordered_set<unsigned int> already_matched_idx_in_keyfrm;

    duplicated_lms_in_keyfrm.clear();

    for (auto& lm : landmarks_to_check) {
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }
        if (lm->is_observed_in_keyframe(keyfrm)) {
            continue;
        }

        // 3D point coordinates with the global reference
        const Vec3_t pos_w = lm->get_pos_in_world();

        // Reproject and compute visibility
        Vec2_t reproj;
        float x_right;
        const bool in_image = keyfrm->camera_->reproject_to_image(rot_cw, trans_cw, pos_w, reproj, x_right);

        // Ignore if it is reprojected outside the image
        if (!in_image) {
            continue;
        }

        // Check if it's within ORB scale levels
        const Vec3_t cam_to_lm_vec = pos_w - trans_wc;
        const auto cam_to_lm_dist = cam_to_lm_vec.norm();
        const auto margin_far = 1.3;
        const auto margin_near = 1.0 / margin_far;
        const auto max_cam_to_lm_dist = margin_far * lm->get_max_valid_distance();
        const auto min_cam_to_lm_dist = margin_near * lm->get_min_valid_distance();

        if (cam_to_lm_dist < min_cam_to_lm_dist || max_cam_to_lm_dist < cam_to_lm_dist) {
            continue;
        }

        // Compute the angle formed by the average vector of the 3D point observation,
        // and discard it if it is wider than the threshold value (60 degrees)
        const Vec3_t obs_mean_normal = lm->get_obs_mean_normal();

        if (cam_to_lm_vec.dot(obs_mean_normal) < 0.5 * cam_to_lm_dist) {
            continue;
        }

        // Acquire keypoints in the cell where the reprojected 3D points exist
        const auto pred_scale_level = lm->predict_scale_level(cam_to_lm_dist, keyfrm->orb_params_->num_levels_, keyfrm->orb_params_->log_scale_factor_);
        const auto indices = keyfrm->get_keypoints_in_cell(reproj(0), reproj(1), margin * keyfrm->orb_params_->scale_factors_.at(pred_scale_level));

        if (indices.empty()) {
            continue;
        }

        // Find a keypoint with the closest descriptor
        const auto lm_desc = lm->get_descriptor();

        unsigned int best_dist = MAX_HAMMING_DIST;
        int best_idx = -1;

        for (const auto idx : indices) {
            if (already_matched_idx_in_keyfrm.count(idx)) {
                continue;
            }
            const auto& undist_keypt = keyfrm->frm_obs_.undist_keypts_.at(idx);

            const auto scale_level = static_cast<unsigned int>(undist_keypt.octave);

            // TODO: shoud determine the scale with 'keyfrm-> get_keypts_in_cell ()'
            if (scale_level + 1 < pred_scale_level || pred_scale_level < scale_level) {
                continue;
            }

            if (do_reprojection_matching) {
                if (!keyfrm->frm_obs_.stereo_x_right_.empty() && keyfrm->frm_obs_.stereo_x_right_.at(idx) >= 0) {
                    // Compute reprojection error with 3 degrees of freedom if a stereo match exists
                    const auto e_x = reproj(0) - undist_keypt.pt.x;
                    const auto e_y = reproj(1) - undist_keypt.pt.y;
                    const auto e_x_right = x_right - keyfrm->frm_obs_.stereo_x_right_.at(idx);
                    const auto reproj_error_sq = e_x * e_x + e_y * e_y + e_x_right * e_x_right;

                    // n=3
                    constexpr float chi_sq_3D = 7.81473;
                    if (chi_sq_3D < reproj_error_sq * keyfrm->orb_params_->inv_level_sigma_sq_.at(scale_level)) {
                        continue;
                    }
                }
                else {
                    // Compute reprojection error with 2 degrees of freedom if a stereo match does not exist
                    const auto e_x = reproj(0) - undist_keypt.pt.x;
                    const auto e_y = reproj(1) - undist_keypt.pt.y;
                    const auto reproj_error_sq = e_x * e_x + e_y * e_y;

                    // n=2
                    constexpr float chi_sq_2D = 5.99146;
                    if (chi_sq_2D < reproj_error_sq * keyfrm->orb_params_->inv_level_sigma_sq_.at(scale_level)) {
                        continue;
                    }
                }
            }

            const auto& desc = keyfrm->frm_obs_.descriptors_.row(idx);

            const auto hamm_dist = compute_descriptor_distance_32(lm_desc, desc);

            if (hamm_dist < best_dist) {
                best_dist = hamm_dist;
                best_idx = idx;
            }
        }

        if (HAMMING_DIST_THR_LOW < best_dist) {
            continue;
        }

        already_matched_idx_in_keyfrm.insert(best_idx);
        auto lm_in_keyfrm = keyfrm->get_landmark(best_idx);
        if (lm_in_keyfrm) {
            // There is association between the 3D point and the keyframe
            // -> Duplication exists
            if (!lm_in_keyfrm->will_be_erased()) {
                duplicated_lms_in_keyfrm[lm] = lm_in_keyfrm;
            }
        }
        else {
            // There is no association between the 3D point and the keyframe
            // Add the observation information
            new_connections.emplace(best_idx, lm);
        }

        ++num_fused;
    }

    return num_fused;
}

template unsigned int fuse::detect_duplication(const std::shared_ptr<data::keyframe>&,
                                               const Mat33_t&,
                                               const Vec3_t&,
                                               const std::vector<std::shared_ptr<data::landmark>>&,
                                               const float,
                                               std::unordered_map<std::shared_ptr<data::landmark>, std::shared_ptr<data::landmark>>&,
                                               std::unordered_map<unsigned int, std::shared_ptr<data::landmark>>&,
                                               bool) const;
template unsigned int fuse::detect_duplication(const std::shared_ptr<data::keyframe>&,
                                               const Mat33_t&,
                                               const Vec3_t&,
                                               const id_ordered_set<std::shared_ptr<data::landmark>>&,
                                               const float,
                                               std::unordered_map<std::shared_ptr<data::landmark>, std::shared_ptr<data::landmark>>&,
                                               std::unordered_map<unsigned int, std::shared_ptr<data::landmark>>&,
                                               bool) const;
template unsigned int fuse::detect_duplication(const std::shared_ptr<data::keyframe>&,
                                               const Mat33_t&,
                                               const Vec3_t&,
                                               const std::unordered_set<std::shared_ptr<data::landmark>>&,
                                               const float,
                                               std::unordered_map<std::shared_ptr<data::landmark>, std::shared_ptr<data::landmark>>&,
                                               std::unordered_map<unsigned int, std::shared_ptr<data::landmark>>&,
                                               bool) const;


// template<typename T>
// unsigned int fuse::replace_duplication(data::keyframe* keyfrm, const T& landmarks_to_check, const float margin) {
//     unsigned int num_fused = 0;

//     const Mat33_t rot_cw = keyfrm->get_rotation();
//     const Vec3_t trans_cw = keyfrm->get_translation();
//     const Vec3_t cam_center = keyfrm->get_trans_wc();

//     for (const auto lm : landmarks_to_check) {
//         if (!lm) {
//             continue;
//         }
//         if (lm->will_be_erased()) {
//             continue;
//         }
//         if (lm->is_observed_in_keyframe(keyfrm)) {
//             continue;
//         }

//         // Global standard 3D point coordinates
//         const Vec3_t pos_w = lm->get_pos_in_world();

//         // Reproject for visibility
//         Vec2_t reproj;
//         float x_right;
//         const bool in_image = keyfrm->camera_->reproject_to_image(rot_cw, trans_cw, pos_w, reproj, x_right);

//         // Through if reprojected outside the image
//         if (!in_image) {
//             continue;
//         }

//         // Make sure it is within the ORB scale
//         const Vec3_t cam_to_lm_vec = pos_w - cam_center;
//         const auto cam_to_lm_dist = cam_to_lm_vec.norm();
//         const auto max_cam_to_lm_dist = lm->get_max_valid_distance();
//         const auto min_cam_to_lm_dist = lm->get_min_valid_distance();

//         if (cam_to_lm_dist < min_cam_to_lm_dist || max_cam_to_lm_dist < cam_to_lm_dist) {
//             continue;
//         }

//         // Calculate the angle of the 3D point with the average observation vector,
//         // and discard if it is larger than the threshold (60deg).
//         const Vec3_t obs_mean_normal = lm->get_obs_mean_normal();

//         if (cam_to_lm_vec.dot(obs_mean_normal) < 0.5 * cam_to_lm_dist) {
//             continue;
//         }

//         // Acquire the feature point of the cell where the point that reprojected the 3D point exists
//         const auto pred_scale_level = lm->predict_scale_level(cam_to_lm_dist, keyfrm);

//         const auto indices = keyfrm->get_keypoints_in_cell(reproj(0), reproj(1), margin * keyfrm->scale_factors_.at(pred_scale_level));

//         if (indices.empty()) {
//             continue;
//         }

//         // Find the feature point with the closest descriptor
//         const auto lm_desc = lm->get_descriptor();

//         unsigned int best_dist = MAX_HAMMING_DIST;
//         int best_idx = -1;

//         for (const auto idx : indices) {
//             const auto& keypt = keyfrm->undist_keypts_.at(idx);

//             const auto scale_level = static_cast<unsigned int>(keypt.octave);

//             // TODO: Use keyfrm-> get_keypts_in_cell () to determine the scale
//             if (scale_level < pred_scale_level - 1 || pred_scale_level < scale_level) {
//                 continue;
//             }

//             if (keyfrm->stereo_x_right_.at(idx) >= 0) {
//                 // Calculate the reprojection error with 3 degrees of freedom if a stereo match exists
//                 const auto e_x = reproj(0) - keypt.pt.x;
//                 const auto e_y = reproj(1) - keypt.pt.y;
//                 const auto e_x_right = x_right - keyfrm->stereo_x_right_.at(idx);
//                 const auto reproj_error_sq = e_x * e_x + e_y * e_y + e_x_right * e_x_right;

//                 // Degrees of freedom n=3
//                 constexpr float chi_sq_3D = 7.81473;
//                 if (chi_sq_3D < reproj_error_sq * keyfrm->inv_level_sigma_sq_.at(scale_level)) {
//                     continue;
//                 }
//             }
//             else {
//                 // Calculate the reprojection error with 2 degrees of freedom if stereo match does not exist
//                 const auto e_x = reproj(0) - keypt.pt.x;
//                 const auto e_y = reproj(1) - keypt.pt.y;
//                 const auto reproj_error_sq = e_x * e_x + e_y * e_y;

//                 // degrees of freedom n=2
//                 constexpr float chi_sq_2D = 5.99146;
//                 if (chi_sq_2D < reproj_error_sq * keyfrm->inv_level_sigma_sq_.at(scale_level)) {
//                     continue;
//                 }
//             }

//             const auto& desc = keyfrm->descriptors_.row(idx);

//             const auto hamm_dist = compute_descriptor_distance_32(lm_desc, desc);

//             if (hamm_dist < best_dist) {
//                 best_dist = hamm_dist;
//                 best_idx = idx;
//             }
//         }

//         if (HAMMING_DIST_THR_LOW < best_dist) {
//             continue;
//         }

//         auto* lm_in_keyfrm = keyfrm->get_landmark(best_idx);
//         if (lm_in_keyfrm) {
//             // There is a 3D point corresponding to the best_idx of keyframe-> When it overlaps
//             if (!lm_in_keyfrm->will_be_erased()) {
//                 // Replace with more reliable (= more observed) 3D points
//                 if (lm->num_observations() < lm_in_keyfrm->num_observations()) {
//                     // Replace with lm_in_keyfrm
//                     lm->replace(lm_in_keyfrm);
//                 }
//                 else {
//                     // Replace with lm
//                     lm_in_keyfrm->replace(lm);
//                 }
//             }
//         }
//         else {
//             // There is no 3D point corresponding to best_idx in keyframe
//             // Add observation information
//             lm->add_observation(keyfrm, best_idx);
//             keyfrm->add_landmark(lm, best_idx);
//         }

//         ++num_fused;
//     }

//     return num_fused;
// }



inline stella_vslam::data::Line* to_raw(stella_vslam::data::Line* p) {
    return p;
}
inline stella_vslam::data::Line* to_raw(const std::shared_ptr<stella_vslam::data::Line>& p) {
    return p.get();
}


// FW:
// plp: Explicitly materialize replace_duplication_line
// 修改后的 replace_duplication_line 函数，风格参考代码2（使用智能指针风格，仅作为示例）
template<typename T>
unsigned int fuse::replace_duplication_line(const std::shared_ptr<data::keyframe>& keyfrm,
                                            const T& lines_to_check,
                                            const float margin) const {
    // 提取旋转、平移及相机中心（均已为 SE3 变换）
    const Mat33_t rot_cw = keyfrm->get_rot_cw();
    const Vec3_t trans_cw = keyfrm->get_trans_cw();
    const Vec3_t cam_center = keyfrm->get_trans_wc();
    
    unsigned int num_fused = 0;
    std::unordered_set<unsigned int> already_matched_idx;

    // 遍历待检测的所有线（假设 lines_to_check 存储 std::shared_ptr<data::Line>）
    for (const auto& lm : lines_to_check) {
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }
        if (lm->is_observed_in_keyframe(keyfrm.get())) {
            continue;
        }

        // 获取全局 3D 线坐标，前 3 为起点，后 3 为终点
        const Vec6_t pos_w = lm->get_pos_in_world();
        const Vec3_t pos_w_sp = pos_w.head(3);
        const Vec3_t pos_w_ep = pos_w.tail(3);

        // 重投影起点和终点到图像平面（可得到右图 x 坐标，此处暂略处理 stereo 情况）
        Vec2_t reproj_sp, reproj_ep;
        float x_right_sp, x_right_ep;
        const bool in_image_sp = keyfrm->camera_->reproject_to_image(rot_cw, trans_cw, pos_w_sp, reproj_sp, x_right_sp);
        const bool in_image_ep = keyfrm->camera_->reproject_to_image(rot_cw, trans_cw, pos_w_ep, reproj_ep, x_right_ep);

        // 如果起点与终点均投影不在图像内则跳过
        if (!in_image_sp && !in_image_ep) {
            continue;
        }

        // 若只有一端不可见，则判断中点是否可见（部分遮挡仍接受）
        bool partial_occlusion = false;
        if (!in_image_sp || !in_image_ep) {
            const Vec3_t pos_w_mp = 0.5 * (pos_w_sp + pos_w_ep);
            Vec2_t reproj_mp;
            float x_right_mp;
            const bool in_image_mp = keyfrm->camera_->reproject_to_image(rot_cw, trans_cw, pos_w_mp, reproj_mp, x_right_mp);
            if (in_image_mp) {
                partial_occlusion = true;
            }
            else {
                continue;
            }
        }

        // 检查线端点的距离是否在有效范围内
        const float cam_to_lm_dist_sp = (pos_w_sp - cam_center).norm();
        const float cam_to_lm_dist_ep = (pos_w_ep - cam_center).norm();
        const auto max_cam_to_lm_dist = lm->get_max_valid_distance();
        const auto min_cam_to_lm_dist = lm->get_min_valid_distance();
        if (cam_to_lm_dist_sp < min_cam_to_lm_dist || max_cam_to_lm_dist < cam_to_lm_dist_sp ||
            cam_to_lm_dist_ep < min_cam_to_lm_dist || max_cam_to_lm_dist < cam_to_lm_dist_ep) {
            continue;
        }

        // 使用中点距离进行尺度预测
        const Vec3_t cam_to_lm_vec_mp = (pos_w_sp + pos_w_ep) * 0.5 - cam_center;
        const auto cam_to_lm_dist_mp = cam_to_lm_vec_mp.norm();
        const int pred_scale_level = lm->predict_scale_level(cam_to_lm_dist_mp, keyfrm->orb_params_->num_levels_, keyfrm->orb_params_->log_scale_factor_);

        // 根据重投影结果和尺度信息，在关键帧中获取候选线的索引（采用智能指针对应结构）
        // const auto indices = keyfrm->get_keylines_in_cell(reproj_sp(0), reproj_sp(1),
        //                                                   reproj_ep(0), reproj_ep(1),
        //                                                   margin * keyfrm->orb_params_->scale_factors_.at(pred_scale_level));
        // 使用安全的缩放半径，避免 pred_scale_level = -1 等非法值导致越界
        const float scaled_margin = safe_scaled_margin(keyfrm.get(), pred_scale_level, margin);
        const auto indices = keyfrm->get_keylines_in_cell(
            reproj_sp(0), reproj_sp(1),
            reproj_ep(0), reproj_ep(1),
            scaled_margin);
        if (indices.empty()) {
            continue;
        }

        // 遍历候选线，寻找描述子距离最小的匹配
        const auto lm_desc = lm->get_descriptor();
        unsigned int best_dist = MAX_HAMMING_DIST;
        int best_idx = -1;

        for (const auto idx : indices) {
            if (already_matched_idx.count(idx)) {
                continue;
            }

            // 从关键帧中获取候选线的结构（假设存于 keyfrm->lsd_obs_.keylines_）
            // const auto& keyline = keyfrm->keylines_.at(idx);
            const auto &keyline = keyfrm->_keylsd.at(idx);
            const auto scale_level = static_cast<unsigned int>(keyline.octave);

            // 计算直线重投影误差：利用起点和终点构造投影直线
            Vec3_t proj_sp { reproj_sp(0), reproj_sp(1), 1.0f };
            Vec3_t proj_ep { reproj_ep(0), reproj_ep(1), 1.0f };
            const Vec3_t proj_line = proj_sp.cross(proj_ep);
            const float norm_line = std::sqrt(proj_line(0)*proj_line(0) + proj_line(1)*proj_line(1));
            // 避免除零错误
            if (norm_line == 0.0f) {
                continue;
            }
            const float reproj_error_sp = (keyline.getStartPoint().x * proj_line(0) +
                                           keyline.getStartPoint().y * proj_line(1) +
                                           proj_line(2)) / norm_line;
            const float reproj_error_ep = (keyline.getEndPoint().x * proj_line(0) +
                                           keyline.getEndPoint().y * proj_line(1) +
                                           proj_line(2)) / norm_line;
            constexpr float chi_sq_2D = 5.99146f;
            if (chi_sq_2D < (reproj_error_sp * reproj_error_sp + reproj_error_ep * reproj_error_ep) *
                              keyfrm->orb_params_->inv_level_sigma_sq_.at(scale_level)) {
                continue;
            }

            // 获取候选线的描述子，并计算汉明距离
            const auto& desc = keyfrm->frm_obs_.descriptors_.row(idx);
            const auto hamm_dist = compute_descriptor_distance_32(lm_desc, desc);
            if (hamm_dist < best_dist) {
                best_dist = hamm_dist;
                best_idx = idx;
            }
        }

        if (HAMMING_DIST_THR_LOW < best_dist) {
            continue;
        }

        already_matched_idx.insert(best_idx);
        // 检查关键帧中该候选线是否已经与某 3D 线建立关联
        auto lm_in_keyfrm = keyfrm->get_landmark_line(best_idx);
        if (lm_in_keyfrm) {
            if (!lm_in_keyfrm->will_be_erased()) {
                // 用观测较多的 3D 线替换（即更可靠的那一端保留）
                if (lm->num_observations() < lm_in_keyfrm->num_observations()) {
                    lm->replace(lm_in_keyfrm);
                }
                else {
                    lm_in_keyfrm->replace(to_raw(lm));
                }
            }
        } else {
            // 没有对应的 3D 线时，建立新的观测关联
            lm->add_observation(keyfrm.get(), best_idx);
            keyfrm->add_landmark_line(to_raw(lm), best_idx);
        }
        ++num_fused;
    }
    return num_fused;
}



// // Explicitly materialize
// template unsigned int fuse::replace_duplication(data::keyframe*, const std::vector<data::landmark*>&, const float);
// template unsigned int fuse::replace_duplication(data::keyframe*, const std::unordered_set<data::landmark*>&, const float);

// FW:
// plp: Explicitly materialize replace_duplication_line
// 显式实例化（根据实际使用的容器类型进行扩展）
template unsigned int fuse::replace_duplication_line(const std::shared_ptr<data::keyframe>&,
                                                     const std::vector<std::shared_ptr<data::Line>>&,
                                                     const float) const;
template unsigned int fuse::replace_duplication_line(const std::shared_ptr<data::keyframe>&,
                                                     const std::unordered_set<std::shared_ptr<data::Line>>&,
                                                     const float) const;
template unsigned int fuse::replace_duplication_line<std::vector<data::Line*>>(
                                                    const std::shared_ptr<data::keyframe>&,
                                                    const std::vector<data::Line*>&,
                                                    float) const;

template unsigned int fuse::replace_duplication_line<std::unordered_set<data::Line*>>(
                                                    const std::shared_ptr<data::keyframe>&,
                                                    const std::unordered_set<data::Line*>&,
                                                    float) const;


} // namespace match
} // namespace stella_vslam
