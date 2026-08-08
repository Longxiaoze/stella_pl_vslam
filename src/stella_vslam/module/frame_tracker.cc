#include "stella_vslam/camera/base.h"
#include "stella_vslam/data/frame.h"
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/match/bow_tree.h"
#include "stella_vslam/match/projection.h"
#include "stella_vslam/match/robust.h"
#include "stella_vslam/module/frame_tracker.h"

#include "stella_vslam/camera/perspective.h"
#include "stella_vslam/solve/triangulator.h"

#include "stella_vslam/data/landmark_line.h"

#include <opencv2/features2d.hpp>
#include "opencv2/highgui.hpp"
#include "stella_vslam/optimize/pose_optimizer_g2o.h"

#include <spdlog/spdlog.h>

namespace stella_vslam {
namespace module {

frame_tracker::frame_tracker(camera::base* camera, const std::shared_ptr<optimize::pose_optimizer>& pose_optimizer,
                             const unsigned int num_matches_thr, bool use_fixed_seed)
    // : camera_(camera), num_matches_thr_(num_matches_thr), use_fixed_seed_(use_fixed_seed), _pose_optimizer_extended_line() {}
    : camera_(camera),
      num_matches_thr_(num_matches_thr),
      pose_optimizer_(pose_optimizer),
      use_fixed_seed_(use_fixed_seed),
      _pose_optimizer_extended_line() {}
// FW: around 4 ms for tracking
// plp: around 4 ms for tracking
bool frame_tracker::motion_based_track(data::frame& curr_frm, const data::frame& last_frm, const Mat44_t& velocity) const {
    match::projection projection_matcher(0.9, true);

    // Set the initial pose by using the motion model
    curr_frm.set_pose_cw(velocity * last_frm.get_pose_cw());

    // Initialize the 2D-3D matches
    curr_frm.erase_landmarks();

    // Reproject the 3D points observed in the last frame and find 2D-3D matches
    const float margin = (camera_->setup_type_ != camera::setup_type_t::Stereo) ? 20 : 10;
    auto num_matches = projection_matcher.match_current_and_last_frames(curr_frm, last_frm, margin);

    if (num_matches < num_matches_thr_) {
        // Increment the margin, and search again
        curr_frm.erase_landmarks();
        num_matches = projection_matcher.match_current_and_last_frames(curr_frm, last_frm, 2 * margin);
    }

    if (num_matches < num_matches_thr_) {
        spdlog::debug("motion based tracking failed: {} matches < {}", num_matches, num_matches_thr_);
        return false;
    }

    // FW: Motion-only BA after enough 3D-2D correspondences are found
    // plp: Motion-only BA after enough 3D-2D correspondences are found
    // pose optimization -> update pose
    std::vector<bool> outlier_flags;
    Mat44_t optimized_pose;
    // 0) 保护：优化器空指针
    if (!_b_use_line_tracking && !pose_optimizer_) {
        spdlog::error("frame_tracker: pose_optimizer_ is null in motion_based_track()");
        return false;
    }
    // 1) 保护：零匹配不进优化
    {
        unsigned int num_assoc = 0;
        for (unsigned int i = 0; i < curr_frm.frm_obs_.num_keypts_; ++i) {
            if (curr_frm.get_landmark(i)) ++num_assoc;
        }
        if (num_assoc == 0) {
            spdlog::debug("motion_based_track: no 2D-3D associations, skip optimize()");
            return false;
        }
    }

    if (_b_use_line_tracking) {
        // FW: need to find also the 2D-3D line support
        std::fill(curr_frm._landmarks_line.begin(), curr_frm._landmarks_line.end(), nullptr);
        unsigned int num_matches_line = projection_matcher.match_current_and_last_frames_line(curr_frm, last_frm, 20);

        // spdlog::info("motion based tracking, num_matches_line: {}", num_matches_line);
        _pose_optimizer_extended_line.optimize(curr_frm, optimized_pose, outlier_flags);
        curr_frm.set_pose_cw(optimized_pose);
    }
    else {
            // Pose optimization
            pose_optimizer_->optimize(curr_frm, optimized_pose, outlier_flags);
            curr_frm.set_pose_cw(optimized_pose);
        }

    // 2) outlier_flags 尺寸兜底
    if (outlier_flags.size() != curr_frm.frm_obs_.num_keypts_) {
        spdlog::warn("motion_based_track: outlier_flags.size() = {}, expected {}. Fill with false.",
                    outlier_flags.size(), curr_frm.frm_obs_.num_keypts_);
        outlier_flags.assign(curr_frm.frm_obs_.num_keypts_, false);
    }

    // Discard the outliers
    const auto num_valid_matches = discard_outliers(outlier_flags, curr_frm);

    // FW: also exclude outlier of line
    // plp: also exclude outlier of line
    if (_b_use_line_tracking) {
        const auto num_valid_matches_line = discard_outliers_line(curr_frm);
        // spdlog::info("motion based tracking, num_valid_matches_line: {}", num_valid_matches_line);
    }

    // spdlog::info("num_valid_matches_line: {}", num_valid_matches_line);

    if (num_valid_matches < num_matches_thr_) {
        spdlog::debug("motion based tracking failed: {} inlier matches < {}", num_valid_matches, num_matches_thr_);
        return false;
    }
    else {
        return true;
    }
}

bool frame_tracker::bow_match_based_track(data::frame& curr_frm, const data::frame& last_frm, const std::shared_ptr<data::keyframe>& ref_keyfrm) const {
    match::bow_tree bow_matcher(0.7, true);

    // Search 2D-2D matches between the ref keyframes and the current frame
    // to acquire 2D-3D matches between the frame keypoints and 3D points observed in the ref keyframe
    std::vector<std::shared_ptr<data::landmark>> matched_lms_in_curr;
    auto num_matches = bow_matcher.match_frame_and_keyframe(ref_keyfrm, curr_frm, matched_lms_in_curr);

    if (num_matches < num_matches_thr_) {
        spdlog::debug("bow match based tracking failed: {} matches < {}", num_matches, num_matches_thr_);
        return false;
    }

    // Update the 2D-3D matches
    curr_frm.set_landmarks(matched_lms_in_curr);

    // Pose optimization
    // The initial value is the pose of the previous frame
    curr_frm.set_pose_cw(last_frm.get_pose_cw());
    
    // FW: in BoW-based tracking case, we search 3D-2D line
    // plp: in BoW-based tracking case, we search 3D-2D line
    if (_b_use_line_tracking) {
        match::projection projection_matcher(0.9, true);
        std::fill(curr_frm._landmarks_line.begin(), curr_frm._landmarks_line.end(), nullptr);
        unsigned int num_matches_line = projection_matcher.match_current_and_last_frames_line(curr_frm, last_frm, 20);

        // spdlog::info("bow match based tracking, num_matches_line: {}", num_matches_line);
    }
    // 0) 保护：优化器空指针
    if (!pose_optimizer_) {
        spdlog::error("frame_tracker: pose_optimizer_ is null in bow_match_based_track()");
        return false;
    }
    // 1) 保护：零匹配不进优化
    {
        unsigned int num_assoc = 0;
        for (unsigned int i = 0; i < curr_frm.frm_obs_.num_keypts_; ++i) {
            if (curr_frm.get_landmark(i)) ++num_assoc;
        }
        if (num_assoc == 0) {
            spdlog::debug("bow_match_based_track: no 2D-3D associations after BoW, skip optimize()");
            return false;
        }
    }

    Mat44_t optimized_pose;
    std::vector<bool> outlier_flags;
    pose_optimizer_->optimize(curr_frm, optimized_pose, outlier_flags);
    curr_frm.set_pose_cw(optimized_pose);

    // 2) outlier_flags 尺寸兜底
    if (outlier_flags.size() != curr_frm.frm_obs_.num_keypts_) {
        spdlog::warn("bow_match_based_track: outlier_flags.size() = {}, expected {}. Fill with false.",
                     outlier_flags.size(), curr_frm.frm_obs_.num_keypts_);
        outlier_flags.assign(curr_frm.frm_obs_.num_keypts_, false);
    }

    // Discard the outliers
    const auto num_valid_matches = discard_outliers(outlier_flags, curr_frm);

    // FW: also exclude outlier of line
    // plp: also exclude outlier of line
    if (_b_use_line_tracking) {
        const auto num_valid_matches_line = discard_outliers_line(curr_frm);
        // spdlog::info("bow match based tracking, num_valid_matches_line: {}", num_valid_matches_line);
    }

    if (num_valid_matches < num_matches_thr_) {
        spdlog::debug("bow match based tracking failed: {} inlier matches < {}", num_valid_matches, num_matches_thr_);
        return false;
    }
    else {
        return true;
    }
}

// FW: around 40 ms, 10 times slower than motion-model based tracking
// plp: around 40 ms, 10 times slower than motion-model based tracking
bool frame_tracker::robust_match_based_track(data::frame& curr_frm, const data::frame& last_frm, const std::shared_ptr<data::keyframe>& ref_keyfrm) const {
    match::robust robust_matcher(0.8, true);

    // Search 2D-2D matches between the ref keyframes and the current frame
    // to acquire 2D-3D matches between the frame keypoints and 3D points observed in the ref keyframe
    std::vector<std::shared_ptr<data::landmark>> matched_lms_in_curr;
    auto num_matches = robust_matcher.match_frame_and_keyframe(curr_frm, ref_keyfrm, matched_lms_in_curr, use_fixed_seed_);

    if (num_matches < num_matches_thr_) {
        spdlog::debug("robust match based tracking failed: {} matches < {}", num_matches, num_matches_thr_);
        return false;
    }


    // Update the 2D-3D matches
    curr_frm.set_landmarks(matched_lms_in_curr);

    // Pose optimization
    // The initial value is the pose of the previous frame
    curr_frm.set_pose_cw(last_frm.get_pose_cw());
   // 0) 保护：优化器空指针
   if (!pose_optimizer_) {
       spdlog::error("frame_tracker: pose_optimizer_ is null in robust_match_based_track()");
       return false;
   }
   // 1) 保护：零匹配不进优化
   {
       unsigned int num_assoc = 0;
       for (unsigned int i = 0; i < curr_frm.frm_obs_.num_keypts_; ++i) {
           if (curr_frm.get_landmark(i)) ++num_assoc;
       }
       if (num_assoc == 0) {
           spdlog::debug("robust_match_based_track: no 2D-3D associations after robust match, skip optimize()");
           return false;
       }
   }

    // FW: in robust-match-based tracking case, we search 3D-2D line correspondence
    // plp: in robust-match-based tracking case, we search 3D-2D line correspondence
    if (_b_use_line_tracking) {
        match::projection projection_matcher(0.9, true);
        std::fill(curr_frm._landmarks_line.begin(), curr_frm._landmarks_line.end(), nullptr);
        unsigned int num_matches_line = projection_matcher.match_current_and_last_frames_line(curr_frm, last_frm, 20);

        // spdlog::info("robust match based tracking, num_matches_line: {}", num_matches_line);
    }

    Mat44_t optimized_pose;
    std::vector<bool> outlier_flags;
    pose_optimizer_->optimize(curr_frm, optimized_pose, outlier_flags);
    curr_frm.set_pose_cw(optimized_pose);

    // 2) outlier_flags 尺寸兜底
    if (outlier_flags.size() != curr_frm.frm_obs_.num_keypts_) {
        spdlog::warn("robust_match_based_track: outlier_flags.size() = {}, expected {}. Fill with false.",
                     outlier_flags.size(), curr_frm.frm_obs_.num_keypts_);
        outlier_flags.assign(curr_frm.frm_obs_.num_keypts_, false);
    }

    // Discard the outliers
    const auto num_valid_matches = discard_outliers(outlier_flags, curr_frm);

    // FW: also exclude outlier of line
    // plp: also exclude outlier of line
    if (_b_use_line_tracking) {
        const auto num_valid_matches_line = discard_outliers_line(curr_frm);
    }

    if (num_valid_matches < num_matches_thr_) {
        spdlog::debug("robust match based tracking failed: {} inlier matches < {}", num_valid_matches, num_matches_thr_);
        return false;
    }
    else {
        return true;
    }
}

// FW:
// plp: set_using_line_tracking
void frame_tracker::set_using_line_tracking() {
    _b_use_line_tracking = true;
}

unsigned int frame_tracker::discard_outliers(const std::vector<bool>& outlier_flags, data::frame& curr_frm) const {
    unsigned int num_valid_matches = 0;

    // for (unsigned int idx = 0; idx < curr_frm.frm_obs_.num_keypts_; ++idx) {

    const size_t N = curr_frm.frm_obs_.num_keypts_;
    const size_t F = outlier_flags.size();

    for (size_t idx = 0; idx < N; ++idx) {
        if (curr_frm.get_landmark(idx) == nullptr) {
            continue;
        }

        // if (outlier_flags.at(idx)) {
        const bool is_outlier = (idx < F) ? outlier_flags[idx] : false;
        if (is_outlier) {
            curr_frm.erase_landmark_with_index(idx);
        }
        else {
            ++num_valid_matches;
        }
    }
    return num_valid_matches;
}

// FW:
// plp: discard_outliers_line
unsigned int frame_tracker::discard_outliers_line(data::frame& curr_frm) const
{
    unsigned int num_valid_matches = 0;

//     for (unsigned int idx = 0; idx < curr_frm._num_keylines; ++idx) {
//         if (!curr_frm._landmarks_line.at(idx))
//  {
//             continue;
//         }

//         auto lm_line = curr_frm._landmarks_line.at(idx);

//         if (curr_frm._outlier_flags_line.at(idx))
//  {
//             curr_frm._landmarks_line.at(idx) = nullptr;
//             curr_frm._outlier_flags_line.at(idx) = false;
//             lm_line->_is_observable_in_tracking = false;
//             lm_line->_identifier_in_local_lm_search = curr_frm.id_;
//             continue;
//         }

//         ++num_valid_matches;
//     }
    const size_t NL  = curr_frm._num_keylines;
    const size_t lmN = curr_frm._landmarks_line.size();
    const size_t fN  = curr_frm._outlier_flags_line.size();
    const size_t M   = std::min({static_cast<size_t>(NL), lmN, fN});

    for (size_t idx = 0; idx < M; ++idx) {
        auto& lm_line = curr_frm._landmarks_line[idx];
        if (!lm_line) continue;

        const bool is_outlier = curr_frm._outlier_flags_line[idx];
        if (is_outlier) {
            curr_frm._landmarks_line[idx] = nullptr;
            curr_frm._outlier_flags_line[idx] = false;
            lm_line->_is_observable_in_tracking = false;
            lm_line->_identifier_in_local_lm_search = curr_frm.id_;
            continue;
        }
        ++num_valid_matches;
    }

    return num_valid_matches;
}

} // namespace module
} // namespace stella_vslam
