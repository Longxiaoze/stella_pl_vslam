#ifndef STELLA_VSLAM_DATA_FRAME_H
#define STELLA_VSLAM_DATA_FRAME_H

#include "stella_vslam/type.h"
#include "stella_vslam/camera/base.h"
#include "stella_vslam/feature/orb_params.h"
#include "stella_vslam/util/converter.h"
#include "stella_vslam/data/frame_observation.h"
#include "stella_vslam/data/bow_vocabulary.h"
#include "stella_vslam/data/marker2d.h"
#include "stella_vslam/data/bow_vocabulary_fwd.h"
#include "stella_vslam/data/common.h"
#include <vector>
#include <atomic>
#include <memory>
#include <unordered_set>
#include <Eigen/Core>
// FW: for LSD ...
// plp: include line_descriptor_custom.hpp
#include <opencv2/features2d.hpp>
#include "stella_vslam/feature/line_descriptor/line_descriptor_custom.hpp"
#include "stella_vslam/data/landmark_line.h"
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/core/eigen.hpp>
#include <opencv2/imgproc/imgproc.hpp>

namespace stella_vslam {

namespace camera {
class base;
} // namespace camera

namespace feature {
class orb_extractor;
struct orb_params;
class LineFeatureTracker; // FW: // plp: add LineFeatureTracker
} // namespace feature

namespace data {

class keyframe;
class landmark;
class Line; // FW: // plp: add Line

class frame {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    frame() = default;

    bool operator==(const frame& frm) { return this->id_ == frm.id_; }
    bool operator!=(const frame& frm) { return !(*this == frm); }

    /**
     * Constructor for monocular frame
     * @param timestamp
     * @param camera
     * @param orb_params
     * @param frm_obs
     * @param markers_2d
     */

    // originally from stella_vslam0.3.11
    frame(const double timestamp, camera::base* camera, feature::orb_params* orb_params,
          const frame_observation frm_obs, const std::unordered_map<unsigned int, marker2d>& markers_2d);
    // plp: monocular for line/plane/line+plane
    frame(const cv::Mat& img_gray, const double timestamp, camera::base* camera, feature::orb_params* orb_params,
          const frame_observation frm_obs, const std::unordered_map<unsigned int, marker2d>& markers_2d,
          feature::LineFeatureTracker* line_extractor,
          const cv::Mat& img_seg_mask);
    // plp: stereo for line/plane/line+plane
    frame(const cv::Mat& left_img_gray,const cv::Mat& right_img_gray, const double timestamp, camera::base* camera, feature::orb_params* orb_params,
          const frame_observation frm_obs, const std::unordered_map<unsigned int, marker2d>& markers_2d,
          feature::LineFeatureTracker *line_extractor, feature::LineFeatureTracker *line_extractor_right,
          const cv::Mat& img_seg_mask);
    // plp: rgbd is as same as monocular

    //! enumeration to control the behavior of extract_orb()
    enum class image_side
    {
        Left,
        Right
    };

    /**
     * Set camera pose and refresh rotation and translation
     * @param pose_cw
     */
    void set_pose_cw(const Mat44_t& pose_cw);

    /**
     * Set camera pose and refresh rotation and translation
     * @param pose_cw
     */
    void set_pose_cw(const g2o::SE3Quat& pose_cw);

    /**
     * Get camera pose
     */
    Mat44_t get_pose_cw() const;

    /**
     * Get the inverse of the camera pose
     */
    Mat44_t get_pose_wc() const;

    /**
     * Get camera center
     * @return
     */
    Vec3_t get_trans_wc() const;

    /**
     * Get inverse of rotation
     * @return
     */
    Mat33_t get_rot_wc() const;
    // FW:
    // plp: update line information
    void update_lsd_info();
    /**
     * Get the translation of the camera pose
     */
    Vec3_t get_trans_cw() const {
        return trans_cw_;
    }

    /**
     * Get the rotation of the camera pose
     */
    Mat33_t get_rot_cw() const {
        return rot_cw_;
    }

    /**
     * Invalidate pose
     */
    void invalidate_pose() {
        pose_is_valid_ = false;
    }

    /**
     * Return true if pose is valid
     */
    bool pose_is_valid() const {
        return pose_is_valid_;
    }

    /**
     * Returns true if BoW has been computed.
     */
    bool bow_is_available() const;

    /**
     * Compute BoW representation
     */
    void compute_bow(bow_vocabulary* bow_vocab);

    /**
     * Check observability of the landmark
     */
    bool can_observe(const std::shared_ptr<landmark>& lm, const float ray_cos_thr,
                     Vec2_t& reproj, float& x_right, unsigned int& pred_scale_level) const;
    // FW: check if the 3D line is in the frustum
    // used in tracking_module::search_local_landmarks_line()
    // notice: for 3D line we do not check ray angle
    // plp: check if the 3D line is in the frustum
    bool can_observe_line(Line *line,
                        Vec2_t &reproj_sp, float &x_right_sp,
                        Vec2_t &reproj_ep, float &x_right_ep, unsigned int &pred_scale_level) const;
    bool has_landmark(const std::shared_ptr<landmark>& lm) const;

    void add_landmark(const std::shared_ptr<landmark>&, const unsigned int idx);

    std::shared_ptr<landmark> get_landmark(const unsigned int idx) const;

    void erase_landmark_with_index(const unsigned int idx);

    void erase_landmark(const std::shared_ptr<landmark>& lm);

    std::vector<std::shared_ptr<landmark>> get_landmarks() const;

    void erase_landmarks();

    void set_landmarks(const std::vector<std::shared_ptr<landmark>>& landmarks);

    /**
     * Get keypoint indices in the cell which reference point is located
     * @param ref_x
     * @param ref_y
     * @param margin
     * @param min_level
     * @param max_level
     * @return
     */
    // FW: same function as "vector<size_t> GetFeaturesInArea()" in ORB-SLAM2
    // find the feature point in the circle with x, y as center, whithin radius as r (margin) and scale in [minLevel, maxLevel]
    // plp: get keypoint indices in the cell which reference point is located
    std::vector<unsigned int> get_keypoints_in_cell(const float ref_x, const float ref_y, const float margin, const int min_level = -1, const int max_level = -1) const;

    // FW: find the feature line in the circle with middle point of the line as center, within radius as r (margin) and scale in [minLevel, maxLevel]
    // compare to the point landmark, we are missing:
    // (1) assigning keylines into grid/cell
    // (2) find keylines in the cell based on the information from (1)
    // plp: get keylines in the cell which reference point is located
    std::vector<unsigned int> get_keylines_in_cell(const float ref_x1, const float ref_y1,
                                                    const float ref_x2, const float ref_y2,
                                                    const float margin,
                                                    const int min_level = -1, const int max_level = -1) const;

    /**
     * Perform stereo triangulation of the keypoint
     * @param idx
     * @return
     */
    Vec3_t triangulate_stereo(const unsigned int idx) const;
    // FW: used in initializer::create_map_for_stereo()
    // plp: perform stereo triangulation of the keypoint
    Vec6_t triangulate_stereo_for_line(const unsigned int idx) const;
    //! current frame ID
    unsigned int id_;

    //! next frame ID
    static std::atomic<unsigned int> next_id_;

    //! timestamp
    double timestamp_;

    //! camera model
    camera::base* camera_ = nullptr;

    //! ORB scale pyramid information
    const feature::orb_params* orb_params_ = nullptr;

    //! constant observations
    frame_observation frm_obs_;

    //! markers 2D (ID to marker2d map)
    std::unordered_map<unsigned int, marker2d> markers_2d_;

    //! BoW features (DBoW2 or FBoW)
    bow_vector bow_vec_;
    bow_feature_vector bow_feat_vec_;

    //! reference keyframe for tracking
    std::shared_ptr<keyframe> ref_keyfrm_ = nullptr;

    //-----------------------------------------
    // FW: pair of <starting point (sp), ending point (ep)>
    // plp: pair of <starting point (sp), ending point (ep)>
    std::vector<std::pair<float, float>> _depths_cooresponding_to_keylines;         // depths
    std::vector<std::pair<float, float>> _stereo_x_right_cooresponding_to_keylines; // disparities

    // FW: for planar mapping module
    // plp: for planar mapping module
    cv::Mat _img_seg_mask; // passed to keyframe, for planar mapping
    cv::Mat _depth_img;    // passed to keyframe, for dense reconstruction (demo)
    cv::Mat _img_rgb;      // passed to keyframe, for assigning color to the dense point cloud (demo), this value is only used in monocular/rgb-d + segmentation (tracking_module.cc)

    //-----------------------------------------
    // FW: LSD/LBD extractor
    // plp: LSD/LBD extractor
    feature::LineFeatureTracker *_line_extractor = nullptr; // passed from tracking_module
    feature::LineFeatureTracker *_line_extractor_right = nullptr;

    // FW: used for monocular / rgb-d / left of stereo
    // plp: used for monocular / rgb-d / left of stereo
    unsigned int _num_keylines = 0;                    // passed to keyframe
    std::vector<cv::line_descriptor::KeyLine> _keylsd; // passed to keyframe
    cv::Mat _lbd_descr;                                // passed to keyframe
    std::vector<Vec3_t> _keyline_functions;            // passed to keyframe

    // FW: used for right of stereo
    // plp: used for right of stereo
    std::vector<cv::line_descriptor::KeyLine> _keylsd_right; // passed to keyframe
    cv::Mat _lbd_descr_right;                                // passed to keyframe
    std::vector<Vec3_t> _keyline_functions_right;            // passed to keyframe
    std::unordered_map<int, int> _good_matches_stereo;       // passed to keyframe

    // FW:
    // plp: for _landmarks_line
    std::vector<Line *> _landmarks_line;
    std::vector<bool> _outlier_flags_line;

    // FW:
    // plp: LSD scale pyramid information
    // LSD scale pyramid information
    //! number of scale levels
    unsigned int _num_scale_levels_lsd;

    /// 返回关键点数量
    size_t num_keypoints() const { return frm_obs_.num_keypts_; }
    /// 访问 landmarks 向量（可读写）
    std::vector<std::shared_ptr<landmark>>& landmarks() { return landmarks_; }
    /// 访问 outlier flags（可读写）
    std::vector<bool>& outlier_flags() { return outlier_flags_; }

    // LSD 缩放信息访问接口
    // plp: LSD scale pyramid information accessors
    unsigned int                    get_num_scale_levels_lsd() const { return _num_scale_levels_lsd; }
    float                           get_scale_factor_lsd()    const { return _scale_factor_lsd; }
    const std::vector<float>&       get_scale_factors_lsd()   const { return _scale_factors_lsd; }
    const std::vector<float>&       get_inv_scale_factors_lsd() const { return _inv_scale_factors_lsd; }
    const std::vector<float>&       get_level_sigma_sq_lsd()   const { return _level_sigma_sq_lsd; }
    const std::vector<float>&       get_inv_level_sigma_sq_lsd() const { return _inv_level_sigma_sq_lsd; }
    float get_log_scale_factor_lsd() const { return _log_scale_factor_lsd; }


private:
    /**
     * Extract ORB feature according to img_size
     * @param img
     * @param mask
     * @param img_side
     */
    // void extract_orb(const cv::Mat &img, const cv::Mat &mask, const image_side &img_side = image_side::Left);
    
    // camera 在世界坐标系下的中心，用于世界坐标转换
    Vec3_t cam_center_;

    // LSD 特征用到的尺度参数
    float _log_scale_factor_lsd;
    // ----- LSD scale pyramid data -----
    float _scale_factor_lsd;
    std::vector<float> _scale_factors_lsd;
    std::vector<float> _inv_scale_factors_lsd;
    std::vector<float> _level_sigma_sq_lsd;
    std::vector<float> _inv_level_sigma_sq_lsd;

    // RGB-D / stereo 三角化用到的深度和右图像 x 坐标
    std::vector<float> depths_;
    std::vector<float> stereo_x_right_;

    // ORB 特征相关（如果 header 中还没声明的话）
    std::vector<cv::KeyPoint>    keypts_, undist_keypts_, keypts_right_, undist_keypts_right_;
    cv::Mat                      descriptors_, descriptors_right_;
    //! landmarks, whose nullptr indicates no-association
    std::vector<std::shared_ptr<landmark>> landmarks_;
    std::vector<bool> outlier_flags_;
    std::unordered_map<std::shared_ptr<landmark>, unsigned int> landmarks_idx_map_;

    //! camera pose: world -> camera
    bool pose_is_valid_ = false;
    Mat44_t pose_cw_;
    // FW: extended for keylines
    // plp: compute disparities from depth information in depthmap
    void compute_stereo_from_depth(const cv::Mat &right_img_depth);
    //-----------------------------------------
    // FW: Monocular/RGB-D
    void extract_line(const cv::Mat &img, std::vector<cv::line_descriptor::KeyLine> &keylsd,
                    cv::Mat &lbd_descr, std::vector<Vec3_t> &keyline_functions);

    // FW: Stereo
    void extract_line_stereo(const cv::Mat &img, std::vector<cv::line_descriptor::KeyLine> &keylsd,
                            cv::Mat &lbd_descr, std::vector<Vec3_t> &keyline_functions,
                            const image_side &img_side);
    //! Camera pose
    //! rotation: world -> camera
    Mat33_t rot_cw_;
    //! translation: world -> camera
    Vec3_t trans_cw_;
    //! rotation: camera -> world
    Mat33_t rot_wc_;
    //! translation: camera -> world
    Vec3_t trans_wc_;
};

} // namespace data
} // namespace stella_vslam

#endif // STELLA_VSLAM_DATA_FRAME_H
