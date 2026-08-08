#ifndef STELLA_VSLAM_DATA_KEYFRAME_H
#define STELLA_VSLAM_DATA_KEYFRAME_H

#include "stella_vslam/type.h"
#include "stella_vslam/camera/base.h"
#include "stella_vslam/feature/orb_params.h"
#include "stella_vslam/data/graph_node.h"
#include "stella_vslam/data/bow_vocabulary.h"
#include "stella_vslam/data/frame_observation.h"
#include "stella_vslam/data/marker2d.h"
#include "stella_vslam/data/bow_vocabulary_fwd.h"

#include <set>
#include <mutex>
#include <atomic>
#include <memory>

#include <g2o/types/sba/types_six_dof_expmap.h>
#include <nlohmann/json_fwd.hpp>
#include <sqlite3.h>
// FW: for LSD ...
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

namespace data {

class frame;
class landmark;
class marker;
class marker2d;
class map_database;
class bow_database;
class Line; // FW:
class camera_database;
class orb_params_database;

class keyframe : public std::enable_shared_from_this<keyframe> {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    /**
     * Constructor for building from a frame
     */
     explicit keyframe(unsigned int id, const frame& frm);
     /**
     * Constructor for map loading
     * (NOTE: some variables must be recomputed after the construction. See the definition.)
     */
     keyframe(const unsigned int id,
              const double timestamp, const Mat44_t& pose_cw, camera::base* camera,
              const feature::orb_params* orb_params, const frame_observation& frm_obs,
              const bow_vector& bow_vec, const bow_feature_vector& bow_feat_vec);
     
     keyframe(const unsigned int id,
              const double timestamp, const Mat44_t& pose_cw, camera::base* camera,
              const feature::orb_params* orb_params, const frame_observation& frm_obs,
              const bow_vector& bow_vec, const bow_feature_vector& bow_feat_vec,
              const unsigned int num_keylines, const std::vector<cv::line_descriptor::KeyLine>& keylines,
              const std::vector<std::pair<float, float>>& stereo_x_right_keylines,
              const std::vector<std::pair<float, float>>& depths_keylines,
              const cv::Mat& lbd_descriptors,
              const unsigned int num_scale_levels_lsd, const float scale_factor_lsd);
     
     virtual ~keyframe();


    // Factory method for create keyframe
    static std::shared_ptr<keyframe> make_keyframe(unsigned int id, const frame& frm);
    static std::shared_ptr<keyframe> make_keyframe(
        const unsigned int id,
        const double timestamp, const Mat44_t& pose_cw, camera::base* camera,
        const feature::orb_params* orb_params, const frame_observation& frm_obs,
        const bow_vector& bow_vec, const bow_feature_vector& bow_feat_vec);
    static std::shared_ptr<keyframe> from_stmt(sqlite3_stmt* stmt,
                                               camera_database* cam_db,
                                               orb_params_database* orb_params_db,
                                               bow_vocabulary* bow_vocab,
                                               unsigned int next_keyframe_id);

    // operator overrides
    bool operator==(const keyframe& keyfrm) const { return id_ == keyfrm.id_; }
    bool operator!=(const keyframe& keyfrm) const { return !(*this == keyfrm); }
    bool operator<(const keyframe& keyfrm) const { return id_ < keyfrm.id_; }
    bool operator<=(const keyframe& keyfrm) const { return id_ <= keyfrm.id_; }
    bool operator>(const keyframe& keyfrm) const { return id_ > keyfrm.id_; }
    bool operator>=(const keyframe& keyfrm) const { return id_ >= keyfrm.id_; }

    /**
     * Encode this keyframe information as JSON
     */
    nlohmann::json to_json() const;

    /**
     * Save this keyframe information to db
     */
    static std::vector<std::pair<std::string, std::string>> columns() {
        return std::vector<std::pair<std::string, std::string>>{
            {"src_frm_id", "INTEGER"}, // removed
            {"ts", "REAL"},
            {"cam", "BLOB"},
            {"orb_params", "BLOB"},
            {"pose_cw", "BLOB"},
            {"n_keypts", "INTEGER"},
            {"undist_keypts", "BLOB"},
            {"x_rights", "BLOB"},
            {"depths", "BLOB"},
            {"descs", "BLOB"},

            // camera pose
            {"rot_cw", "BLOB"},
            {"trans_cw", "BLOB"},

            {"lm_ids", "INTEGER"},
            // graph information
            {"span_parent", "BLOB"},
            {"span_children", "BLOB"},
            {"loop_edges", "BLOB"},
            
            // orb scale information
            {"n_scale_levels", "BLOB"},
            {"scale_factor", "BLOB"},

            // 3D lines
            {"n_keylines", "BLOB"},
            {"keylines", "BLOB"},
            {"x_rights_keylines", "BLOB"},
            {"depths_keylines", "BLOB"},
            {"descs_keylines", "BLOB"},
            {"lm_line_ids", "BLOB"},
            // LSD scale information
            {"n_scale_levels_lsd", "BLOB"},
            {"scale_factor_lsd", "BLOB"}};
    };
    bool bind_to_stmt(sqlite3* db, sqlite3_stmt* stmt) const;

    //-----------------------------------------
    // camera pose

    /**
     * Set camera pose
     */
    void set_pose_cw(const Mat44_t& pose_cw);

    /**
     * Set camera pose
     */
    void set_pose_cw(const g2o::SE3Quat& pose_cw);

    /**
     * Get the camera pose
     */
    Mat44_t get_pose_cw() const;

    /**
     * Get the inverse of the camera pose
     */
    Mat44_t get_pose_wc() const;

    /**
     * Get the camera center
     */
    Vec3_t get_trans_wc() const;

    /**
     * Get the rotation of the camera pose
     */
    Mat33_t get_rot_cw() const;

    /**
     * Get the translation of the camera pose
     */
    Vec3_t get_trans_cw() const;

    //-----------------------------------------
    // features and observations

    /**
     * Returns true if BoW has been computed.
     */
    bool bow_is_available() const;

    /**
     * Compute BoW representation
     */
    void compute_bow(bow_vocabulary* bow_vocab);

    /**
     * Add a landmark observed by myself at keypoint idx
     */
    void add_landmark(std::shared_ptr<landmark> lm, const unsigned int idx);

    // FW: for line landmark
    // plp: add landmark line
    void add_landmark_line(Line* line, const unsigned int idx);

    /**
     * Erase a landmark observed by myself at keypoint idx
     */
    void erase_landmark_with_index(const unsigned int idx);

    // FW: for line landmark
    // plp: erase landmark line with index
    void erase_landmark_line_with_index(const unsigned int idx);  

    /**
     * Erase a landmark
     */
    void erase_landmark(const std::shared_ptr<landmark>& lm);
    
    // FW: for line landmark
    // plp: erase landmark line
    void erase_landmark_line(Line* line);  
    
    /**
     * Update all of the landmarks
     */
    void update_landmarks();
    
    void replace_landmark(const std::shared_ptr<landmark>& lm, unsigned int idx);
    
    // FW: for line landmark
    // plp: replace landmark line
    void replace_landmark_line(Line* line, const unsigned int idx);

    /**
     * Get all of the landmarks
     * (NOTE: including nullptr)
     */
    std::vector<std::shared_ptr<landmark>> get_landmarks() const;

    // FW: for line landmark
    // plp: get landmarks line
    std::vector<Line*> get_landmarks_line() const;

    /**
     * Get the valid landmarks
     */
    std::set<std::shared_ptr<landmark>> get_valid_landmarks() const;

    // FW: for line landmark
    // plp: get valid landmarks line
    std::set<Line*> get_valid_landmarks_line() const;

    /**
     * Get the number of tracked landmarks which have observers equal to or greater than the threshold
     */
    unsigned int get_num_tracked_landmarks(const unsigned int min_num_obs_thr) const;

    // FW: for line landmark
    // plp: get number of tracked landmarks line
    unsigned int get_num_tracked_landmarks_line(const unsigned int min_num_obs_thr) const;

    /**
     * Get the landmark associated keypoint idx
     */
     std::shared_ptr<landmark>& get_landmark(const unsigned int idx);

    // FW: for line landmark
    // plp: get landmark line
    Line* get_landmark_line(const unsigned int idx) const;

    /**
     * Get the keypoint indices in the cell which reference point is located
     */
    std::vector<unsigned int> get_keypoints_in_cell(const float ref_x, const float ref_y, const float margin,
                                                const int min_level = -1, const int max_level = -1) const;

    // FW: same as frame.h/cc
    // plp: get keylines in the cell which reference point is located
    std::vector<unsigned int> get_keylines_in_cell(const float ref_x1, const float ref_y1,
                                                const float ref_x2, const float ref_y2,
                                                const float margin,
                                                const int min_level = -1, const int max_level = -1) const;

    /**
     * Triangulate the keypoint using the disparity
     * NOTE: stereo camera only
     */
    Vec3_t triangulate_stereo(const unsigned int idx) const;

    // FW: for line landmark, used for triangulation (RGB-D/Stereo)
    // plp: triangulate the keypoint using the disparity
    Vec6_t triangulate_stereo_for_line(const unsigned int idx) const;

    /**
     * Compute median of depths
     */
    float compute_median_depth(const bool abs = false) const;

    /**
     * Whether or not the camera setting is capable of obtaining depth information
     */
    bool depth_is_available() const;

    /**
     * Add a marker
     */
    void add_marker(const std::shared_ptr<marker>& mkr);

    /**
     * Get all of the markers
     * (NOTE: including nullptr)
     */
    std::vector<std::shared_ptr<marker>> get_markers() const;

    //-----------------------------------------
    // flags

    /**
     * Set this keyframe as non-erasable
     */
    void set_not_to_be_erased();

    /**
     * Set this keyframe as erasable
     */
    void set_to_be_erased();

    /**
     * Erase this keyframe
     */
    void prepare_for_erasing(map_database* map_db, bow_database* bow_db);

    /**
     * Whether this keyframe will be erased shortly or not
     */
    bool will_be_erased();

    //-----------------------------------------
    // meta information

    //! keyframe ID
    unsigned int id_;

    //! timestamp in seconds
    const double timestamp_;

    //-----------------------------------------
    // camera parameters

    //! camera model
    camera::base* camera_;

    //-----------------------------------------
    // feature extraction parameters

    //! ORB feature extraction model
    const feature::orb_params* orb_params_;

    //-----------------------------------------
    // constant observations

    const frame_observation frm_obs_;

    //! observed markers 2D (ID to marker2d map)
    std::unordered_map<unsigned int, marker2d> markers_2d_;

    //! BoW features (DBoW2 or FBoW)
    bow_vector bow_vec_;
    bow_feature_vector bow_feat_vec_;

    //-----------------------------------------
    // covisibility graph

    //! graph node
    // const std::unique_ptr<graph_node> graph_node_ = nullptr;
    std::unique_ptr<graph_node> graph_node_;

    //-----------------------------------------
    // FW: for planar_mapping_module
    // plp: for planar mapping module
    void set_segmentation_mask(const cv::Mat& img_seg_mask);
    cv::Mat get_segmentation_mask() const;

    void set_depth_map(const cv::Mat& depth_img);
    cv::Mat get_depth_map() const;

    void set_img_rgb(const cv::Mat& img_rgb);
    cv::Mat get_img_rgb() const;

    //-----------------------------------------
    // FW: for line tracking
    // plp: for line tracking
    // monocular / RGB-D / left of stereo
    const std::vector<cv::line_descriptor::KeyLine> _keylsd;
    const cv::Mat _lbd_descr;
    const std::vector<Vec3_t> _keyline_functions;
    unsigned int _num_keylines;

    // pair of <starting point (sp), ending point (ep)>
    // used only for RGB-D, a trivial value 1.0 is assigned for stereo as indicator
    const std::vector<std::pair<float, float>> _depths_cooresponding_to_keylines;         // depths
    const std::vector<std::pair<float, float>> _stereo_x_right_cooresponding_to_keylines; // disparities

    // right image of stereo
    const std::vector<cv::line_descriptor::KeyLine> _keylsd_right;
    const cv::Mat _lbd_descr_right;
    const std::vector<Vec3_t> _keyline_functions_right;
    const std::unordered_map<int, int> _good_matches_stereo; // 2D-2D line matches between stereo image pair

    unsigned int _num_scale_levels;
    float _scale_factor;
    // FW:
    // plp: for _landmarks_line
    // LSD scale pyramid information
    //! number of scale levels
    unsigned int _num_scale_levels_lsd;
    //! scale factor
    float _scale_factor_lsd;
    //! log scale factor
    float _log_scale_factor_lsd;
    //! list of scale factors
    std::vector<float> _scale_factors_lsd;
    //! list of inverse of scale factors
    std::vector<float> _inv_scale_factors_lsd;
    //! list of sigma^2 (sigma=1.0 at scale=0) for optimization
    std::vector<float> _level_sigma_sq_lsd;
    //! list of 1 / sigma^2 for optimization
    std::vector<float> _inv_level_sigma_sq_lsd;

    void initialize_lsd_scale_information();

    inline Mat33_t skew(const Vec3_t& t) const
    {
        Mat33_t S;
        S << 0, -t.z(), t.y(), t.z(), 0, -t.x(), -t.y(), t.x(), 0;
        return S;
    }

private:
    //-----------------------------------------
    // camera pose

    //! need mutex for access to poses
    mutable std::mutex mtx_pose_;
    //! camera pose from the world to the current
    Mat44_t pose_cw_;
    //! camera pose from the current to the world
    Mat44_t pose_wc_;
    //! camera center
    Vec3_t trans_wc_;

    //-----------------------------------------
    // observations

    //! need mutex for access to observations
    mutable std::mutex mtx_observations_;
    //! observed landmarks
    std::vector<std::shared_ptr<landmark>> landmarks_;
    
    //-----------------------------------------
    // marker observations

    //! observed markers
    std::unordered_map<unsigned int, std::shared_ptr<marker>> markers_;

    //-----------------------------------------
    // FW: for planar mapping module
    // plp: for planar mapping module
    cv::Mat _img_seg_mask; // for planar mapping
    cv::Mat _depth_img;    // for dense reconstruction (demo)
    cv::Mat _img_rgb;      // for assigning color to the dense point cloud (demo)

    //-----------------------------------------
    // FW: for line tracking
    // plp: for line tracking
    std::vector<Line*> _landmarks_line;


    //-----------------------------------------
    // flags

    //! flag which indicates this keyframe is erasable or not
    std::atomic<bool> cannot_be_erased_{false};

    //! flag which indicates this keyframe will be erased
    std::atomic<bool> will_be_erased_{false};
};

} // namespace data
} // namespace stella_vslam

#endif // STELLA_VSLAM_DATA_KEYFRAME_H
