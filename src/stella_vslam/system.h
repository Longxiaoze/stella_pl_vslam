#ifndef STELLA_VSLAM_SYSTEM_H
#define STELLA_VSLAM_SYSTEM_H

#include "stella_vslam/type.h"
#include "stella_vslam/data/bow_vocabulary_fwd.h"
#include "stella_vslam/io/map_database_io_base.h"
#include <string>
#include <thread>
#include <memory>
#include <mutex>
#include <atomic>

#include <opencv2/core/mat.hpp>

namespace stella_vslam {

class config;
class tracking_module;
class mapping_module;
class global_optimization_module;
class Planar_Mapping_module; // FW: we add a new module called planar_mapping module

namespace camera {
class base;
} // namespace camera

namespace data {
class frame;
class camera_database;
class orb_params_database;
class map_database;
class bow_database;
class Plane; // FW:
} // namespace data

namespace feature {
class orb_extractor;
struct orb_params;
class LineFeatureTracker; // FW:
} // namespace feature

namespace marker_detector {
class base;
} // namespace marker_detector

namespace publish {
class map_publisher;
class frame_publisher;
} // namespace publish

class system {
public:
    //! Constructor
    system(const std::shared_ptr<config>& cfg, const std::string& vocab_file_path,
            const bool b_seg_or_not = false,
            const bool b_use_line_tracking = false);

    //! Destructor
    ~system();

    //-----------------------------------------
    // system startup and shutdown

    //! Print system information
    void print_info();

    //! Startup the SLAM system
    void startup(const bool need_initialize = true);

    //! Shutdown the SLAM system
    void shutdown();

    //-----------------------------------------
    // data I/O

    //! Save the frame trajectory in the specified format
    void save_frame_trajectory(const std::string& path, const std::string& format) const;

    //! Save the keyframe trajectory in the specified format
    void save_keyframe_trajectory(const std::string& path, const std::string& format) const;

    //! Load the map database from file
    bool load_map_database(const std::string& path) const;

    //! Save the map database to file
    bool save_map_database(const std::string& path) const;

    //! Get the map publisher
    const std::shared_ptr<publish::map_publisher> get_map_publisher() const;

    //! Get the frame publisher
    const std::shared_ptr<publish::frame_publisher> get_frame_publisher() const;

    //-----------------------------------------
    // module management

    //! Enable the mapping module
    void enable_mapping_module();

    //! Disable the mapping module
    void disable_mapping_module();

    //! The mapping module is enabled or not
    bool mapping_module_is_enabled() const;

    //! Enable the loop detector
    void enable_loop_detector();

    //! Disable the loop detector
    void disable_loop_detector();

    //! The loop detector is enabled or not
    bool loop_detector_is_enabled() const;

    //! Request loop closure
    bool request_loop_closure(int keyfrm1_id, int keyfrm2_id);

    //! Loop BA is running or not
    bool loop_BA_is_running() const;

    //! Abort the loop BA externally
    void abort_loop_BA();

    //-----------------------------------------
    // data feeding methods

    std::shared_ptr<Mat44_t> feed_frame(const data::frame& frm, const cv::Mat& img);

    //! Feed a monocular frame to SLAM system
    //! (NOTE: distorted images are acceptable if calibrated)
    data::frame create_monocular_frame(const cv::Mat& img, const double timestamp, const cv::Mat& mask = cv::Mat{});
    std::shared_ptr<Mat44_t> feed_monocular_frame(const cv::Mat& img, const double timestamp, const cv::Mat& mask = cv::Mat{});
    // FW: same monocular function but with segmentation mask as auxiliary input
    data::frame create_monocular_frame(const cv::Mat& img, const cv::Mat& seg_mask_img, const double timestamp, const cv::Mat& mask = cv::Mat{});
    std::shared_ptr<Mat44_t> feed_monocular_frame(const cv::Mat& img, const cv::Mat& seg_mask_img, const double timestamp, const cv::Mat& mask = cv::Mat{});

    //! Feed a stereo frame to SLAM system
    //! (Note: Left and Right images must be stereo-rectified)
    data::frame create_stereo_frame(const cv::Mat& left_img, const cv::Mat& right_img, const double timestamp, const cv::Mat& mask = cv::Mat{});
    std::shared_ptr<Mat44_t> feed_stereo_frame(const cv::Mat& left_img, const cv::Mat& right_img, const double timestamp, const cv::Mat& mask = cv::Mat{});
    // FW: stereo + planar segmentation
    data::frame create_stereo_frame(const cv::Mat& left_img, const cv::Mat& right_img, const cv::Mat& seg_mask_img, const double timestamp, const cv::Mat& mask = cv::Mat{});
    std::shared_ptr<Mat44_t> feed_stereo_frame(const cv::Mat& left_img, const cv::Mat& right_img, const cv::Mat& seg_mask_img, const double timestamp, const cv::Mat& mask = cv::Mat{});

    //! Feed an RGBD frame to SLAM system
    //! (Note: RGB and Depth images must be aligned)
    data::frame create_RGBD_frame(const cv::Mat& rgb_img, const cv::Mat& depthmap, const double timestamp, const cv::Mat& mask);
    std::shared_ptr<Mat44_t> feed_RGBD_frame(const cv::Mat& rgb_img, const cv::Mat& depthmap, const double timestamp, const cv::Mat& mask = cv::Mat{});
    // FW: RGB-D + planar segmentation
    data::frame create_RGBD_frame(const cv::Mat& rgb_img, const cv::Mat& depthmap, const cv::Mat& seg_mask_img, const double timestamp, const cv::Mat& mask);
    std::shared_ptr<Mat44_t> feed_RGBD_frame(const cv::Mat& rgb_img, const cv::Mat& depthmap, const cv::Mat& seg_mask_img, const double timestamp, const cv::Mat& mask = cv::Mat{});

    //-----------------------------------------
    // pose initializing/updating

    //! Request to update the pose to a given one.
    //! Return failure in case if previous request was not finished.
    bool relocalize_by_pose(const Mat44_t& cam_pose_wc);
    bool relocalize_by_pose_2d(const Mat44_t& cam_pose_wc, const Vec3_t& normal_vector);

    //! Access initialization info (monocular initializer)
    unsigned int get_initializer_frame_id() const;
    double get_initializer_frame_timestamp() const;

    //-----------------------------------------
    // management for pause

    //! Pause the tracking module
    void pause_tracker();

    //! The tracking module is paused or not
    bool tracker_is_paused() const;

    //! Resume the tracking module
    void resume_tracker();

    //-----------------------------------------
    // management for reset

    //! Request to reset the system
    void request_reset();

    //! Reset of the system is requested or not
    bool reset_is_requested() const;

    //-----------------------------------------
    // management for terminate

    //! Request to terminate the system
    void request_terminate();

    //! Access the internal map database (read-only operations)
    data::map_database* get_map_database() const;

    //!! Termination of the system is requested or not
    bool terminate_is_requested() const;

    //-----------------------------------------
    // FW: (Planar Mapping Module)
    // some parameters need to be loaded from yaml
    const std::string _cfg_path = "./src/stella_vslam/planar_mapping_parameters.yaml";
    void load_configuration(const std::string path);

    void final_refinement_plane(); // this function does not bring too much improvement on ATE
    // config

    camera::base* get_camera() const;

    //! depthmap factor (pixel_value / depthmap_factor = true_depth)
    double depthmap_factor_ = 1.0;

    // FW: LSD/LBD extractors
    feature::LineFeatureTracker *_line_extractor = nullptr;
    feature::LineFeatureTracker *_line_extractor_right = nullptr;

private:
    //! Check reset request of the system
    void check_reset_request();

    //! Pause the mapping module and the global optimization module
    void pause_other_threads() const;

    //! Resume the mapping module and the global optimization module
    void resume_other_threads() const;

    //! config
    const std::shared_ptr<config> cfg_;
    //! camera model
    camera::base* camera_ = nullptr;

    //! camera database
    data::camera_database* cam_db_ = nullptr;

    //! parameters for orb feature extraction
    feature::orb_params* orb_params_ = nullptr;

    //! orb_params database
    data::orb_params_database* orb_params_db_ = nullptr;

    //! map database
    data::map_database* map_db_ = nullptr;

    //! BoW vocabulary
    data::bow_vocabulary* bow_vocab_ = nullptr;

    //! BoW database
    data::bow_database* bow_db_ = nullptr;

    //! tracker
    tracking_module* tracker_ = nullptr;

    //! mapping module
    mapping_module* mapper_ = nullptr;
    //! mapping thread
    std::unique_ptr<std::thread> mapping_thread_ = nullptr;

    //! global optimization module
    global_optimization_module* global_optimizer_ = nullptr;
    //! global optimization thread
    std::unique_ptr<std::thread> global_optimization_thread_ = nullptr;

    // FW: planar mapping module
    Planar_Mapping_module* _planar_mapper = nullptr;
    // ORB extractors
    //! ORB extractor for left/monocular image
    feature::orb_extractor* extractor_left_ = nullptr;
    //! ORB extractor for right image
    feature::orb_extractor* extractor_right_ = nullptr;
    //! ORB extractor only when used in initializing
    feature::orb_extractor* ini_extractor_left_ = nullptr;

    //! marker detector
    marker_detector::base* marker_detector_ = nullptr;

    //! frame publisher
    std::shared_ptr<publish::frame_publisher> frame_publisher_ = nullptr;
    //! map publisher
    std::shared_ptr<publish::map_publisher> map_publisher_ = nullptr;

    //! map I/O
    std::shared_ptr<io::map_database_io_base> map_database_io_ = nullptr;

    //! system running status flag
    std::atomic<bool> system_is_running_{false};

    //! mutex for reset flag
    mutable std::mutex mtx_reset_;
    //! reset flag
    bool reset_is_requested_ = false;

    //! mutex for terminate flag
    mutable std::mutex mtx_terminate_;
    //! terminate flag
    bool terminate_is_requested_ = false;

    //! mutex for flags of enable/disable mapping module
    mutable std::mutex mtx_mapping_;

    //! mutex for flags of enable/disable loop detector
    mutable std::mutex mtx_loop_detector_;

    //-----------------------------------------
    // FW: a boolean variable indicates the system has segmentation mask as input, with corresponding RGB image
    bool _b_seg_or_not = false;

    // FW: a boolean variable indicates the system will use LSD/LBD
    bool _b_use_line_tracking = false;
    //! Temporary variables for visualization
    std::vector<cv::KeyPoint> keypts_;
};

} // namespace stella_vslam

#endif // STELLA_VSLAM_SYSTEM_H
