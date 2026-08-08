#include "stella_vslam/data/common.h"
#include "stella_vslam/data/frame.h"
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/data/marker.h"
#include "stella_vslam/data/map_database.h"
#include "stella_vslam/data/bow_database.h"
#include "stella_vslam/data/camera_database.h"
#include "stella_vslam/data/orb_params_database.h"
#include "stella_vslam/data/bow_vocabulary.h"
#include "stella_vslam/feature/orb_params.h"
#include "stella_vslam/util/converter.h"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

namespace stella_vslam {
namespace data {

// FW: from a frame
// plp: constructor for building from a frame
keyframe::keyframe(unsigned int id, const frame& frm)
    : id_(id), timestamp_(frm.timestamp_),
      camera_(frm.camera_), orb_params_(frm.orb_params_),
      frm_obs_(frm.frm_obs_), markers_2d_(frm.markers_2d_),
      bow_vec_(frm.bow_vec_), bow_feat_vec_(frm.bow_feat_vec_),
      // FW:
      // plp: for line features
      _keylsd(frm._keylsd), _lbd_descr(frm._lbd_descr.clone()),
      _keyline_functions(frm._keyline_functions), _num_keylines(frm._num_keylines),
      _depths_cooresponding_to_keylines(frm._depths_cooresponding_to_keylines),
      _stereo_x_right_cooresponding_to_keylines(frm._stereo_x_right_cooresponding_to_keylines),
      // FW:
      // plp: for stereo line features
      _keylsd_right(frm._keylsd_right), _lbd_descr_right(frm._lbd_descr_right),
      _keyline_functions_right(frm._keyline_functions_right), _good_matches_stereo(frm._good_matches_stereo),
      // FW:
      // plp: for LSD scale pyramid
      _num_scale_levels_lsd(frm.get_num_scale_levels_lsd()),
      _scale_factor_lsd   (frm.get_scale_factor_lsd()),
      _log_scale_factor_lsd(frm.get_log_scale_factor_lsd()),
      _scale_factors_lsd  (frm.get_scale_factors_lsd()),
      _inv_scale_factors_lsd(frm.get_inv_scale_factors_lsd()),
      _level_sigma_sq_lsd   (frm.get_level_sigma_sq_lsd()),
      _inv_level_sigma_sq_lsd(frm.get_inv_level_sigma_sq_lsd()),
      // FW:
      landmarks_(frm.get_landmarks()),
      // FW:
      // plp: for line features
      _landmarks_line(frm._landmarks_line)
{
    // set pose parameters (pose_wc_, trans_wc_) using frm.get_pose_cw()
    set_pose_cw(frm.get_pose_cw());
}

// FW: from map loading
// plp: constructor for building from map loading
keyframe::keyframe(const unsigned int id, const double timestamp,
                   const Mat44_t& pose_cw, camera::base* camera,
                   const feature::orb_params* orb_params, const frame_observation& frm_obs,
                   const bow_vector& bow_vec, const bow_feature_vector& bow_feat_vec)
    : id_(id),
      timestamp_(timestamp), camera_(camera),
      orb_params_(orb_params), frm_obs_(frm_obs),
      bow_vec_(bow_vec), bow_feat_vec_(bow_feat_vec),
      landmarks_(std::vector<std::shared_ptr<landmark>>(frm_obs_.num_keypts_, nullptr)) {
    // set pose parameters (pose_wc_, trans_wc_) using pose_cw_
    set_pose_cw(pose_cw);

    // The following process needs to take place:
    //   should set the pointers of landmarks_ using add_landmark()
    //   should set connections using graph_node->update_connections()
    //   should set spanning_parent_ using graph_node->set_spanning_parent()
    //   should set spanning_children_ using graph_node->add_spanning_child()
    //   should set loop_edges_ using graph_node->add_loop_edge()
}

// FW: from map loading: points + lines
// plp: constructor for building from map loading: points + lines
keyframe::keyframe(const unsigned int id, const double timestamp,
                   const Mat44_t& pose_cw, camera::base* camera,
                   const feature::orb_params* orb_params, const frame_observation& frm_obs,
                   const bow_vector& bow_vec, const bow_feature_vector& bow_feat_vec,
                   const unsigned int num_keylines, const std::vector<cv::line_descriptor::KeyLine>& keylines,
                   const std::vector<std::pair<float, float>>& stereo_x_right_keylines,
                   const std::vector<std::pair<float, float>>& depths_keylines,
                   const cv::Mat& lbd_descriptors,
                   const unsigned int num_scale_levels_lsd, const float scale_factor_lsd)
    : id_(id),
      timestamp_(timestamp), camera_(camera),
      orb_params_(orb_params), frm_obs_(frm_obs),
      bow_vec_(bow_vec), bow_feat_vec_(bow_feat_vec),
      landmarks_(std::vector<std::shared_ptr<landmark>>(frm_obs_.num_keypts_, nullptr)),
      // FW:
      _num_keylines(num_keylines), _keylsd(keylines),
      _stereo_x_right_cooresponding_to_keylines(stereo_x_right_keylines),
      _depths_cooresponding_to_keylines(depths_keylines),
      _lbd_descr(lbd_descriptors),
      // FW:
      _num_scale_levels_lsd(num_scale_levels_lsd), _scale_factor_lsd(scale_factor_lsd),
      // FW:
      _landmarks_line(std::vector<Line*>(num_keylines, nullptr)) {

    // set pose parameters (pose_wc_, trans_wc_) using pose_cw_
    set_pose_cw(pose_cw);

    // The following process needs to take place:
    //   should set the pointers of landmarks_ using add_landmark()
    //   should set connections using graph_node->update_connections()
    //   should set spanning_parent_ using graph_node->set_spanning_parent()
    //   should set spanning_children_ using graph_node->add_spanning_child()
    //   should set loop_edges_ using graph_node->add_loop_edge()

    // FW:
    initialize_lsd_scale_information();
}

keyframe::~keyframe() {
    SPDLOG_TRACE("keyframe::~keyframe: {}", id_);
}

std::shared_ptr<keyframe> keyframe::make_keyframe(unsigned int id, const frame& frm) {
    auto ptr = std::allocate_shared<keyframe>(Eigen::aligned_allocator<keyframe>(), id, frm);
    // covisibility graph node (connections is not assigned yet)
    ptr->graph_node_ = stella_vslam::make_unique<graph_node>(ptr);
    return ptr;
}

std::shared_ptr<keyframe> keyframe::make_keyframe(
    const unsigned int id, const double timestamp,
    const Mat44_t& pose_cw, camera::base* camera,
    const feature::orb_params* orb_params, const frame_observation& frm_obs,
    const bow_vector& bow_vec, const bow_feature_vector& bow_feat_vec) {
    auto ptr = std::allocate_shared<keyframe>(
        Eigen::aligned_allocator<keyframe>(),
        id, timestamp,
        pose_cw, camera, orb_params,
        frm_obs, bow_vec, bow_feat_vec);
    // covisibility graph node (connections is not assigned yet)
    ptr->graph_node_ = stella_vslam::make_unique<graph_node>(ptr);
    return ptr;
}

std::shared_ptr<keyframe> keyframe::from_stmt(sqlite3_stmt* stmt,
                                              camera_database* cam_db,
                                              orb_params_database* orb_params_db,
                                              bow_vocabulary* bow_vocab,
                                              unsigned int next_keyframe_id) {
    const char* p;
    int column_id = 0;
    auto id = sqlite3_column_int64(stmt, column_id);
    column_id++;
    // NOTE: src_frm_id is removed
    column_id++;
    auto timestamp = sqlite3_column_double(stmt, column_id);
    column_id++;
    p = reinterpret_cast<const char*>(sqlite3_column_blob(stmt, column_id));
    std::string camera_name(p, p + sqlite3_column_bytes(stmt, column_id));
    const auto camera = cam_db->get_camera(camera_name);
    assert(camera != nullptr);
    column_id++;
    p = reinterpret_cast<const char*>(sqlite3_column_blob(stmt, column_id));
    std::string orb_params_name(p, p + sqlite3_column_bytes(stmt, column_id));
    const auto orb_params = orb_params_db->get_orb_params(orb_params_name);
    assert(orb_params != nullptr);
    column_id++;
    Mat44_t pose_cw;
    p = reinterpret_cast<const char*>(sqlite3_column_blob(stmt, column_id));
    std::memcpy(pose_cw.data(), p, sqlite3_column_bytes(stmt, column_id));
    column_id++;
    unsigned int num_keypts = sqlite3_column_int64(stmt, column_id);
    column_id++;
    std::vector<cv::KeyPoint> undist_keypts(num_keypts);
    p = reinterpret_cast<const char*>(sqlite3_column_blob(stmt, column_id));
    std::memcpy(undist_keypts.data(), p, sqlite3_column_bytes(stmt, column_id));
    column_id++;
    std::vector<float> stereo_x_right;
    std::vector<float> depths;
    if (camera->setup_type_ != stella_vslam::camera::setup_type_t::Monocular) {
        stereo_x_right.resize(num_keypts);
        p = reinterpret_cast<const char*>(sqlite3_column_blob(stmt, column_id));
        std::memcpy(stereo_x_right.data(), p, sqlite3_column_bytes(stmt, column_id));
        column_id++;
        depths.resize(num_keypts);
        p = reinterpret_cast<const char*>(sqlite3_column_blob(stmt, column_id));
        std::memcpy(depths.data(), p, sqlite3_column_bytes(stmt, column_id));
        column_id++;
    }
    else {
        column_id += 2;
    }
    cv::Mat descriptors(num_keypts, 32, CV_8U);
    p = reinterpret_cast<const char*>(sqlite3_column_blob(stmt, column_id));
    std::memcpy(descriptors.data, p, sqlite3_column_bytes(stmt, column_id));
    column_id++;

    auto bearings = eigen_alloc_vector<Vec3_t>();
    camera->convert_keypoints_to_bearings(undist_keypts, bearings);
    assert(bearings.size() == num_keypts);

    // Construct a new object
    data::bow_vector bow_vec;
    data::bow_feature_vector bow_feat_vec;
    // Assign all the keypoints into grid
    std::vector<std::vector<std::vector<unsigned int>>> keypt_indices_in_cells;
    stella_vslam::data::assign_keypoints_to_grid(camera, undist_keypts, keypt_indices_in_cells);
    // Construct frame_observation
    frame_observation frm_obs{num_keypts, descriptors, undist_keypts, bearings, stereo_x_right, depths, keypt_indices_in_cells};
    // Compute BoW
    data::bow_vocabulary_util::compute_bow(bow_vocab, descriptors, bow_vec, bow_feat_vec);
    auto keyfrm = data::keyframe::make_keyframe(
        id + next_keyframe_id, timestamp, pose_cw, camera, orb_params,
        frm_obs, bow_vec, bow_feat_vec);
    return keyfrm;
}

nlohmann::json keyframe::to_json() const {
    // extract landmark IDs
    std::vector<int> landmark_ids(landmarks_.size(), -1);
    for (unsigned int i = 0; i < landmark_ids.size(); ++i) {
        if (landmarks_.at(i) && !landmarks_.at(i)->will_be_erased()) {
            landmark_ids.at(i) = landmarks_.at(i)->id_;
        }
    }

    // extract spanning tree parent
    const auto& spanning_parent = graph_node_->get_spanning_parent();

    // extract spanning tree children
    const auto spanning_children = graph_node_->get_spanning_children();
    std::vector<int> spanning_child_ids;
    spanning_child_ids.reserve(spanning_children.size());
    for (const auto& spanning_child : spanning_children) {
        spanning_child_ids.push_back(spanning_child->id_);
    }

    // extract loop edges
    const auto loop_edges = graph_node_->get_loop_edges();
    std::vector<int> loop_edge_ids;
    for (const auto& loop_edge : loop_edges) {
        loop_edge_ids.push_back(loop_edge->id_);
    }
    // plp: extract landmark_points or landmark_line IDs
    if (_num_keylines == 0) {
        return {{"ts", timestamp_},
                {"cam", camera_->name_},
                {"orb_params", orb_params_->name_},
                // camera pose
                {"rot_cw", convert_rotation_to_json(pose_cw_.block<3, 3>(0, 0))},
                {"trans_cw", convert_translation_to_json(pose_cw_.block<3, 1>(0, 3))},
                // features and observations
                {"n_keypts", frm_obs_.num_keypts_},
                {"undist_keypts", convert_keypoints_to_json(frm_obs_.undist_keypts_)},
                {"x_rights", frm_obs_.stereo_x_right_},
                {"depths", frm_obs_.depths_},
                {"descs", convert_descriptors_to_json(frm_obs_.descriptors_)},
                {"lm_ids", landmark_ids},
                // graph information
                {"span_parent", spanning_parent ? spanning_parent->id_ : -1},
                {"span_children", spanning_child_ids},
                {"loop_edges", loop_edge_ids}};
    }
    else
    {
        // FW: extract landmark_line IDs
        // plp: extract landmark_line IDs
        std::vector<int> landmark_line_ids(_landmarks_line.size(), -1);
        for (unsigned int i = 0; i < landmark_line_ids.size(); ++i)
        {
            if (_landmarks_line.at(i) && !_landmarks_line.at(i)->will_be_erased())
            {
                landmark_line_ids.at(i) = _landmarks_line.at(i)->_id;
            }
        }
        return {{"ts", timestamp_},
                {"cam", camera_->name_},
                {"orb_params", orb_params_->name_},
                // camera pose
                {"rot_cw", convert_rotation_to_json(pose_cw_.block<3, 3>(0, 0))},
                {"trans_cw", convert_translation_to_json(pose_cw_.block<3, 1>(0, 3))},
                // features and observations
                {"n_keypts", frm_obs_.num_keypts_},
                {"undist_keypts", convert_keypoints_to_json(frm_obs_.undist_keypts_)},
                {"x_rights", frm_obs_.stereo_x_right_},
                {"depths", frm_obs_.depths_},
                {"descs", convert_descriptors_to_json(frm_obs_.descriptors_)},
                {"lm_ids", landmark_ids},
                // graph information
                {"span_parent", spanning_parent ? spanning_parent->id_ : -1},
                {"span_children", spanning_child_ids},
                {"loop_edges", loop_edge_ids},
                
                // orb scale information
                // {"n_scale_levels", num_scale_levels_},
                // {"scale_factor", scale_factor_},

                // 3D lines
                {"n_keylines", _num_keylines},
                {"keylines", convert_keylines_to_json(_keylsd)},
                {"x_rights_keylines", _stereo_x_right_cooresponding_to_keylines},
                {"depths_keylines", _depths_cooresponding_to_keylines},
                {"descs_keylines", convert_lbd_descriptors_to_json(_lbd_descr)},
                {"lm_line_ids", landmark_line_ids},
                // LSD scale information
                {"n_scale_levels_lsd", _num_scale_levels_lsd},
                {"scale_factor_lsd", _scale_factor_lsd}};
    }
}

bool keyframe::bind_to_stmt(sqlite3* db, sqlite3_stmt* stmt) const {
    int ret = SQLITE_ERROR;
    int column_id = 1;
    ret = sqlite3_bind_int64(stmt, column_id++, id_);
    // NOTE: src_frm_id is removed
    column_id++;
    ret = sqlite3_bind_double(stmt, column_id++, timestamp_);
    if (ret == SQLITE_OK) {
        const auto& camera_name = camera_->name_;
        ret = sqlite3_bind_blob(stmt, column_id++, camera_name.c_str(), camera_name.size(), SQLITE_TRANSIENT);
    }
    if (ret == SQLITE_OK) {
        const auto& orb_params_name = orb_params_->name_;
        ret = sqlite3_bind_blob(stmt, column_id++, orb_params_name.c_str(), orb_params_name.size(), SQLITE_TRANSIENT);
    }
    if (ret == SQLITE_OK) {
        const Mat44_t pose_cw = get_pose_cw();
        ret = sqlite3_bind_blob(stmt, column_id++, pose_cw.data(), pose_cw.rows() * pose_cw.cols() * sizeof(decltype(pose_cw)::Scalar), SQLITE_TRANSIENT);
    }
    size_t num_keypts = 0;
    if (ret == SQLITE_OK) {
        num_keypts = frm_obs_.undist_keypts_.size();
        ret = sqlite3_bind_int64(stmt, column_id++, num_keypts);
    }
    if (ret == SQLITE_OK) {
        const auto& undist_keypts = frm_obs_.undist_keypts_;
        assert(undist_keypts.size() == num_keypts);
        ret = sqlite3_bind_blob(stmt, column_id++, undist_keypts.data(), undist_keypts.size() * sizeof(std::remove_reference<decltype(undist_keypts)>::type::value_type), SQLITE_TRANSIENT);
    }
    if (ret == SQLITE_OK) {
        const auto& stereo_x_right = frm_obs_.stereo_x_right_;
        ret = sqlite3_bind_blob(stmt, column_id++, stereo_x_right.data(), stereo_x_right.size() * sizeof(std::remove_reference<decltype(stereo_x_right)>::type::value_type), SQLITE_TRANSIENT);
    }
    if (ret == SQLITE_OK) {
        const auto& depths = frm_obs_.depths_;
        ret = sqlite3_bind_blob(stmt, column_id++, depths.data(), depths.size() * sizeof(std::remove_reference<decltype(depths)>::type::value_type), SQLITE_TRANSIENT);
    }
    if (ret == SQLITE_OK) {
        const auto& descriptors = frm_obs_.descriptors_;
        assert(descriptors.dims == 2);
        assert(descriptors.channels() == 1);
        assert(descriptors.cols == 32);
        assert(descriptors.rows > 0 && static_cast<size_t>(descriptors.rows) == num_keypts);
        assert(descriptors.elemSize() == 1);
        ret = sqlite3_bind_blob(stmt, column_id++, descriptors.data, descriptors.total() * descriptors.elemSize(), SQLITE_TRANSIENT);
    }
    if (ret != SQLITE_OK) {
        spdlog::error("SQLite error (bind): {}", sqlite3_errmsg(db));
    }
    return ret == SQLITE_OK;
}

void keyframe::set_pose_cw(const Mat44_t& pose_cw) {
    std::lock_guard<std::mutex> lock(mtx_pose_);
    pose_cw_ = pose_cw;

    const Mat33_t rot_cw = pose_cw_.block<3, 3>(0, 0);
    const Vec3_t trans_cw = pose_cw_.block<3, 1>(0, 3);
    const Mat33_t rot_wc = rot_cw.transpose();
    trans_wc_ = -rot_wc * trans_cw;

    pose_wc_ = Mat44_t::Identity();
    pose_wc_.block<3, 3>(0, 0) = rot_wc;
    pose_wc_.block<3, 1>(0, 3) = trans_wc_;
}

void keyframe::set_pose_cw(const g2o::SE3Quat& pose_cw) {
    set_pose_cw(util::converter::to_eigen_mat(pose_cw));
}

Mat44_t keyframe::get_pose_cw() const {
    std::lock_guard<std::mutex> lock(mtx_pose_);
    return pose_cw_;
}

Mat44_t keyframe::get_pose_wc() const {
    std::lock_guard<std::mutex> lock(mtx_pose_);
    return pose_wc_;
}

Vec3_t keyframe::get_trans_wc() const {
    std::lock_guard<std::mutex> lock(mtx_pose_);
    return trans_wc_;
}

Mat33_t keyframe::get_rot_cw() const {
    std::lock_guard<std::mutex> lock(mtx_pose_);
    return pose_cw_.block<3, 3>(0, 0);
}

Vec3_t keyframe::get_trans_cw() const {
    std::lock_guard<std::mutex> lock(mtx_pose_);
    return pose_cw_.block<3, 1>(0, 3);
}

void keyframe::set_img_rgb(const cv::Mat& img_rgb) {
    img_rgb.copyTo(_img_rgb);                  // ← 用你类里真实的成员名
}
cv::Mat keyframe::get_img_rgb() const {
    return _img_rgb;                           // 按值返回，符合已声明的原型
}

void keyframe::set_depth_map(const cv::Mat& depth_img) {
    depth_img.copyTo(_depth_img);
}
cv::Mat keyframe::get_depth_map() const {
    return _depth_img;
}

void keyframe::set_segmentation_mask(const cv::Mat& img_seg_mask) {
    img_seg_mask.copyTo(_img_seg_mask);
}
cv::Mat keyframe::get_segmentation_mask() const {
    return _img_seg_mask;
}

bool keyframe::bow_is_available() const {
    return !bow_vec_.empty() && !bow_feat_vec_.empty();
}

void keyframe::compute_bow(bow_vocabulary* bow_vocab) {
    bow_vocabulary_util::compute_bow(bow_vocab, frm_obs_.descriptors_, bow_vec_, bow_feat_vec_);
}

void keyframe::add_landmark(std::shared_ptr<landmark> lm, const unsigned int idx) {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    landmarks_.at(idx) = lm;
}
// FW:
// plp: add landmark line
void keyframe::add_landmark_line(Line* line, const unsigned int idx) {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    _landmarks_line.at(idx) = line;
}

void keyframe::erase_landmark_with_index(const unsigned int idx) {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    landmarks_.at(idx) = nullptr;
}

// FW:
// plp: erase landmark line with index
void keyframe::erase_landmark_line_with_index(const unsigned int idx)
{
    std::lock_guard<std::mutex> lock(mtx_observations_);
    _landmarks_line.at(idx) = nullptr;
}

void keyframe::erase_landmark(const std::shared_ptr<landmark>& lm) {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    int idx = lm->get_index_in_keyframe(shared_from_this());
    if (0 <= idx) {
        landmarks_.at(static_cast<unsigned int>(idx)) = nullptr;
    }
}

// FW:
// plp: erase landmark line
void keyframe::erase_landmark_line(Line* line)
{
    int idx = line->get_index_in_keyframe(this);
    if (0 <= idx)
    {
        _landmarks_line.at(static_cast<unsigned int>(idx)) = nullptr;
    }
}

void keyframe::replace_landmark(const std::shared_ptr<landmark>& lm, unsigned int idx) {
    landmarks_.at(idx) = lm;
}

// FW:
// plp: replace landmark line
void keyframe::replace_landmark_line(Line* line, const unsigned int idx)
{
    _landmarks_line.at(idx) = line;
}


// FW:
// plp: get landmarks line
std::vector<Line*> keyframe::get_landmarks_line() const
{
    std::lock_guard<std::mutex> lock(mtx_observations_);
    return _landmarks_line;
}

void keyframe::update_landmarks() {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    for (unsigned int idx = 0; idx < landmarks_.size(); ++idx) {
        auto lm = landmarks_.at(idx);
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }

        // update connection
        lm->add_observation(shared_from_this(), idx);
        // update geometry
        lm->update_mean_normal_and_obs_scale_variance();
        lm->compute_descriptor();
    }
}

std::vector<std::shared_ptr<landmark>> keyframe::get_landmarks() const {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    return landmarks_;
}

std::set<std::shared_ptr<landmark>> keyframe::get_valid_landmarks() const {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    std::set<std::shared_ptr<landmark>> valid_landmarks;

    for (const auto& lm : landmarks_) {
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }

        valid_landmarks.insert(lm);
    }

    return valid_landmarks;
}

// FW:
// plp: get valid landmarks line
std::set<Line*> keyframe::get_valid_landmarks_line() const
{
    std::lock_guard<std::mutex> lock(mtx_observations_);
    std::set<Line*> valid_landmarks;

    for (const auto lm : _landmarks_line)
    {
        if (!lm)
        {
            continue;
        }
        if (lm->will_be_erased())
        {
            continue;
        }
        valid_landmarks.insert(lm);
    }
    return valid_landmarks;
}

unsigned int keyframe::get_num_tracked_landmarks(const unsigned int min_num_obs_thr) const {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    unsigned int num_tracked_lms = 0;

    if (0 < min_num_obs_thr) {
        for (const auto& lm : landmarks_) {
            if (!lm) {
                continue;
            }
            if (lm->will_be_erased()) {
                continue;
            }

            if (min_num_obs_thr <= lm->num_observations()) {
                ++num_tracked_lms;
            }
        }
    }
    else {
        for (const auto& lm : landmarks_) {
            if (!lm) {
                continue;
            }
            if (lm->will_be_erased()) {
                continue;
            }

            ++num_tracked_lms;
        }
    }

    return num_tracked_lms;
}

// FW:
// plp: get number of tracked landmarks line
unsigned int keyframe::get_num_tracked_landmarks_line(const unsigned int min_num_obs_thr) const
{
    std::lock_guard<std::mutex> lock(mtx_observations_);
    unsigned int num_tracked_lms = 0;

    if (0 < min_num_obs_thr)
    {
        for (const auto lm : _landmarks_line)
        {
            if (!lm)
            {
                continue;
            }
            if (lm->will_be_erased())
            {
                continue;
            }

            if (min_num_obs_thr <= lm->num_observations())
            {
                ++num_tracked_lms;
            }
        }
    }
    else
    {
        for (const auto lm : _landmarks_line)
        {
            if (!lm)
            {
                continue;
            }
            if (lm->will_be_erased())
            {
                continue;
            }

            ++num_tracked_lms;
        }
    }

    return num_tracked_lms;
}

std::shared_ptr<landmark>& keyframe::get_landmark(const unsigned int idx) {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    return landmarks_.at(idx);
}

std::vector<unsigned int> keyframe::get_keypoints_in_cell(const float ref_x, const float ref_y, const float margin,
                                                          const int min_level, const int max_level) const {
    return data::get_keypoints_in_cell(camera_, frm_obs_, ref_x, ref_y, margin, min_level, max_level);
}

// FW:
// plp: get landmark line
Line* keyframe::get_landmark_line(const unsigned int idx) const
{
    std::lock_guard<std::mutex> lock(mtx_observations_);
    return _landmarks_line.at(idx);
}

// FW: same from frame.cc
// plp: get keylines in cell same from frame.cc
std::vector<unsigned int> keyframe::get_keylines_in_cell(const float ref_x1, const float ref_y1,
                                                            const float ref_x2, const float ref_y2,
                                                            const float margin,
                                                            const int min_level, const int max_level) const
{
    return data::get_keylines_in_cell(_keylsd, ref_x1, ref_y1, ref_x2, ref_y2, margin, min_level, max_level);
}
// FW: used for triangulation (RGB-D/Stereo)
// plp: triangulate stereo for line
Vec6_t keyframe::triangulate_stereo_for_line(const unsigned int idx) const
{
    assert(camera_->setup_type_ != camera::setup_type_t::Monocular);

    auto camera = static_cast<camera::perspective*>(camera_);

    // generate 3D lines using depth
    if (camera_->setup_type_ == camera::setup_type_t::RGBD)
    {
        const float depth_sp = _depths_cooresponding_to_keylines.at(idx).first;
        const float depth_ep = _depths_cooresponding_to_keylines.at(idx).second;

        if (0.0 < depth_sp && 0.0 < depth_ep)
        {
            const float x_sp = _keylsd.at(idx).getStartPoint().x;
            const float y_sp = _keylsd.at(idx).getStartPoint().y;
            const float unproj_x_sp = (x_sp - camera->cx_) * depth_sp * camera->fx_inv_;
            const float unproj_y_sp = (y_sp - camera->cy_) * depth_sp * camera->fy_inv_;

            const float x_ep = _keylsd.at(idx).getEndPoint().x;
            const float y_ep = _keylsd.at(idx).getEndPoint().y;
            const float unproj_x_ep = (x_ep - camera->cx_) * depth_ep * camera->fx_inv_;
            const float unproj_y_ep = (y_ep - camera->cy_) * depth_ep * camera->fy_inv_;

            const Vec3_t pos_c_sp{unproj_x_sp, unproj_y_sp, depth_sp};
            const Vec3_t pos_c_ep{unproj_x_ep, unproj_y_ep, depth_ep};

            // Convert from camera coordinates to world coordinates
            {
                std::lock_guard<std::mutex> lock(mtx_pose_);
                Vec3_t pos_w_sp = pose_wc_.block<3, 3>(0, 0) * pos_c_sp + pose_wc_.block<3, 1>(0, 3);
                Vec3_t pos_w_ep = pose_wc_.block<3, 3>(0, 0) * pos_c_ep + pose_wc_.block<3, 1>(0, 3);

                Vec6_t pos_w_line;
                pos_w_line << pos_w_sp(0), pos_w_sp(1), pos_w_sp(2), pos_w_ep(0), pos_w_ep(1), pos_w_ep(2);

                return pos_w_line;
            }
        }
        else
        {
            return Vec6_t::Zero();
        }
    }

    // triangulate 3D lins using stereo image pair (endpoints found by trimming)
    if (camera_->setup_type_ == camera::setup_type_t::Stereo)
    {
        if (!_good_matches_stereo.count(idx))
        {
            return Vec6_t::Zero();
        }

        const int queryIdx = _good_matches_stereo.at(idx);

        cv::line_descriptor::KeyLine keyline1 = _keylsd[idx];
        cv::line_descriptor::KeyLine keyline2 = _keylsd_right[queryIdx];

        // the two projection matrix of the stereo image pair, after rectification
        Mat34_t P1, P2;
        P1 << camera->fx_, 0, camera->cx_, 0,
            0, camera->fy_, camera->cy_, 0,
            0, 0, 1.0, 0;

        P2 << camera->fx_, 0, camera->cx_, -camera_->focal_x_baseline_,
            0, camera->fy_, camera->cy_, 0,
            0, 0, 1.0, 0;

        // construct two planes
        Vec3_t xs_1{keyline1.getStartPoint().x, keyline1.getStartPoint().y, 1.0};
        Vec3_t xe_1{keyline1.getEndPoint().x, keyline1.getEndPoint().y, 1.0};
        Vec3_t line_1 = xs_1.cross(xe_1);
        Vec4_t plane_1 = line_1.transpose() * P1;

        Vec3_t xs_2{keyline2.getStartPoint().x, keyline2.getStartPoint().y, 1.0};
        Vec3_t xe_2{keyline2.getEndPoint().x, keyline2.getEndPoint().y, 1.0};
        Vec3_t line_2 = xs_2.cross(xe_2);
        Vec4_t plane_2 = line_2.transpose() * P2;

        // calculate dual Pluecker matrix via two plane intersection
        Mat44_t L_star = plane_1 * plane_2.transpose() - plane_2 * plane_1.transpose();

        // extract Pluecker coordinates of the 3D line (infinite line representation)
        Mat33_t d_skew = L_star.block<3, 3>(0, 0);
        Vec3_t d;
        d << d_skew(2, 1), d_skew(0, 2), d_skew(1, 0); // the direction vector of the line
        Vec3_t m = L_star.block<3, 1>(0, 3);           // the moment vector of the line

        Vec6_t plucker_coord;
        plucker_coord << m(0), m(1), m(2), d(0), d(1), d(2);

        // endpoints trimming (using keyframe 1)
        Mat66_t transformation_line_cw = Eigen::Matrix<double, 6, 6>::Zero();
        transformation_line_cw.block<3, 3>(0, 0) = Mat33_t::Identity();
        transformation_line_cw.block<3, 3>(3, 3) = Mat33_t::Identity();
        transformation_line_cw.block<3, 3>(0, 3) = Mat33_t::Zero();

        Mat33_t _K;
        _K << camera->fy_, 0.0, 0.0,
            0.0, camera->fx_, 0.0,
            -camera->fy_ * camera->cx_, -camera->fx_ * camera->cy_, camera->fx_ * camera->fy_;

        Vec3_t reproj_line_function;
        reproj_line_function = _K * (transformation_line_cw * plucker_coord).block<3, 1>(0, 0);

        double l1 = reproj_line_function(0);
        double l2 = reproj_line_function(1);
        double l3 = reproj_line_function(2);

        // calculate closet point on the re-projected line
        auto sp = keyline1.getStartPoint();
        auto ep = keyline1.getEndPoint();
        double x_sp_closet = -(sp.y - (l2 / l1) * sp.x + (l3 / l2)) * ((l1 * l2) / (l1 * l1 + l2 * l2));
        double y_sp_closet = -(l1 / l2) * x_sp_closet - (l3 / l2);

        double x_ep_closet = -(ep.y - (l2 / l1) * ep.x + (l3 / l2)) * ((l1 * l2) / (l1 * l1 + l2 * l2));
        double y_ep_closet = -(l1 / l2) * x_ep_closet - (l3 / l2);

        // calculate another point
        double x_0sp = 0;
        double y_0sp = sp.y - (l2 / l1) * sp.x;

        double x_0ep = 0;
        double y_0ep = ep.y - (l2 / l1) * ep.x;

        // calculate 3D plane (using keyframe 1)
        Vec3_t point2d_sp_closet{x_sp_closet, y_sp_closet, 1.0};
        Vec3_t point2d_0sp{x_0sp, y_0sp, 1.0};
        Vec3_t line_temp_sp = point2d_sp_closet.cross(point2d_0sp);
        Vec4_t plane3d_temp_sp = P1.transpose() * line_temp_sp;

        Vec3_t point2d_ep_closet{x_ep_closet, y_ep_closet, 1.0};
        Vec3_t point2d_0ep{x_0ep, y_0ep, 1.0};
        Vec3_t line_temp_ep = point2d_ep_closet.cross(point2d_0ep);
        Vec4_t plane3d_temp_ep = P1.transpose() * line_temp_ep;

        // calculate intersection of the 3D plane and 3d line
        Mat44_t line3d_pluecker_matrix = Eigen::Matrix<double, 4, 4>::Zero();
        line3d_pluecker_matrix.block<3, 3>(0, 0) = g2o::skew(m);
        line3d_pluecker_matrix.block<3, 1>(0, 3) = d;
        line3d_pluecker_matrix.block<1, 3>(3, 0) = -d.transpose();

        Vec4_t intersect_endpoint_sp, intersect_endpoint_ep;
        intersect_endpoint_sp = line3d_pluecker_matrix * plane3d_temp_sp;
        intersect_endpoint_ep = line3d_pluecker_matrix * plane3d_temp_ep;

        Vec3_t sp_c_3D, ep_c_3D;
        sp_c_3D << intersect_endpoint_sp(0) / intersect_endpoint_sp(3),
            intersect_endpoint_sp(1) / intersect_endpoint_sp(3),
            intersect_endpoint_sp(2) / intersect_endpoint_sp(3);

        ep_c_3D << intersect_endpoint_ep(0) / intersect_endpoint_ep(3),
            intersect_endpoint_ep(1) / intersect_endpoint_ep(3),
            intersect_endpoint_ep(2) / intersect_endpoint_ep(3);

        // Convert from camera coordinates to world coordinates
        {
            std::lock_guard<std::mutex> lock(mtx_pose_);
            Vec3_t pos_w_sp = pose_wc_.block<3, 3>(0, 0) * sp_c_3D + pose_wc_.block<3, 1>(0, 3);
            Vec3_t pos_w_ep = pose_wc_.block<3, 3>(0, 0) * ep_c_3D + pose_wc_.block<3, 1>(0, 3);

            Vec6_t pos_w_line;
            pos_w_line << pos_w_sp(0), pos_w_sp(1), pos_w_sp(2), pos_w_ep(0), pos_w_ep(1), pos_w_ep(2);

            if (0 < pos_w_sp(2) && 0 < pos_w_ep(2))
            {
                return pos_w_line;
            }
            else
            {
                return Vec6_t::Zero();
            }
        }
    }

    return Vec6_t::Zero();
}


Vec3_t keyframe::triangulate_stereo(const unsigned int idx) const {
    Mat44_t pose_wc;
    {
        std::lock_guard<std::mutex> lock(mtx_pose_);
        pose_wc = pose_wc_;
    }
    return data::triangulate_stereo(camera_, pose_wc.block<3, 3>(0, 0), pose_wc.block<3, 1>(0, 3), frm_obs_, idx);
}

float keyframe::compute_median_depth(const bool abs) const {
    std::vector<std::shared_ptr<landmark>> landmarks;
    Mat44_t pose_cw;
    {
        std::lock_guard<std::mutex> lock1(mtx_observations_);
        std::lock_guard<std::mutex> lock2(mtx_pose_);
        landmarks = landmarks_;
        pose_cw = pose_cw_;
    }

    std::vector<float> depths;
    depths.reserve(frm_obs_.num_keypts_);
    const Vec3_t rot_cw_z_row = pose_cw.block<1, 3>(2, 0);
    const float trans_cw_z = pose_cw(2, 3);

    for (const auto& lm : landmarks) {
        if (!lm) {
            continue;
        }
        const Vec3_t pos_w = lm->get_pos_in_world();
        // transfrom the landmark from world coordinates to current (keyframe) camera coordinates, and aggregate all the z value
        // z_c = (R31*X + R32*Y + R33*Z) + t_z
        const auto pos_c_z = rot_cw_z_row.dot(pos_w) + trans_cw_z;
        depths.push_back(abs ? std::abs(pos_c_z) : pos_c_z);
    }

    std::sort(depths.begin(), depths.end());

    return depths.at((depths.size() - 1) / 2);
}

bool keyframe::depth_is_available() const {
    return camera_->setup_type_ != camera::setup_type_t::Monocular;
}

void keyframe::add_marker(const std::shared_ptr<marker>& mkr) {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    markers_[mkr->id_] = mkr;
}

std::vector<std::shared_ptr<marker>> keyframe::get_markers() const {
    std::lock_guard<std::mutex> lock(mtx_observations_);
    std::vector<std::shared_ptr<marker>> markers;
    markers.reserve(markers_.size());
    for (const auto& id_marker : markers_) {
        markers.push_back(id_marker.second);
    }
    return markers;
}

void keyframe::set_not_to_be_erased() {
    cannot_be_erased_ = true;
}

void keyframe::set_to_be_erased() {
    if (!graph_node_->has_loop_edge()) {
        cannot_be_erased_ = false;
    }
}

void keyframe::prepare_for_erasing(map_database* map_db, bow_database* bow_db) {
    if (graph_node_->is_spanning_root()) {
        spdlog::warn("cannot erase the root node: {}", id_);
        return;
    }

    // cannot erase if the frag is raised
    if (cannot_be_erased_) {
        return;
    }

    // 1. raise the flag which indicates it has been erased

    SPDLOG_TRACE("keyframe::prepare_for_erasing {}", id_);
    will_be_erased_ = true;

    // 2. remove associations between keypoints and landmarks

    {
        std::lock_guard<std::mutex> lock(mtx_observations_);
        for (const auto& lm : landmarks_) {
            if (!lm) {
                continue;
            }
            if (lm->will_be_erased()) {
                continue;
            }
            lm->erase_observation(map_db, shared_from_this());
            if (!lm->will_be_erased()) {
                lm->compute_descriptor();
                lm->update_mean_normal_and_obs_scale_variance();
            }
        }
    }
    // FW: also remove the associations between keylines and 3D lines
    // plp: remove associations between keylines and 3D lines
    for (const auto lm_line : _landmarks_line) {
        if (!lm_line)
        {
            continue;
        }
        // lm_line->erase_observation(map_db, shared_from_this());
        lm_line->erase_observation(this);
    }

    // 3. recover covisibility graph and spanning tree

    // remove covisibility information
    graph_node_->erase_all_connections();
    // recover spanning tree
    graph_node_->recover_spanning_connections();

    // 3. update frame statistics

    map_db->replace_reference_keyframe(shared_from_this(), graph_node_->get_spanning_parent());

    // 4. remove myself from the databased

    map_db->erase_keyframe(shared_from_this());
    bow_db->erase_keyframe(shared_from_this());
}

bool keyframe::will_be_erased() {
    return will_be_erased_;
}

// FW:
// plp: initialize_lsd_scale_information
void keyframe::initialize_lsd_scale_information()
{
    // calculate scale_factors at each level of image pyramid
    std::vector<float> scale_factors(_num_scale_levels_lsd, 1.0);
    if (_num_scale_levels_lsd > 1)
    {
        for (unsigned int level = 1; level < _num_scale_levels_lsd; ++level)
        {
            scale_factors.at(level) = _scale_factor_lsd * scale_factors.at(level - 1);
        }
        _scale_factors_lsd = scale_factors;
    }
    else
    {
        _scale_factors_lsd = scale_factors;
    }

    // calculate inv_scale_factors
    std::vector<float> inv_scale_factors(_num_scale_levels_lsd, 1.0);
    if (_num_scale_levels_lsd > 1)
    {
        for (unsigned int level = 1; level < _num_scale_levels_lsd; ++level)
        {
            inv_scale_factors.at(level) = (1.0f / _scale_factor_lsd) * inv_scale_factors.at(level - 1);
        }
        _inv_scale_factors_lsd = inv_scale_factors;
    }
    else
    {
        _inv_scale_factors_lsd = inv_scale_factors;
    }

    // calculate level_sigma_sq
    std::vector<float> level_sigma_sq(_num_scale_levels_lsd, 1.0);
    float scale_factor_at_level = 1.0;
    if (_num_scale_levels_lsd > 1)
    {
        for (unsigned int level = 1; level < _num_scale_levels_lsd; ++level)
        {
            scale_factor_at_level = _scale_factor_lsd * scale_factor_at_level;
            level_sigma_sq.at(level) = scale_factor_at_level * scale_factor_at_level;
        }
        _level_sigma_sq_lsd = level_sigma_sq;
    }
    else
    {
        _level_sigma_sq_lsd = level_sigma_sq;
    }

    // calculate inv_level_sigma_sq
    std::vector<float> inv_level_sigma_sq(_num_scale_levels_lsd, 1.0);
    scale_factor_at_level = 1.0;
    if (_num_scale_levels_lsd > 1)
    {
        for (unsigned int level = 1; level < _num_scale_levels_lsd; ++level)
        {
            scale_factor_at_level = _scale_factor_lsd * scale_factor_at_level;
            inv_level_sigma_sq.at(level) = 1.0f / (scale_factor_at_level * scale_factor_at_level);
        }
        _inv_level_sigma_sq_lsd = inv_level_sigma_sq;
    }
    else
    {
        _inv_level_sigma_sq_lsd = inv_level_sigma_sq;
    }
}


} // namespace data
} // namespace stella_vslam
