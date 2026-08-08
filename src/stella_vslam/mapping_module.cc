#include "stella_vslam/type.h"
#include "stella_vslam/mapping_module.h"
#include "stella_vslam/tracking_module.h"
#include "stella_vslam/global_optimization_module.h"
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/data/map_database.h"
#include "stella_vslam/match/fuse.h"
#include "stella_vslam/match/robust.h"
#include "stella_vslam/module/two_view_triangulator.h"
// plp: include two_view_triangulator_line
#include "stella_vslam/module/two_view_triangulator_line.h"
#include "stella_vslam/solve/essential_solver.h"

#include <system_error>

#include "stella_vslam/camera/perspective.h"
#include <Eigen/SVD>

#include <unordered_set>
#include "stella_vslam/optimize/local_bundle_adjuster_factory.h"

#include <thread>
#include <fstream>
#include <string>
#include <sstream>

#include <spdlog/spdlog.h>
// FW:
// plp: include Plane planar_mapping_module
#include "stella_vslam/planar_mapping_module.h"
namespace stella_vslam {

// plp: mapping_module with line and plane
mapping_module::mapping_module(const YAML::Node& yaml_node, data::map_database* map_db, data::bow_database* bow_db, data::bow_vocabulary* bow_vocab)
    : local_map_cleaner_(new module::local_map_cleaner(yaml_node, map_db, bow_db)),
      map_db_(map_db), bow_db_(bow_db), bow_vocab_(bow_vocab),
      local_bundle_adjuster_(optimize::local_bundle_adjuster_factory::create(yaml_node)),
      _local_bundle_adjuster_extended_plane(new optimize::local_bundle_adjuster_extended_plane(map_db_)), // FW: TODO: not initialize if no planar mapping
      _local_bundle_adjuster_extended_line(new optimize::local_bundle_adjuster_extended_line(map_db_)),   // FW: TODO: not initialize if no line tracking
      enable_interruption_of_landmark_generation_(yaml_node["enable_interruption_of_landmark_generation"].as<bool>(true)),
      enable_interruption_before_local_BA_(yaml_node["enable_interruption_before_local_BA"].as<bool>(true)),
      num_covisibilities_for_landmark_generation_(yaml_node["num_covisibilities_for_landmark_generation"].as<unsigned int>(10)),
      num_covisibilities_for_landmark_fusion_(yaml_node["num_covisibilities_for_landmark_fusion"].as<unsigned int>(10)) {
    spdlog::debug("CONSTRUCT: mapping_module");
    // FW: pass the boolean variable to map_cleaner
    // plp: pass the boolean variable to map_cleaner
    if (map_db_->_b_use_line_tracking) {
        local_map_cleaner_->_b_use_line_tracking = true;
    }
    spdlog::debug("load mapping parameters");

    spdlog::debug("load monocular mappping parameters");
    if (yaml_node["baseline_dist_thr"]) {
        if (yaml_node["baseline_dist_thr_ratio"]) {
            throw std::runtime_error("Do not set both baseline_dist_thr_ratio and baseline_dist_thr.");
        }
        baseline_dist_thr_ = yaml_node["baseline_dist_thr"].as<double>(1.0);
        use_baseline_dist_thr_ratio_ = false;
        spdlog::debug("Use baseline_dist_thr: {}", baseline_dist_thr_);
    }
    else {
        baseline_dist_thr_ratio_ = yaml_node["baseline_dist_thr_ratio"].as<double>(0.02);
        use_baseline_dist_thr_ratio_ = true;
        spdlog::debug("Use baseline_dist_thr_ratio: {}", baseline_dist_thr_ratio_);
    }
}

mapping_module::~mapping_module() {
    spdlog::debug("DESTRUCT: mapping_module");
}

void mapping_module::set_tracking_module(tracking_module* tracker) {
    tracker_ = tracker;
}

void mapping_module::set_global_optimization_module(global_optimization_module* global_optimizer) {
    global_optimizer_ = global_optimizer;
}

void mapping_module::set_planar_mapping_module(Planar_Mapping_module* planar_mapper) {
    _planar_mapper = planar_mapper;
}

void mapping_module::run() {
    spdlog::info("start mapping module");

    is_terminated_ = false;
    set_is_idle(true);

    while (true) {
        // waiting time for the other threads
        std::this_thread::sleep_for(std::chrono::milliseconds(5));

        // check if termination is requested
        if (terminate_is_requested()) {
            // terminate and break
            SPDLOG_TRACE("mapping_module: terminate");
            terminate();
            break;
        }

        // check if reset is requested
        if (reset_is_requested()) {
            // reset and continue
            reset();
            set_is_idle(true);
            continue;
        }

        // check if pause is requested and not prevented
        if (pause_is_requested()) {
            SPDLOG_TRACE("mapping_module: tracker_->is_stopped_keyframe_insertion");
            auto future_stop_keyframe_insertion = tracker_->async_stop_keyframe_insertion();
            future_stop_keyframe_insertion.get();
            if (!keyframe_is_queued()) {
                set_is_idle(true);
                pause();
                SPDLOG_TRACE("mapping_module: waiting");
                // check if termination or reset is requested during pause
                while (is_paused() && !terminate_is_requested() && !reset_is_requested()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(3));
                }
                auto future_start_keyframe_insertion = tracker_->async_start_keyframe_insertion();
                future_start_keyframe_insertion.get();
                SPDLOG_TRACE("mapping_module: resume");
            }
        }

        // if the queue is empty, the following process is not needed
        if (!keyframe_is_queued()) {
            set_is_idle(true);
            continue;
        }

        set_is_idle(false);
        // create and extend the map with the new keyframe
        mapping_with_new_keyframe();
        // send the new keyframe to the global optimization module
        if (!cur_keyfrm_->graph_node_->is_spanning_root()) {
            global_optimizer_->queue_keyframe(cur_keyfrm_);
        }
    }

    spdlog::info("terminate mapping module");
}

void mapping_module::queue_keyframe(const std::shared_ptr<data::keyframe>& keyfrm) {
    std::lock_guard<std::mutex> lock(mtx_keyfrm_queue_);
    keyfrms_queue_.push_back(keyfrm);
    abort_local_BA_ = true;
}

unsigned int mapping_module::get_num_queued_keyframes() const {
    std::lock_guard<std::mutex> lock(mtx_keyfrm_queue_);
    return keyfrms_queue_.size();
}

bool mapping_module::keyframe_is_queued() const {
    std::lock_guard<std::mutex> lock(mtx_keyfrm_queue_);
    return !keyfrms_queue_.empty();
}

bool mapping_module::is_idle() const {
    return is_idle_;
}

void mapping_module::set_is_idle(const bool is_idle) {
    is_idle_ = is_idle;

#ifdef DETERMINISTIC
    // alert the tracker that it can carry on
    if (is_idle_)
        processing_cv_.notify_one();
#endif
}

bool mapping_module::is_skipping_localBA() const {
    auto queued_keyframes = get_num_queued_keyframes();
    return queued_keyframes >= queue_threshold_;
}

void mapping_module::abort_local_BA() {
    abort_local_BA_ = true;
}

namespace {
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
} // namespace

void mapping_module::mapping_with_new_keyframe() {
    // dequeue
    {
        std::lock_guard<std::mutex> lock(mtx_keyfrm_queue_);
        // dequeue -> cur_keyfrm_
        cur_keyfrm_ = keyfrms_queue_.front();
        keyfrms_queue_.pop_front();
    }
    const auto tracking_state = tracker_ ? tracker_->get_tracking_state() : tracker_state_t::Initializing;
    const int thread_count = get_current_thread_count();
    spdlog::info("mapping_with_new_keyframe: dequeued keyframe id={} (use_line_tracking={}, tracking_state={}, thread_count={})",
                 cur_keyfrm_ ? static_cast<int>(cur_keyfrm_->id_) : -1,
                 map_db_ && map_db_->_b_use_line_tracking,
                 static_cast<int>(tracking_state),
                 thread_count);
    if (tracking_state != tracker_state_t::Tracking) {
        spdlog::warn("mapping_with_new_keyframe: tracker state {} (not Tracking) when processing keyframe {}", static_cast<int>(tracking_state),
                     cur_keyfrm_ ? static_cast<int>(cur_keyfrm_->id_) : -1);
    }

    // store the new keyframe to the database
    // FW: -> compute BOW of cur_keyfrm
    //     -> update graph (check if associate landmark is linked to this keyframe)
    //     -> for the lm which is observed in the keyframe but not linked, add observation and update normal&depth and calculate descriptor
    //     -> add this keyframe into the map_db
    // FW: same procedure for 3D line landmark
    // plp:-> compute BOW of cur_keyfrm
    //     -> update graph (check if associate landmark is linked to this keyframe)
    //     -> for the lm which is observed in the keyframe but not linked, add observation and update normal&depth and calculate descriptor
    //     -> add this keyframe into the map_db
    // plp: same procedure for 3D line landmark
    store_new_keyframe();

    // remove invalid landmarks
    local_map_cleaner_->remove_invalid_landmarks(cur_keyfrm_->id_);

    // FW: MapLines Culling
    // plp: MapLines Culling
    if (map_db_->_b_use_line_tracking) {
        local_map_cleaner_->remove_redundant_landmarks_line(cur_keyfrm_->id_);
    }

    // triangulate new landmarks between the current keyframe and each of the covisibilities
    // FW: similarly, try to match 2D line segments cross keyframes and triangulate 3D Line
    // plp: similarly, try to match 2D line segments cross keyframes and triangulate 3D Line
    std::atomic<bool> abort_create_new_landmarks{false};
    if (!enable_interruption_of_landmark_generation_) {
        create_new_landmarks(abort_create_new_landmarks);
    }
    else {
        auto future_create_new_landmark = std::async(std::launch::async,
                                                     [this, &abort_create_new_landmarks]() {
                                                         create_new_landmarks(abort_create_new_landmarks);
                                                     });
        while (future_create_new_landmark.wait_for(std::chrono::milliseconds(1)) == std::future_status::timeout) {
            if (keyframe_is_queued()) {
                abort_create_new_landmarks = true;
            }
        }
    }

    SPDLOG_TRACE("mapping_module: update_new_keyframe (current keyframe is {})", cur_keyfrm_->id_);


    // detect and resolve the duplication of the landmarks observed in the current frame
    // FW: similar procedure for 3D lines
    // plp: similar procedure for 3D lines
    update_new_keyframe();

    if (enable_interruption_before_local_BA_ && (keyframe_is_queued() || pause_is_requested())) {
        return;
    }
    SPDLOG_TRACE("mapping_module: local bundle adjustment (current keyframe is {})", cur_keyfrm_->id_);

    // FW: detect new plane
    // plp: detect new plane
    if (map_db_->_b_seg_or_not) {
        if (_planar_mapper->process_new_kf(cur_keyfrm_)) {
            _planar_mapper->refinement();
        }
    }

    // local BA after a new keyframe is added
    abort_local_BA_ = false;
    const bool tracking_is_good = (tracking_state == tracker_state_t::Tracking);
    if (!tracking_is_good) {
        spdlog::warn("mapping_with_new_keyframe: skip local BA because tracker is not in Tracking state (state={})",
                     static_cast<int>(tracking_state));
    }

    if (tracking_is_good && 2 < map_db_->get_num_keyframes()) {
        if (is_skipping_localBA()) {
            spdlog::debug("Skipped localBA due to insufficient performance");
        }
        else {
            bool line_ba_attempted = false;
            bool line_ba_succeeded = false;
            if (map_db_->_b_use_line_tracking && optimize::local_bundle_adjuster_extended_line::is_enabled()) { // FW: local BA using lines
                if (!optimize::local_bundle_adjuster_extended_line::is_enabled()) {
                    spdlog::warn("mapping_with_new_keyframe: extended local BA disabled after previous failure; skipping for keyframe {}",
                                 cur_keyfrm_ ? static_cast<int>(cur_keyfrm_->id_) : -1);
                    abort_local_BA_ = true;
                }
                else {
                // plp: local BA using lines
                spdlog::info("mapping_with_new_keyframe: invoking extended local BA (keyframe={}, abort_flag_ptr={}, abort_flag_value={})",
                             cur_keyfrm_ ? static_cast<int>(cur_keyfrm_->id_) : -1,
                             static_cast<const void*>(&abort_local_BA_),
                             abort_local_BA_);
                line_ba_attempted = true;
                try {
                    _local_bundle_adjuster_extended_line->optimize(map_db_, cur_keyfrm_, &abort_local_BA_);
                    abort_local_BA_ = false; // reset for fallback
                }
                catch (const std::system_error& e) {
                    spdlog::error("mapping_with_new_keyframe: extended local BA threw std::system_error (code={} message={})",
                                  e.code().value(), e.what());
                    abort_local_BA_ = true;
                }
                catch (const std::exception& e) {
                    spdlog::error("mapping_with_new_keyframe: extended local BA threw exception: {}", e.what());
                    abort_local_BA_ = true;
                }
                catch (...) {
                    spdlog::error("mapping_with_new_keyframe: extended local BA threw unknown exception");
                    abort_local_BA_ = true;
                }
                line_ba_succeeded = !abort_local_BA_ && optimize::local_bundle_adjuster_extended_line::is_enabled();
                if (abort_local_BA_) {
                    if (!optimize::local_bundle_adjuster_extended_line::is_enabled()) {
                        spdlog::warn("mapping_with_new_keyframe: extended local BA aborted due to previous failure (keyframe={})",
                                     cur_keyfrm_ ? static_cast<int>(cur_keyfrm_->id_) : -1);
                    }
                    else {
                        spdlog::debug("mapping_with_new_keyframe: extended local BA aborted early (keyframe={})",
                                      cur_keyfrm_ ? static_cast<int>(cur_keyfrm_->id_) : -1);
                    }
                }
                }
            }
            if (!line_ba_attempted || !line_ba_succeeded) {
                if (line_ba_attempted && !line_ba_succeeded) {
                    spdlog::info("mapping_with_new_keyframe: falling back to point-only local BA (keyframe={})",
                                 cur_keyfrm_ ? static_cast<int>(cur_keyfrm_->id_) : -1);
                }
                abort_local_BA_ = false; // reset before fallback

                try {
                    local_bundle_adjuster_->optimize(map_db_, cur_keyfrm_, &abort_local_BA_);
                    abort_local_BA_ = false; // reset for fallback
                }
                catch (const std::system_error& e) {
                    spdlog::error("mapping_with_new_keyframe: local BA threw std::system_error: {}", e.what());
                    abort_local_BA_ = true;
                }
                catch (const std::exception& e) {
                    spdlog::error("mapping_with_new_keyframe: local BA threw exception: {}", e.what());
                    abort_local_BA_ = true;
                }
                catch (...) {
                    spdlog::error("mapping_with_new_keyframe: local BA threw unknown exception");
                    abort_local_BA_ = true;
                }
                if (abort_local_BA_) {
                    spdlog::warn("mapping_with_new_keyframe: local BA aborted (abort_flag_value=true)");
                }
                try {
                    _local_bundle_adjuster_extended_line->optimize(map_db_, cur_keyfrm_, &abort_local_BA_);
                    abort_local_BA_ = false; // reset for fallback
                    
                }
                catch (const std::system_error& e) {
                    spdlog::error("mapping_with_new_keyframe: line local BA threw std::system_error: {}", e.what());
                    abort_local_BA_ = true;
                }
                catch (const std::exception& e) {
                    spdlog::error("mapping_with_new_keyframe: line local BA threw exception: {}", e.what());
                    abort_local_BA_ = true;
                }
                catch (...) {
                    spdlog::error("mapping_with_new_keyframe: line local BA threw unknown exception");
                    abort_local_BA_ = true;
                }

                if (abort_local_BA_) {
                    spdlog::warn("mapping_with_new_keyframe: line local BA aborted (abort_flag_value=true)");
                }
            }
        }
    }

    // FW: TODO:
    // plp: extended local BA with point and plane todo
    // extended local BA with point and plane
    // if (map_db_->_b_seg_or_not)
    // {
    //     if (2 < map_db_->get_num_keyframes())
    //     {
    //         if (1 <= map_db_->get_num_landmark_planes())
    //         {
    //             _local_bundle_adjuster_extended_plane->optimize(cur_keyfrm_, &abort_local_BA_);
    //         }
    //         else
    //         {
    //             // (default)
    //             local_bundle_adjuster_->optimize(cur_keyfrm_, &abort_local_BA_);
    //         }
    //     }
    // }

    // remove redundant keyframes after local BA
    local_map_cleaner_->remove_redundant_keyframes(cur_keyfrm_);
}

void mapping_module::store_new_keyframe() {
    // compute BoW feature vector
    if (!cur_keyfrm_->bow_is_available()) {
        cur_keyfrm_->compute_bow(bow_vocab_);
    }

    // Set landmarks into local_map_cleaner to exclude invalid landmarks
    const auto cur_lms = cur_keyfrm_->get_landmarks();
    for (unsigned int idx = 0; idx < cur_lms.size(); ++idx) {
        auto lm = cur_lms.at(idx);
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }

        local_map_cleaner_->add_fresh_landmark(lm);
    }

    // FW: TODO: connections updated according to 3D points, for now without 3D line
    // plp: TODO connections updated according to 3D points, for now without 3D line
    // update graph
    cur_keyfrm_->graph_node_->update_connections(map_db_->get_min_num_shared_lms());
    // FW: update graph (check 3D lines)
    // plp: update graph (check 3D lines)
    if (map_db_->_b_use_line_tracking) {
        const auto cur_lms_line = cur_keyfrm_->get_landmarks_line();
        for (unsigned int idx_l = 0; idx_l < cur_lms_line.size(); ++idx_l)
        {
            auto lm_line = cur_lms_line.at(idx_l);
            if (!lm_line)
            {
                continue;
            }
            if (lm_line->will_be_erased())
            {
                continue;
            }

            if (lm_line->is_observed_in_keyframe(cur_keyfrm_.get()))
            {
                // this 3D line is observed, add it to local map cleaner
                local_map_cleaner_->add_fresh_landmark_line(lm_line);
                continue;
            }

            // if this 3D line is somehow not linked to the curr_keyframe, add observation
            lm_line->add_observation(cur_keyfrm_.get(), idx_l);

            // 关键修复：确保参考关键帧有效，直接设置为当前关键帧
            lm_line->set_ref_keyframe(cur_keyfrm_.get());

            lm_line->update_information();
            lm_line->compute_descriptor();
        }
    }



    // store the new keyframe to the map database
    map_db_->add_keyframe(cur_keyfrm_);
}

void mapping_module::create_new_landmarks(std::atomic<bool>& abort_create_new_landmarks) {
    // get the covisibilities of `cur_keyfrm_`
    // in order to triangulate landmarks between `cur_keyfrm_` and each of the covisibilities
    const auto cur_covisibilities = cur_keyfrm_->graph_node_->get_top_n_covisibilities(num_covisibilities_for_landmark_generation_);

    // lowe's_ratio will not be used
    match::robust robust_matcher(0.0, false);

    // camera center of the current keyframe
    const Vec3_t cur_cam_center = cur_keyfrm_->get_trans_wc();

    for (unsigned int i = 0; i < cur_covisibilities.size(); ++i) {
        // if any keyframe is queued, abort the triangulation
        if (1 < i && abort_create_new_landmarks) {
            return;
        }

        // get the neighbor keyframe
        auto ngh_keyfrm = cur_covisibilities.at(i);

        // camera center of the neighbor keyframe
        const Vec3_t ngh_cam_center = ngh_keyfrm->get_trans_wc();

        // compute the baseline between the current and neighbor keyframes
        const Vec3_t baseline_vec = ngh_cam_center - cur_cam_center;
        const auto baseline_dist = baseline_vec.norm();

        // if the scene scale is much smaller than the baseline, abort the triangulation
        if (use_baseline_dist_thr_ratio_) {
            const float median_depth_in_ngh = ngh_keyfrm->compute_median_depth(true);
            if (baseline_dist < baseline_dist_thr_ratio_ * median_depth_in_ngh) {
                continue;
            }
        }
        else {
            if (baseline_dist < baseline_dist_thr_) {
                continue;
            }
        }

        // FW: matching and triangulation in parallel
        // plp: matching and triangulation in parallel
        if (map_db_->_b_use_line_tracking) {
            std::thread threadLineTriangulation(&mapping_module::triangulate_line_with_two_keyframes, this, cur_keyfrm_, ngh_keyfrm);
            threadLineTriangulation.join();
        }

        // estimate matches between the current and neighbor keyframes,
        // then reject outliers using Essential matrix computed from the two camera poses

        // (cur bearing) * E_ngh_to_cur * (ngh bearing) = 0
        // const Mat33_t E_ngh_to_cur = solve::essential_solver::create_E_21(ngh_keyfrm, cur_keyfrm_);
        const Mat33_t E_ngh_to_cur = solve::essential_solver::create_E_21(ngh_keyfrm->get_rot_cw(), ngh_keyfrm->get_trans_cw(),
                                                                        cur_keyfrm_->get_rot_cw(), cur_keyfrm_->get_trans_cw());

        // vector of matches (idx in the current, idx in the neighbor)
        std::vector<std::pair<unsigned int, unsigned int>> matches;
        robust_matcher.match_for_triangulation(cur_keyfrm_, ngh_keyfrm, E_ngh_to_cur, matches);

        // triangulation
        triangulate_with_two_keyframes(cur_keyfrm_, ngh_keyfrm, matches);
        
    }
}

void mapping_module::triangulate_with_two_keyframes(const std::shared_ptr<data::keyframe>& keyfrm_1, const std::shared_ptr<data::keyframe>& keyfrm_2,
                                                    const std::vector<std::pair<unsigned int, unsigned int>>& matches) {
    std::lock_guard<std::mutex> lock(data::map_database::mtx_database_);
    const module::two_view_triangulator triangulator(keyfrm_1, keyfrm_2, 1.0);

#ifdef USE_OPENMP
#pragma omp parallel for
#endif
    for (int64_t i = 0; i < static_cast<int64_t>(matches.size()); ++i) {
        const auto idx_1 = matches.at(i).first;
        const auto idx_2 = matches.at(i).second;

        // triangulate between idx_1 and idx_2
        Vec3_t pos_w;

        // FW: triangulation + check positive depth + check reprojection error + check scale consistency
        // plp: triangulation + check positive depth + check reprojection error + check scale consistency
        if (!triangulator.triangulate(idx_1, idx_2, pos_w)) {
            // failed
            continue;
        }
        // succeeded

        // create a landmark object
        auto lm = std::make_shared<data::landmark>(map_db_->next_landmark_id_++, pos_w, keyfrm_1);

        lm->connect_to_keyframe(keyfrm_1, idx_1);
        lm->connect_to_keyframe(keyfrm_2, idx_2);

        lm->compute_descriptor();
        lm->update_mean_normal_and_obs_scale_variance();

        map_db_->add_landmark(lm);
        // wait for redundancy check
#ifdef USE_OPENMP
#pragma omp critical
#endif
        {
            local_map_cleaner_->add_fresh_landmark(lm);
        }
    }
}

// FW:
// plp: triangulate_line_with_two_keyframes
void mapping_module::triangulate_line_with_two_keyframes(const std::shared_ptr<data::keyframe>& cur_keyfrm, const std::shared_ptr<data::keyframe>& ngh_keyfrm) {
    if (cur_keyfrm->_keylsd.size() == 0 || ngh_keyfrm->_keylsd.size() == 0) {
        return;
    }

    // FW: TODO: maybe find a more robust way to match lines?
    // plp: match line features  may be a better way to match lines !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    std::vector<cv::DMatch> lsd_matches;
    cv::Ptr<cv::line_descriptor::BinaryDescriptorMatcher> binary_descriptor_matcher;
    binary_descriptor_matcher = cv::line_descriptor::BinaryDescriptorMatcher::createBinaryDescriptorMatcher();

    // cur_keyfrm (query), ngh_keyfrm (train)
    binary_descriptor_matcher->match(cur_keyfrm->_lbd_descr, ngh_keyfrm->_lbd_descr, lsd_matches);

    // select best matches
    std::vector<cv::DMatch> good_matches;
    std::vector<cv::line_descriptor::KeyLine> good_Keylines;
    good_matches.clear();
    for (unsigned j = 0; j < lsd_matches.size(); j++){
        // spdlog::info("lsd_matches.distance: {}", lsd_matches[j].distance);

        if (lsd_matches[j].distance < 50) {// original: 30
            cv::DMatch mt = lsd_matches[j];
            cv::line_descriptor::KeyLine line1 = cur_keyfrm->_keylsd[mt.queryIdx];
            cv::line_descriptor::KeyLine line2 = ngh_keyfrm->_keylsd[mt.trainIdx];

            // check the distance
            cv::Point2f serr = line1.getStartPoint() - line2.getStartPoint();
            cv::Point2f eerr = line1.getEndPoint() - line2.getEndPoint();
            const float distance_s = sqrt(serr.dot(serr));
            const float distance_e = sqrt(eerr.dot(eerr));

            // check the angle
            const float angle = abs((abs(line1.angle) - abs(line2.angle))) * 180 / 3.14;

            // spdlog::info("distance between sp: {}", distance_s);
            // spdlog::info("distance between ep: {}", distance_e);
            // spdlog::info("angle_1: {}", line1.angle * 180 / 3.14);
            // spdlog::info("angle_2: {}", line2.angle * 180 / 3.14);
            // spdlog::info("angle: {}", angle);
            // std::cout << std::endl;

            // select good matches, we give bigger thresholds as we match across keyframes
            if (distance_s < 400 && distance_e < 400 && angle < 20) {
                // original: distance < 200, angle < 5 deg 
                good_matches.push_back(lsd_matches[j]);
            }
        }
    }

    // // save / visualize best matches for debugging
    // if (good_matches.size() > 10)
    // {
    //     visualize_line_match(cur_keyfrm_->get_img_rgb(),
    //                          ngh_keyfrm->get_img_rgb(),
    //                          cur_keyfrm_->_keylsd,
    //                          ngh_keyfrm->_keylsd,
    //                          good_matches);

    //     std::cout << "good_matches = " << good_matches.size()
    //               << " cur_keyframe->keylsd = " << cur_keyfrm_->_keylsd.size()
    //               << " ngh_keyframe->keylsd = " << ngh_keyfrm->_keylsd.size()
    //               << std::endl;
    // }

    // initialize the two view triangulator for line
    const module::two_view_triangulator_line triangulator_line(cur_keyfrm, ngh_keyfrm, 1.0f);

#ifdef USE_OPENMP
#pragma omp parallel for
#endif
    for (unsigned int k = 0; k < good_matches.size(); k++) {
        // variables should be all in Eigen, not in cv::Mat
        // get matched line segments
        cv::DMatch mt = good_matches[k];

        // avoid duplicate triangulation
        if (cur_keyfrm->get_landmark_line(mt.queryIdx) || ngh_keyfrm->get_landmark_line(mt.trainIdx))
            continue;

        Vec6_t pos_w_line;
        if (!triangulator_line.triangulate(mt.queryIdx, mt.trainIdx, pos_w_line)) {
            continue;
        }

        // construct 3D line landmark
        auto lm_line = new data::Line(pos_w_line, cur_keyfrm.get(), map_db_);

        // link keyframe to landmark
        lm_line->add_observation(cur_keyfrm.get(), mt.queryIdx);
        lm_line->add_observation(ngh_keyfrm.get(), mt.trainIdx);

        // link landmark to keyframe
        cur_keyfrm->add_landmark_line(lm_line, mt.queryIdx);
        ngh_keyfrm->add_landmark_line(lm_line, mt.trainIdx);

        // calculate distinctive descriptors
        lm_line->compute_descriptor();

        // update some information
        lm_line->update_information();

        // add landmark to the map database
        map_db_->add_landmark_line(lm_line);

#ifdef USE_OPENMP
#pragma omp critical
#endif
        {
            // add it also to the local map cleaner
            local_map_cleaner_->add_fresh_landmark_line(lm_line);
        }
    }
}

void mapping_module::update_new_keyframe() {
    std::lock_guard<std::mutex> lock(data::map_database::mtx_database_);
    // get the targets to check landmark fusion
    // std::unordered_set<data::keyframe*>
    const auto fuse_tgt_keyfrms = cur_keyfrm_->graph_node_->get_top_n_covisibilities(num_covisibilities_for_landmark_fusion_);

    // resolve the duplication of landmarks between the current keyframe and the targets
    nondeterministic::unordered_map<std::shared_ptr<data::landmark>, std::shared_ptr<data::landmark>> replaced_lms;
    fuse_landmark_duplication(fuse_tgt_keyfrms, replaced_lms);
    tracker_->replace_landmarks_in_last_frm(replaced_lms);

    // FW:
    // plp: fuse_landmark_duplication_line
    if (map_db_->_b_use_line_tracking) {
        fuse_landmark_duplication_line(fuse_tgt_keyfrms);
    }

    // update the geometries (3D points)
    const auto cur_landmarks = cur_keyfrm_->get_landmarks();
    for (const auto& lm : cur_landmarks) {
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }
        if (!lm->has_representative_descriptor()) {
            spdlog::warn("has not representative descriptor {}", lm->id_);
            lm->compute_descriptor();
        }
        if (!lm->has_valid_prediction_parameters()) {
            spdlog::warn("has not valid prediction parameters");
            lm->update_mean_normal_and_obs_scale_variance();
        }
    }

    // FW: update the geometries (3D lines)
    // plp: update the geometries (3D lines)
    if (map_db_->_b_use_line_tracking)
 {
        const auto cur_landmarks_line = cur_keyfrm_->get_landmarks_line();
        for (const auto lm_line : cur_landmarks_line)
     {
            if (!lm_line)
         {
                continue;
            }
            if (lm_line->will_be_erased())
         {
                continue;
            }
            lm_line->compute_descriptor();
            lm_line->update_information();
        }
    }

    // update the graph
    // FW: TODO: now not with 3D line for updating graph
    // plp: TODO: now not with 3D line for updating graph
    cur_keyfrm_->graph_node_->update_connections(map_db_->get_min_num_shared_lms());
}


void mapping_module::fuse_landmark_duplication(const std::vector<std::shared_ptr<data::keyframe>>& fuse_tgt_keyfrms,
                                               nondeterministic::unordered_map<std::shared_ptr<data::landmark>, std::shared_ptr<data::landmark>>& replaced_lms) {
    match::fuse fuse_matcher(0.6);
    {
        // reproject the landmarks observed in the current keyframe to each of the targets, and acquire
        // - additional matches
        // - duplication of matches
        // then, add matches and solve duplication
        auto cur_landmarks = cur_keyfrm_->get_landmarks();
        for (const auto& fuse_tgt_keyfrm : fuse_tgt_keyfrms) {
            std::unordered_map<std::shared_ptr<data::landmark>, std::shared_ptr<data::landmark>> duplicated_lms_in_keyfrm;
            std::unordered_map<unsigned int, std::shared_ptr<data::landmark>> new_connections;
            const Mat33_t rot_cw = fuse_tgt_keyfrm->get_rot_cw();
            const Vec3_t trans_cw = fuse_tgt_keyfrm->get_trans_cw();
            fuse_matcher.detect_duplication(fuse_tgt_keyfrm, rot_cw, trans_cw, cur_landmarks, 3.0, duplicated_lms_in_keyfrm, new_connections, true);

            // There is association between the 3D point and the keyframe
            // -> Duplication exists
            for (const auto& lms_pair : duplicated_lms_in_keyfrm) {
                auto lm_to_replace = lms_pair.first;
                auto lm_in_keyfrm = lms_pair.second;
                // Replace with more reliable 3D points (= more observable)
                assert(!replaced_lms.count(lm_in_keyfrm));
                assert(!replaced_lms.count(lm_to_replace));
                if (lm_to_replace->num_observations() < lm_in_keyfrm->num_observations()) {
                    std::swap(lm_to_replace, lm_in_keyfrm);
                }
                // Replace lm_in_keyfrm with lm_to_replace
                if (lm_to_replace->id_ != lm_in_keyfrm->id_) {
                    replaced_lms[lm_in_keyfrm] = lm_to_replace;
                    lm_in_keyfrm->replace(lm_to_replace, map_db_);
                    if (!lm_to_replace->has_representative_descriptor()) {
                        lm_to_replace->compute_descriptor();
                    }
                    if (!lm_to_replace->has_valid_prediction_parameters()) {
                        lm_to_replace->update_mean_normal_and_obs_scale_variance();
                    }
                }
            }

            for (const auto& best_idx_lm : new_connections) {
                const auto& best_idx = best_idx_lm.first;
                auto lm = best_idx_lm.second;
                while (replaced_lms.count(lm)) {
                    lm = replaced_lms[lm];
                }
                lm->connect_to_keyframe(fuse_tgt_keyfrm, best_idx);
                lm->update_mean_normal_and_obs_scale_variance();
                lm->compute_descriptor();
            }
        }
    }

    {
        // reproject the landmarks observed in each of the targets to each of the current frame, and acquire
        // - additional matches
        // - duplication of matches
        // then, add matches and solve duplication
        nondeterministic::unordered_set<std::shared_ptr<data::landmark>> candidate_landmarks_to_fuse;

        for (const auto& fuse_tgt_keyfrm : fuse_tgt_keyfrms) {
            const auto fuse_tgt_landmarks = fuse_tgt_keyfrm->get_landmarks();

            for (const auto& lm : fuse_tgt_landmarks) {
                if (!lm) {
                    continue;
                }
                if (lm->will_be_erased()) {
                    continue;
                }

                if (static_cast<bool>(candidate_landmarks_to_fuse.count(lm))) {
                    continue;
                }
                candidate_landmarks_to_fuse.insert(lm);
            }
        }

        std::unordered_map<std::shared_ptr<data::landmark>, std::shared_ptr<data::landmark>> duplicated_lms_in_keyfrm;
        std::unordered_map<unsigned int, std::shared_ptr<data::landmark>> new_connections;
        const Mat33_t rot_cw = cur_keyfrm_->get_rot_cw();
        const Vec3_t trans_cw = cur_keyfrm_->get_trans_cw();
        fuse_matcher.detect_duplication(cur_keyfrm_, rot_cw, trans_cw, candidate_landmarks_to_fuse, 3.0, duplicated_lms_in_keyfrm, new_connections, true);

        // There is association between the 3D point and the keyframe
        // -> Duplication exists
        for (const auto& lms_pair : duplicated_lms_in_keyfrm) {
            auto lm_to_replace = lms_pair.first;
            auto lm_in_keyfrm = lms_pair.second;
            // Replace with more reliable 3D points (= more observable)
            assert(!replaced_lms.count(lm_in_keyfrm));
            assert(!replaced_lms.count(lm_to_replace));
            if (lm_to_replace->num_observations() < lm_in_keyfrm->num_observations()) {
                std::swap(lm_to_replace, lm_in_keyfrm);
            }
            // Replace lm_in_keyfrm with lm_to_replace
            if (lm_to_replace->id_ != lm_in_keyfrm->id_) {
                replaced_lms[lm_in_keyfrm] = lm_to_replace;
                lm_in_keyfrm->replace(lm_to_replace, map_db_);
                if (!lm_to_replace->has_representative_descriptor()) {
                    lm_to_replace->compute_descriptor();
                }
                if (!lm_to_replace->has_valid_prediction_parameters()) {
                    lm_to_replace->update_mean_normal_and_obs_scale_variance();
                }
            }
        }

        for (const auto& best_idx_lm : new_connections) {
            const auto& best_idx = best_idx_lm.first;
            auto lm = best_idx_lm.second;
            while (replaced_lms.count(lm)) {
                lm = replaced_lms[lm];
            }
            lm->connect_to_keyframe(cur_keyfrm_, best_idx);
            lm->update_mean_normal_and_obs_scale_variance();
            lm->compute_descriptor();
        }
    }
}

// FW:
// plp: fuse_landmark_duplication_line
void mapping_module::fuse_landmark_duplication_line(const std::vector<std::shared_ptr<data::keyframe>>& fuse_tgt_keyfrms) {
    match::fuse matcher(0.6f);

    float margin = 10.0; // FW: debug this margin

 {
        // reproject the landmarks observed in the current keyframe to each of the targets, and acquire
        // - additional matches
        // - duplication of matches
        // then, add matches and solve duplication
        auto cur_landmarks_line = cur_keyfrm_->get_landmarks_line();
        for (const auto& fuse_tgt_keyfrm : fuse_tgt_keyfrms)
     {
            matcher.replace_duplication_line(fuse_tgt_keyfrm, cur_landmarks_line, margin);
        }
    }

 {
        // reproject the landmarks observed in each of the targets to each of the current frame, and acquire
        // - additional matches
        // - duplication of matches
        // then, add matches and solve duplication
        std::unordered_set<data::Line*> candidate_landmarks_to_fuse;
        candidate_landmarks_to_fuse.reserve(fuse_tgt_keyfrms.size() * cur_keyfrm_->_num_keylines);

        for (const auto& fuse_tgt_keyfrm : fuse_tgt_keyfrms)
     {
            const auto fuse_tgt_landmarks_line = fuse_tgt_keyfrm->get_landmarks_line();

            for (const auto lm_line : fuse_tgt_landmarks_line)
         {
                if (!lm_line)
             {
                    continue;
                }
                if (lm_line->will_be_erased())
             {
                    continue;
                }

                if (static_cast<bool>(candidate_landmarks_to_fuse.count(lm_line)))
             {
                    continue;
                }
                candidate_landmarks_to_fuse.insert(lm_line);
            }
        }

        matcher.replace_duplication_line(cur_keyfrm_, candidate_landmarks_to_fuse, margin);
    }
}

std::shared_future<void> mapping_module::async_reset() {
    std::lock_guard<std::mutex> lock(mtx_reset_);
    reset_is_requested_ = true;
    if (!future_reset_.valid()) {
        future_reset_ = promise_reset_.get_future().share();
    }
    return future_reset_;
}

bool mapping_module::reset_is_requested() const {
    std::lock_guard<std::mutex> lock(mtx_reset_);
    return reset_is_requested_;
}

void mapping_module::reset() {
    std::lock_guard<std::mutex> lock(mtx_reset_);
    spdlog::info("reset mapping module");
    keyfrms_queue_.clear();
    local_map_cleaner_->reset();
    reset_is_requested_ = false;
    promise_reset_.set_value();
    promise_reset_ = std::promise<void>();
    future_reset_ = std::shared_future<void>();
}

std::shared_future<void> mapping_module::async_pause() {
    std::lock_guard<std::mutex> lock_pause(mtx_pause_);
    pause_is_requested_ = true;
    abort_local_BA_ = true;
    if (!future_pause_.valid()) {
        future_pause_ = promise_pause_.get_future().share();
    }

    std::lock_guard<std::mutex> lock_terminate(mtx_terminate_);
    SPDLOG_TRACE("mapping_module::async_pause is_terminated_={} is_paused_={}", is_terminated_, is_paused_);
    std::shared_future<void> future_pause = future_pause_;
    if (is_terminated_ || is_paused_) {
        promise_pause_.set_value();
        // Clear request
        promise_pause_ = std::promise<void>();
        future_pause_ = std::shared_future<void>();
    }
    return future_pause;
}

bool mapping_module::is_paused() const {
    std::lock_guard<std::mutex> lock(mtx_pause_);
    return is_paused_;
}

bool mapping_module::pause_is_requested() const {
    std::lock_guard<std::mutex> lock(mtx_pause_);
    return pause_is_requested_;
}

void mapping_module::pause() {
    std::lock_guard<std::mutex> lock(mtx_pause_);
    spdlog::info("pause mapping module");
    is_paused_ = true;
    promise_pause_.set_value();
    promise_pause_ = std::promise<void>();
    future_pause_ = std::shared_future<void>();
}

void mapping_module::resume() {
    std::lock_guard<std::mutex> lock1(mtx_pause_);
    std::lock_guard<std::mutex> lock2(mtx_terminate_);

    // if it has been already terminated, cannot resume
    if (is_terminated_) {
        return;
    }

    assert(keyfrms_queue_.empty());

    is_paused_ = false;
    pause_is_requested_ = false;

    spdlog::info("resume mapping module");
}

std::shared_future<void> mapping_module::async_terminate() {
    std::lock_guard<std::mutex> lock(mtx_terminate_);
    terminate_is_requested_ = true;
    if (!future_terminate_.valid()) {
        future_terminate_ = promise_terminate_.get_future().share();
    }
    return future_terminate_;
}

bool mapping_module::is_terminated() const {
    std::lock_guard<std::mutex> lock(mtx_terminate_);
    return is_terminated_;
}

bool mapping_module::terminate_is_requested() const {
    std::lock_guard<std::mutex> lock(mtx_terminate_);
    return terminate_is_requested_;
}

void mapping_module::terminate() {
    {
        std::lock_guard<std::mutex> lock_pause(mtx_pause_);
        is_paused_ = true;
        promise_pause_.set_value();
        promise_pause_ = std::promise<void>();
        future_pause_ = std::shared_future<void>();
    }
    {
        std::lock_guard<std::mutex> lock_terminate(mtx_terminate_);
        is_terminated_ = true;
        set_is_idle(true);
        promise_terminate_.set_value();
        promise_terminate_ = std::promise<void>();
        future_terminate_ = std::shared_future<void>();
    }
}

// FW: used for debug
// plp: used for debug
void mapping_module::visualize_line_match(cv::Mat imageMat1, cv::Mat imageMat2,
                                            std::vector<cv::line_descriptor::KeyLine> octave0_1,
                                            std::vector<cv::line_descriptor::KeyLine> octave0_2,
                                            std::vector<cv::DMatch> good_matches) {
    cv::Mat img1, img2;
    if (imageMat1.channels() != 3)
 {
        cv::cvtColor(imageMat1, img1, cv::COLOR_GRAY2BGR);
    }
    else
 {
        img1 = imageMat1;
    }

    if (imageMat2.channels() != 3)
 {
        cv::cvtColor(imageMat2, img2, cv::COLOR_GRAY2BGR);
    }
    else
 {
        img2 = imageMat2;
    }

    cv::Mat lsd_outImg;
    std::vector<char> lsd_mask(good_matches.size(), 1);
    drawLineMatches(img1, octave0_1, img2, octave0_2, good_matches, lsd_outImg,
                    cv::Scalar::all(-1), cv::Scalar::all(-1), lsd_mask,
                    cv::line_descriptor::DrawLinesMatchesFlags::DEFAULT);

    int lowest = 0, highest = 255;
    int range = (highest - lowest) + 1;
    for (size_t k = 0; k < good_matches.size(); ++k) {
        cv::DMatch mt = good_matches[k];

        cv::line_descriptor::KeyLine line1 = octave0_1[mt.queryIdx]; // trainIdx
        cv::line_descriptor::KeyLine line2 = octave0_2[mt.trainIdx]; // queryIdx

        unsigned int r = lowest + int(rand() % range);
        unsigned int g = lowest + int(rand() % range);
        unsigned int b = lowest + int(rand() % range);
        cv::Point startPoint = cv::Point(int(line1.startPointX), int(line1.startPointY));
        cv::Point endPoint = cv::Point(int(line1.endPointX), int(line1.endPointY));
        cv::line(img1, startPoint, endPoint, cv::Scalar(r, g, b), 2, 8);

        cv::Point startPoint2 = cv::Point(int(line2.startPointX), int(line2.startPointY));
        cv::Point endPoint2 = cv::Point(int(line2.endPointX), int(line2.endPointY));
        cv::line(img2, startPoint2, endPoint2, cv::Scalar(r, g, b), 2, 8);

        // visualize the shift of ending points in image2
        cv::line(img2, startPoint, startPoint2, cv::Scalar(0, 0, 255), 1, 8);
        cv::line(img2, endPoint, endPoint2, cv::Scalar(0, 0, 255), 1, 8);
    }

    std::string name = std::to_string(_frame_num);
    std::string path = "./lsd_matches/";
    name = path + name + ".jpg";
    _frame_num++;
    cv::imwrite(name, lsd_outImg);

        /* plot matches */
        // cv::cvtColor(imageMat2, img2, cv::COLOR_GRAY2BGR);
        // cv::namedWindow("LSD matches");
        // cv::imshow("LSD matches", lsd_outImg);
        // // namedWindow("LSD matches1", CV_WINDOW_NORMAL);
        // cv::namedWindow("LSD matches2");
        // imshow("LSD matches1", img1);
        // cv::imshow("LSD matches2", img2);
        // cv::waitKey(1);
}
} // namespace stella_vslam
