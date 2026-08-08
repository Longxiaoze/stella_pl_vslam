
#include "util/euroc_util.h"

#ifdef USE_PANGOLIN_VIEWER
#include "pangolin_viewer/viewer.h"
#elif USE_SOCKET_PUBLISHER
#include "socket_publisher/publisher.h"
#endif
#include "alignment_lib/alignment.hpp"

#include "stella_vslam/system.h"
#include "stella_vslam/config.h"
#include "stella_vslam/camera/base.h"
#include "stella_vslam/util/stereo_rectifier.h"
#include "stella_vslam/util/image_converter.h"
#include "stella_vslam/util/yaml.h"
#include "stella_vslam/util/converter.h"

#include <iostream>
#include <algorithm>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <thread>
#include <optional>
#include <unordered_set>
#include <unordered_map>
#include <sstream>
#include <limits>

#include <opencv2/core/core.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "stella_vslam/feature/line_descriptor/line_descriptor_custom.hpp"
#include <opencv2/video/tracking.hpp>
#include <spdlog/spdlog.h>
#include <popl.hpp>

#include <ceres/ceres.h>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Dense>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

#ifdef USE_AFM_TORCH
#include <torch/script.h>
#include <torch/torch.h>
#include <yaml-cpp/yaml.h>
#include "squeeze.hpp"
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <ghc/filesystem.hpp>
namespace fs = ghc::filesystem;

static Eigen::Vector3d camera_center_from_world_to_camera(const stella_vslam::Mat44_t &T_C_W) {
    const Eigen::Matrix3d R_C_W = T_C_W.block<3, 3>(0, 0).cast<double>();
    const Eigen::Vector3d t_C_W = T_C_W.block<3, 1>(0, 3).cast<double>();
    return -R_C_W.transpose() * t_C_W;
}

static stella_vslam::Mat44_t apply_alignment_to_pose(const stella_vslam::Mat44_t &T_Ws_C,
                                                     const Eigen::Matrix3d &R_align,
                                                     double scale_align,
                                                     const Eigen::Vector3d &t_align,
                                                     const std::optional<Eigen::Quaterniond> &q_align = std::nullopt) {
    // stella_vslam returns T^Ws_C (camera -> SLAM world), whereas the PnL
    // module and the paper use T^C_L (line world -> camera).  Apply the Sim3
    // to the camera centre and camera-to-world orientation first, then invert
    // exactly once to obtain the PnL convention (paper equations (5), (7),
    // and (8)).
    const Eigen::Matrix3d R_Ws_C = T_Ws_C.block<3, 3>(0, 0).cast<double>();
    const Eigen::Vector3d c_Ws = T_Ws_C.block<3, 1>(0, 3).cast<double>();

    Eigen::Matrix3d R_total = R_align;
    Eigen::Vector3d t_total = t_align;
    if (q_align) {
        // The extra rotation acts in the map frame, so left-multiply both rotation and translation.
        Eigen::Matrix3d R_extra = q_align->toRotationMatrix();
        R_total = R_extra * R_total;
        t_total = R_extra * t_total;
    }

    const Eigen::Matrix3d R_L_C = R_total * R_Ws_C;
    const Eigen::Vector3d c_L = scale_align * (R_total * c_Ws) + t_total;

    const Eigen::Matrix3d R_C_L = R_L_C.transpose();
    const Eigen::Vector3d t_C_L = -R_C_L * c_L;

    Eigen::Matrix4d T_out = Eigen::Matrix4d::Identity();
    T_out.block<3, 3>(0, 0) = R_C_L;
    T_out.block<3, 1>(0, 3) = t_C_L;
    return T_out.cast<stella_vslam::Mat44_t::Scalar>();
}

static alignment_lib::Pose tum_pose_from_camera_to_world(const stella_vslam::Mat44_t &T_W_C,
                                                         double timestamp) {
    alignment_lib::Pose pose;
    pose.timestamp = timestamp;
    pose.position = T_W_C.block<3, 1>(0, 3).cast<double>();
    Eigen::Quaterniond q_W_C(T_W_C.block<3, 3>(0, 0).cast<double>());
    if (q_W_C.w() < 0.0) {
        q_W_C.coeffs() *= -1.0;
    }
    pose.orientation = q_W_C.normalized();
    return pose;
}

static alignment_lib::Pose tum_pose_from_world_to_camera(const stella_vslam::Mat44_t &T_C_W,
                                                         double timestamp) {
    alignment_lib::Pose pose;
    pose.timestamp = timestamp;
    pose.position = camera_center_from_world_to_camera(T_C_W);
    const Eigen::Matrix3d R_W_C = T_C_W.block<3, 3>(0, 0).cast<double>().transpose();
    Eigen::Quaterniond q_W_C(R_W_C);
    if (q_W_C.w() < 0.0) {
        q_W_C.coeffs() *= -1.0;
    }
    pose.orientation = q_W_C.normalized();
    return pose;
}

[[maybe_unused]] static bool compute_sim3_alignment(const std::vector<Eigen::Vector3d> &slam_centers,
                                                    const std::vector<Eigen::Vector3d> &map_centers,
                                                    Eigen::Matrix3d &R_align,
                                                    double &scale_align,
                                                    Eigen::Vector3d &t_align) {
    if (slam_centers.size() != map_centers.size() || slam_centers.size() < 2) {
        return false;
    }
    const size_t N = slam_centers.size();
    Eigen::MatrixXd src(3, N);
    Eigen::MatrixXd dst(3, N);
    for (size_t i = 0; i < N; ++i) {
        src.col(i) = slam_centers[i];
        dst.col(i) = map_centers[i];
    }
    Eigen::Matrix4d sim3 = Eigen::umeyama(src, dst, true);
    Eigen::Matrix3d sR = sim3.block<3, 3>(0, 0);
    double s_candidate = sR.col(0).norm();
    if (s_candidate < 1e-9 || !std::isfinite(s_candidate)) {
        return false;
    }
    Eigen::Matrix3d R_candidate = sR / s_candidate;
    if (R_candidate.determinant() < 0.0) {
        std::cout << "[LineMap] The Sim(3) alignment rotation has a negative determinant; correcting the coordinate-system handedness." << std::endl;
        R_candidate *= -1.0;
    }
    R_align = R_candidate;
    scale_align = std::abs(s_candidate);
    t_align = sim3.block<3, 1>(0, 3);
    return true;
}

struct RotationAlignResidual {
    RotationAlignResidual(const Eigen::Matrix3d &R_slam_cw, const Eigen::Matrix3d &R_map_cw)
        : R_slam_cw_(R_slam_cw), R_map_cw_(R_map_cw) {}

    template <typename T>
    bool operator()(const T *const q, T *residuals) const {
        Eigen::Quaternion<T> quat(q[0], q[1], q[2], q[3]);
        Eigen::Matrix<T, 3, 3> R_align = quat.normalized().toRotationMatrix();
        // Camera-to-world rotations satisfy R_map_cw ≈ R_align * R_slam_cw.
        Eigen::Matrix<T, 3, 3> R_est = R_align * R_slam_cw_.cast<T>();
        // minimize logSO3( R_est^T * R_map_cw )
        Eigen::Matrix<T, 3, 3> R_err = R_est.transpose() * R_map_cw_.cast<T>();
        Eigen::AngleAxis<T> aa(R_err);
        Eigen::Matrix<T, 3, 1> r = aa.angle() * aa.axis();
        residuals[0] = r(0);
        residuals[1] = r(1);
        residuals[2] = r(2);
        return true;
    }

    Eigen::Matrix3d R_slam_cw_;
    Eigen::Matrix3d R_map_cw_;
};

static Eigen::Matrix3d optimize_alignment_rotation(const std::vector<std::pair<Eigen::Matrix3d, Eigen::Matrix3d>> &rot_pairs,
                                                   const Eigen::Matrix3d &R_init) {
    if (rot_pairs.empty()) {
        return R_init;
    }
    // Every synchronized pose directly observes the same world-frame
    // rotation: R_L_Ws = R_L_C * R_Ws_C^T.  Its projected chordal mean is a
    // reliable initialization even when the position samples are nearly
    // collinear; the geodesic Ceres refinement below then implements Eq. (6).
    Eigen::Matrix3d rotation_sum = Eigen::Matrix3d::Zero();
    for (const auto &rp : rot_pairs) {
        rotation_sum += rp.second * rp.first.transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(rotation_sum,
                                          Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d correction = Eigen::Matrix3d::Identity();
    correction(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant();
    const Eigen::Matrix3d R_chordal = svd.matrixU() * correction * svd.matrixV().transpose();

    double q[4] = {1.0, 0.0, 0.0, 0.0};
    Eigen::Quaterniond q_init(R_chordal);
    q_init.normalize();
    q[0] = q_init.w();
    q[1] = q_init.x();
    q[2] = q_init.y();
    q[3] = q_init.z();

    ceres::Problem problem;
    problem.AddParameterBlock(q, 4, new ceres::QuaternionParameterization());
    for (const auto &rp : rot_pairs) {
        ceres::CostFunction *cost =
            new ceres::AutoDiffCostFunction<RotationAlignResidual, 3, 4>(new RotationAlignResidual(rp.first, rp.second));
        problem.AddResidualBlock(cost, nullptr, q);
    }
    ceres::Solver::Options options;
    options.max_num_iterations = 20;
    options.linear_solver_type = ceres::DENSE_QR;
    options.minimizer_type = ceres::TRUST_REGION;
    options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
    options.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);

    Eigen::Quaterniond q_res(q[0], q[1], q[2], q[3]);
    q_res.normalize();
    return q_res.toRotationMatrix();
}

static bool recompute_scale_translation_with_rotation(const std::vector<Eigen::Vector3d> &slam_centers,
                                                       const std::vector<Eigen::Vector3d> &map_centers,
                                                       const Eigen::Matrix3d &R_align,
                                                       double &scale_out,
                                                       Eigen::Vector3d &t_out) {
    if (slam_centers.size() < 2 || slam_centers.size() != map_centers.size()) {
        return false;
    }
    Eigen::Vector3d c_slam = Eigen::Vector3d::Zero();
    Eigen::Vector3d c_map = Eigen::Vector3d::Zero();
    for (size_t i = 0; i < slam_centers.size(); ++i) {
        c_slam += slam_centers[i];
        c_map += map_centers[i];
    }
    c_slam /= static_cast<double>(slam_centers.size());
    c_map /= static_cast<double>(map_centers.size());
    double numerator = 0.0;
    double denominator = 0.0;
    for (size_t i = 0; i < slam_centers.size(); ++i) {
        const Eigen::Vector3d src = slam_centers[i] - c_slam;
        const Eigen::Vector3d dst = map_centers[i] - c_map;
        numerator += dst.dot(R_align * src);
        denominator += src.squaredNorm();
    }
    if (denominator < 1e-12) {
        return false;
    }
    const double scale = numerator / denominator;
    if (!std::isfinite(scale) || scale <= 1e-9) {
        return false;
    }
    scale_out = scale;
    t_out = c_map - scale_out * R_align * c_slam;
    return true;
}

struct AlignmentEstimation {
    double scale = 1.0;
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
    Eigen::Vector3d translation = Eigen::Vector3d::Zero();
    std::optional<Eigen::Quaterniond> q_align;
};

static std::optional<AlignmentEstimation> compute_alignment_from_samples(
    const alignment_lib::Trajectory &slam_traj,
    const alignment_lib::Trajectory &pnl_traj,
    double max_time_diff_sec,
    bool enable_rot_refine) {
    alignment_lib::Associations matches = alignment_lib::AssociateTrajectories(pnl_traj, slam_traj, max_time_diff_sec);
    if (matches.size() < 2) {
        return std::nullopt;
    }
    auto align_res = alignment_lib::ComputeAlignment(pnl_traj, slam_traj, matches);

    AlignmentEstimation est;
    est.scale = align_res.scale;
    est.rotation = align_res.rotation;
    est.translation = align_res.translation;

    std::vector<std::pair<Eigen::Matrix3d, Eigen::Matrix3d>> rot_pairs;
    std::vector<Eigen::Vector3d> slam_centers;
    std::vector<Eigen::Vector3d> map_centers;
    rot_pairs.reserve(matches.size());
    slam_centers.reserve(matches.size());
    map_centers.reserve(matches.size());
    for (const auto &m : matches) {
        const Eigen::Matrix3d R_est_cw = slam_traj[m.est_index].orientation.toRotationMatrix();
        const Eigen::Matrix3d R_gt_cw = pnl_traj[m.gt_index].orientation.toRotationMatrix();
        rot_pairs.emplace_back(R_est_cw, R_gt_cw);
        slam_centers.push_back(slam_traj[m.est_index].position);
        map_centers.push_back(pnl_traj[m.gt_index].position);
    }
    if (enable_rot_refine && !rot_pairs.empty()) {
        // Equation (6) returns the complete Ws->L rotation, not an extra
        // post-rotation.  Once R changes, equations (5) and (8) require scale
        // and translation to be solved again in the same frame.
        Eigen::Matrix3d R_refined = optimize_alignment_rotation(rot_pairs, est.rotation);
        double refined_scale = est.scale;
        Eigen::Vector3d refined_translation = est.translation;
        if (recompute_scale_translation_with_rotation(slam_centers, map_centers,
                                                       R_refined, refined_scale,
                                                       refined_translation)) {
            est.rotation = R_refined;
            est.scale = refined_scale;
            est.translation = refined_translation;
        }
    }
    return est;
}

static std::optional<Eigen::Matrix4d> parse_tum_pose_line(const std::string &tum_pose_str) {
    if (tum_pose_str.empty()) {
        return std::nullopt;
    }
    std::istringstream iss(tum_pose_str);
    double tx = 0.0, ty = 0.0, tz = 0.0, qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0;
    if (!(iss >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) {
        spdlog::error("[LineMap] Failed to parse the initial pose. Expected: tx ty tz qx qy qz qw");
        return std::nullopt;
    }
    Eigen::Quaterniond q(qw, qx, qy, qz);
    if (q.norm() < 1e-9) {
        spdlog::error("[LineMap] The initial-pose quaternion norm is too small.");
        return std::nullopt;
    }
    q.normalize();
    Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
    Eigen::Matrix3d R_wc = q.toRotationMatrix();
    Eigen::Matrix3d R_cw = R_wc.transpose();
    Eigen::Vector3d t_cw = -R_cw * Eigen::Vector3d(tx, ty, tz);
    T.block<3, 3>(0, 0) = R_cw;
    T.block<3, 1>(0, 3) = t_cw;
    return T;
}

struct AfmDetectorParams {
    std::string config_path;
    std::string model_path;
    int gpu_id = 0;
    int input_res = 320;
    float threshold = 0.2f;
    size_t max_points = 0;
};

#ifdef USE_AFM_TORCH
struct AfmRawLine {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float width = 0.0f;
};

static void read_afm_settings(const std::string &cfg_path, int &input_res, float &threshold) {
    if (cfg_path.empty()) {
        return;
    }
    try {
        YAML::Node root = YAML::LoadFile(cfg_path);
        if (root["INPUT"] && root["INPUT"]["IN_RES"]) {
            int res = root["INPUT"]["IN_RES"].as<int>(input_res);
            if (res > 0) {
                input_res = res;
            }
        }
        if (root["TEST"] && root["TEST"]["DISPLAY"] && root["TEST"]["DISPLAY"]["THRESHOLD"]) {
            float thr = root["TEST"]["DISPLAY"]["THRESHOLD"].as<float>(threshold);
            if (thr > 0.0f) {
                threshold = thr;
            }
        }
    }
    catch (const std::exception &e) {
        spdlog::warn("[AFM] Failed to parse the AFM configuration: {}", e.what());
    }
}

static std::vector<AfmRawLine> lsgenerator_from_offset(const torch::Tensor &offset, size_t max_points) {
    std::vector<AfmRawLine> result;
    if (!offset.defined() || offset.dim() != 3 || offset.size(0) != 2) {
        spdlog::warn("[AFM] Invalid offset shape; expected [2, H, W].");
        return result;
    }
    auto off = offset.detach().contiguous();
    const int H = static_cast<int>(off.size(1));
    const int W = static_cast<int>(off.size(2));

    auto processed = off.sign() * (-off.abs()).exp();
    auto off_x = processed[0] * static_cast<float>(W);
    auto off_y = processed[1] * static_cast<float>(H);
    auto off_x_c = off_x.contiguous();
    auto off_y_c = off_y.contiguous();
    const float *px = off_x_c.data_ptr<float>();
    const float *py = off_y_c.data_ptr<float>();

    std::vector<float> arr_x;
    std::vector<float> arr_y;
    std::vector<float> arr_ang;
    arr_x.reserve(H * W);
    arr_y.reserve(H * W);
    arr_ang.reserve(H * W);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int idx = y * W + x;
            float xx = static_cast<float>(x) + px[idx];
            float yy = static_cast<float>(y) + py[idx];
            if (xx < 0.0f || xx > static_cast<float>(W - 1) || yy < 0.0f || yy > static_cast<float>(H - 1)) {
                continue;
            }
            float theta = std::atan2(py[idx], px[idx]) + static_cast<float>(M_PI) * 0.5f;
            theta = std::fmod(theta, static_cast<float>(M_PI));
            if (theta < 0.0f) {
                theta += static_cast<float>(M_PI);
            }
            arr_x.push_back(xx);
            arr_y.push_back(yy);
            arr_ang.push_back(theta);
        }
    }
    if (arr_x.empty()) {
        spdlog::warn("[AFM] lsgenerator_from_offset produced no valid offsets.");
        return result;
    }

    if (max_points > 0 && arr_x.size() > max_points) {
        size_t stride = std::max<size_t>(1, arr_x.size() / max_points);
        std::vector<float> sx, sy, sa;
        sx.reserve(max_points);
        sy.reserve(max_points);
        sa.reserve(max_points);
        for (size_t i = 0; i < arr_x.size(); i += stride) {
            sx.push_back(arr_x[i]);
            sy.push_back(arr_y[i]);
            sa.push_back(arr_ang[i]);
            if (sx.size() >= max_points) {
                break;
            }
        }
        arr_x.swap(sx);
        arr_y.swap(sy);
        arr_ang.swap(sa);
    }

    std::vector<float> rectangles(5 * arr_x.size(), 0.0f);
    int num = 0;
    _region_grow(H, W, arr_x.data(), arr_y.data(), arr_ang.data(), static_cast<int>(arr_x.size()),
                 rectangles.data(), &num);
    result.reserve(num);
    for (int i = 0; i < num; ++i) {
        AfmRawLine l;
        l.x1 = rectangles[5 * i + 0];
        l.y1 = rectangles[5 * i + 1];
        l.x2 = rectangles[5 * i + 2];
        l.y2 = rectangles[5 * i + 3];
        l.width = rectangles[5 * i + 4];
        result.push_back(l);
    }
    return result;
}

class AfmLineDetector {
public:
    explicit AfmLineDetector(const AfmDetectorParams &params) : params_(params) {}

    bool initialize() {
        read_afm_settings(params_.config_path, params_.input_res, params_.threshold);
        if (params_.model_path.empty()) {
            spdlog::warn("[AFM] No TorchScript model path was provided; AFM detection is disabled.");
            return false;
        }
        if (params_.gpu_id >= 0 && torch::cuda::is_available()) {
            device_ = torch::Device(torch::kCUDA, params_.gpu_id);
        }
        else {
            device_ = torch::Device(torch::kCPU);
        }
        try {
            module_ = torch::jit::load(params_.model_path, device_);
            module_.to(device_);
            module_.eval();
            ready_ = true;
            spdlog::info("[AFM] Loaded model: {}", params_.model_path);
        }
        catch (const c10::Error &e) {
            spdlog::error("[AFM] Failed to load the model: {}", e.what());
            ready_ = false;
        }
        return ready_;
    }

    std::vector<cv::Vec4f> detect(const cv::Mat &img_bgr) const {
        if (!ready_) {
            return {};
        }
        cv::Mat bgr;
        if (img_bgr.channels() == 3) {
            bgr = img_bgr;
        }
        else {
            cv::cvtColor(img_bgr, bgr, cv::COLOR_GRAY2BGR);
        }

        cv::Mat resized;
        cv::resize(bgr, resized, cv::Size(params_.input_res, params_.input_res));
        cv::Mat float_img;
        resized.convertTo(float_img, CV_32F, 1.0 / 255.0);
        std::vector<cv::Mat> chs;
        cv::split(float_img, chs);
        if (chs.size() == 3) {
            chs[0] = (chs[0] - 0.485f) / 0.229f;
            chs[1] = (chs[1] - 0.456f) / 0.224f;
            chs[2] = (chs[2] - 0.406f) / 0.225f;
            cv::merge(chs, float_img);
        }

        auto img_tensor = torch::from_blob(float_img.data,
                                           {params_.input_res, params_.input_res, 3},
                                           torch::kFloat).clone();
        img_tensor = img_tensor.permute({2, 0, 1}).unsqueeze(0).to(device_);

        torch::NoGradGuard no_grad;
        torch::Tensor afmap_pred;
        try {
            torch::jit::script::Module &mod = const_cast<torch::jit::script::Module &>(module_);
            afmap_pred = mod.forward({img_tensor}).toTensor();
        }
        catch (const c10::Error &e) {
            spdlog::warn("[AFM] Inference failed: {}", e.what());
            return {};
        }
        if (afmap_pred.dim() != 4 || afmap_pred.size(0) != 1) {
            spdlog::warn("[AFM] The model returned an invalid output shape.");
            return {};
        }
        auto offset = afmap_pred.squeeze(0).to(torch::kCPU);
        const int h0 = static_cast<int>(offset.size(1));
        const int w0 = static_cast<int>(offset.size(2));
        auto lines_raw = lsgenerator_from_offset(offset, params_.max_points);
        std::vector<cv::Vec4f> lines_out;
        lines_out.reserve(lines_raw.size());

        const float sx = static_cast<float>(img_bgr.cols) / static_cast<float>(w0);
        const float sy = static_cast<float>(img_bgr.rows) / static_cast<float>(h0);
        for (const auto &ln : lines_raw) {
            float len = std::hypot(ln.x2 - ln.x1, ln.y2 - ln.y1);
            if (len <= 20.0f) {
                continue;
            }
            float ratio = ln.width / std::max(1e-3f, len);
            if (ratio > params_.threshold) {
                continue;
            }
            cv::Vec4f scaled(ln.x1 * sx, ln.y1 * sy, ln.x2 * sx, ln.y2 * sy);
            lines_out.push_back(scaled);
        }
        return lines_out;
    }

private:
    AfmDetectorParams params_;
    torch::Device device_{torch::kCPU};
    torch::jit::script::Module module_;
    bool ready_ = false;
};
#endif

#ifdef USE_STACK_TRACE_LOGGER
#include <backward.hpp>
#endif

#ifdef USE_GOOGLE_PERFTOOLS
#include <gperftools/profiler.h>
#endif

struct LineMapAlignmentConfig {
    Eigen::Matrix3d R_L_Ws = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_L_Ws = Eigen::Vector3d::Zero();
    mutable Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
    cv::Mat cv_K;
    cv::Mat dist_coeffs;
    mutable int image_width = 0;
    mutable int image_height = 0;
    mutable cv::Mat cv_K_optimal;
    bool skip_undistort = false;
};

struct Line3D {
    Eigen::Vector3d start;
    Eigen::Vector3d end;
};

struct Line2D {
    size_t index = 0;
    Eigen::Vector2d start;
    Eigen::Vector2d end;
    Eigen::Vector2d direction;
    Eigen::Vector2d center;
    double length = 0.0;
    Eigen::Vector3d line_param; // normalized Ax + By + C = 0

    Line2D() = default;
    Line2D(size_t idx, const Eigen::Vector2d &s, const Eigen::Vector2d &e) {
        index = idx;
        start = s;
        end = e;
        Eigen::Vector2d diff = end - start;
        length = diff.norm();
        if (length > 1e-6) {
            direction = diff / length;
        }
        else {
            direction = Eigen::Vector2d::Zero();
        }
        center = 0.5 * (start + end);
        Eigen::Vector3d hs(start.x(), start.y(), 1.0);
        Eigen::Vector3d he(end.x(), end.y(), 1.0);
        line_param = hs.cross(he);
        double norm = std::sqrt(line_param.x() * line_param.x() + line_param.y() * line_param.y());
        if (norm > 1e-6) {
            line_param /= norm;
        }
    }
};

struct PairMatch {
    Line2D line2d;
    Line3D line3d;
    size_t idx2d = 0;
    size_t idx3d = 0;
    double score = 0.0;
};

struct LineProjectionResidual {
    LineProjectionResidual(const Eigen::Vector3d &line_param,
                           const Eigen::Vector3d &pt_start,
                           const Eigen::Vector3d &pt_end,
                           const Eigen::Matrix3d &K)
        : line_param_(line_param), pt_start_(pt_start), pt_end_(pt_end), K_(K) {}

    template <typename T>
    bool operator()(const T *const q, const T *const t, T *residuals) const {
        Eigen::Quaternion<T> quat(q[0], q[1], q[2], q[3]);
        Eigen::Matrix<T, 3, 3> R = quat.normalized().toRotationMatrix();
        Eigen::Matrix<T, 3, 1> trans(t[0], t[1], t[2]);

        Eigen::Matrix<T, 3, 1> ps = R * pt_start_.cast<T>() + trans;
        Eigen::Matrix<T, 3, 1> pe = R * pt_end_.cast<T>() + trans;
        const T eps = T(1e-6);
        if (ps(2) < eps)
            ps(2) = eps;
        if (pe(2) < eps)
            pe(2) = eps;
        Eigen::Matrix<T, 3, 1> proj_s = K_.cast<T>() * ps;
        Eigen::Matrix<T, 3, 1> proj_e = K_.cast<T>() * pe;

        const T xs = proj_s(0) / proj_s(2);
        const T ys = proj_s(1) / proj_s(2);
        const T xe = proj_e(0) / proj_e(2);
        const T ye = proj_e(1) / proj_e(2);

        const T A = T(line_param_(0));
        const T B = T(line_param_(1));
        const T C = T(line_param_(2));

        residuals[0] = A * xs + B * ys + C;
        residuals[1] = A * xe + B * ye + C;
        return true;
    }

    Eigen::Vector3d line_param_;
    Eigen::Vector3d pt_start_;
    Eigen::Vector3d pt_end_;
    Eigen::Matrix3d K_;
};

struct CameraPosePriorResidual {
    CameraPosePriorResidual(const Eigen::Matrix3d &R_prior,
                            const Eigen::Vector3d &t_prior,
                            double inv_sigma_center,
                            double inv_sigma_rotation)
        : q_prior_(R_prior),
          center_prior_(-R_prior.transpose() * t_prior),
          inv_sigma_center_(inv_sigma_center),
          inv_sigma_rotation_(inv_sigma_rotation) {}

    template <typename T>
    bool operator()(const T *const q, const T *const t, T *residuals) const {
        Eigen::Quaternion<T> quat(q[0], q[1], q[2], q[3]);
        quat.normalize();
        Eigen::Matrix<T, 3, 1> trans(t[0], t[1], t[2]);
        Eigen::Matrix<T, 3, 1> center = -quat.toRotationMatrix().transpose() * trans;
        for (int i = 0; i < 3; ++i) {
            residuals[i] = (center(i) - T(center_prior_(i))) * T(inv_sigma_center_);
        }

        Eigen::Quaternion<T> q_prior(T(q_prior_.w()), T(q_prior_.x()),
                                     T(q_prior_.y()), T(q_prior_.z()));
        Eigen::Quaternion<T> q_err = q_prior.conjugate() * quat;
        // Around the propagated prior, twice the vector part is the SO(3)
        // logarithm to first order and avoids constraining world->camera t.
        residuals[3] = T(2.0 * inv_sigma_rotation_) * q_err.x();
        residuals[4] = T(2.0 * inv_sigma_rotation_) * q_err.y();
        residuals[5] = T(2.0 * inv_sigma_rotation_) * q_err.z();
        return true;
    }

    Eigen::Quaterniond q_prior_;
    Eigen::Vector3d center_prior_;
    double inv_sigma_center_ = 1.0;
    double inv_sigma_rotation_ = 1.0;
};

class LineMapLocalizer {
public:
    bool initialize(const std::string &sensor_yaml_path,
                    const std::string &line_map_path,
                    const std::optional<Eigen::Matrix4d> &initial_pose_L_C,
                    const std::optional<AfmDetectorParams> &afm_params,
                    bool use_afm_detector,
                    const std::string &point_cloud_path = "",
                    double angle_thresh_rad = 0.10471976, // ~6 degrees, a stricter angular constraint
                    double dist_thresh_px = 8.0,
                    size_t min_matches = 8,
                    size_t max_matches = 80) {
        angle_thresh_rad_ = angle_thresh_rad;
        dist_thresh_px_ = dist_thresh_px;
        min_matches_ = min_matches;
        max_matches_ = max_matches;
        alignment_computed_ = false;
        align_transform_ = Eigen::Matrix4d::Identity();
        dense_points_.clear();
        use_visibility_filter_ = false;
        visible_lines_cache_.clear();
        depth_buffer_.clear();
        bool sensor_ok = load_sensor_yaml(sensor_yaml_path, initial_pose_L_C);
        bool map_ok = line_map_path.empty() ? false : load_line_map(line_map_path);
        ready_ = sensor_ok && map_ok;
        alignment_ready_ = sensor_ok;
        if (!point_cloud_path.empty()) {
            bool pcl_ok = load_point_cloud(point_cloud_path);
            if (!pcl_ok) {
                spdlog::warn("[LineMap] Failed to load the dense point cloud; continuing with line segments without occlusion filtering.");
            }
            use_visibility_filter_ = pcl_ok && !dense_points_.empty();
            if (use_visibility_filter_) {
                spdlog::info("[LineMap] Loaded the dense point cloud: {} points, voxel size {:.2f} m",
                             dense_points_.size(), point_cloud_voxel_size_);
            }
        }
        if (ready_) {
            lsd_detector_ = cv::line_descriptor::LSDDetectorC::createLSDDetectorC();
#ifdef USE_AFM_TORCH
            if (use_afm_detector && afm_params && !afm_params->model_path.empty()) {
                afm_params_ = *afm_params;
                afm_detector_ = std::make_unique<AfmLineDetector>(afm_params_);
                if (!afm_detector_->initialize()) {
                    afm_detector_.reset();
                    spdlog::warn("[LineMap] Failed to initialize AFM line detection; falling back to LSD.");
                }
                else {
                    spdlog::info("[LineMap] AFM line detection is enabled.");
                }
            }
            else if (!use_afm_detector) {
                spdlog::info("[LineMap] AFM is disabled by configuration; using LSD.");
            }
            else if (!afm_params || afm_params->model_path.empty()) {
                spdlog::warn("[LineMap] No AFM model path was provided; using LSD.");
            }
#endif
        }
        return ready_;
    }

    bool is_ready() const { return ready_; }
    bool has_alignment() const { return alignment_ready_; }
    void enable_debug_projection(const std::string &dir_path) {
        if (dir_path.empty()) {
            debug_enabled_ = false;
            return;
        }
        debug_enabled_ = true;
        debug_dir_ = fs::path(dir_path);
        try {
            fs::create_directories(debug_dir_);
        }
        catch (const std::exception &e) {
            std::cerr << "[LineMap] Failed to create debug directory " << dir_path << ": " << e.what() << std::endl;
            debug_enabled_ = false;
        }
    }

    // Render 3D line segments from a supplied pose for end-to-end visualization.
    void dump_pose_only(const cv::Mat &raw_img,
                        const Eigen::Matrix4d &T_L_C,
                        double timestamp,
                        const std::string &suffix) const {
        if (!debug_enabled_) {
            return;
        }
        const std::vector<std::optional<Line3D>> *visible_lines = nullptr;
        if (use_visibility_filter_) {
            visible_lines = &compute_visible_lines(T_L_C);
        }
        dump_projection_overlay(raw_img, T_L_C, {}, {}, timestamp, suffix, visible_lines);
    }

    stella_vslam::Mat44_t compose_alignment(const stella_vslam::Mat44_t &T_Ws_C) const {
        Eigen::Matrix4d T_Ws_C_d = T_Ws_C.cast<double>();
        if (!alignment_computed_) {
            initialize_alignment(T_Ws_C_d);
        }
        return apply_alignment_to_pose(T_Ws_C, align_rot_, align_scale_, align_origin_map_);
    }

    void update_scale_with_refined_pose(const stella_vslam::Mat44_t &T_Ws_C,
                                        const stella_vslam::Mat44_t &T_L_C_refined) {
        Eigen::Matrix4d T_Ws_C_d = T_Ws_C.cast<double>();
        Eigen::Matrix4d T_L_C_refined_d = T_L_C_refined.cast<double>();
        if (!alignment_computed_) {
            initialize_alignment(T_Ws_C_d);
        }
        Eigen::Matrix3d R_map = T_L_C_refined_d.block<3, 3>(0, 0);
        Eigen::Vector3d t_map = T_L_C_refined_d.block<3, 1>(0, 3);
        Eigen::Vector3d c_map = -R_map.transpose() * t_map;
        if (!have_bootstrap_pose_) {
            // Use the first registered frame as the scale baseline and update from later displacements.
            bootstrap_center_ws_ = T_Ws_C_d.block<3, 1>(0, 3);
            bootstrap_center_map_ = c_map;
            have_bootstrap_pose_ = true;
            refresh_align_transform();
            std::cout << "[LineMap] Recorded the first-frame pose as the scale baseline." << std::endl;
        }
        update_rotation_from_pair(T_Ws_C_d, T_L_C_refined_d);
        update_scale_from_pair(T_Ws_C_d, T_L_C_refined_d);
        update_translation_bias(T_Ws_C_d, T_L_C_refined_d);
    }

    bool refine_pose(const stella_vslam::Mat44_t &T_Ws_C,
                     const std::optional<stella_vslam::Mat44_t> &T_L_C_pred,
                     const cv::Mat &raw_img,
                     double frame_timestamp,
                     stella_vslam::Mat44_t &T_L_C_refined,
                     double &mean_residual,
                     size_t &used_matches) {
        used_matches = 0;
        mean_residual = std::numeric_limits<double>::infinity();
        if (!ready_) {
            return false;
        }
        stella_vslam::Mat44_t T_L_C_init = T_L_C_pred ? *T_L_C_pred : compose_alignment(T_Ws_C);

        std::vector<cv::line_descriptor::KeyLine> keylines;
        detect_lines(raw_img, keylines);
        if (keylines.empty()) {
            return false;
        }
        std::vector<Line2D> lines2d = convert_keylines(keylines);
        if (lines2d.empty()) {
            return false;
        }
        const std::vector<std::optional<Line3D>> *visible_lines_init = nullptr;
        if (use_visibility_filter_) {
            visible_lines_init = &compute_visible_lines(T_L_C_init);
        }
        auto matches = find_initial_matches(T_L_C_init, lines2d, visible_lines_init);
        if (debug_enabled_) {
            dump_projection_overlay(raw_img, T_L_C_init, lines2d, matches, frame_timestamp, "init", visible_lines_init);
        }
        const size_t min_required = std::max<size_t>(3, min_matches_ / 2);
        if (matches.size() < min_required) {
            spdlog::debug("[LineMap] Initial line matches ({}) are below the minimum ({}).", matches.size(), min_required);
            return false;
        }
        if (matches.size() < min_matches_) {
            spdlog::debug("[LineMap] Initial line matches ({}) are below the preferred count ({}); continuing with relaxed optimization.", matches.size(), min_matches_);
        }
        // RANSAC-like pre-filter: retain up to max_matches_ low-residual inliers below the threshold.
        double ransac_thresh = dist_thresh_px_ * 1.5;
        matches = filter_inliers(T_L_C_init, matches, ransac_thresh, max_matches_);
        if (matches.size() < min_required) {
            spdlog::debug("[LineMap] Line matches after pre-filtering ({}) are below the minimum ({}).", matches.size(), min_required);
            return false;
        }
        if (matches.size() > max_matches_) {
            spdlog::debug("[LineMap] Truncating {} line matches to {}.", matches.size(), max_matches_);
            matches.resize(max_matches_);
        }

        Eigen::Matrix3d R_init = T_L_C_init.block<3, 3>(0, 0);
        Eigen::Vector3d t_init = T_L_C_init.block<3, 1>(0, 3);
        Eigen::Quaterniond q_init(R_init);

        double q[4] = {q_init.w(), q_init.x(), q_init.y(), q_init.z()};
        double t[3] = {t_init.x(), t_init.y(), t_init.z()};

        ceres::Problem problem;
        problem.AddParameterBlock(q, 4, new ceres::QuaternionParameterization());
        problem.AddParameterBlock(t, 3);

        // Apply the motion prior to the physical camera centre and orientation.
        // Directly penalising world->camera t is incorrect when the camera rotates.
        Eigen::Matrix3d R_prior = R_init;
        Eigen::Vector3d t_prior = t_init;
        if (T_L_C_pred) {
            R_prior = T_L_C_pred->block<3, 3>(0, 0);
            t_prior = T_L_C_pred->block<3, 1>(0, 3);
        }
        constexpr double inv_sigma_center = 1.0 / 0.15;
        constexpr double inv_sigma_rotation = 1.0 / (5.0 * M_PI / 180.0);
        ceres::CostFunction *pose_prior =
            new ceres::AutoDiffCostFunction<CameraPosePriorResidual, 6, 4, 3>(
                new CameraPosePriorResidual(R_prior, t_prior,
                                            inv_sigma_center, inv_sigma_rotation));
        problem.AddResidualBlock(pose_prior, new ceres::HuberLoss(1.0), q, t);

        for (const auto &match : matches) {
            ceres::CostFunction *cost_function =
                new ceres::AutoDiffCostFunction<LineProjectionResidual, 2, 4, 3>(
                    new LineProjectionResidual(match.line2d.line_param,
                                               match.line3d.start,
                                               match.line3d.end,
                                               align_cfg_.K));
            problem.AddResidualBlock(cost_function, new ceres::HuberLoss(dist_thresh_px_), q, t);
        }

        ceres::Solver::Options options;
        options.max_num_iterations = 60;
        options.function_tolerance = 1e-9;
        options.gradient_tolerance = 1e-10;
        options.parameter_tolerance = 1e-9;
        options.linear_solver_type = ceres::DENSE_QR;
        options.minimizer_progress_to_stdout = false;
        ceres::Solver::Summary summary;
        ceres::Solve(options, &problem, &summary);
        if (!summary.IsSolutionUsable()) {
            if (debug_enabled_) {
                dump_projection_overlay(raw_img, T_L_C_init, lines2d, matches, frame_timestamp, "solver_fail", visible_lines_init);
            }
            return false;
        }

        Eigen::Quaterniond q_res(q[0], q[1], q[2], q[3]);
        q_res.normalize();
        Eigen::Matrix4d T_L_C_refined_d = Eigen::Matrix4d::Identity();
        T_L_C_refined_d.block<3, 3>(0, 0) = q_res.toRotationMatrix();
        T_L_C_refined_d.block<3, 1>(0, 3) = Eigen::Vector3d(t[0], t[1], t[2]);

        // Filter inliers after optimization and optionally run one more optimization pass.
        auto inliers_after = filter_inliers(T_L_C_refined_d, matches, dist_thresh_px_, max_matches_);
        if (inliers_after.size() >= min_required && inliers_after.size() < matches.size()) {
            matches = inliers_after;
            // Run the optimizer again using only the inliers.
            ceres::Problem problem2;
            problem2.AddParameterBlock(q, 4, new ceres::QuaternionParameterization());
            problem2.AddParameterBlock(t, 3);
            ceres::CostFunction *pose_prior2 =
                new ceres::AutoDiffCostFunction<CameraPosePriorResidual, 6, 4, 3>(
                    new CameraPosePriorResidual(R_prior, t_prior,
                                                inv_sigma_center, inv_sigma_rotation));
            problem2.AddResidualBlock(pose_prior2, new ceres::HuberLoss(1.0), q, t);
            for (const auto &match : matches) {
                ceres::CostFunction *cost_function =
                    new ceres::AutoDiffCostFunction<LineProjectionResidual, 2, 4, 3>(
                        new LineProjectionResidual(match.line2d.line_param,
                                                   match.line3d.start,
                                                   match.line3d.end,
                                                   align_cfg_.K));
                problem2.AddResidualBlock(cost_function, new ceres::HuberLoss(dist_thresh_px_), q, t);
            }
            ceres::Solve(options, &problem2, &summary);
            q_res = Eigen::Quaterniond(q[0], q[1], q[2], q[3]);
            q_res.normalize();
            T_L_C_refined_d.block<3, 3>(0, 0) = q_res.toRotationMatrix();
            T_L_C_refined_d.block<3, 1>(0, 3) = Eigen::Vector3d(t[0], t[1], t[2]);
        }

        mean_residual = compute_mean_residual(T_L_C_refined_d, matches);
        used_matches = matches.size();
        const double residual_thresh_relaxed = dist_thresh_px_;
        if (!std::isfinite(mean_residual) || mean_residual > residual_thresh_relaxed) {
            if (debug_enabled_) {
                const auto *visible_lines_refined = use_visibility_filter_
                                                        ? &compute_visible_lines(T_L_C_refined_d)
                                                        : visible_lines_init;
                dump_projection_overlay(raw_img, T_L_C_refined_d, lines2d, matches, frame_timestamp, "residual_high", visible_lines_refined);
            }
            return false;
        }

        // A low line residual alone can select a repeated wall/ceiling
        // structure.  Reject solutions that make an implausibly large jump
        // away from the SLAM-propagated PnL prior.
        const Eigen::Vector3d center_prior = -R_prior.transpose() * t_prior;
        const Eigen::Matrix3d R_result = T_L_C_refined_d.block<3, 3>(0, 0);
        const Eigen::Vector3d t_result = T_L_C_refined_d.block<3, 1>(0, 3);
        const Eigen::Vector3d center_result = -R_result.transpose() * t_result;
        const double centre_jump_m = (center_result - center_prior).norm();
        const double rotation_jump_rad =
            Eigen::AngleAxisd(R_prior.transpose() * R_result).angle();
        constexpr double kMaxPriorCentreCorrectionM = 0.20;
        constexpr double kMaxPriorRotationCorrectionRad = 8.0 * M_PI / 180.0;
        if (centre_jump_m > kMaxPriorCentreCorrectionM ||
            rotation_jump_rad > kMaxPriorRotationCorrectionRad) {
            spdlog::debug(
                "[LineMap] Rejected a PnL pose jump: centre={:.3f} m rotation={:.2f} deg",
                centre_jump_m, rotation_jump_rad * 180.0 / M_PI);
            return false;
        }

        if (debug_enabled_) {
            const auto *visible_lines_refined = use_visibility_filter_
                                                    ? &compute_visible_lines(T_L_C_refined_d)
                                                    : visible_lines_init;
            dump_projection_overlay(raw_img, T_L_C_refined_d, lines2d, matches, frame_timestamp, "refined", visible_lines_refined);
        }
        T_L_C_refined = T_L_C_refined_d;
        return true;
    }

private:
    struct VoxelKey {
        std::int64_t x = 0;
        std::int64_t y = 0;
        std::int64_t z = 0;
        bool operator==(const VoxelKey &other) const {
            return x == other.x && y == other.y && z == other.z;
        }
    };

    struct VoxelKeyHash {
        std::size_t operator()(const VoxelKey &k) const {
            std::size_t h1 = std::hash<std::int64_t>()(k.x);
            std::size_t h2 = std::hash<std::int64_t>()(k.y);
            std::size_t h3 = std::hash<std::int64_t>()(k.z);
            return h1 ^ (h2 << 1) ^ (h3 << 7);
        }
    };

    bool alignment_ready_ = false;
    bool ready_ = false;
    LineMapAlignmentConfig align_cfg_;
    std::vector<Line3D> map_lines_;
    std::vector<Eigen::Vector3d> dense_points_;
    double angle_thresh_rad_ = 0.10471976;      // baseline angular threshold in radians (~6 degrees)
    double dist_thresh_px_ = 8.0;               // sum of endpoint-to-line distances in pixels
    size_t min_matches_ = 8;
    size_t max_matches_ = 80;
    size_t max_lines2d_ = 220;
    double min_direction_spread_ = 0.001;       // warning threshold; does not reject a pose
    double point_cloud_voxel_size_ = 0.01;
    double occlusion_margin_ = 0.05;
    int occlusion_samples_ = 24;
    double min_visible_ratio_ = 0.1;
    double min_visible_length_m_ = 0.05;
    bool use_visibility_filter_ = false;
    bool use_flow_filter_ = true;
    double flow_gate_radius_px_ = 40.0;
    double flow_err_thresh_ = 12.0;
    int flow_min_tracks_ = 6;
    cv::Ptr<cv::line_descriptor::LSDDetectorC> lsd_detector_;
    mutable bool alignment_computed_ = false;
    mutable Eigen::Matrix4d align_transform_ = Eigen::Matrix4d::Identity();
    mutable Eigen::Matrix3d align_rot_ = Eigen::Matrix3d::Identity();
    mutable Eigen::Vector3d align_origin_map_ = Eigen::Vector3d::Zero();
    mutable double align_scale_ = 1.0;
    mutable bool scale_initialized_ = false;
    mutable bool rotation_refined_ = false;
    bool debug_enabled_ = false;
    fs::path debug_dir_;
    bool have_bootstrap_pose_ = false;
    Eigen::Vector3d bootstrap_center_ws_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d bootstrap_center_map_ = Eigen::Vector3d::Zero();
    Eigen::Matrix4d initial_pose_L_C_ = Eigen::Matrix4d::Identity();
    bool initial_pose_set_ = false;
#ifdef USE_AFM_TORCH
    std::unique_ptr<AfmLineDetector> afm_detector_;
    AfmDetectorParams afm_params_;
#endif
    mutable cv::Mat undist_map1_;
    mutable cv::Mat undist_map2_;
    mutable bool undist_map_ready_ = false;
    mutable std::vector<std::optional<Line3D>> visible_lines_cache_;
    mutable std::vector<float> depth_buffer_;
    mutable cv::Mat prev_undistorted_gray_;
    mutable std::vector<cv::Point2f> prev_midpoints_ud_;

    bool ensure_undistort_maps(const cv::Size &size) const {
        if (align_cfg_.skip_undistort) {
            return false;
        }
        if (align_cfg_.cv_K.empty()) {
            return false;
        }
        if (undist_map_ready_ && undist_map1_.size() == size && undist_map2_.size() == size) {
            return true;
        }
        // Match afm/detect_2d_line.cpp: undistort with alpha=0 and retain the original size.
        cv::Mat new_K = cv::getOptimalNewCameraMatrix(align_cfg_.cv_K,
                                                      align_cfg_.dist_coeffs,
                                                      size,
                                                      0.0);  // alpha=0 minimizes black borders
        align_cfg_.cv_K_optimal = new_K;
        // Detection and map projection must use one undistorted pixel plane.
        cv::cv2eigen(new_K, align_cfg_.K);
        cv::initUndistortRectifyMap(align_cfg_.cv_K, align_cfg_.dist_coeffs, cv::Mat(),
                                    new_K, size,
                                    CV_32FC1, undist_map1_, undist_map2_);
        undist_map_ready_ = !undist_map1_.empty() && !undist_map2_.empty();
        // Keep matching and projection in the same undistorted pixel plane and image size.
        align_cfg_.image_width = size.width;
        align_cfg_.image_height = size.height;
        return undist_map_ready_;
    }

    cv::Point2f undist_to_raw(const cv::Point2f &pt_ud) const {
        if (!undist_map_ready_) {
            return pt_ud;
        }
        const int x = std::clamp(static_cast<int>(std::round(pt_ud.x)), 0, undist_map1_.cols - 1);
        const int y = std::clamp(static_cast<int>(std::round(pt_ud.y)), 0, undist_map1_.rows - 1);
        float rx = undist_map1_.at<float>(y, x);
        float ry = undist_map2_.at<float>(y, x);
        return cv::Point2f(rx, ry);
    }

    cv::Point2f raw_to_undist(const cv::Point2f &pt_raw) const {
        if (align_cfg_.cv_K.empty()) {
            return pt_raw;
        }
        cv::Mat pts_in(1, 1, CV_32FC2);
        pts_in.at<cv::Vec2f>(0, 0) = cv::Vec2f(pt_raw.x, pt_raw.y);
        cv::Mat pts_out;
        const cv::Mat &P = align_cfg_.cv_K_optimal.empty() ? align_cfg_.cv_K : align_cfg_.cv_K_optimal;
        cv::undistortPoints(pts_in, pts_out, align_cfg_.cv_K, align_cfg_.dist_coeffs, cv::Mat(), P);
        cv::Vec2f out = pts_out.at<cv::Vec2f>(0, 0);
        return cv::Point2f(out[0], out[1]);
    }

    void initialize_alignment(const Eigen::Matrix4d &T_Ws_C_d) const {
        // T_Ws_C_d is T^Ws_C (camera -> SLAM world).
        Eigen::Matrix3d R_ws_c = T_Ws_C_d.block<3, 3>(0, 0);
        Eigen::Vector3d c_ws = T_Ws_C_d.block<3, 1>(0, 3);
        Eigen::Matrix3d R_map = initial_pose_L_C_.block<3, 3>(0, 0);
        Eigen::Vector3d t_map = initial_pose_L_C_.block<3, 1>(0, 3);
        const Eigen::Vector3d c_map = -R_map.transpose() * t_map;
        align_rot_ = R_map.transpose() * R_ws_c.transpose();
        align_scale_ = 1.0;
        align_origin_map_ = c_map - align_scale_ * align_rot_ * c_ws;
        scale_initialized_ = false;
        rotation_refined_ = false;
        alignment_computed_ = true;
        refresh_align_transform();
        std::cout << "[LineMap] First-frame alignment matrix:\n" << align_transform_ << std::endl;
    }

    void update_rotation_from_pair(const Eigen::Matrix4d &T_Ws_C_d,
                                   const Eigen::Matrix4d &T_L_C_refined_d) {
        Eigen::Matrix3d R_ws_c = T_Ws_C_d.block<3, 3>(0, 0);
        Eigen::Matrix3d R_map = T_L_C_refined_d.block<3, 3>(0, 0);
        Eigen::Matrix3d R_align_est = R_map.transpose() * R_ws_c.transpose();
        Eigen::Quaterniond q_current(align_rot_);
        Eigen::Quaterniond q_est(R_align_est);
        if (q_current.dot(q_est) < 0.0) {
            q_est.coeffs() *= -1.0;
        }
        if (!rotation_refined_) {
            align_rot_ = q_est.normalized().toRotationMatrix();
            rotation_refined_ = true;
            std::cout << "[LineMap] Initialized rotation calibration." << std::endl;
            refresh_align_transform();
            return;
        }
        constexpr double rot_alpha = 0.15;
        Eigen::Quaterniond q_updated = q_current.slerp(rot_alpha, q_est);
        q_updated.normalize();
        align_rot_ = q_updated.toRotationMatrix();
        refresh_align_transform();
    }

    void update_scale_from_pair(const Eigen::Matrix4d &T_Ws_C_d,
                                const Eigen::Matrix4d &T_L_C_refined_d) {
        Eigen::Vector3d c_ws = T_Ws_C_d.block<3, 1>(0, 3);
        Eigen::Matrix3d R_map = T_L_C_refined_d.block<3, 3>(0, 0);
        Eigen::Vector3d t_map = T_L_C_refined_d.block<3, 1>(0, 3);
        Eigen::Vector3d delta_ws = align_rot_ * (c_ws - bootstrap_center_ws_);
        Eigen::Vector3d delta_map = (-R_map.transpose() * t_map) - bootstrap_center_map_;
        double denom = delta_ws.squaredNorm();
        if (denom < 1e-8) {
            return;
        }
        double s_est = delta_map.dot(delta_ws) / denom;
        if (!std::isfinite(s_est) || s_est <= 1e-6) {
            return;
        }
        double prev_scale = align_scale_;
        if (!scale_initialized_) {
            align_scale_ = s_est;
            scale_initialized_ = true;
            std::cout << "[LineMap] Initialized scale factor: " << align_scale_ << std::endl;
            refresh_align_transform();
        }
        else {
            constexpr double alpha = 0.2;
            align_scale_ = (1.0 - alpha) * align_scale_ + alpha * s_est;
            double rel_change = prev_scale > 1e-9
                                    ? std::abs(align_scale_ - prev_scale) / prev_scale
                                    : std::abs(align_scale_ - prev_scale);
            if (rel_change > 0.05) {
                std::cout << "[LineMap] Updated scale factor: " << align_scale_
                          << " (estimate=" << s_est << ")" << std::endl;
            }
            refresh_align_transform();
        }
    }

    void update_translation_bias(const Eigen::Matrix4d &T_Ws_C_d,
                                 const Eigen::Matrix4d &T_L_C_refined_d) {
        Eigen::Matrix3d R_map = T_L_C_refined_d.block<3, 3>(0, 0);
        Eigen::Vector3d t_map = T_L_C_refined_d.block<3, 1>(0, 3);
        Eigen::Vector3d c_ws = T_Ws_C_d.block<3, 1>(0, 3);
        Eigen::Vector3d c_map = -R_map.transpose() * t_map;
        Eigen::Vector3d desired_origin = c_map - align_scale_ * align_rot_ * c_ws;
        constexpr double beta = 0.2;
        align_origin_map_ = (1.0 - beta) * align_origin_map_ + beta * desired_origin;
        refresh_align_transform();
    }

    void refresh_align_transform() const {
        Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
        T.block<3, 3>(0, 0) = align_scale_ * align_rot_;
        T.block<3, 1>(0, 3) = align_origin_map_;
        align_transform_ = T;
    }

    static double direction_spread(const std::vector<Line3D> &lines) {
        if (lines.size() < 2) {
            return 0.0;
        }
        Eigen::MatrixXd dirs(lines.size(), 3);
        for (size_t i = 0; i < lines.size(); ++i) {
            Eigen::Vector3d dir = lines[i].end - lines[i].start;
            double n = dir.norm();
            if (n < 1e-6) {
                dir = Eigen::Vector3d::Zero();
            }
            else {
                dir /= n;
            }
            dirs.row(i) = dir.transpose();
        }
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(dirs, Eigen::ComputeThinV);
        auto singular = svd.singularValues();
        return singular.minCoeff();
    }

    void dump_projection_overlay(const cv::Mat &raw_img,
                                 const Eigen::Matrix4d &T_L_C,
                                 const std::vector<Line2D> &lines2d,
                                 const std::vector<PairMatch> &matches,
                                 double timestamp,
                                 const std::string &suffix,
                                 const std::vector<std::optional<Line3D>> *visible_lines = nullptr) const {
        if (!debug_enabled_) {
            return;
        }
        if (raw_img.empty()) {
            return;
        }
        // Visualize the undistorted image used by AFM.
        cv::Mat canvas_gray;
        if (ensure_undistort_maps(raw_img.size())) {
            cv::remap(raw_img, canvas_gray, undist_map1_, undist_map2_, cv::INTER_LINEAR);
        }
        else if (!align_cfg_.skip_undistort && !align_cfg_.cv_K.empty() && !align_cfg_.dist_coeffs.empty()) {
            cv::undistort(raw_img, canvas_gray, align_cfg_.cv_K, align_cfg_.dist_coeffs,
                          align_cfg_.cv_K_optimal.empty() ? align_cfg_.cv_K : align_cfg_.cv_K_optimal);
        }
        else {
            canvas_gray = raw_img;
        }
        cv::Mat canvas;
        if (canvas_gray.channels() == 1) {
            cv::cvtColor(canvas_gray, canvas, cv::COLOR_GRAY2BGR);
        }
        else {
            canvas = canvas_gray.clone();
        }
        Eigen::Matrix3d R = T_L_C.block<3, 3>(0, 0);
        Eigen::Vector3d t = T_L_C.block<3, 1>(0, 3);
        const Eigen::Matrix3d &K_draw = align_cfg_.K;

        std::unordered_set<size_t> matched_3d;
        std::unordered_set<size_t> matched_2d;
        for (const auto &match : matches) {
            if (match.idx3d < map_lines_.size()) {
                matched_3d.insert(match.idx3d);
            }
            matched_2d.insert(match.idx2d);
        }

        const bool use_visible = visible_lines && visible_lines->size() == map_lines_.size();

        // Draw all 3D map lines in red and matched lines thicker using undistorted intrinsics.
        for (size_t idx = 0; idx < map_lines_.size(); ++idx) {
            const Line3D *line_ptr = &map_lines_[idx];
            if (use_visible) {
                const auto &opt_line = visible_lines->at(idx);
                if (!opt_line) {
                    continue;
                }
                line_ptr = &opt_line.value();
            }
            const auto &line3d = *line_ptr;
            Eigen::Vector3d ps = R * line3d.start + t;
            Eigen::Vector3d pe = R * line3d.end + t;
            if (ps.z() <= 1e-6 || pe.z() <= 1e-6) {
                continue;
            }
            Eigen::Vector3d proj_s = K_draw * ps;
            Eigen::Vector3d proj_e = K_draw * pe;
            Eigen::Vector2d p1(proj_s.x() / proj_s.z(), proj_s.y() / proj_s.z());
            Eigen::Vector2d p2(proj_e.x() / proj_e.z(), proj_e.y() / proj_e.z());
            cv::Point pt1(static_cast<int>(std::round(p1.x())), static_cast<int>(std::round(p1.y())));
            cv::Point pt2(static_cast<int>(std::round(p2.x())), static_cast<int>(std::round(p2.y())));
            const int thickness = matched_3d.count(idx) ? 3 : 1;
            cv::line(canvas, pt1, pt2, cv::Scalar(0, 0, 255), thickness, cv::LINE_AA);
        }

        // Detected 2D lines already use the undistorted pixel plane.
        for (const auto &line2d : lines2d) {
            cv::Point pt1(static_cast<int>(std::round(line2d.start.x())),
                          static_cast<int>(std::round(line2d.start.y())));
            cv::Point pt2(static_cast<int>(std::round(line2d.end.x())),
                          static_cast<int>(std::round(line2d.end.y())));
            const int thickness = matched_2d.count(line2d.index) ? 3 : 1;
            cv::line(canvas, pt1, pt2, cv::Scalar(0, 255, 0), thickness, cv::LINE_AA);
        }
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3) << timestamp << "_" << suffix << ".png";
        const auto out_path = debug_dir_ / oss.str();
        try {
            cv::imwrite(out_path.string(), canvas);
        }
        catch (const std::exception &e) {
            std::cerr << "[LineMap] Failed to write the projection visualization: " << e.what() << std::endl;
        }
    }

    bool load_sensor_yaml(const std::string &path,
                          const std::optional<Eigen::Matrix4d> &initial_pose_L_C) {
        // Read intrinsics and distortion only from the supplied YAML; take the initial pose from arguments.
        if (path.empty()) {
            std::cerr << "[LineMap] No camera-configuration YAML was provided." << std::endl;
            return false;
        }
        const std::string &yaml_path = path;
        try {
            YAML::Node node = YAML::LoadFile(yaml_path);
            YAML::Node cam = node["Camera"];
            if (!cam) {
                throw std::runtime_error("The camera configuration is missing the Camera node.");
            }

            auto require_scalar = [](const YAML::Node &parent, const char *key) -> double {
                if (!parent[key]) {
                    throw std::runtime_error(std::string("The camera configuration is missing Camera/") + key);
                }
                return parent[key].as<double>();
            };

            double fx = require_scalar(cam, "fx");
            double fy = require_scalar(cam, "fy");
            double cx = require_scalar(cam, "cx");
            double cy = require_scalar(cam, "cy");
            align_cfg_.cv_K = (cv::Mat_<double>(3, 3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
            cv::cv2eigen(align_cfg_.cv_K, align_cfg_.K);

            align_cfg_.dist_coeffs.release();
            std::vector<double> coeffs;
            coeffs.push_back(cam["k1"] ? cam["k1"].as<double>() : 0.0);
            coeffs.push_back(cam["k2"] ? cam["k2"].as<double>() : 0.0);
            coeffs.push_back(cam["p1"] ? cam["p1"].as<double>() : 0.0);
            coeffs.push_back(cam["p2"] ? cam["p2"].as<double>() : 0.0);
            if (cam["k3"]) {
                coeffs.push_back(cam["k3"].as<double>());
            }
            if (!coeffs.empty()) {
                align_cfg_.dist_coeffs = cv::Mat(1, static_cast<int>(coeffs.size()), CV_64F);
                std::copy(coeffs.begin(), coeffs.end(), align_cfg_.dist_coeffs.ptr<double>());
            }

            align_cfg_.image_width = cam["cols"] ? cam["cols"].as<int>() : 0;
            align_cfg_.image_height = cam["rows"] ? cam["rows"].as<int>() : 0;

            std::cout << "[LineMap] Loaded camera intrinsics and distortion coefficients: " << yaml_path << std::endl;

            Eigen::Matrix4d T_init = Eigen::Matrix4d::Identity();
            if (initial_pose_L_C) {
                T_init = *initial_pose_L_C;
                initial_pose_set_ = true;
                std::cout << "[LineMap] Using the initial pose supplied by the command line (T_cw)." << std::endl;
            }
            else {
                initial_pose_set_ = false;
                std::cout << "[LineMap] No initial pose was provided; using the identity pose." << std::endl;
            }

            align_cfg_.R_L_Ws = T_init.block<3, 3>(0, 0);
            align_cfg_.t_L_Ws = T_init.block<3, 1>(0, 3);
            initial_pose_L_C_ = T_init;

            return true;
        }
        catch (const std::exception &e) {
            std::cerr << "[LineMap] Failed to parse EuRoC_mono.yaml or the initial pose: " << e.what() << std::endl;
            return false;
        }
    }

    bool load_line_map(const std::string &path) {
        std::ifstream fin(path);
        if (!fin.is_open()) {
            std::cerr << "[LineMap] Could not open line_3d.txt: " << path << std::endl;
            return false;
        }
        map_lines_.clear();
        double x1, y1, z1, x2, y2, z2;
        while (fin >> x1 >> y1 >> z1 >> x2 >> y2 >> z2) {
            Line3D line;
            line.start = Eigen::Vector3d(x1, y1, z1);
            line.end = Eigen::Vector3d(x2, y2, z2);
            // Remove line segments shorter than 0.2 m.
            if ((line.end - line.start).norm() >= 0.2) {
                map_lines_.push_back(line);
            }
        }
        if (map_lines_.empty()) {
            std::cerr << "[LineMap] line_3d contains no data." << std::endl;
            return false;
        }
        return true;
    }

    bool load_point_cloud(const std::string &path) {
        dense_points_.clear();
        std::ifstream fin(path);
        if (!fin.is_open()) {
            std::cerr << "[LineMap] Could not open the dense point-cloud PLY: " << path << std::endl;
            return false;
        }
        std::string line;
        bool header_done = false;
        bool is_ascii = false;
        std::size_t vertex_count = 0;
        while (std::getline(fin, line)) {
            if (line.rfind("format", 0) == 0 && line.find("ascii") != std::string::npos) {
                is_ascii = true;
            }
            if (line.rfind("element vertex", 0) == 0) {
                std::istringstream iss(line);
                std::string tmp;
                iss >> tmp >> tmp >> vertex_count;
            }
            if (line == "end_header") {
                header_done = true;
                break;
            }
        }
        if (!header_done) {
            std::cerr << "[LineMap] The PLY header is incomplete: " << path << std::endl;
            return false;
        }
        if (!is_ascii) {
            spdlog::warn("[LineMap] Only ASCII PLY is supported; attempting to read the current format anyway.");
        }
        if (vertex_count == 0) {
            std::cerr << "[LineMap] The PLY header does not contain a vertex count: " << path << std::endl;
            return false;
        }

        struct VoxelAccum {
            Eigen::Vector3d sum = Eigen::Vector3d::Zero();
            int count = 0;
        };

        const bool use_voxel = point_cloud_voxel_size_ > 1e-6;
        std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash> voxels;
        if (use_voxel) {
            voxels.reserve(static_cast<std::size_t>(vertex_count * 0.3));
        }
        std::size_t loaded = 0;
        const double inv_voxel = use_voxel ? 1.0 / point_cloud_voxel_size_ : 0.0;
        while (loaded < vertex_count && std::getline(fin, line)) {
            if (line.empty()) {
                continue;
            }
            std::istringstream iss(line);
            double x = 0.0;
            double y = 0.0;
            double z = 0.0;
            if (!(iss >> x >> y >> z)) {
                continue;
            }
            if (use_voxel) {
                VoxelKey key{
                    static_cast<std::int64_t>(std::floor(x * inv_voxel)),
                    static_cast<std::int64_t>(std::floor(y * inv_voxel)),
                    static_cast<std::int64_t>(std::floor(z * inv_voxel))};
                auto &acc = voxels[key];
                acc.sum += Eigen::Vector3d(x, y, z);
                acc.count += 1;
            }
            else {
                dense_points_.push_back(Eigen::Vector3d(x, y, z));
            }
            ++loaded;
        }

        if (use_voxel) {
            dense_points_.reserve(voxels.size());
            for (const auto &kv : voxels) {
                if (kv.second.count <= 0) {
                    continue;
                }
                dense_points_.push_back(kv.second.sum / static_cast<double>(kv.second.count));
            }
        }

        if (dense_points_.empty()) {
            std::cerr << "[LineMap] The dense point cloud is empty or could not be parsed: " << path << std::endl;
            return false;
        }

        spdlog::info("[LineMap] Read PLY point cloud: {} original points, {} after filtering (voxel {:.3f} m)",
                     vertex_count, dense_points_.size(), point_cloud_voxel_size_);
        return true;
    }

    std::optional<Line3D> clip_line_with_depth(const Line3D &line,
                                               const Eigen::Matrix3d &R,
                                               const Eigen::Vector3d &t,
                                               const std::vector<float> &depth_buffer,
                                               int width,
                                               int height) const {
        const int samples = std::max(2, occlusion_samples_);
        const double fx = align_cfg_.K(0, 0);
        const double fy = align_cfg_.K(1, 1);
        const double cx = align_cfg_.K(0, 2);
        const double cy = align_cfg_.K(1, 2);
        std::vector<double> ts(samples + 1, 0.0);
        std::vector<bool> visible(samples + 1, false);
        bool any_in_frame = false;

        for (int i = 0; i <= samples; ++i) {
            double alpha = static_cast<double>(i) / static_cast<double>(samples);
            ts[i] = alpha;
            Eigen::Vector3d pw = line.start * (1.0 - alpha) + line.end * alpha;
            Eigen::Vector3d pc = R * pw + t;
            if (pc.z() <= 1e-6) {
                continue;
            }
            double invz = 1.0 / pc.z();
            int u = static_cast<int>(std::round(fx * pc.x() * invz + cx));
            int v = static_cast<int>(std::round(fy * pc.y() * invz + cy));
            if (u < 0 || u >= width || v < 0 || v >= height) {
                continue;
            }
            any_in_frame = true;
            const float depth = depth_buffer[static_cast<std::size_t>(v * width + u)];
            double threshold = std::isfinite(depth)
                                   ? static_cast<double>(depth) + occlusion_margin_
                                   : std::numeric_limits<double>::infinity();
            visible[i] = pc.z() <= threshold;
        }

        if (!any_in_frame) {
            return std::nullopt;
        }

        size_t best_start = 0;
        size_t best_end = 0;
        double best_span = -1.0;
        size_t idx = 0;
        while (idx < visible.size()) {
            if (!visible[idx]) {
                ++idx;
                continue;
            }
            size_t j = idx;
            while (j < visible.size() && visible[j]) {
                ++j;
            }
            double span = ts[j - 1] - ts[idx];
            if (span > best_span) {
                best_span = span;
                best_start = idx;
                best_end = j - 1;
            }
            idx = j;
        }

        if (best_span <= 0.0) {
            return std::nullopt;
        }

        double full_len = (line.end - line.start).norm();
        double visible_len = full_len * best_span;
        if (best_span < min_visible_ratio_ || visible_len < min_visible_length_m_) {
            return std::nullopt;
        }

        double t_start = ts[best_start];
        double t_end = ts[best_end];
        Line3D clipped;
        clipped.start = line.start * (1.0 - t_start) + line.end * t_start;
        clipped.end = line.start * (1.0 - t_end) + line.end * t_end;
        return clipped;
    }

    const std::vector<std::optional<Line3D>> &compute_visible_lines(const Eigen::Matrix4d &T_L_C) const {
        if (visible_lines_cache_.size() != map_lines_.size()) {
            visible_lines_cache_.assign(map_lines_.size(), std::nullopt);
        }
        if (!use_visibility_filter_ || dense_points_.empty() || align_cfg_.image_width <= 0 || align_cfg_.image_height <= 0) {
            for (size_t i = 0; i < map_lines_.size(); ++i) {
                visible_lines_cache_[i] = map_lines_[i];
            }
            return visible_lines_cache_;
        }

        const int width = align_cfg_.image_width;
        const int height = align_cfg_.image_height;
        depth_buffer_.assign(static_cast<std::size_t>(width * height), std::numeric_limits<float>::infinity());
        Eigen::Matrix3d R = T_L_C.block<3, 3>(0, 0);
        Eigen::Vector3d t = T_L_C.block<3, 1>(0, 3);
        const double fx = align_cfg_.K(0, 0);
        const double fy = align_cfg_.K(1, 1);
        const double cx = align_cfg_.K(0, 2);
        const double cy = align_cfg_.K(1, 2);

        for (const auto &pw : dense_points_) {
            Eigen::Vector3d pc = R * pw + t;
            if (pc.z() <= 1e-6) {
                continue;
            }
            double invz = 1.0 / pc.z();
            int u = static_cast<int>(std::round(fx * pc.x() * invz + cx));
            int v = static_cast<int>(std::round(fy * pc.y() * invz + cy));
            if (u < 0 || u >= width || v < 0 || v >= height) {
                continue;
            }
            float &depth = depth_buffer_[static_cast<std::size_t>(v * width + u)];
            if (pc.z() < depth) {
                depth = static_cast<float>(pc.z());
            }
        }

        for (size_t i = 0; i < map_lines_.size(); ++i) {
            visible_lines_cache_[i] = clip_line_with_depth(map_lines_[i], R, t, depth_buffer_, width, height);
            if (!visible_lines_cache_[i]) {
                // The line is outside the view or fully occluded.
            }
        }
        return visible_lines_cache_;
    }

    void detect_lines(const cv::Mat &raw_img, std::vector<cv::line_descriptor::KeyLine> &keylines) const {
        cv::Mat bgr_img;
        if (raw_img.channels() == 3) {
            bgr_img = raw_img;
        }
        else {
            cv::cvtColor(raw_img, bgr_img, cv::COLOR_GRAY2BGR);
        }

        cv::Mat undistorted_bgr;
        if (ensure_undistort_maps(bgr_img.size())) {
            cv::remap(bgr_img, undistorted_bgr, undist_map1_, undist_map2_, cv::INTER_LINEAR);
        }
        else {
            undistorted_bgr = bgr_img;
        }
        cv::Mat undistorted_gray;
        cv::cvtColor(undistorted_bgr, undistorted_gray, cv::COLOR_BGR2GRAY);

        // Compute optical flow to constrain the matching region.
        std::vector<cv::Point2f> flow_pred;
        std::vector<uchar> flow_status;
        std::vector<float> flow_err;
        if (use_flow_filter_ && !prev_undistorted_gray_.empty() && !prev_midpoints_ud_.empty() &&
            prev_undistorted_gray_.size() == undistorted_gray.size()) {
            try {
                cv::calcOpticalFlowPyrLK(prev_undistorted_gray_, undistorted_gray,
                                         prev_midpoints_ud_, flow_pred, flow_status, flow_err,
                                         cv::Size(21, 21), 3,
                                         cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01),
                                         cv::OPTFLOW_LK_GET_MIN_EIGENVALS, 1e-4);
            }
            catch (const std::exception &e) {
                spdlog::warn("[LineMap] Optical-flow computation failed: {}", e.what());
                flow_pred.clear();
            }
        }
        int good_flow_cnt = 0;
        for (size_t i = 0; i < flow_status.size(); ++i) {
            if (flow_status[i] && flow_err[i] <= flow_err_thresh_) {
                ++good_flow_cnt;
            }
        }
        const bool flow_gate_enabled = use_flow_filter_ && good_flow_cnt >= flow_min_tracks_ && !flow_pred.empty();
        auto pass_flow_gate = [&](const cv::Point2f &mid_ud) {
            if (!flow_gate_enabled) {
                return true;
            }
            const float rad2 = static_cast<float>(flow_gate_radius_px_ * flow_gate_radius_px_);
            for (size_t i = 0; i < flow_pred.size(); ++i) {
                if (!flow_status[i] || flow_err[i] > flow_err_thresh_) {
                    continue;
                }
                float dx = flow_pred[i].x - mid_ud.x;
                float dy = flow_pred[i].y - mid_ud.y;
                float dist2 = dx * dx + dy * dy;
                if (dist2 <= rad2) {
                    return true;
                }
            }
            return false;
        };

        std::vector<cv::Point2f> curr_midpoints_ud;
        curr_midpoints_ud.reserve(300);

#ifdef USE_AFM_TORCH
        if (afm_detector_) {
            auto lines_afm = afm_detector_->detect(undistorted_bgr);
            spdlog::info("[LineMap][AFM] Detected {} line segments.", lines_afm.size());
            keylines.clear();
            keylines.reserve(lines_afm.size());
            for (const auto &ln : lines_afm) {
                // AFM runs on the undistorted image; keep this pixel plane.
                cv::Point2f p1_ud(ln[0], ln[1]);
                cv::Point2f p2_ud(ln[2], ln[3]);
                cv::line_descriptor::KeyLine kl;
                kl.startPointX = p1_ud.x;
                kl.startPointY = p1_ud.y;
                kl.endPointX = p2_ud.x;
                kl.endPointY = p2_ud.y;
                kl.sPointInOctaveX = kl.startPointX;
                kl.sPointInOctaveY = kl.startPointY;
                kl.ePointInOctaveX = kl.endPointX;
                kl.ePointInOctaveY = kl.endPointY;
                kl.lineLength = std::sqrt((kl.startPointX - kl.endPointX) * (kl.startPointX - kl.endPointX) +
                                          (kl.startPointY - kl.endPointY) * (kl.startPointY - kl.endPointY));
                kl.angle = std::atan2(kl.endPointY - kl.startPointY, kl.endPointX - kl.startPointX);
                kl.class_id = static_cast<int>(keylines.size());
                kl.octave = 0;
                kl.response = kl.lineLength;
                kl.pt = cv::Point2f((kl.startPointX + kl.endPointX) * 0.5f,
                                    (kl.startPointY + kl.endPointY) * 0.5f);
                kl.numOfPixels = static_cast<int>(kl.lineLength);
                cv::Point2f mid_ud = kl.pt;
                if (!pass_flow_gate(mid_ud)) {
                    continue;
                }
                keylines.push_back(kl);
                curr_midpoints_ud.push_back(mid_ud);
            }
            if (!keylines.empty()) {
                prev_undistorted_gray_ = undistorted_gray.clone();
                prev_midpoints_ud_ = curr_midpoints_ud;
                return;
            }
            spdlog::warn("[LineMap] AFM detected no line segments; falling back to LSD.");
        }
#endif

        cv::line_descriptor::LSDDetectorC::LSDOptions opts;
        opts.refine = 1;
        opts.scale = 0.5;
        opts.sigma_scale = 0.6;
        opts.quant = 2.0;
        opts.ang_th = 22.5;
        opts.log_eps = 1.0;
        opts.density_th = 0.6;
        opts.n_bins = 1024;
        opts.min_length = 0.03 * std::min(undistorted_gray.cols, undistorted_gray.rows);

        std::vector<cv::line_descriptor::KeyLine> detected;
        if (lsd_detector_) {
            lsd_detector_->detect(undistorted_gray, detected, 2, 1, opts);
        }
        keylines.clear();
        for (const auto &kl : detected) {
            if (kl.octave != 0) {
                continue;
            }
            if (kl.lineLength < 20.0f) {
                continue;
            }
            // LSD also runs on the undistorted image.  Its endpoints and the
            // projected 3D endpoints therefore use the same optimal K.
            cv::line_descriptor::KeyLine kl_raw = kl;
            kl_raw.sPointInOctaveX = kl_raw.startPointX;
            kl_raw.sPointInOctaveY = kl_raw.startPointY;
            kl_raw.ePointInOctaveX = kl_raw.endPointX;
            kl_raw.ePointInOctaveY = kl_raw.endPointY;
            kl_raw.pt = cv::Point2f((kl_raw.startPointX + kl_raw.endPointX) * 0.5f,
                                    (kl_raw.startPointY + kl_raw.endPointY) * 0.5f);
            kl_raw.lineLength = std::sqrt((kl_raw.startPointX - kl_raw.endPointX) * (kl_raw.startPointX - kl_raw.endPointX) +
                                          (kl_raw.startPointY - kl_raw.endPointY) * (kl_raw.startPointY - kl_raw.endPointY));
            kl_raw.numOfPixels = static_cast<int>(kl_raw.lineLength);
            cv::Point2f mid_ud = kl_raw.pt;
            if (!pass_flow_gate(mid_ud)) {
                continue;
            }
            keylines.push_back(kl_raw);
            curr_midpoints_ud.push_back(mid_ud);
        }
        spdlog::info("[LineMap][LSD] Detected {} line segments ({} after filtering).", detected.size(), keylines.size());

        // Update the optical-flow reference.
        prev_undistorted_gray_ = undistorted_gray.clone();
        prev_midpoints_ud_ = curr_midpoints_ud;
    }

    std::vector<Line2D> convert_keylines(const std::vector<cv::line_descriptor::KeyLine> &keylines) const {
        std::vector<Line2D> lines2d;
        lines2d.reserve(keylines.size());
        for (const auto &kl : keylines) {
            Eigen::Vector2d s(kl.startPointX, kl.startPointY);
            Eigen::Vector2d e(kl.endPointX, kl.endPointY);
            Line2D line(lines2d.size(), s, e);
            if (line.length > 1.0) {
                lines2d.push_back(line);
            }
        }
        std::sort(lines2d.begin(), lines2d.end(),
                  [](const Line2D &a, const Line2D &b) { return a.length > b.length; });
        if (lines2d.size() > max_lines2d_) {
            lines2d.resize(max_lines2d_);
        }
        return lines2d;
    }

    double overlap_ratio(const Line2D &line2d,
                         const Eigen::Vector2d &uv1,
                         const Eigen::Vector2d &uv2) const {
        Eigen::Vector2d dir = line2d.direction;
        if (line2d.length < 1e-6) {
            return 0.0;
        }
        auto proj_scalar = [&](const Eigen::Vector2d &pt) {
            return (pt - line2d.start).dot(dir);
        };
        double line_min = 0.0;
        double line_max = line2d.length;
        double proj1 = proj_scalar(uv1);
        double proj2 = proj_scalar(uv2);
        double seg_min = std::min(proj1, proj2);
        double seg_max = std::max(proj1, proj2);
        double overlap = std::max(0.0, std::min(line_max, seg_max) - std::max(line_min, seg_min));
        if (overlap <= 0.0) {
            return 0.0;
        }
        double len_proj = seg_max - seg_min;
        double denom = std::max(1e-6, std::min(len_proj, line2d.length));
        return overlap / denom;
    }

    std::vector<PairMatch> find_initial_matches(const Eigen::Matrix4d &T_L_C,
                                                const std::vector<Line2D> &lines2d,
                                                const std::vector<std::optional<Line3D>> *visible_lines = nullptr) const {
        std::vector<PairMatch> matches;
        Eigen::Matrix3d R = T_L_C.block<3, 3>(0, 0);
        Eigen::Vector3d t = T_L_C.block<3, 1>(0, 3);
        const int width = align_cfg_.image_width;
        const int height = align_cfg_.image_height;

        const double min_length_ratio = 0.5;
        const double max_length_ratio = 3.5;
        const double min_overlap_ratio = 0.5;
        const double min_overlap_len_ratio = 0.5;
        const double border_margin = 20.0;
        const double angle_thresh = std::max(0.1, angle_thresh_rad_);
        const double cos_angle_thresh = std::cos(angle_thresh);
        const double dist_thresh = std::max(dist_thresh_px_, 50.0);
        size_t subset_size = std::min(max_lines2d_, lines2d.size());
        if (subset_size == 0 || map_lines_.empty()) {
            return matches;
        }
        const bool use_visible = visible_lines && visible_lines->size() == map_lines_.size();

        struct Candidate {
            PairMatch pm;
            double cost = 0.0;
        };
        std::vector<Candidate> candidates;
        candidates.reserve(subset_size * map_lines_.size());

        for (size_t i = 0; i < subset_size; ++i) {
            const Line2D &line2d = lines2d[i];
            for (size_t j = 0; j < map_lines_.size(); ++j) {
                const Line3D *line_ptr = &map_lines_[j];
                if (use_visible) {
                    const auto &opt_line = visible_lines->at(j);
                    if (!opt_line) {
                        continue;
                    }
                    line_ptr = &opt_line.value();
                }
                const auto &line3d = *line_ptr;
                Eigen::Vector3d p1_cam = R * line3d.start + t;
                Eigen::Vector3d p2_cam = R * line3d.end + t;
                if (p1_cam.z() <= 1e-6 || p2_cam.z() <= 1e-6) {
                    continue;
                }
                Eigen::Vector3d proj_s = align_cfg_.K * p1_cam;
                Eigen::Vector3d proj_e = align_cfg_.K * p2_cam;
                Eigen::Vector2d uv1(proj_s.x() / proj_s.z(), proj_s.y() / proj_s.z());
                Eigen::Vector2d uv2(proj_e.x() / proj_e.z(), proj_e.y() / proj_e.z());
                if (width > 0 && height > 0) {
                    if (!(-border_margin <= uv1.x() && uv1.x() <= width + border_margin &&
                          -border_margin <= uv1.y() && uv1.y() <= height + border_margin &&
                          -border_margin <= uv2.x() && uv2.x() <= width + border_margin &&
                          -border_margin <= uv2.y() && uv2.y() <= height + border_margin)) {
                        continue;
                    }
                }

                Eigen::Vector2d seg = uv2 - uv1;
                double len_proj = seg.norm();
                if (len_proj < 5.0) {
                    continue;
                }
                Eigen::Vector2d dir_proj = seg / len_proj;
                double cos_angle = std::abs(dir_proj.dot(line2d.direction));
                if (cos_angle < cos_angle_thresh) {
                    continue;
                }
                double length_ratio = len_proj / (line2d.length + 1e-6);
                if (length_ratio < min_length_ratio || length_ratio > max_length_ratio) {
                    continue;
                }
                double overlap = overlap_ratio(line2d, uv1, uv2);
                double overlap_len = overlap * std::min(len_proj, line2d.length);
                if (overlap < min_overlap_ratio || overlap_len < min_overlap_len_ratio * std::min(len_proj, line2d.length)) {
                    continue;
                }

                double dist1 = std::abs(line2d.line_param.dot(Eigen::Vector3d(uv1.x(), uv1.y(), 1.0)));
                double dist2 = std::abs(line2d.line_param.dot(Eigen::Vector3d(uv2.x(), uv2.y(), 1.0)));
                double dist = dist1 + dist2;
                if (dist >= dist_thresh) {
                    continue;
                }

                Candidate c;
                c.pm.line2d = line2d;
                c.pm.line3d = line3d;
                c.pm.idx2d = line2d.index;
                c.pm.idx3d = j;
                c.pm.score = dist;
                c.cost = dist;
                candidates.push_back(c);
            }
        }

        if (candidates.empty()) {
            return matches;
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate &a, const Candidate &b) { return a.cost < b.cost; });

        std::vector<bool> used2d(subset_size, false);
        std::vector<bool> used3d(map_lines_.size(), false);
        for (const auto &c : candidates) {
            if (c.pm.idx2d >= subset_size || c.pm.idx3d >= map_lines_.size()) {
                continue;
            }
            if (used2d[c.pm.idx2d] || used3d[c.pm.idx3d]) {
                continue;
            }
            matches.push_back(c.pm);
            used2d[c.pm.idx2d] = true;
            used3d[c.pm.idx3d] = true;
            if (matches.size() >= max_matches_) {
                break;
            }
        }

        return matches;
    }

    bool project_line_to_image(const Eigen::Matrix3d &R,
                               const Eigen::Vector3d &t,
                               const Line3D &line,
                               Eigen::Vector2d &p1,
                               Eigen::Vector2d &p2) const {
        Eigen::Vector3d ps = R * line.start + t;
        Eigen::Vector3d pe = R * line.end + t;
        if (ps.z() <= 1e-6 || pe.z() <= 1e-6) {
            return false;
        }
        Eigen::Vector3d proj_s = align_cfg_.K * ps;
        Eigen::Vector3d proj_e = align_cfg_.K * pe;
        p1 = Eigen::Vector2d(proj_s.x() / proj_s.z(), proj_s.y() / proj_s.z());
        p2 = Eigen::Vector2d(proj_e.x() / proj_e.z(), proj_e.y() / proj_e.z());
        return true;
    }

    double compute_mean_residual(const Eigen::Matrix4d &T_L_C,
                                 const std::vector<PairMatch> &matches) const {
        if (matches.empty()) {
            return std::numeric_limits<double>::infinity();
        }
        Eigen::Matrix3d R = T_L_C.block<3, 3>(0, 0);
        Eigen::Vector3d t = T_L_C.block<3, 1>(0, 3);
        double total = 0.0;
        int count = 0;
        for (const auto &match : matches) {
            Eigen::Vector2d p1, p2;
            if (!project_line_to_image(R, t, match.line3d, p1, p2)) {
                continue;
            }
            Eigen::Vector3d hs(p1.x(), p1.y(), 1.0);
            Eigen::Vector3d he(p2.x(), p2.y(), 1.0);
            double d1 = std::fabs(match.line2d.line_param.dot(hs));
            double d2 = std::fabs(match.line2d.line_param.dot(he));
            total += d1 + d2;
            count += 2;
        }
        if (count == 0) {
            return std::numeric_limits<double>::infinity();
        }
        return total / static_cast<double>(count);
    }

    double match_residual(const Eigen::Matrix4d &T_L_C, const PairMatch &m) const {
        Eigen::Matrix3d R = T_L_C.block<3, 3>(0, 0);
        Eigen::Vector3d t = T_L_C.block<3, 1>(0, 3);
        Eigen::Vector2d p1, p2;
        if (!project_line_to_image(R, t, m.line3d, p1, p2)) {
            return std::numeric_limits<double>::infinity();
        }
        Eigen::Vector3d hs(p1.x(), p1.y(), 1.0);
        Eigen::Vector3d he(p2.x(), p2.y(), 1.0);
        double d1 = std::fabs(m.line2d.line_param.dot(hs));
        double d2 = std::fabs(m.line2d.line_param.dot(he));
        return d1 + d2;
    }

    std::vector<PairMatch> filter_inliers(const Eigen::Matrix4d &T_L_C,
                                          const std::vector<PairMatch> &matches,
                                          double thresh,
                                          size_t max_keep) const {
        struct ResidualItem {
            PairMatch pm;
            double r = 0.0;
        };
        std::vector<ResidualItem> items;
        items.reserve(matches.size());
        for (const auto &m : matches) {
            double r = match_residual(T_L_C, m);
            if (std::isfinite(r)) {
                items.push_back({m, r});
            }
        }
        std::sort(items.begin(), items.end(), [](const ResidualItem &a, const ResidualItem &b) {
            return a.r < b.r;
        });
        std::vector<PairMatch> inliers;
        inliers.reserve(std::min(max_keep, items.size()));
        for (const auto &it : items) {
            if (it.r > thresh) {
                break;
            }
            inliers.push_back(it.pm);
            if (inliers.size() >= max_keep) {
                break;
            }
        }
        return inliers;
    }
};

struct TumWriterState {
    bool has_prev = false;
    Eigen::Quaterniond prev_q = Eigen::Quaterniond::Identity();
};

static void append_tum_pose(std::ofstream &ofs,
                            TumWriterState &state,
                            double timestamp,
                            const stella_vslam::Mat44_t &T_L_C) {
    stella_vslam::Mat44_t T_C_L = stella_vslam::util::converter::inverse_pose(T_L_C);
    Eigen::Matrix3d R = T_C_L.block<3, 3>(0, 0).cast<double>();
    Eigen::Vector3d t = T_C_L.block<3, 1>(0, 3).cast<double>();
    // Save directly in the SLAM camera frame (z forward) without swapping the y/z axes.
    Eigen::Quaterniond q(R);
    if (state.has_prev && q.dot(state.prev_q) < 0.0) {
        q.coeffs() *= -1.0;
    }
    state.prev_q = q;
    state.has_prev = true;
    ofs.setf(std::ios::fixed, std::ios::floatfield);
    ofs.precision(6);
    ofs << timestamp << " ";
    ofs.precision(7);
    ofs << t(0) << " " << t(1) << " " << t(2) << " "
        << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
}

int mono_tracking(const std::shared_ptr<stella_vslam::system>& slam,
                  const std::shared_ptr<stella_vslam::config>& cfg,
                  const std::string& sequence_dir_path,
                  const unsigned int frame_skip,
                  const unsigned int pnl_interval,
                  const bool no_sleep,
                  const bool wait_loop_ba,
                  const bool auto_term,
                  const std::string& eval_log_dir,
                  const std::string& map_db_path,
                  const bool equal_hist,
                  const bool disable_gui,
                  const std::string& sensor_yaml_path,
                  const std::string& line3d_path,
                  const std::string& point_cloud_path,
                  const std::string& abs_traj_save_path,
                  const std::string& line_debug_dir,
                  const std::optional<Eigen::Matrix4d>& initial_pose_L_C,
                  double line_start_time,
                  const std::optional<AfmDetectorParams>& afm_params,
                  bool use_afm_detector,
                  bool enable_rot_refine,
                  size_t align_sample_count,
                  unsigned int max_frames) {
    const euroc_sequence sequence(sequence_dir_path);
    const auto frames = sequence.get_frames();

    // // build a SLAM system
    // // FW:
    // // - the 3rd parameter: b_seg_or_not (not support),
    // // - the 4th parameter: b_use_line_tracking (optional)
    // stella_vslam::system SLAM(cfg, vocab_file_path,
    //                      false,
    //                      true);

    // // startup the SLAM process
    // SLAM.startup();

    // create a viewer object
    // and pass the frame_publisher and the map_publisher
#ifdef USE_PANGOLIN_VIEWER
    pangolin_viewer::viewer viewer(
        stella_vslam::util::yaml_optional_ref(cfg->yaml_node_, "PangolinViewer"), slam, slam->get_frame_publisher(), slam->get_map_publisher());
#elif USE_SOCKET_PUBLISHER
    socket_publisher::publisher publisher(
        stella_vslam::util::yaml_optional_ref(cfg->yaml_node_, "SocketPublisher"), slam, slam->get_frame_publisher(), slam->get_map_publisher());
#endif

    std::vector<double> track_times;
    track_times.reserve(frames.size());

    LineMapLocalizer localizer;
    bool localizer_alignment_ready = false;
    bool localizer_ready = false;
    std::optional<stella_vslam::Mat44_t> user_initial_line_pose;
    if (initial_pose_L_C) {
        user_initial_line_pose = initial_pose_L_C->cast<stella_vslam::Mat44_t::Scalar>();
    }
    if (!sensor_yaml_path.empty() || !line3d_path.empty()) {
        localizer_ready = localizer.initialize(sensor_yaml_path, line3d_path, initial_pose_L_C, afm_params, use_afm_detector, point_cloud_path);
        localizer_alignment_ready = localizer.has_alignment();
        if (localizer_ready) {
            std::cout << "[LineMap] Loaded the 3D line map and camera configuration." << std::endl;
            if (!line_debug_dir.empty()) {
                localizer.enable_debug_projection(line_debug_dir);
                std::cout << "[LineMap] Line-projection debug output directory: " << line_debug_dir << std::endl;
            }
            if (!user_initial_line_pose) {
                std::cout << "[LineMap] --line-init-pose was not provided; PnL relocalization remains disabled." << std::endl;
            }
        }
        else if (localizer_alignment_ready) {
            std::cout << "[LineMap] Loaded the camera-alignment configuration; only aligned absolute poses will be exported." << std::endl;
        }
        else {
            std::cout << "[LineMap] Failed to load the 3D line map or camera configuration; retaining raw SLAM poses." << std::endl;
        }
    }

    std::ofstream ofs_abs_init;
    std::ofstream ofs_abs_aligned;
    std::ofstream ofs_pnl;
    fs::path abs_init_path;
    fs::path abs_aligned_path;
    TumWriterState init_writer_state;
    TumWriterState aligned_writer_state;
    TumWriterState pnl_writer_state;
    bool abs_traj_configured = false;
    if (!abs_traj_save_path.empty()) {
        fs::path base_path = fs::path(abs_traj_save_path);
        std::string stem = base_path.stem().string();
        std::string ext = base_path.extension().string();
        if (ext.empty()) {
            ext = ".txt";
        }
        fs::path init_path = base_path.parent_path() / (stem + "_init" + ext);
        fs::path aligned_path = base_path.parent_path() / (stem + "_aligned" + ext);
        fs::path line_pose_path = base_path.parent_path() / (stem + "_pnl" + ext);
        abs_init_path = init_path;
        abs_aligned_path = aligned_path;
        ofs_abs_init.open(init_path.string());
        ofs_abs_aligned.open(aligned_path.string());
        ofs_pnl.open(line_pose_path.string());
        if (!ofs_abs_init.is_open()) {
            std::cerr << "[LineMap] Could not open the initialization-stage trajectory output: " << init_path.string() << std::endl;
        }
        if (!ofs_abs_aligned.is_open()) {
            std::cerr << "[LineMap] Could not open the aligned trajectory output: " << aligned_path.string() << std::endl;
        }
        if (!ofs_pnl.is_open()) {
            std::cerr << "[LineMap] Could not open the PnL trajectory output: " << line_pose_path.string() << std::endl;
        }
        if (ofs_abs_init.is_open()) {
            std::cout << "[LineMap] Initialization-stage trajectory output: " << init_path.string() << std::endl;
        }
        if (ofs_abs_aligned.is_open()) {
            std::cout << "[LineMap] Aligned trajectory output: " << aligned_path.string() << std::endl;
        }
        if (ofs_pnl.is_open()) {
            std::cout << "[LineMap] PnL 6DoF trajectory output: " << line_pose_path.string() << std::endl;
        }
        abs_traj_configured = true;
    }

    stella_vslam::Mat44_t last_T_Ws_C = stella_vslam::Mat44_t::Identity();
    bool last_T_Ws_C_valid = false;
    std::optional<stella_vslam::Mat44_t> last_refined_T_L_C;
    // SLAM camera-to-world pose sampled with the last successful PnL pose.
    // It is used only for relative rotation: monocular translation has an
    // unknown and run-dependent scale, so importing it here destabilizes the
    // metric line-map prior.
    std::optional<stella_vslam::Mat44_t> slam_pose_at_last_pnl;
    std::optional<stella_vslam::Mat44_t> pnl_pose_at_init;
    bool slam_initialized = false;
    stella_vslam::Mat44_t slam_pose_before_init = stella_vslam::Mat44_t::Identity();
    std::optional<stella_vslam::Mat44_t> slam_pose_after_init;
    struct PnlPoseRecord {
        double timestamp = 0.0;
        stella_vslam::Mat44_t pose;
    };
    std::vector<PnlPoseRecord> pnl_history;
    constexpr size_t kMaxPnlHistory = 200;
    std::vector<std::pair<double, stella_vslam::Mat44_t>> slam_pose_log;

    alignment_lib::Trajectory slam_align_samples;  // SLAM trajectory in the camera frame for Sim(3) alignment
    alignment_lib::Trajectory pnl_align_samples;   // metric PnL trajectory
    const size_t kAlignSamplesAfterInit = std::max<size_t>(align_sample_count, 2);
    const size_t kMaxAlignSamples = std::max<size_t>(kAlignSamplesAfterInit, 200);
    const double kAlignMaxTimeDiff = 1e-3;
    size_t align_lock_target = kAlignSamplesAfterInit;
    bool alignment_locked = false;
    Eigen::Matrix3d alignment_rot = Eigen::Matrix3d::Identity();
    Eigen::Vector3d alignment_trans = Eigen::Vector3d::Zero();
    double alignment_scale = 1.0;
    std::optional<Eigen::Quaterniond> alignment_quat;
    double init_origin_timestamp = -1.0;
    double init_finish_timestamp = -1.0;

    constexpr double kPnlSmallChangeThresh = 2.0; // mean absolute intensity threshold for negligible image change
    auto make_small_change_image = [](const cv::Mat &src) -> cv::Mat {
        if (src.empty()) {
            return cv::Mat();
        }
        cv::Mat gray;
        if (src.channels() == 3) {
            cv::cvtColor(src, gray, cv::COLOR_BGR2GRAY);
        }
        else {
            gray = src;
        }
        if (gray.depth() != CV_8U) {
            double minv = 0.0;
            double maxv = 0.0;
            cv::minMaxLoc(gray, &minv, &maxv);
            double scale = (maxv - minv) > 1e-3 ? 255.0 / (maxv - minv) : 1.0;
            double shift = -minv * scale;
            cv::Mat normed;
            gray.convertTo(normed, CV_8U, scale, shift);
            gray = normed;
        }
        const int target = 160;
        if (gray.cols > target || gray.rows > target) {
            double scale = static_cast<double>(target) / static_cast<double>(std::max(gray.cols, gray.rows));
            cv::Mat resized;
            cv::resize(gray, resized, cv::Size(), scale, scale, cv::INTER_AREA);
            return resized;
        }
        return gray;
    };
    auto compute_change_score = [](const cv::Mat &prev, const cv::Mat &curr) -> double {
        if (prev.empty() || curr.empty()) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        cv::Mat curr_resized;
        if (curr.size() != prev.size()) {
            cv::resize(curr, curr_resized, prev.size(), 0, 0, cv::INTER_AREA);
        }
        else {
            curr_resized = curr;
        }
        cv::Mat diff;
        cv::absdiff(prev, curr_resized, diff);
        return cv::mean(diff)[0];
    };
    cv::Mat prev_pnl_change_img;

    // run the SLAM in another thread
    std::thread thread([&]() {
        auto push_pnl_history = [&](double ts, const stella_vslam::Mat44_t &pose) {
            pnl_history.push_back({ts, pose});
            if (pnl_history.size() > kMaxPnlHistory) {
                pnl_history.erase(pnl_history.begin());
            }
        };

        auto find_pnl_pose = [&](double ts, double tol) -> std::optional<stella_vslam::Mat44_t> {
            std::optional<stella_vslam::Mat44_t> result;
            double best_diff = tol;
            for (const auto &rec : pnl_history) {
                double diff = std::fabs(rec.timestamp - ts);
                if (diff <= best_diff) {
                    best_diff = diff;
                    result = rec.pose;
                }
            }
            return result;
        };

        auto add_align_sample = [&](const stella_vslam::Mat44_t &slam_pose,
                                    const stella_vslam::Mat44_t &line_pose,
                                    double timestamp) {
            if (slam_align_samples.size() >= kMaxAlignSamples) {
                slam_align_samples.erase(slam_align_samples.begin());
                pnl_align_samples.erase(pnl_align_samples.begin());
            }
            // SLAM returns camera->world; PnL returns line-world->camera.
            slam_align_samples.push_back(tum_pose_from_camera_to_world(slam_pose, timestamp));
            pnl_align_samples.push_back(tum_pose_from_world_to_camera(line_pose, timestamp));
        };

        auto try_lock_alignment = [&](double current_ts) {
            if (alignment_locked) {
                return;
            }
            if (slam_align_samples.size() < align_lock_target || pnl_align_samples.size() < align_lock_target) {
                return;
            }
            auto est = compute_alignment_from_samples(slam_align_samples, pnl_align_samples, kAlignMaxTimeDiff, enable_rot_refine);
            if (!est) {
                std::cerr << "[LineMap] alignment_lib failed with " << slam_align_samples.size() << " samples." << std::endl;
                return;
            }
            alignment_scale = est->scale;
            alignment_rot = est->rotation;
            alignment_trans = est->translation;
            alignment_quat = est->q_align;
            alignment_locked = true;
            std::cout << "[LineMap] Global alignment completed: samples=" << slam_align_samples.size()
                      << " scale=" << alignment_scale
                      << " timestamp=" << std::fixed << std::setprecision(3) << current_ts << std::endl;
            if (alignment_quat) {
                const auto &q = *alignment_quat;
                std::cout << "[LineMap] Additional alignment quaternion (wxyz): "
                          << q.w() << ", " << q.x() << ", " << q.y() << ", " << q.z() << std::endl;
            }
        };

        const size_t num_frames_to_process = max_frames == 0
                                                 ? frames.size()
                                                 : std::min<size_t>(frames.size(), max_frames);
        for (size_t i = 0; i < num_frames_to_process; ++i) {
            if (wait_loop_ba) {
                while (slam->loop_BA_is_running() || !slam->mapping_module_is_enabled()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                }
            }

            const auto &frame = frames.at(i);
            cv::Mat img;
            if (equal_hist) {
                img = cv::imread(frame.left_img_path_, cv::IMREAD_UNCHANGED);
                stella_vslam::util::equalize_histogram(img);
            }
            else {
                img = cv::imread(frame.left_img_path_, cv::IMREAD_GRAYSCALE);
            }
            if (img.empty()) {
                continue;
            }

            cv::Mat curr_change_img = make_small_change_image(img);

            const auto tp_1 = std::chrono::steady_clock::now();

            bool pnl_success = false;
            stella_vslam::Mat44_t T_line_refined = stella_vslam::Mat44_t::Identity();
            double pnl_mean_residual = 0.0;
            size_t pnl_used_matches = 0;
            bool skip_pnl_due_small_change = false;

            if ((i % pnl_interval == 0) && frame.timestamp_ + 1e-9 >= line_start_time &&
                localizer_ready && user_initial_line_pose && !alignment_locked) {
                double change_score = std::numeric_limits<double>::quiet_NaN();
                if (!prev_pnl_change_img.empty() && !curr_change_img.empty()) {
                    change_score = compute_change_score(prev_pnl_change_img, curr_change_img);
                    if (std::isfinite(change_score) && change_score < kPnlSmallChangeThresh) {
                        skip_pnl_due_small_change = true;
                        spdlog::debug("[LineMap] Global image change {:.3f} is below threshold {:.3f}; retaining the previous pose.", change_score, kPnlSmallChangeThresh);
                    }
                }
                stella_vslam::Mat44_t T_seed_Ws_C = last_T_Ws_C_valid ? last_T_Ws_C : stella_vslam::Mat44_t::Identity();
                std::optional<stella_vslam::Mat44_t> predicted_line_pose = user_initial_line_pose;
                if (!pnl_history.empty()) {
                    // Propagate the last metric PnL pose with SLAM's local
                    // frame-to-frame motion.  This is only a correspondence
                    // seed: the line-map Ceres solve and its physical jump
                    // gate still determine the exported 6DoF PnL pose.  Both
                    // SLAM matrices are camera->world; PnL is
                    // line-world->camera, hence the explicit inverse pair.
                    Eigen::Matrix4d T_L_Cprev = pnl_history.back().pose.cast<double>().inverse();
                    if (slam_pose_at_last_pnl && last_T_Ws_C_valid) {
                        const Eigen::Matrix4d T_Cprev_Ccurr =
                            slam_pose_at_last_pnl->cast<double>().inverse() *
                            T_seed_Ws_C.cast<double>();
                        T_L_Cprev = T_L_Cprev * T_Cprev_Ccurr;
                    }
                    predicted_line_pose =
                        T_L_Cprev.inverse().cast<stella_vslam::Mat44_t::Scalar>();
                }
                if (!skip_pnl_due_small_change &&
                    localizer.refine_pose(T_seed_Ws_C, predicted_line_pose, img, frame.timestamp_, T_line_refined, pnl_mean_residual, pnl_used_matches)) {
                    pnl_success = true;
                    last_refined_T_L_C = T_line_refined;
                    push_pnl_history(frame.timestamp_, T_line_refined);
                    if (last_T_Ws_C_valid) {
                        slam_pose_at_last_pnl = T_seed_Ws_C;
                    }
                    if (!pnl_pose_at_init) {
                        pnl_pose_at_init = T_line_refined;
                    }
                    if (ofs_pnl.is_open()) {
                        append_tum_pose(ofs_pnl, pnl_writer_state, frame.timestamp_, T_line_refined);
                    }
                    spdlog::info("[LineMap] Frame {:.3f}: PnL succeeded with {} matches and residual {:.3f}.",
                                 frame.timestamp_, pnl_used_matches, pnl_mean_residual);
                }
                else if (!slam_initialized) {
                    spdlog::debug("[LineMap] Frame {:.3f}: PnL failed; waiting for the next frame.", frame.timestamp_);
                }
            }

            if (!curr_change_img.empty()) {
                prev_pnl_change_img = curr_change_img;
            }

            stella_vslam::Mat44_t T_Ws_C_current = last_T_Ws_C_valid ? last_T_Ws_C : stella_vslam::Mat44_t::Identity();
            if (i % frame_skip == 0) {
                auto T_Ws_C_ptr = slam->feed_monocular_frame(img, frame.timestamp_);
                if (T_Ws_C_ptr) {
                    T_Ws_C_current = *T_Ws_C_ptr;
                    last_T_Ws_C = *T_Ws_C_ptr;
                    last_T_Ws_C_valid = true;
                    if (!slam_initialized) {
                        slam_initialized = true;
                        slam_pose_after_init = *T_Ws_C_ptr;
                        init_finish_timestamp = frame.timestamp_;
                        init_origin_timestamp = slam->get_initializer_frame_timestamp();

                        size_t bootstrap_added = 0;
                        constexpr double kPnlTsTol = 1e-3;
                        if (init_origin_timestamp > 0.0) {
                            if (auto pnl_origin = find_pnl_pose(init_origin_timestamp, kPnlTsTol)) {
                                add_align_sample(stella_vslam::Mat44_t::Identity(), *pnl_origin, init_origin_timestamp);
                                ++bootstrap_added;
                                std::cout << "[LineMap] Alignment sample from initialization-origin PnL frame: ts="
                                          << std::fixed << std::setprecision(3) << init_origin_timestamp << std::endl;
                            }
                            else {
                                spdlog::warn("[LineMap] No PnL result was found for the initialization-origin frame (ts={}).", init_origin_timestamp);
                            }
                        }
                        if (auto pnl_finish = find_pnl_pose(init_finish_timestamp, kPnlTsTol)) {
                            add_align_sample(*T_Ws_C_ptr, *pnl_finish, init_finish_timestamp);
                            ++bootstrap_added;
                            std::cout << "[LineMap] Alignment sample from initialization-completion PnL frame: ts="
                                      << std::fixed << std::setprecision(3) << init_finish_timestamp << std::endl;
                        }
                        else {
                            spdlog::warn("[LineMap] No PnL result was found for the initialization-completion frame (ts={}).", init_finish_timestamp);
                        }

                        align_lock_target = std::max<size_t>(kAlignSamplesAfterInit, 2);
                        std::cout << "[LineMap] SLAM initialization completed; collecting at least "
                                  << align_lock_target << " alignment samples (" << bootstrap_added << " collected)." << std::endl;
                    }
                }
                else if (!slam_initialized) {
                    slam_pose_before_init = stella_vslam::Mat44_t::Identity();
                }
            }

            if (slam_initialized && pnl_success && !alignment_locked) {
                add_align_sample(T_Ws_C_current, T_line_refined, frame.timestamp_);
                if (slam_align_samples.size() % 5 == 0) {
                    std::cout << "[LineMap] Collected alignment samples: " << slam_align_samples.size()
                              << "/" << align_lock_target << std::endl;
                }
                try_lock_alignment(frame.timestamp_);
            }

            // Save policy:
            // - Before locking: current PnL, then latest PnL, then raw SLAM pose.
            // - After locking: always transform the SLAM pose with the fixed Sim(3).
            stella_vslam::Mat44_t pose_to_save = T_Ws_C_current;
            if (alignment_locked) {
                pose_to_save = apply_alignment_to_pose(T_Ws_C_current,
                                                       alignment_rot,
                                                       alignment_scale,
                                                       alignment_trans,
                                                       alignment_quat);
            }
            else if (pnl_success) {
                pose_to_save = T_line_refined;
            }
            else if (last_refined_T_L_C) {
                pose_to_save = *last_refined_T_L_C;
            }
            // Debug option: negate qx after alignment and use it consistently for saving/rendering.
            // if (alignment_locked) {
            //     Eigen::Matrix4d Td = pose_to_save.cast<double>();
            //     Eigen::Quaterniond q(Td.block<3, 3>(0, 0));
            //     q.normalize();
            //     q.x() = -q.x();
            //     Td.block<3, 3>(0, 0) = q.toRotationMatrix();
            //     pose_to_save = Td.cast<stella_vslam::Mat44_t::Scalar>();
            // }

            const bool has_pose_to_save = last_T_Ws_C_valid || pnl_success || last_refined_T_L_C.has_value() || alignment_locked;
            if ((i % frame_skip == 0) && has_pose_to_save) {
                if (last_T_Ws_C_valid) {
                    slam_pose_log.emplace_back(frame.timestamp_, T_Ws_C_current);
                }
                if (!alignment_locked) {
                    if (ofs_abs_init.is_open()) {
                        append_tum_pose(ofs_abs_init, init_writer_state, frame.timestamp_, pose_to_save);
                    }
                }
                else {
                    if (ofs_abs_aligned.is_open()) {
                        append_tum_pose(ofs_abs_aligned, aligned_writer_state, frame.timestamp_, pose_to_save);
                    }
                }
            }
            if (!line_debug_dir.empty() && (i % frame_skip == 0) && localizer_ready) {
                localizer.dump_pose_only(img, pose_to_save.cast<double>(), frame.timestamp_, "pose");
            }

            const auto tp_2 = std::chrono::steady_clock::now();
            const auto track_time = std::chrono::duration_cast<std::chrono::duration<double>>(tp_2 - tp_1).count();
            if (i % frame_skip == 0) {
                track_times.push_back(track_time);
            }

            if (!no_sleep && i + 1 < num_frames_to_process) {
                const auto wait_time = frames.at(i + 1).timestamp_ - (frame.timestamp_ + track_time);
                if (0.0 < wait_time) {
                    std::this_thread::sleep_for(std::chrono::microseconds(static_cast<unsigned int>(wait_time * 1e6)));
                }
            }

            if (slam->terminate_is_requested()) {
                break;
            }
        }

        while (slam->loop_BA_is_running()) {
            std::this_thread::sleep_for(std::chrono::microseconds(5000));
        }
        if (!disable_gui) {
#ifdef USE_PANGOLIN_VIEWER
            if (auto_term) {
                viewer.request_terminate();
            }
#elif USE_SOCKET_PUBLISHER
            if (auto_term) {
                publisher.request_terminate();
            }
#endif
        }
    });

    // run the viewer in the current thread
    if (!disable_gui) {
#ifdef USE_PANGOLIN_VIEWER
        viewer.run();
#elif USE_SOCKET_PUBLISHER
        publisher.run();
#endif
    }

    thread.join();

    if (!alignment_locked && !slam_align_samples.empty() && !pnl_align_samples.empty()) {
        if (auto est = compute_alignment_from_samples(slam_align_samples, pnl_align_samples, kAlignMaxTimeDiff, enable_rot_refine)) {
            alignment_scale = est->scale;
            alignment_rot = est->rotation;
            alignment_trans = est->translation;
            alignment_quat = est->q_align;
            alignment_locked = true;
            std::cout << "[LineMap] Post-run alignment_lib alignment completed: samples=" << slam_align_samples.size()
                      << " scale=" << alignment_scale << std::endl;
        }
        else {
            std::cerr << "[LineMap] Post-run alignment failed because there were too few samples or pose association failed." << std::endl;
        }
    }

    if (slam_pose_after_init) {
        std::cout << "[LineMap] SLAM pose before initialization (identity by default):\n"
                  << slam_pose_before_init.cast<double>() << std::endl;
        std::cout << "[LineMap] SLAM pose after initialization:\n"
                  << slam_pose_after_init->cast<double>() << std::endl;
    }
    if (pnl_pose_at_init) {
        std::cout << "[LineMap] PnL pose during initialization:\n"
                  << pnl_pose_at_init->cast<double>() << std::endl;
    }
    if (alignment_locked) {
        std::cout << "[LineMap] Fixed alignment result: scale=" << alignment_scale
                  << " translation=" << alignment_trans.transpose() << std::endl;
        if (alignment_quat) {
            const auto &q = *alignment_quat;
            std::cout << "[LineMap] Additional alignment quaternion (wxyz): "
                      << q.w() << ", " << q.x() << ", " << q.y() << ", " << q.z() << std::endl;
        }
    }

    // shutdown the SLAM process
    slam->shutdown();

    if (ofs_abs_init.is_open()) {
        ofs_abs_init.close();
    }
    if (ofs_abs_aligned.is_open()) {
        ofs_abs_aligned.close();
    }
    if (ofs_pnl.is_open()) {
        ofs_pnl.close();
    }
    if (alignment_locked && abs_traj_configured && !slam_pose_log.empty()) {
        try {
            std::ofstream ofs(abs_aligned_path.string(), std::ios::out | std::ios::trunc);
            if (!ofs.is_open()) {
                std::cerr << "[LineMap] Could not write the aligned trajectory: " << abs_aligned_path << std::endl;
            }
            else {
                TumWriterState rewrite_state;
                for (const auto &entry : slam_pose_log) {
                    auto aligned_pose = apply_alignment_to_pose(entry.second,
                                                                alignment_rot,
                                                                alignment_scale,
                                                                alignment_trans,
                                                                alignment_quat);
                    append_tum_pose(ofs, rewrite_state, entry.first, aligned_pose);
                }
                std::cout << "[LineMap] Wrote aligned trajectory: " << abs_aligned_path
                          << " (" << slam_pose_log.size() << " frames)." << std::endl;
            }
        }
        catch (const std::exception &e) {
            std::cerr << "[LineMap] Failed to rewrite the aligned trajectory: " << e.what() << std::endl;
        }
    }

    if (!eval_log_dir.empty()) {
        // output the trajectories for evaluation
        slam->save_frame_trajectory(eval_log_dir + "/frame_trajectory.txt", "TUM");
        slam->save_keyframe_trajectory(eval_log_dir + "/keyframe_trajectory.txt", "TUM");
        // output the tracking times for evaluation
        std::ofstream ofs(eval_log_dir + "/track_times.txt", std::ios::out);
        if (ofs.is_open()) {
            for (const auto track_time : track_times) {
                ofs << track_time << std::endl;
            }
            ofs.close();
        }
    }


    if (!track_times.empty()) {
        std::sort(track_times.begin(), track_times.end());
        const auto total_track_time = std::accumulate(track_times.begin(), track_times.end(), 0.0);
        std::cout << "median tracking time: " << track_times.at(track_times.size() / 2) << "[s]" << std::endl;
        std::cout << "mean tracking time: " << total_track_time / track_times.size() << "[s]" << std::endl;
    }
    else {
        std::cout << "no tracking timing recorded." << std::endl;
    }
    if (!map_db_path.empty()) {
        if (!slam->save_map_database(map_db_path)) {
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}

int stereo_tracking(const std::shared_ptr<stella_vslam::system>& slam,
                    const std::shared_ptr<stella_vslam::config>& cfg,
                    const std::string& sequence_dir_path,
                    const unsigned int frame_skip,
                    const bool no_sleep,
                    const bool wait_loop_ba,
                    const bool auto_term,
                    const std::string& eval_log_dir,
                    const std::string& map_db_path,
                    const bool equal_hist,
                    const bool disable_gui)
{
    const euroc_sequence sequence(sequence_dir_path);
    const auto frames = sequence.get_frames();

    const stella_vslam::util::stereo_rectifier rectifier(cfg, slam->get_camera());

    // // build a SLAM system
    // // FW:
    // // - the 3rd parameter: b_seg_or_not (not support),
    // // - the 4th parameter: b_use_line_tracking (optional)
    // stella_vslam::system SLAM(cfg, vocab_file_path, false, true);

    // // startup the SLAM process
    // SLAM.startup();

    // create a viewer object
    // and pass the frame_publisher and the map_publisher
#ifdef USE_PANGOLIN_VIEWER
    pangolin_viewer::viewer viewer(
        stella_vslam::util::yaml_optional_ref(cfg->yaml_node_, "PangolinViewer"), slam, slam->get_frame_publisher(), slam->get_map_publisher());
#elif USE_SOCKET_PUBLISHER
    socket_publisher::publisher publisher(
        stella_vslam::util::yaml_optional_ref(cfg->yaml_node_, "SocketPublisher"), slam, slam->get_frame_publisher(), slam->get_map_publisher());
#endif

    std::vector<double> track_times;
    track_times.reserve(frames.size());

    cv::Mat left_img_rect, right_img_rect;

    // run the SLAM in another thread
    std::thread thread([&]()
                       {
                           for (unsigned int i = 0; i < frames.size(); ++i)
                           {
                                // wait until the loop BA is finished
                                if (wait_loop_ba) {
                                    while (slam->loop_BA_is_running() || !slam->mapping_module_is_enabled()) {
                                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                                    }
                                }
                               const auto &frame = frames.at(i);
                               cv::Mat left_img, right_img;
                               if (equal_hist)
                               {
                                   left_img = cv::imread(frame.left_img_path_, cv::IMREAD_UNCHANGED);
                                   right_img = cv::imread(frame.right_img_path_, cv::IMREAD_UNCHANGED);
                                   stella_vslam::util::equalize_histogram(left_img);
                                   stella_vslam::util::equalize_histogram(right_img);
                               }
                               else
                               {
                                   left_img = cv::imread(frame.left_img_path_, cv::IMREAD_GRAYSCALE);
                                   right_img = cv::imread(frame.right_img_path_, cv::IMREAD_GRAYSCALE);
                               }

                               if (left_img.empty() || right_img.empty())
                               {
                                   continue;
                               }

                               rectifier.rectify(left_img, right_img, left_img_rect, right_img_rect);

                               const auto tp_1 = std::chrono::steady_clock::now();

                               if (i % frame_skip == 0)
                               {
                                   // input the current frame and estimate the camera pose
                                   slam->feed_stereo_frame(left_img_rect, right_img_rect, frame.timestamp_);
                               }

                               const auto tp_2 = std::chrono::steady_clock::now();

                               const auto track_time = std::chrono::duration_cast<std::chrono::duration<double>>(tp_2 - tp_1).count();
                               if (i % frame_skip == 0)
                               {
                                   track_times.push_back(track_time);
                               }

                               // wait until the timestamp of the next frame
                               if (!no_sleep && i < frames.size() - 1)
                               {
                                   const auto wait_time = frames.at(i + 1).timestamp_ - (frame.timestamp_ + track_time);
                                   if (0.0 < wait_time)
                                   {
                                       std::this_thread::sleep_for(std::chrono::microseconds(static_cast<unsigned int>(wait_time * 1e6)));
                                   }
                               }

                               // check if the termination of SLAM system is requested or not
                               if (slam->terminate_is_requested())
                               {
                                   break;
                               }
                           }

                           // wait until the loop BA is finished
                           while (slam->loop_BA_is_running())
                           {
                               std::this_thread::sleep_for(std::chrono::microseconds(5000));
                           }
                           if (!disable_gui) {
        // automatically close the viewer
#ifdef USE_PANGOLIN_VIEWER
                           if (auto_term)
                           {
                               viewer.request_terminate();
                           }
#elif USE_SOCKET_PUBLISHER
                           if (auto_term)
                           {
                               publisher.request_terminate();
                           }
#endif
                           }
                       });
    if (!disable_gui) {
    // run the viewer in the current thread
#ifdef USE_PANGOLIN_VIEWER
    viewer.run();
#elif USE_SOCKET_PUBLISHER
    publisher.run();
#endif
    }

    thread.join();

    // shutdown the SLAM process
    slam->shutdown();

    if (!eval_log_dir.empty()) {
        // output the trajectories for evaluation
        slam->save_frame_trajectory(eval_log_dir + "/frame_trajectory.txt", "TUM");
        slam->save_keyframe_trajectory(eval_log_dir + "/keyframe_trajectory.txt", "TUM");
        // output the tracking times for evaluation
        std::ofstream ofs(eval_log_dir + "/track_times.txt", std::ios::out);
        if (ofs.is_open()) {
            for (const auto track_time : track_times) {
                ofs << track_time << std::endl;
            }
            ofs.close();
        }
    }


    std::sort(track_times.begin(), track_times.end());
    const auto total_track_time = std::accumulate(track_times.begin(), track_times.end(), 0.0);
    std::cout << "median tracking time: " << track_times.at(track_times.size() / 2) << "[s]" << std::endl;
    std::cout << "mean tracking time: " << total_track_time / track_times.size() << "[s]" << std::endl;
    if (!map_db_path.empty()) {
        if (!slam->save_map_database(map_db_path)) {
            return EXIT_FAILURE;
        }
    }

    return EXIT_SUCCESS;
}

int main(int argc, char *argv[])
{
#ifdef USE_STACK_TRACE_LOGGER
    backward::SignalHandling sh;
#endif

    // create options
    popl::OptionParser op("Allowed options");
    auto help = op.add<popl::Switch>("h", "help", "produce help message");
    auto vocab_file_path = op.add<popl::Value<std::string>>("v", "vocab", "vocabulary file path");
    auto data_dir_path = op.add<popl::Value<std::string>>("d", "data-dir", "directory path which contains dataset");
    auto config_file_path = op.add<popl::Value<std::string>>("c", "config", "config file path");
    auto frame_skip = op.add<popl::Value<unsigned int>>("", "frame-skip", "interval of frame skip", 1);
    auto pnl_interval = op.add<popl::Value<unsigned int>>("", "pnl-interval", "PnL sampling interval without skipping visual SLAM frames", 1);
    auto no_sleep = op.add<popl::Switch>("", "no-sleep", "not wait for next frame in real time");
    auto wait_loop_ba = op.add<popl::Switch>("", "wait-loop-ba", "wait until the loop BA is finished");
    auto auto_term = op.add<popl::Switch>("", "auto-term", "automatically terminate the viewer");
    auto log_level = op.add<popl::Value<std::string>>("", "log-level", "log level", "info");
    auto eval_log_dir = op.add<popl::Value<std::string>>("", "eval-log-dir", "store trajectory and tracking times at this path (Specify the directory where it exists.)", "");
    auto map_db_path_in = op.add<popl::Value<std::string>>("i", "map-db-in", "load a map from this path", "");
    auto map_db_path_out = op.add<popl::Value<std::string>>("o", "map-db-out", "store a map database at this path after slam", "");
    auto disable_mapping = op.add<popl::Switch>("", "disable-mapping", "disable mapping");
    auto disable_loop_detector = op.add<popl::Switch>("", "disable-loop-detector", "disable loop detection and loop BA");
    auto equal_hist = op.add<popl::Switch>("", "equal-hist", "apply histogram equalization");
    auto disable_gui = op.add<popl::Switch>("", "disable-gui", "run without GUI");
    auto sensor_yaml_path = op.add<popl::Value<std::string>>("", "line-sensor-yaml", "sensor.yaml path for 2D-3D pose tracking", "");
    auto line3d_path = op.add<popl::Value<std::string>>("", "line-3d", "path to the line_3d.txt 3D line map", "");
    auto input_ply = op.add<popl::Value<std::string>>("", "input-ply", "dense point-cloud PLY path used for occlusion filtering", "");
    auto line_init_pose = op.add<popl::Value<std::string>>("", "line-init-pose", "initial pose (TUM: tx ty tz qx qy qz qw)", "");
    auto line_start_time = op.add<popl::Value<double>>("", "line-start-time", "PnL start timestamp used to synchronize the GT prior with the first solve frame", 0.0);
    auto abs_traj_path = op.add<popl::Value<std::string>>("", "abs-traj-out", "output TUM file for the aligned PnL/Sim(3) pose trajectory", "");
    auto line_debug_dir = op.add<popl::Value<std::string>>("", "line-debug-dir", "directory for 3D-2D line-projection visualizations", "");
    auto afm_config = op.add<popl::Value<std::string>>("", "afm-config", "AFM configuration file, e.g. experiments/afm_unet_euroc.yaml", "");
    auto afm_model = op.add<popl::Value<std::string>>("", "afm-model", "AFM TorchScript model path (.pt)", "");
    auto afm_gpu = op.add<popl::Value<int>>("", "afm-gpu", "AFM GPU ID; use -1 for CPU", 0);
    auto afm_input_res = op.add<popl::Value<int>>("", "afm-input-res", "AFM input resolution; overrides the configuration", 320);
    auto afm_threshold = op.add<popl::Value<double>>("", "afm-threshold", "AFM width-to-length threshold", 0.2);
    auto afm_max_points = op.add<popl::Value<size_t>>("", "afm-max-points", "AFM downsampled point count; 0 uses all points", 0);
    auto line_detector = op.add<popl::Value<std::string>>("", "line-detector", "line detector: auto/afm/lsd", "auto");
    auto enable_rot_refine = op.add<popl::Switch>("", "enable-rot-refine", "compatibility option: enable paper-style Sim(3) rotation refinement (default)");
    auto disable_rot_refine = op.add<popl::Switch>("", "disable-rot-refine", "use camera-centre Umeyama alignment without orientation refinement");
    auto align_samples = op.add<popl::Value<size_t>>("", "align-samples", "number of synchronized PnL/SLAM samples for online alignment", 35);
    auto max_frames = op.add<popl::Value<unsigned int>>("", "max-frames", "maximum number of images to process; 0 processes all images", 0);

    try
    {
        op.parse(argc, argv);
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        std::cerr << std::endl;
        std::cerr << op << std::endl;
        return EXIT_FAILURE;
    }

    // check validness of options
    if (help->is_set())
    {
        std::cerr << op << std::endl;
        return EXIT_FAILURE;
    }
    if (!op.unknown_options().empty()) {
        for (const auto& unknown_option : op.unknown_options()) {
            std::cerr << "unknown_options: " << unknown_option << std::endl;
        }
        std::cerr << op << std::endl;
        return EXIT_FAILURE;
    }
    if (!vocab_file_path->is_set() || !data_dir_path->is_set() || !config_file_path->is_set())
    {
        std::cerr << "invalid arguments" << std::endl;
        std::cerr << std::endl;
        std::cerr << op << std::endl;
        return EXIT_FAILURE;
    }

    // setup logger
    spdlog::set_pattern("[%Y-%m-%d %H:%M:%S.%e] %^[%L] %v%$");
    spdlog::set_level(spdlog::level::from_str(log_level->value()));

    std::optional<Eigen::Matrix4d> initial_pose_L_C;
    if (line_init_pose->is_set() && !line_init_pose->value().empty()) {
        initial_pose_L_C = parse_tum_pose_line(line_init_pose->value());
        if (!initial_pose_L_C) {
            std::cerr << "Failed to parse the initial pose; exiting." << std::endl;
            return EXIT_FAILURE;
        }
    }

    std::optional<AfmDetectorParams> afm_params;
    if (afm_model->is_set() && !afm_model->value().empty()) {
        AfmDetectorParams params;
        params.model_path = afm_model->value();
        params.config_path = afm_config->value();
        params.gpu_id = afm_gpu->value();
        params.input_res = afm_input_res->value();
        params.threshold = static_cast<float>(afm_threshold->value());
        params.max_points = afm_max_points->value();
        afm_params = params;
    }
    std::string detector_sel = "auto";
    if (line_detector->is_set()) {
        detector_sel = line_detector->value();
    }
    std::transform(detector_sel.begin(), detector_sel.end(), detector_sel.begin(), ::tolower);
    bool use_afm_detector = detector_sel != "lsd";
#ifndef USE_AFM_TORCH
    use_afm_detector = false;
#endif
    if (use_afm_detector && (!afm_params || afm_params->model_path.empty())) {
        spdlog::warn("[LineMap] AFM was selected without a model; falling back to LSD.");
        use_afm_detector = false;
    }

    // load configuration
    std::shared_ptr<stella_vslam::config> cfg;
    try
    {
        cfg = std::make_shared<stella_vslam::config>(config_file_path->value());
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << std::endl;
        return EXIT_FAILURE;
    }

#ifdef USE_GOOGLE_PERFTOOLS
    ProfilerStart("slam.prof");
#endif

    // build a slam system--------------------------- remove from line 214-221 to here
    // plp:
    // FW:
    // - the 3rd parameter: b_seg_or_not (not support),
    // - the 4th parameter: b_use_line_tracking (optional)
    auto slam = std::make_shared<stella_vslam::system>(cfg, vocab_file_path->value(), false, true);
    bool need_initialize = true;
    if (map_db_path_in->is_set()) {  // load a map database need to be checked!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        need_initialize = false;
        const auto path = fs::path(map_db_path_in->value());
        if (path.extension() == ".yaml") {
            YAML::Node node = YAML::LoadFile(path);
            for (const auto& map_path : node["maps"].as<std::vector<std::string>>()) {
                if (!slam->load_map_database(path.parent_path() / map_path)) {
                    return EXIT_FAILURE;
                }
            }
        }
        else {
            if (!slam->load_map_database(path)) {
                return EXIT_FAILURE;
            }
        }
    }
    slam->startup(need_initialize);
    if (disable_loop_detector->is_set()) {
        slam->disable_loop_detector();
    }
    if (disable_mapping->is_set()) {
        slam->disable_mapping_module();
    }

    // run tracking
    int ret;
    if (slam->get_camera()->setup_type_ == stella_vslam::camera::setup_type_t::Monocular) {
        ret = mono_tracking(slam,
                            cfg,
                            data_dir_path->value(),
                            frame_skip->value(),
                            std::max(1U, pnl_interval->value()),
                            no_sleep->is_set(),
                            wait_loop_ba->is_set(),
                            auto_term->is_set(),
                            eval_log_dir->value(),
                            map_db_path_out->value(),
                            equal_hist->is_set(),
                            disable_gui->value(),
                            sensor_yaml_path->value().empty()
                                ? config_file_path->value()
                                : sensor_yaml_path->value(),
                            line3d_path->value(),
                            input_ply->value(),
                            abs_traj_path->value(),
                            line_debug_dir->value(),
                            initial_pose_L_C,
                            line_start_time->value(),
#ifdef USE_AFM_TORCH
                            afm_params
#else
                            std::nullopt
#endif
                            ,
                            use_afm_detector,
                            enable_rot_refine->is_set() || !disable_rot_refine->is_set(),
                            align_samples->value(),
                            max_frames->value());
    }
    else if (slam->get_camera()->setup_type_ == stella_vslam::camera::setup_type_t::Stereo) {
        ret = stereo_tracking(slam,
                              cfg,
                              data_dir_path->value(),
                              frame_skip->value(),
                              no_sleep->is_set(),
                              wait_loop_ba->is_set(),
                              auto_term->is_set(),
                              eval_log_dir->value(),
                              map_db_path_out->value(),
                              equal_hist->is_set(),
                              disable_gui->value());
    }
    else {
        throw std::runtime_error("Invalid setup type: " + slam->get_camera()->get_setup_type_string());
    }

#ifdef USE_GOOGLE_PERFTOOLS
    ProfilerStop();
#endif

    return ret;
}


// ./build/run_euroc_slam_with_line   -v /media/longxiaoze/Data1/datasets/orb_vocab.fbow   -d /media/longxiaoze/Data1/datasets/euroc/V2_01_easy/mav0/   -c ./example/euroc/EuRoC_mono.yaml   --line-3d /home/longxiaoze/stella_exp/2D-3D-pose-tracking/map_fusion/config/V2_01_easy/line_3d.txt   --abs-traj-out ./abs_trajectory_LiDAR.txt   --eval-log-dir ./   --line-debug-dir ./line_overlays_v2_01   --line-init-pose "-1.079762675 0.427307958 1.307837791 0.566857612 0.555995896 -0.425585541 -0.434071634"   --afm-config /home/longxiaoze/stella_exp/afm/experiments/afm_unet_euroc.yaml   --afm-model /home/longxiaoze/stella_exp/afm/afm_ts.pt   --afm-gpu 0 --afm-input-res 320 --afm-threshold 0.2 --line-detector lsd
