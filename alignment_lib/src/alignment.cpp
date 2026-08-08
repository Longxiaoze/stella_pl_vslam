#include "alignment_lib/alignment.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace alignment_lib {

Associations AssociateTrajectories(const Trajectory& gt,
                                   const Trajectory& est,
                                   double max_time_diff) {
    Associations matches;
    if (gt.empty() || est.empty()) {
        return matches;
    }

    std::size_t i = 0;
    std::size_t j = 0;
    while (i < gt.size() && j < est.size()) {
        double dt = gt[i].timestamp - est[j].timestamp;
        if (std::abs(dt) <= max_time_diff) {
            matches.push_back({i, j});
            ++i;
            ++j;
        } else if (dt > 0.0) {
            ++j;
        } else {
            ++i;
        }
    }
    return matches;
}

AlignmentResult ComputeAlignment(const Trajectory& gt,
                                 const Trajectory& est,
                                 const Associations& matches) {
    if (matches.size() < 2) {
        throw std::runtime_error("Not enough matched poses to compute alignment.");
    }

    Eigen::MatrixXd src(3, matches.size());
    Eigen::MatrixXd dst(3, matches.size());
    for (std::size_t k = 0; k < matches.size(); ++k) {
        src.col(static_cast<Eigen::Index>(k)) = est[matches[k].est_index].position;
        dst.col(static_cast<Eigen::Index>(k)) = gt[matches[k].gt_index].position;
    }

    // Umeyama directly returns the Sim(3) that maps estimated camera centres
    // into the reference frame: p_gt = s R p_est + t.
    Eigen::Matrix4d transform = Eigen::umeyama(src, dst, true);
    Eigen::Matrix3d sr = transform.block<3, 3>(0, 0);
    double scale = sr.col(0).norm();
    if (scale == 0.0) {
        throw std::runtime_error("Estimated scale is zero.");
    }
    Eigen::Matrix3d rotation = sr / scale;
    if (rotation.determinant() < 0) {
        rotation = -rotation;
        scale = -scale;
    }

    Eigen::Vector3d translation = transform.block<3, 1>(0, 3);

    Trajectory aligned = ApplyAlignment(est, scale, rotation, translation, std::nullopt);

    Trajectory aligned_matches;
    Trajectory gt_matches;
    aligned_matches.reserve(matches.size());
    gt_matches.reserve(matches.size());
    for (const auto& m : matches) {
        aligned_matches.push_back(aligned[m.est_index]);
        gt_matches.push_back(gt[m.gt_index]);
    }

    AlignmentResult result;
    result.scale = scale;
    result.rotation = rotation;
    result.translation = translation;
    result.aligned_traj = std::move(aligned);
    result.aligned_matches = std::move(aligned_matches);
    result.gt_matches = std::move(gt_matches);
    return result;
}

Trajectory ApplyAlignment(const Trajectory& traj,
                          double scale,
                          const Eigen::Matrix3d& rotation,
                          const Eigen::Vector3d& translation,
                          const std::optional<Eigen::Quaterniond>& q_align) {
    Trajectory aligned;
    aligned.reserve(traj.size());

    Eigen::Matrix3d R_base = rotation;
    Eigen::Vector3d t_base = translation;
    if (q_align.has_value()) {
        Eigen::Matrix3d R_extra = q_align.value().toRotationMatrix();
        R_base = R_extra * R_base;
        t_base = R_extra * t_base;
    }

    for (const auto& pose : traj) {
        Pose out_pose;
        out_pose.timestamp = pose.timestamp;
        out_pose.position = scale * (R_base * pose.position) + t_base;

        Eigen::Matrix3d R0 = pose.orientation.toRotationMatrix();
        Eigen::Matrix3d R1 = R_base * R0;

        Eigen::Quaterniond q_out(R1);
        q_out.normalize();
        if (q_out.w() < 0) {
            q_out.coeffs() *= -1.0;
        }
        out_pose.orientation = q_out;
        aligned.push_back(out_pose);
    }
    return aligned;
}

Eigen::Matrix4d BuildAffine(double scale,
                            const Eigen::Matrix3d& rotation,
                            const Eigen::Vector3d& translation) {
    Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
    transform.block<3, 3>(0, 0) = scale * rotation;
    transform.block<3, 1>(0, 3) = translation;
    return transform;
}

}  // namespace alignment_lib
