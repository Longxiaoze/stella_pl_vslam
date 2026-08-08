#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <optional>
#include <vector>

#include "alignment_lib/trajectory.hpp"

namespace alignment_lib {

struct Association {
    std::size_t gt_index{};
    std::size_t est_index{};
};

using Associations = std::vector<Association>;

struct AlignmentResult {
    double scale{1.0};
    Eigen::Matrix3d rotation{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d translation{Eigen::Vector3d::Zero()};
    Trajectory aligned_traj;
    Trajectory aligned_matches;
    Trajectory gt_matches;
};

Associations AssociateTrajectories(const Trajectory& gt,
                                   const Trajectory& est,
                                   double max_time_diff);

AlignmentResult ComputeAlignment(const Trajectory& gt,
                                 const Trajectory& est,
                                 const Associations& matches);

Trajectory ApplyAlignment(const Trajectory& traj,
                          double scale,
                          const Eigen::Matrix3d& rotation,
                          const Eigen::Vector3d& translation,
                          const std::optional<Eigen::Quaterniond>& q_align = std::nullopt);

Eigen::Matrix4d BuildAffine(double scale,
                            const Eigen::Matrix3d& rotation,
                            const Eigen::Vector3d& translation);

}  // namespace alignment_lib
