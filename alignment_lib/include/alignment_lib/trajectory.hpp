#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>

namespace alignment_lib {

struct Pose {
    double timestamp{0.0};
    Eigen::Vector3d position{Eigen::Vector3d::Zero()};
    Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
};

using Trajectory = std::vector<Pose>;

}  // namespace alignment_lib
