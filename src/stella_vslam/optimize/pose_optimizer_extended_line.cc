#include "stella_vslam/data/frame.h"
#include "stella_vslam/data/keyframe.h"
#include "stella_vslam/data/landmark.h"
#include "stella_vslam/optimize/pose_optimizer.h"
#include "stella_vslam/optimize/terminate_action.h"
#include "stella_vslam/optimize/internal/se3/pose_opt_edge_wrapper.h"
#include "stella_vslam/util/converter.h"

#include <vector>
#include <mutex>

#include <Eigen/StdVector>
#include <g2o/core/solver.h>
#include <g2o/core/block_solver.h>
#include <g2o/core/sparse_optimizer.h>
#include <g2o/core/robust_kernel_impl.h>
#include <g2o/solvers/eigen/linear_solver_eigen.h>
#include <g2o/solvers/dense/linear_solver_dense.h>
#include <g2o/core/optimization_algorithm_levenberg.h>

// FW:
#include <spdlog/spdlog.h>
#include "stella_vslam/data/landmark_line.h"
#include "stella_vslam/optimize/pose_optimizer_extended_line.h"
#include <opencv2/line_descriptor.hpp>                 // 新增：提供 KeyLine 的方法


// FW: 3D Line using Plücker coordinates, and orthonormal representation (4DOF minimal representation)
#include "stella_vslam/optimize/internal/line3d.h"
#include "stella_vslam/optimize/internal/landmark_vertex_line3d.h"
#include "stella_vslam/optimize/internal/landmark_vertex_container_line3d.h"

namespace stella_vslam {
namespace optimize {

pose_optimizer_extended_line::pose_optimizer_extended_line(const unsigned int num_trials, const unsigned int num_each_iter)
    : num_trials_(num_trials), num_each_iter_(num_each_iter) {}

unsigned int pose_optimizer_extended_line::optimize(const data::frame& frm,
                                                    Mat44_t& optimized_pose,
                                                    std::vector<bool>& outlier_flags) const {
    // 由调用者维护线外点标记更合理；这里临时建一个本地容器并传下去
    std::vector<bool> outlier_flags_line_local;
    outlier_flags_line_local.assign(frm._num_keylines, false);

    const auto num_valid_obs = optimize(
        frm.get_pose_cw(), frm.frm_obs_, frm.orb_params_, frm.camera_,
        frm.get_landmarks(), optimized_pose, outlier_flags,
        frm._num_keylines, frm._landmarks_line, frm._keylsd,
        frm._stereo_x_right_cooresponding_to_keylines,
        frm.get_inv_level_sigma_sq_lsd(),
        outlier_flags_line_local);
    return num_valid_obs;
}
unsigned int pose_optimizer_extended_line::optimize(const Mat44_t& cam_pose_cw,
                                                    const data::frame_observation& frm_obs,
                                                    const feature::orb_params* orb_params,
                                                    const camera::base* camera,
                                                    const std::vector<std::shared_ptr<data::landmark>>& landmarks,
                                                    Mat44_t& optimized_pose,
                                                    std::vector<bool>& outlier_flags,
                                                    unsigned int _num_keylines,
                                                    const std::vector<data::Line*>& landmarks_line,
                                                    const std::vector<cv::line_descriptor::KeyLine>& keylsd,
                                                    const std::vector<std::pair<float,float>>& stereo_x_right_cooresponding_to_keylines,
                                                    const std::vector<float>& inv_level_sigma_sq_lsd,
                                                    std::vector<bool>& outlier_flags_line) const {
    // FW: the pose optimizer is the so called motion-only BA, happens right after a frame is tracked successfully
    //  Input: frame with 3D-2D point correspondences
    //  (the position of linked 3D point is considered as constant, while the pose of the frame is optimized to minimum re-projection error)

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ---------------------------------------------------------[1] build optimizer ---------------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    // The solver type defines the method to solve the matrix inverse and the structure of the sparse matrix.
    // define a linear solver, which can be:
    //      LinearSolverCholmod: use sparse cholesky decomposition method. Inherited from LinearSolverCCS
    //      LinearSolverCSparse: use the CSparse method. Inherited from LinearSolverCCS
    //      LinearSolverPCG: uses the preconditioned conjugate gradient method, inherited from LinearSolver
    //      LinearSolverDense: use dense cholesky decomposition method. Inherited from LinearSolver
    //      LinearSolverEigen: the only dependency is eigen, which is solved by sparse Cholesky in eigen,
    //                         so it can be easily used in other places after compilation, and its performance is similar to CSparse.
    //                         Inherited from LinearSolver.
    // the dimension of the pose matrix, can be:
    //      BlockSolver_6_3: indicates that the pose is 6-dimensional and the observation point is 3-dimensional. Used for BA in 3D SLAM
    //      BlockSolver_7_3: a scale is added on the basis of BlockSolver_6_3
    //      BlockSolver_3_2: indicates that the pose is 3-dimensional and the observation point is 2-dimensional
    auto linear_solver = g2o::make_unique<g2o::LinearSolverEigen<g2o::BlockSolver_6_3::PoseMatrixType>>(); //  pose->6DOF, landmark->3DOF
    // create a block solver, using the linear solver defined above
    auto block_solver = g2o::make_unique<g2o::BlockSolver_6_3>(std::move(linear_solver));
    // create the optimization algorithm, such as Gauss-Newton, Gradient-Descent , Levenberg-Marquardt:
    //      g2o::OptimizationAlgorithmGaussNewton
    //      g2o::OptimizationAlgorithmLevenberg
    //      g2o::OptimizationAlgorithmDogleg
    auto algorithm = new g2o::OptimizationAlgorithmLevenberg(std::move(block_solver));

    // !declaring an sparse optimizer
    g2o::SparseOptimizer optimizer; // graph model
    // setup the optimizer
    auto terminateAction = new terminate_action;
    terminateAction->setGainThreshold(1e-3);
    optimizer.addPostIterationAction(terminateAction);
    optimizer.setAlgorithm(algorithm);
    // print debug log in the terminal, if true
    optimizer.setVerbose(false);

    unsigned int num_init_obs = 0; // number of 3D points observed in this frame, initialized as 0

    // --------------------------------------------------------------------------------------------------------------------------------------
    // -----------------------------------------[2] Convert frame to g2o vertex and set to optimizer-----------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    auto frm_vtx = new internal::se3::shot_vertex();                          // create a frame vertex
    frm_vtx->setId(0);                                             // set vertex id == frame id
    frm_vtx->setEstimate(util::converter::to_g2o_SE3(cam_pose_cw)); // initialize the estimation value as the current pose of this frame
    frm_vtx->setFixed(false);                                            // vertex not fixed, means to be optimized
    optimizer.addVertex(frm_vtx);                                        // add this frame vertex to the optimizer
    if (!optimizer.vertex(frm_vtx->id())) {
        std::cout << "Add frame vertex: " << frm_vtx->id() << std::endl;
        optimizer.addVertex(frm_vtx);
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ----------------------------------------[3] Connect landmark's vertex with reprojection edge------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------
    // number of keypoints
    const unsigned int num_keypts = frm_obs.num_keypts_;
    outlier_flags.resize(num_keypts);
    std::fill(outlier_flags.begin(), outlier_flags.end(), false);
    // container of reprojection edge
    using pose_opt_edge_wrapper = internal::se3::pose_opt_edge_wrapper;
    // one frame observe many 3D points, this vector saves all the edge connected to those points
    std::vector<pose_opt_edge_wrapper> pose_opt_edge_wraps;
    // number of edges = number of keypoints observed by this frame
    pose_opt_edge_wraps.reserve(num_keypts);
    //  Chi-square value with significance level of 5%
    //  Degrees of freedom n=2
    constexpr float chi_sq_2D = 5.99146;
    const float sqrt_chi_sq_2D = std::sqrt(chi_sq_2D);
    // Degrees of freedom n=3
    constexpr float chi_sq_3D = 7.81473;
    const float sqrt_chi_sq_3D = std::sqrt(chi_sq_3D);

    // loop though all the key-points within the frame, find valid landmark
    for (unsigned int idx = 0; idx < num_keypts; ++idx) {
        const auto& lm = landmarks.at(idx);
        if (!lm) {
            continue;
        }
        if (lm->will_be_erased()) {
            continue;
        }

        ++num_init_obs;
        outlier_flags.at(idx) = false;

        // Connect the frame's vertex with a reprojection edge
        // cv::KeyPoint
        const auto& undist_keypt = frm_obs.undist_keypts_.at(idx);
        // x_right -> disparities, for monocular, it should be less than 0
        const float x_right = frm_obs.stereo_x_right_.empty() ? -1.0f : frm_obs.stereo_x_right_.at(idx);
         // octave: (pyramid layer) from which the keypoint has been extracted
        const float inv_sigma_sq = orb_params->inv_level_sigma_sq_.at(undist_keypt.octave);

        const auto sqrt_chi_sq = (camera->setup_type_ == camera::setup_type_t::Monocular)
                                     ? sqrt_chi_sq_2D
                                     : sqrt_chi_sq_3D;
        auto pose_opt_edge_wrap = pose_opt_edge_wrapper(camera, frm_vtx, lm->get_pos_in_world(),
                                                        idx, undist_keypt.pt.x, undist_keypt.pt.y, x_right,
                                                        inv_sigma_sq, sqrt_chi_sq);
        pose_opt_edge_wraps.push_back(pose_opt_edge_wrap);
        optimizer.addEdge(pose_opt_edge_wrap.edge_);
    }

    // if number of 3D points observed less than 5, skip this optimization
    if (num_init_obs < 5) {
        return 0;
    }

    // FW:
    // connect 3D line with reprojection edge
    const unsigned int num_keylines = _num_keylines;
    outlier_flags_line.assign(num_keylines, false);
    std::vector<pose_opt_edge_wrapper> pose_opt_edge_wraps_for_line3d;
    pose_opt_edge_wraps_for_line3d.reserve(num_keylines);

    for (unsigned int idx = 0; idx < num_keylines; ++idx)
    {
        auto lm_line = landmarks_line.at(idx);
        if (!lm_line)
        {
            continue;
        }
        if (lm_line->will_be_erased())
        {
            continue;
        }
        outlier_flags_line.at(idx) = false;

        // Connect the frame's vertex with a reprojection edge
        const auto &keyline = keylsd.at(idx);
        const float x_right_sp = stereo_x_right_cooresponding_to_keylines[idx].first; // x_right -> disparities, for monocular, it should be less than 0
        const float inv_sigma_sq = inv_level_sigma_sq_lsd.at(keyline.octave); // octave: (pyramid layer) from which the keyline has been extracted
        const auto sqrt_chi_sq = sqrt_chi_sq_2D;

        // edge using line of Plücker coordinates and orthonormal representation
        auto pose_opt_edge_wrap_line3d = pose_opt_edge_wrapper(camera, frm_vtx,
                                                                lm_line->get_PlueckerCoord(), idx,
                                                                keyline.getStartPoint(), keyline.getEndPoint(),
                                                                x_right_sp, inv_sigma_sq, sqrt_chi_sq);

        
        pose_opt_edge_wraps_for_line3d.push_back(pose_opt_edge_wrap_line3d);
        optimizer.addEdge(pose_opt_edge_wrap_line3d.edge_);
    }

    // --------------------------------------------------------------------------------------------------------------------------------------
    // ------------------------------------------------------[4] Run robust BA---------------------------------------------------------------
    // --------------------------------------------------------------------------------------------------------------------------------------

    unsigned int num_bad_obs = 0;
     // num_trials_ = 4
    for (unsigned int trial = 0; trial < num_trials_; ++trial) {
        // !start bundle optimization, use the optimizer defined in [1,2], with the edge added in [3]
         // initialize the optimizer
        optimizer.initializeOptimization();
        // run the optimizer, num_each_iter_ = 10
        optimizer.optimize(num_each_iter_);

        num_bad_obs = 0;

        // loop through the pose_edge
        for (auto& pose_opt_edge_wrap : pose_opt_edge_wraps) {
            // ::g2o::OptimizableGraph::Edge
            auto edge = pose_opt_edge_wrap.edge_;

            // compute error when outlier_flag == true
            if (outlier_flags.at(pose_opt_edge_wrap.idx_)) {
                edge->computeError();
            }

            if (pose_opt_edge_wrap.is_monocular_) { // Monocular
                if (chi_sq_2D < edge->chi2()) { // find outliers according to chi2 value of the edge
                    // which will be optimized in next iteration
                    outlier_flags.at(pose_opt_edge_wrap.idx_) = true;
                    pose_opt_edge_wrap.set_as_outlier();
                    ++num_bad_obs;
                }
                else {
                    outlier_flags.at(pose_opt_edge_wrap.idx_) = false;
                    pose_opt_edge_wrap.set_as_inlier();
                }
            }
            else { // Stereo/RGB-D
                if (chi_sq_3D < edge->chi2()) {
                    outlier_flags.at(pose_opt_edge_wrap.idx_) = true;
                    pose_opt_edge_wrap.set_as_outlier();
                    ++num_bad_obs;
                }
                else {
                    outlier_flags.at(pose_opt_edge_wrap.idx_) = false;
                    pose_opt_edge_wrap.set_as_inlier();
                }
            }

            if (trial == num_trials_ - 2) {
                edge->setRobustKernel(nullptr);
            }
        }

        if (num_init_obs - num_bad_obs < 5) {
            break;
        }

        // FW:
        // loop through the pose_edge between line and frame
        for (auto &pose_opt_edge_wrap_line3d : pose_opt_edge_wraps_for_line3d)
        {
            auto edge = pose_opt_edge_wrap_line3d.edge_;

            // compute error when outlier_flag == true
            if (outlier_flags_line.at(pose_opt_edge_wrap_line3d.idx_))
            {
                edge->computeError();
            }

            if (chi_sq_2D < edge->chi2())
            {
                outlier_flags_line.at(pose_opt_edge_wrap_line3d.idx_) = true;
                pose_opt_edge_wrap_line3d.set_as_outlier();
                // ++num_bad_obs;
            }
            else
            {
                outlier_flags_line.at(pose_opt_edge_wrap_line3d.idx_) = false;
                pose_opt_edge_wrap_line3d.set_as_inlier();
            }

            if (trial == num_trials_ - 2)
            {
                edge->setRobustKernel(nullptr);
            }
        }
    }
    delete terminateAction;
    
    // 5. Update the information

    optimized_pose = util::converter::to_eigen_mat(frm_vtx->estimate());

    return num_init_obs - num_bad_obs;
}

} // namespace optimize
} // namespace stella_vslam
