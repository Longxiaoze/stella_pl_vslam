

#ifndef STELLA_VSLAM_OPTIMIZE_POSE_OPTIMIZER_EXTENDED_LINE_H
#define STELLA_VSLAM_OPTIMIZE_POSE_OPTIMIZER_EXTENDED_LINE_H
#include "stella_vslam/optimize/pose_optimizer.h"
#include "stella_vslam/data/landmark_line.h" 
#include "stella_vslam/type.h"
namespace stella_vslam
{

    namespace data
    {
        class frame;
        struct frame_observation;
        class keyframe;
        class landmark_line;
    }

    namespace optimize
    {

        class pose_optimizer_extended_line
        {
        public:
            /**
             * Constructor
             * @param num_trials
             * @param num_each_iter
             */
            explicit pose_optimizer_extended_line(const unsigned int num_trials = 4, const unsigned int num_each_iter = 10);

            /**
             * Destructor
             */
            virtual ~pose_optimizer_extended_line() = default;

            /**
             * Perform pose optimization
             * @param frm
             * @return
             */
            unsigned int optimize(const data::frame& frm, Mat44_t& optimized_pose, std::vector<bool>& outlier_flags) const;

            unsigned int optimize(const Mat44_t& cam_pose_cw,
                                const data::frame_observation& frm_obs,
                                const feature::orb_params* orb_params,
                                const camera::base* camera,
                                const std::vector<std::shared_ptr<data::landmark>>& landmarks,
                                Mat44_t& optimized_pose,
                                std::vector<bool>& outlier_flags,
                                unsigned int num_keylines,
                                const std::vector<data::Line*>& landmarks_line,  // 改为 raw ptr 列表以匹配 frame
                                const std::vector<cv::line_descriptor::KeyLine>& keylsd, // 保持 KeyLine
                                const std::vector<std::pair<float,float>>& stereo_x_right_corresponding_to_keylines, // 改为 pair<float,float>
                                const std::vector<float>& inv_level_sigma_sq_lsd,
                                std::vector<bool>& outlier_flags_line) const;
        private:
            //! Number of robust optimization trials
            const unsigned int num_trials_ = 4;

            //! Number of optimization iterations
            const unsigned int num_each_iter_ = 10;
        };
    }
}

#endif
