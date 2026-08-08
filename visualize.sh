#!/usr/bin/env bash
set -euo pipefail

SEQUENCE="${1:-V2_01_easy}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${REPO_DIR}/.venv/bin/python}"
unset PYTHONPATH
export PYTHONNOUSERSITE=1
SCALED_TRAJ_ROOT="${SCALED_TRAJ_ROOT:-${RESULT_ROOT:-${REPO_DIR}/results/scaled_trajs}}"
GT_BUNDLE_ROOT="${GT_BUNDLE_ROOT:-${REPO_DIR}/results/gts}"
VOXEL_SIZE="${VOXEL_SIZE:-0.02}"
CLOUD_CROP_MARGIN="${CLOUD_CROP_MARGIN:-1.5}"
FRAME_STEP="${FRAME_STEP:-100}"
FRAME_SIZE="${FRAME_SIZE:-0.08}"
POINT_SIZE="${POINT_SIZE:-2.0}"

OUT_DIR="${SCALED_TRAJ_ROOT}/${SEQUENCE}"
POSE_PATH="${OUT_DIR}/abs_trajectory_LiDAR_aligned.txt"
GT_PATH="${GT_BUNDLE_ROOT}/${SEQUENCE}/ground_truth_in_lidar.txt"
PLY_PATH="${GT_BUNDLE_ROOT}/${SEQUENCE}/pointcloud/data.ply"
LINE_PATH="${GT_BUNDLE_ROOT}/${SEQUENCE}/line_map/line_3d.txt"

for required in "${POSE_PATH}" "${GT_PATH}" "${PLY_PATH}" "${LINE_PATH}"; do
    if [[ ! -s "${required}" ]]; then
        echo "Required visualization input does not exist or is empty: ${required}" >&2
        exit 2
    fi
done

echo "Recovered trajectory (orange): ${POSE_PATH}"
echo "Ground truth in LiDAR frame (green): ${GT_PATH}"
echo "Dense point cloud (gray): ${PLY_PATH}"
echo "3D line map (blue): ${LINE_PATH}"

if [[ "${VISUALIZE_DRY_RUN:-0}" == "1" ]]; then
    exit 0
fi

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "Python virtual environment is missing. Run ./setup.sh first." >&2
    exit 2
fi

"${PYTHON_BIN}" "${REPO_DIR}/test/vis_pose_3dline_densePCD.py" \
    --line-file "${LINE_PATH}" \
    --pose-file "${POSE_PATH}" \
    --gt-pose "${GT_PATH}" \
    --dense-pcd "${PLY_PATH}" \
    --voxel-size "${VOXEL_SIZE}" \
    --cloud-crop-margin "${CLOUD_CROP_MARGIN}" \
    --point-size "${POINT_SIZE}" \
    --frame-step "${FRAME_STEP}" \
    --frame-size "${FRAME_SIZE}"
