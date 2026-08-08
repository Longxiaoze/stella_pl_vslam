#!/usr/bin/env python3
"""Select a motion-excited PnL start and interpolate its GT camera pose.

The first valid GT sample can precede useful monocular motion by several
seconds.  Holding that pose as a PnL prior until SLAM initialization then
creates a stale prior.  This tool finds the first short interval with enough
translation, snaps its beginning to a camera timestamp, and emits the
interpolated TUM pose used only as the initial PnL prior.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from evaluate_pnl_global_pose import load_tum


def camera_timestamps(image_dir: Path) -> np.ndarray:
    stamps = []
    for path in image_dir.glob("*.png"):
        try:
            stamps.append(int(path.stem) * 1e-9)
        except ValueError:
            continue
    if not stamps:
        raise RuntimeError(f"no timestamp-named PNG images in {image_dir}")
    return np.sort(np.asarray(stamps, dtype=np.float64))


def first_motion_start(
    stamps: np.ndarray,
    positions: np.ndarray,
    window_sec: float,
    translation_m: float,
) -> tuple[float, float, float]:
    for index, stamp in enumerate(stamps):
        end = int(np.searchsorted(stamps, stamp + window_sec, side="left"))
        if end >= len(stamps):
            break
        baseline = float(np.linalg.norm(positions[end] - positions[index]))
        duration = float(stamps[end] - stamp)
        if baseline >= translation_m:
            return float(stamp), duration, baseline
    raise RuntimeError(
        f"no {window_sec:.3f} s GT interval reaches {translation_m:.4f} m translation"
    )


def first_startup_baseline(
    stamps: np.ndarray, positions: np.ndarray, baseline_m: float
) -> tuple[float, float]:
    distances = np.linalg.norm(positions - positions[0], axis=1)
    indices = np.flatnonzero(distances >= baseline_m)
    if not len(indices):
        raise RuntimeError(
            f"trajectory never reaches the requested {baseline_m:.4f} m startup baseline"
        )
    index = int(indices[0])
    return float(stamps[index]), float(distances[index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--window-sec", type=float, default=0.5)
    parser.add_argument("--translation-m", type=float, default=0.02)
    parser.add_argument(
        "--startup-baseline-m",
        type=float,
        default=1.0,
        help="minimum displacement from the first GT pose before PnL starts",
    )
    parser.add_argument(
        "--timestamp",
        type=float,
        help="explicit start timestamp; disables automatic motion selection",
    )
    parser.add_argument(
        "--calibration-json",
        type=Path,
        help="optional fixed GT-world to line-map calibration",
    )
    parser.add_argument(
        "--calibration-yaml",
        type=Path,
        help="OpenCV sensor.yaml containing initialRotation/initialTranslation",
    )
    parser.add_argument(
        "--calibration-key",
        help="entry in --calibration-json (for example V1 or V2)",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    if args.window_sec <= 0.0:
        raise ValueError("--window-sec must be positive")
    if args.translation_m <= 0.0:
        raise ValueError("--translation-m must be positive")
    if args.startup_baseline_m <= 0.0:
        raise ValueError("--startup-baseline-m must be positive")

    gt = load_tum(args.ground_truth)
    images = camera_timestamps(args.image_dir)
    valid_images = images[(images >= gt.stamps[0]) & (images <= gt.stamps[-1])]
    if not len(valid_images):
        raise RuntimeError("no camera timestamp overlaps the GT interval")

    if args.timestamp is None:
        motion_start, motion_duration, motion_baseline = first_motion_start(
            gt.stamps, gt.positions, args.window_sec, args.translation_m
        )
        baseline_start, startup_baseline = first_startup_baseline(
            gt.stamps, gt.positions, args.startup_baseline_m
        )
        raw_start = max(motion_start, baseline_start)
        method = "first motion-excited pose after the requested startup baseline"
    else:
        raw_start = float(args.timestamp)
        motion_start = None
        baseline_start = None
        motion_duration = None
        motion_baseline = None
        startup_baseline = None
        method = "explicit timestamp"

    image_index = int(np.searchsorted(valid_images, raw_start, side="left"))
    if image_index >= len(valid_images):
        raise RuntimeError("selected PnL start lies after the last valid image")
    selected = float(valid_images[image_index])
    position = np.column_stack(
        [np.interp([selected], gt.stamps, gt.positions[:, axis]) for axis in range(3)]
    )[0]
    rotation_gt = Slerp(gt.stamps, gt.rotations)([selected])
    raw_position = position.copy()
    raw_quaternion = rotation_gt.as_quat()[0]
    applied_calibration = None
    if args.calibration_yaml:
        storage = cv2.FileStorage(
            str(args.calibration_yaml), cv2.FILE_STORAGE_READ
        )
        if not storage.isOpened():
            raise RuntimeError(f"cannot open calibration {args.calibration_yaml}")
        rotation_lg = storage.getNode("initialRotation").mat()
        translation_lg = storage.getNode("initialTranslation").mat()
        storage.release()
        if rotation_lg is None or translation_lg is None:
            raise KeyError(
                f"initialRotation/initialTranslation missing in {args.calibration_yaml}"
            )
        rotation_lg = np.asarray(rotation_lg, dtype=np.float64)
        translation_lg = np.asarray(translation_lg, dtype=np.float64).reshape(-1)
        applied_calibration = {
            "source": str(args.calibration_yaml),
            "rotation": rotation_lg.tolist(),
            "translation": translation_lg.tolist(),
        }
        position = rotation_lg @ position + translation_lg
        rotation = Rotation.from_matrix(rotation_lg @ rotation_gt.as_matrix()[0])
    elif args.calibration_json:
        calibrations = json.loads(args.calibration_json.read_text(encoding="utf-8"))
        key = args.calibration_key
        if not key or key not in calibrations:
            raise KeyError(
                f"calibration key {key!r} is not present in {args.calibration_json}"
            )
        applied_calibration = calibrations[key]
        rotation_lg = np.asarray(applied_calibration["rotation"], dtype=np.float64)
        translation_lg = np.asarray(
            applied_calibration["translation"], dtype=np.float64
        )
        if rotation_lg.shape != (3, 3) or translation_lg.shape != (3,):
            raise ValueError("calibration rotation/translation must have shapes 3x3/3")
        position = rotation_lg @ position + translation_lg
        rotation = Rotation.from_matrix(rotation_lg @ rotation_gt.as_matrix()[0])
    else:
        rotation = rotation_gt[0]
    quaternion = rotation.as_quat()

    report = {
        "method": method,
        "ground_truth_interval": [float(gt.stamps[0]), float(gt.stamps[-1])],
        "motion_window_sec": float(args.window_sec),
        "motion_translation_threshold_m": float(args.translation_m),
        "startup_baseline_threshold_m": float(args.startup_baseline_m),
        "detected_motion_start": motion_start,
        "detected_startup_baseline_time": baseline_start,
        "detected_window_start": raw_start,
        "detected_window_duration_sec": motion_duration,
        "detected_window_translation_m": motion_baseline,
        "detected_startup_baseline_m": startup_baseline,
        "selected_camera_timestamp": selected,
        "raw_initial_pose_T_G_C_tum": [
            *raw_position.tolist(),
            *raw_quaternion.tolist(),
        ],
        "applied_gt_to_line_calibration": applied_calibration,
        "initial_pose_T_L_C_tum": [*position.tolist(), *quaternion.tolist()],
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    values = [selected, *position.tolist(), *quaternion.tolist()]
    print(" ".join(f"{value:.12f}" for value in values))


if __name__ == "__main__":
    main()
