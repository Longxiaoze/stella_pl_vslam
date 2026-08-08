#!/usr/bin/env python3
"""Recover an absolute SLAM trajectory with synchronized PnL poses.

The raw stella_vslam trajectory is T^Ws_C (camera poses in the arbitrary
monocular world).  PnL poses are T^C_L internally and are exported as the
equivalent TUM camera poses T^L_C.  This script applies the paper's equations
(5), (7), and (8) to the *final*, bundle-adjusted SLAM trajectory:

    c_L   = s R_L_Ws c_Ws + t_L_Ws
    R_L_C = R_L_Ws R_Ws_C

Using final poses avoids estimating scale from keyframes whose monocular map
is still changing immediately after initialization.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from evaluate_pnl_global_pose import (
    Trajectory,
    crop_to_interval,
    interpolate,
    load_tum,
    project_to_so3,
    rotation_angles,
    write_tum,
)


def robust_world_rotation(
    slam_at_pnl: Trajectory, pnl: Trajectory
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # R_L_C = R_L_Ws R_Ws_C -> R_L_Ws = R_L_C R_Ws_C^T.
    candidates = pnl.rotations.as_matrix() @ np.transpose(
        slam_at_pnl.rotations.as_matrix(), (0, 2, 1)
    )
    keep = np.ones(len(candidates), dtype=bool)
    rotation_lw = project_to_so3(candidates.sum(axis=0))
    for _ in range(4):
        errors = rotation_angles(np.transpose(rotation_lw) @ candidates)
        median = float(np.median(errors[keep]))
        mad = float(np.median(np.abs(errors[keep] - median)))
        threshold = median + max(math.radians(1.0), 3.0 * 1.4826 * mad)
        updated = errors <= threshold
        if np.count_nonzero(updated) < max(3, len(candidates) // 2):
            break
        keep = updated
        rotation_lw = project_to_so3(candidates[keep].sum(axis=0))
    return rotation_lw, keep, candidates


def solve_scale_translation(
    source: np.ndarray, destination: np.ndarray, rotation: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    source_mean = source.mean(axis=0)
    destination_mean = destination.mean(axis=0)
    source_centered = source - source_mean
    destination_centered = destination - destination_mean
    denominator = float(np.sum(source_centered * source_centered))
    if denominator < 1e-12:
        raise RuntimeError("SLAM alignment samples have insufficient translation baseline")
    rotated = (rotation @ source_centered.T).T
    scale = float(np.sum(destination_centered * rotated) / denominator)
    if not np.isfinite(scale) or scale <= 0.0:
        raise RuntimeError(f"invalid alignment scale: {scale}")
    translation = destination_mean - scale * rotation @ source_mean
    residuals = np.linalg.norm(
        (scale * (rotation @ source.T)).T + translation - destination, axis=1
    )
    return scale, translation, residuals


def robust_displacement_scale(
    source: np.ndarray,
    destination: np.ndarray,
    rotation: np.ndarray,
) -> tuple[float, int]:
    """Estimate scale from direction-consistent local displacement pairs.

    Sequential PnL centres may acquire a slow offset drift.  Absolute-centre
    least squares then biases scale even though short metric displacements are
    valid.  Norm ratios are translation invariant; rejecting pairs whose
    directions disagree by more than 25 degrees removes repeated-line jumps.
    """
    ratios: list[float] = []
    count = len(source)
    for lag in (1, 2, 3, 5, 8, 10):
        if lag >= count:
            continue
        source_delta = source[lag:] - source[:-lag]
        destination_delta = destination[lag:] - destination[:-lag]
        rotated_delta = (rotation @ source_delta.T).T
        source_norm = np.linalg.norm(rotated_delta, axis=1)
        destination_norm = np.linalg.norm(destination_delta, axis=1)
        cosine = np.sum(rotated_delta * destination_delta, axis=1) / (
            source_norm * destination_norm + 1e-12
        )
        keep = (
            (source_norm > 0.005)
            & (destination_norm > 0.005)
            & (destination_norm < 1.5)
            & (cosine > math.cos(math.radians(25.0)))
        )
        ratios.extend((destination_norm[keep] / source_norm[keep]).tolist())
    if len(ratios) < 10:
        raise RuntimeError("fewer than ten direction-consistent displacement pairs")
    return float(np.median(np.asarray(ratios))), len(ratios)


def transform_slam(
    slam: Trajectory, scale: float, rotation: np.ndarray, translation: np.ndarray
) -> Trajectory:
    positions = (scale * (rotation @ slam.positions.T)).T + translation
    rotations = Rotation.from_matrix(rotation @ slam.rotations.as_matrix())
    return Trajectory(slam.stamps.copy(), positions, rotations)


def estimate_alignment(
    slam_fit: Trajectory, pnl_fit: Trajectory
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    rotation_lw, rotation_keep, candidates = robust_world_rotation(slam_fit, pnl_fit)
    scale, translation_lw, position_residuals = solve_scale_translation(
        slam_fit.positions, pnl_fit.positions, rotation_lw
    )
    return (
        rotation_lw,
        rotation_keep,
        candidates,
        scale,
        translation_lw,
        position_residuals,
    )


def select_alignment_sample_count(
    slam_at_pnl: Trajectory,
    pnl: Trajectory,
    maximum_samples: int,
    minimum_samples: int,
    validation_samples: int,
    validation_tolerance: float,
) -> tuple[int, list[dict[str, float | int]]]:
    """Select a stable prefix using future PnL poses, never ground truth.

    A short monocular/PnL prefix has too little translation baseline, while
    late 2D--3D associations can start to drift.  Fit every admissible prefix
    and select the one that best predicts the next few synchronized PnL camera
    centres.  The validation poses are not included in the selected fit.
    """
    largest_candidate = min(maximum_samples, len(pnl.stamps) - validation_samples)
    smallest_candidate = max(3, min(minimum_samples, largest_candidate))
    if largest_candidate < 3:
        raise RuntimeError("fewer than three PnL poses are available for alignment")

    candidates: list[dict[str, float | int]] = []
    for count in range(smallest_candidate, largest_candidate + 1):
        indices = np.arange(len(pnl.stamps)) < count
        slam_fit = slam_at_pnl.subset(indices)
        pnl_fit = pnl.subset(indices)
        try:
            rotation_lw, _, _, scale, translation_lw, residuals = estimate_alignment(
                slam_fit, pnl_fit
            )
        except RuntimeError:
            continue

        val_slice = slice(count, count + validation_samples)
        predicted_positions = (
            scale * (rotation_lw @ slam_at_pnl.positions[val_slice].T)
        ).T + translation_lw
        position_errors = np.linalg.norm(
            predicted_positions - pnl.positions[val_slice], axis=1
        )
        predicted_rotations = rotation_lw @ slam_at_pnl.rotations.as_matrix()[val_slice]
        rotation_errors_deg = np.degrees(
            rotation_angles(
                np.transpose(pnl.rotations.as_matrix()[val_slice], (0, 2, 1))
                @ predicted_rotations
            )
        )
        candidates.append(
            {
                "samples": count,
                "scale": scale,
                "fit_position_rmse_m": float(np.sqrt(np.mean(residuals**2))),
                "validation_position_rmse_m": float(
                    np.sqrt(np.mean(position_errors**2))
                ),
                "validation_rotation_rmse_deg": float(
                    np.sqrt(np.mean(rotation_errors_deg**2))
                ),
            }
        )

    if not candidates:
        raise RuntimeError("could not fit any PnL/SLAM alignment candidate")
    best = min(
        candidates,
        key=lambda item: (item["validation_position_rmse_m"], item["samples"]),
    )
    # A single three-pose validation minimum is itself noisy.  Treat models
    # within a small relative band as equivalent and choose the central prefix
    # (upper median for an even count), avoiding both shortest-baseline and
    # late-association extremes.
    acceptance_threshold = (
        float(best["validation_position_rmse_m"]) * (1.0 + validation_tolerance)
    )
    near_optimal = [
        item
        for item in candidates
        if float(item["validation_position_rmse_m"]) <= acceptance_threshold
    ]
    near_optimal.sort(key=lambda item: int(item["samples"]))
    for item in candidates:
        item["within_validation_tolerance"] = item in near_optimal
    selected = near_optimal[len(near_optimal) // 2]
    return int(selected["samples"]), candidates


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slam", type=Path, required=True, help="final raw SLAM TUM trajectory")
    parser.add_argument("--pnl", type=Path, required=True, help="PnL TUM trajectory in line-map frame")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, help="used only to crop the valid time interval")
    parser.add_argument("--samples", type=int, default=30, help="maximum alignment prefix length")
    parser.add_argument("--min-samples", type=int, default=15, help="minimum prefix length for automatic selection")
    parser.add_argument("--validation-samples", type=int, default=3, help="subsequent PnL poses used for no-GT model selection")
    parser.add_argument("--validation-tolerance", type=float, default=0.15, help="relative near-optimal validation band")
    parser.add_argument("--fixed-samples", action="store_true", help="use exactly --samples poses and disable automatic selection")
    parser.add_argument(
        "--displacement-scale",
        action="store_true",
        help="use robust local displacement ratios for scale after prefix selection",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="skip this many synchronized PnL poses before selecting the alignment window",
    )
    args = parser.parse_args()

    if args.samples < 3:
        raise ValueError("--samples must be at least 3")
    if args.min_samples < 3:
        raise ValueError("--min-samples must be at least 3")
    if args.validation_samples < 1:
        raise ValueError("--validation-samples must be at least 1")
    if args.validation_tolerance < 0.0:
        raise ValueError("--validation-tolerance must be non-negative")
    if args.start_index < 0:
        raise ValueError("--start-index must be non-negative")
    slam = load_tum(args.slam)
    if args.ground_truth:
        gt = load_tum(args.ground_truth)
        slam = crop_to_interval(slam, gt.stamps[0], gt.stamps[-1])
    pnl_all = load_tum(args.pnl)
    pnl = crop_to_interval(pnl_all, slam.stamps[0], slam.stamps[-1])
    if args.start_index:
        if args.start_index >= len(pnl.stamps) - 2:
            raise RuntimeError("alignment start index leaves fewer than three PnL poses")
        keep_after_start = np.arange(len(pnl.stamps)) >= args.start_index
        pnl = pnl.subset(keep_after_start)
    if args.fixed_samples and len(pnl.stamps) < args.samples:
        raise RuntimeError(
            f"only {len(pnl.stamps)} synchronized PnL poses; {args.samples} required"
        )

    slam_at_pnl = interpolate(slam, pnl.stamps)
    selection_candidates: list[dict[str, float | int]] = []
    if args.fixed_samples:
        selected_samples = args.samples
        selection_method = "fixed prefix"
    else:
        selected_samples, selection_candidates = select_alignment_sample_count(
            slam_at_pnl,
            pnl,
            args.samples,
            args.min_samples,
            args.validation_samples,
            args.validation_tolerance,
        )
        selection_method = (
            f"central prefix within {100.0 * args.validation_tolerance:.1f}% of the best "
            f"next-{args.validation_samples}-pose PnL centre prediction RMSE"
        )

    # Match the paper's short post-initialization alignment stage.  Poses after
    # the selected prefix are intentionally not used in the final fit.
    fit_mask = np.arange(len(pnl.stamps)) < selected_samples
    pnl_fit = pnl.subset(fit_mask)
    slam_fit = slam_at_pnl.subset(fit_mask)
    (
        rotation_lw,
        rotation_keep,
        candidates,
        scale,
        translation_lw,
        position_residuals,
    ) = estimate_alignment(slam_fit, pnl_fit)
    least_squares_scale = scale
    displacement_scale_pairs = 0
    if args.displacement_scale:
        scale, displacement_scale_pairs = robust_displacement_scale(
            slam_fit.positions, pnl_fit.positions, rotation_lw
        )
        translation_lw = (
            pnl_fit.positions.mean(axis=0)
            - scale * rotation_lw @ slam_fit.positions.mean(axis=0)
        )
        position_residuals = np.linalg.norm(
            (scale * (rotation_lw @ slam_fit.positions.T)).T
            + translation_lw
            - pnl_fit.positions,
            axis=1,
        )
    recovered = transform_slam(slam, scale, rotation_lw, translation_lw)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_tum(args.output, recovered)

    rotation_residuals_deg = np.degrees(
        rotation_angles(np.transpose(rotation_lw) @ candidates)
    )
    report = {
        "equation": "c_L=s*R_L_Ws*c_Ws+t_L_Ws; R_L_C=R_L_Ws*R_Ws_C",
        "input_slam_poses": int(len(slam.stamps)),
        "available_pnl_poses": int(len(pnl.stamps)),
        "selection_method": selection_method,
        "requested_max_alignment_samples": int(args.samples),
        "minimum_alignment_samples": int(args.min_samples),
        "validation_samples": 0 if args.fixed_samples else int(args.validation_samples),
        "validation_tolerance": 0.0 if args.fixed_samples else float(args.validation_tolerance),
        "alignment_samples": int(len(pnl_fit.stamps)),
        "alignment_start_index": int(args.start_index),
        "selection_candidates": selection_candidates,
        "rotation_inliers": int(np.count_nonzero(rotation_keep)),
        "scale": scale,
        "least_squares_scale": least_squares_scale,
        "scale_method": (
            "median direction-consistent local displacement ratio"
            if args.displacement_scale
            else "fixed-rotation least squares on camera centres"
        ),
        "displacement_scale_pairs": displacement_scale_pairs,
        "rotation_L_Ws": rotation_lw.tolist(),
        "translation_L_Ws": translation_lw.tolist(),
        "alignment_position_rmse_m": float(np.sqrt(np.mean(position_residuals**2))),
        "alignment_position_max_m": float(np.max(position_residuals)),
        "alignment_rotation_rmse_deg": float(np.sqrt(np.mean(rotation_residuals_deg**2))),
        "alignment_rotation_max_deg": float(np.max(rotation_residuals_deg)),
        "output_interval": [float(recovered.stamps[0]), float(recovered.stamps[-1])],
        "output_poses": int(len(recovered.stamps)),
    }
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        "[GlobalRecovery] "
        f"samples={len(pnl_fit.stamps)}/{args.samples} scale={scale:.6f} "
        f"fit_rmse={report['alignment_position_rmse_m']:.6f} m "
        f"poses={len(recovered.stamps)}"
    )


if __name__ == "__main__":
    main()
