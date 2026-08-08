#!/usr/bin/env python3
"""Evaluate PnL and recovered global poses against a TUM ground truth.

The PnL trajectory is expressed in the LiDAR/3D-line frame L, while EuRoC
ground truth can have a small fixed frame offset.  This tool estimates only a
rigid G->L transform from synchronized 6DoF PnL poses.  It never rescales the
ground truth for the APE calculation; the independently reported Sim(3) scale
is therefore the same absolute-scale diagnostic used by the paper.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class Trajectory:
    stamps: np.ndarray
    positions: np.ndarray
    rotations: Rotation  # camera -> trajectory world frame

    def subset(self, mask: np.ndarray) -> "Trajectory":
        return Trajectory(self.stamps[mask], self.positions[mask], self.rotations[mask])


def load_tum(path: Path) -> Trajectory:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for raw in stream:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            values = line.split()
            if len(values) < 8:
                continue
            rows.append([float(v) for v in values[:8]])
    if not rows:
        raise RuntimeError(f"trajectory has no valid TUM poses: {path}")
    data = np.asarray(rows, dtype=np.float64)
    order = np.argsort(data[:, 0])
    data = data[order]
    return Trajectory(data[:, 0], data[:, 1:4], Rotation.from_quat(data[:, 4:8]))


def interpolate(reference: Trajectory, stamps: np.ndarray) -> Trajectory:
    if np.any(stamps < reference.stamps[0]) or np.any(stamps > reference.stamps[-1]):
        raise ValueError("requested timestamps extend beyond the reference interval")
    positions = np.column_stack(
        [np.interp(stamps, reference.stamps, reference.positions[:, axis]) for axis in range(3)]
    )
    rotations = Slerp(reference.stamps, reference.rotations)(stamps)
    return Trajectory(stamps.copy(), positions, rotations)


def crop_to_interval(traj: Trajectory, start: float, end: float) -> Trajectory:
    return traj.subset((traj.stamps >= start) & (traj.stamps <= end))


def project_to_so3(matrix: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(matrix)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(u @ vt)
    return u @ correction @ vt


def rotation_angles(matrices: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(matrices).magnitude()


def robust_lidar_from_gt(pnl: Trajectory, gt_at_pnl: Trajectory) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # R_L_C = R_L_G R_G_C, hence every pose provides R_L_G.
    candidates = pnl.rotations.as_matrix() @ np.transpose(gt_at_pnl.rotations.as_matrix(), (0, 2, 1))
    keep = np.ones(len(candidates), dtype=bool)
    rotation_lg = project_to_so3(candidates.sum(axis=0))
    for _ in range(4):
        errors = rotation_angles(np.transpose(rotation_lg) @ candidates)
        median = float(np.median(errors[keep]))
        mad = float(np.median(np.abs(errors[keep] - median)))
        threshold = median + max(math.radians(2.0), 3.0 * 1.4826 * mad)
        new_keep = errors <= threshold
        if np.count_nonzero(new_keep) < max(3, len(candidates) // 2):
            break
        keep = new_keep
        rotation_lg = project_to_so3(candidates[keep].sum(axis=0))

    translations = pnl.positions - (rotation_lg @ gt_at_pnl.positions.T).T
    translation_lg = np.median(translations[keep], axis=0)
    position_errors = np.linalg.norm(
        pnl.positions - ((rotation_lg @ gt_at_pnl.positions.T).T + translation_lg), axis=1
    )
    pos_median = float(np.median(position_errors[keep]))
    pos_mad = float(np.median(np.abs(position_errors[keep] - pos_median)))
    pos_threshold = pos_median + max(0.03, 3.0 * 1.4826 * pos_mad)
    keep &= position_errors <= pos_threshold
    if np.count_nonzero(keep) >= 3:
        rotation_lg = project_to_so3(candidates[keep].sum(axis=0))
        translations = pnl.positions - (rotation_lg @ gt_at_pnl.positions.T).T
        translation_lg = np.median(translations[keep], axis=0)
    return rotation_lg, translation_lg, keep


def transform_trajectory(traj: Trajectory, rotation: np.ndarray, translation: np.ndarray) -> Trajectory:
    positions = (rotation @ traj.positions.T).T + translation
    rotations = Rotation.from_matrix(rotation @ traj.rotations.as_matrix())
    return Trajectory(traj.stamps.copy(), positions, rotations)


def pose_errors(est: Trajectory, ref: Trajectory) -> dict[str, float | int]:
    translation = np.linalg.norm(est.positions - ref.positions, axis=1)
    relative_rotation = np.transpose(ref.rotations.as_matrix(), (0, 2, 1)) @ est.rotations.as_matrix()
    rotation_deg = np.degrees(rotation_angles(relative_rotation))
    return {
        "poses": int(len(est.stamps)),
        "translation_rmse_m": float(np.sqrt(np.mean(translation**2))),
        "translation_mean_m": float(np.mean(translation)),
        "translation_median_m": float(np.median(translation)),
        "translation_max_m": float(np.max(translation)),
        "rotation_rmse_deg": float(np.sqrt(np.mean(rotation_deg**2))),
        "rotation_mean_deg": float(np.mean(rotation_deg)),
        "rotation_median_deg": float(np.median(rotation_deg)),
        "rotation_max_deg": float(np.max(rotation_deg)),
    }


def absolute_scale(est: Trajectory, ref: Trajectory) -> float:
    src = est.positions - est.positions.mean(axis=0)
    dst = ref.positions - ref.positions.mean(axis=0)
    covariance = dst.T @ src / len(src)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        sign[-1] = -1.0
    variance = float(np.mean(np.sum(src * src, axis=1)))
    if variance < 1e-12:
        return float("nan")
    return float(np.dot(singular, sign) / variance)


def similarity_align(est: Trajectory, ref: Trajectory) -> tuple[Trajectory, float, np.ndarray, np.ndarray]:
    """Return the conventional Sim(3)-aligned estimate used for APE tables.

    This is a diagnostic only.  It must never replace the absolute trajectory,
    because it deliberately uses all synchronized ground-truth positions.
    """
    source_mean = est.positions.mean(axis=0)
    destination_mean = ref.positions.mean(axis=0)
    source = est.positions - source_mean
    destination = ref.positions - destination_mean
    covariance = destination.T @ source / len(source)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0.0:
        sign[-1] = -1.0
    rotation = u @ np.diag(sign) @ vt
    variance = float(np.mean(np.sum(source * source, axis=1)))
    if variance < 1e-12:
        raise RuntimeError("trajectory has insufficient baseline for Sim(3) alignment")
    scale = float(np.dot(singular, sign) / variance)
    translation = destination_mean - scale * rotation @ source_mean
    positions = (scale * (rotation @ est.positions.T)).T + translation
    rotations = Rotation.from_matrix(rotation @ est.rotations.as_matrix())
    return Trajectory(est.stamps.copy(), positions, rotations), scale, rotation, translation


def write_tum(path: Path, traj: Trajectory) -> None:
    quaternions = traj.rotations.as_quat()
    with path.open("w", encoding="utf-8") as stream:
        for stamp, position, quat in zip(traj.stamps, traj.positions, quaternions):
            stream.write(
                f"{stamp:.9f} {position[0]:.9f} {position[1]:.9f} {position[2]:.9f} "
                f"{quat[0]:.9f} {quat[1]:.9f} {quat[2]:.9f} {quat[3]:.9f}\n"
            )


def markdown_metrics(name: str, metrics: dict[str, float | int]) -> Iterable[str]:
    yield f"### {name}"
    yield ""
    yield f"- synchronized poses: {metrics['poses']}"
    yield f"- translation APE RMSE / mean / max: {metrics['translation_rmse_m']:.6f} / {metrics['translation_mean_m']:.6f} / {metrics['translation_max_m']:.6f} m"
    yield f"- rotation APE RMSE / mean / max: {metrics['rotation_rmse_deg']:.4f} / {metrics['rotation_mean_deg']:.4f} / {metrics['rotation_max_deg']:.4f} deg"
    yield ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--pnl", type=Path, required=True)
    parser.add_argument("--aligned", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    gt = load_tum(args.ground_truth)
    pnl = crop_to_interval(load_tum(args.pnl), gt.stamps[0], gt.stamps[-1])
    if len(pnl.stamps) < 3:
        raise RuntimeError("fewer than three PnL poses overlap the ground-truth interval")
    gt_at_pnl = interpolate(gt, pnl.stamps)

    rotation_lg, translation_lg, calibration_inliers = robust_lidar_from_gt(pnl, gt_at_pnl)
    gt_lidar = transform_trajectory(gt, rotation_lg, translation_lg)
    gt_lidar_at_pnl = transform_trajectory(gt_at_pnl, rotation_lg, translation_lg)
    pnl_metrics = pose_errors(pnl, gt_lidar_at_pnl)
    scale = absolute_scale(pnl, gt_lidar_at_pnl)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tum(args.output_dir / "ground_truth_in_lidar.txt", gt_lidar)
    write_tum(args.output_dir / "pnl_gt_overlap.txt", pnl)
    write_tum(args.output_dir / "ground_truth_at_pnl.txt", gt_lidar_at_pnl)

    result: dict[str, object] = {
        "ground_truth_interval": [float(gt.stamps[0]), float(gt.stamps[-1])],
        "T_L_G": {
            "rotation": rotation_lg.tolist(),
            "translation": translation_lg.tolist(),
            "calibration_inliers": int(np.count_nonzero(calibration_inliers)),
            "calibration_poses": int(len(calibration_inliers)),
        },
        "pnl_absolute_scale": scale,
        "pnl": pnl_metrics,
    }

    aligned_metrics = None
    aligned_sim3_metrics = None
    if args.aligned and args.aligned.exists() and args.aligned.stat().st_size:
        aligned = crop_to_interval(load_tum(args.aligned), gt.stamps[0], gt.stamps[-1])
        if len(aligned.stamps):
            gt_at_aligned = transform_trajectory(interpolate(gt, aligned.stamps), rotation_lg, translation_lg)
            aligned_metrics = pose_errors(aligned, gt_at_aligned)
            result["aligned_slam"] = aligned_metrics
            aligned_sim3, sim3_scale, sim3_rotation, sim3_translation = similarity_align(
                aligned, gt_at_aligned
            )
            aligned_sim3_metrics = pose_errors(aligned_sim3, gt_at_aligned)
            result["paper_style_sim3_diagnostic"] = {
                "warning": "diagnostic only; uses all synchronized ground-truth poses and is not written back to the recovered trajectory",
                "scale": sim3_scale,
                "scale_correction_to_gt": sim3_scale,
                "trajectory_scale_ratio": 1.0 / sim3_scale,
                "rotation": sim3_rotation.tolist(),
                "translation": sim3_translation.tolist(),
                **aligned_sim3_metrics,
            }
            write_tum(args.output_dir / "aligned_gt_overlap.txt", aligned)
            write_tum(args.output_dir / "ground_truth_at_aligned.txt", gt_at_aligned)

    (args.output_dir / "evaluation.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report = [
        "# PnL and global-pose evaluation",
        "",
        f"Ground-truth interval: `{gt.stamps[0]:.9f}` to `{gt.stamps[-1]:.9f}`.",
        "All exported overlap trajectories are strictly inside this interval.",
        "",
        f"Rigid GT→LiDAR calibration used {np.count_nonzero(calibration_inliers)}/{len(calibration_inliers)} PnL poses.",
        f"Translation `t_L_G`: `{translation_lg[0]:.6f} {translation_lg[1]:.6f} {translation_lg[2]:.6f}` m.",
        f"PnL absolute scale (no scale used in APE): `{scale:.6f}`.",
        "",
    ]
    report.extend(markdown_metrics("PnL 6DoF vs GT in LiDAR frame", pnl_metrics))
    if aligned_metrics is not None:
        report.extend(markdown_metrics("Recovered global SLAM vs GT in LiDAR frame", aligned_metrics))
    if aligned_sim3_metrics is not None:
        sim3_diagnostic = result["paper_style_sim3_diagnostic"]
        report.extend(
            [
                "### Metric-scale diagnostic",
                "",
                f"- scale correction required to match GT: {sim3_diagnostic['scale_correction_to_gt']:.6f}",
                f"- recovered trajectory / GT scale ratio: {sim3_diagnostic['trajectory_scale_ratio']:.6f}",
                "- target value for both conventions: 1.0",
                "",
            ]
        )
        report.extend(
            markdown_metrics(
                "Paper-style Sim(3) APE diagnostic (not used for trajectory recovery)",
                aligned_sim3_metrics,
            )
        )
        report.extend(
            [
                "This diagnostic uses all synchronized ground-truth positions; it is reported only to compare with the paper and is never written back to the recovered trajectory.",
                "",
            ]
        )
    (args.output_dir / "evaluation.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
