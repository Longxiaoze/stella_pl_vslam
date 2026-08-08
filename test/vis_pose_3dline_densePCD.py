#!/usr/bin/env python3

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import open3d as o3d


def quaternion_to_rotation_matrix(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=float)
    norm = np.linalg.norm(q)
    if norm == 0:
        return np.eye(3)

    q /= norm
    x, y, z, w = q

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    return np.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ]
    )


def load_line_segments(line_file: Path, color: Sequence[float]) -> o3d.geometry.LineSet:
    points: List[Sequence[float]] = []
    lines: List[Sequence[int]] = []
    colors: List[Sequence[float]] = []

    with line_file.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            tokens = stripped.split()
            if len(tokens) != 6:
                raise ValueError(f"Expected 6 values per line, got {len(tokens)} (line {idx + 1})")

            values = tuple(float(v) for v in tokens)
            p0, p1 = values[:3], values[3:]
            start_idx = len(points)
            points.extend((p0, p1))
            lines.append((start_idx, start_idx + 1))
            colors.append(tuple(color))

    if not points:
        raise ValueError(f"No valid line segments found in {line_file}")

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(np.asarray(points, dtype=float))
    line_set.lines = o3d.utility.Vector2iVector(np.asarray(lines, dtype=int))
    line_set.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=float))
    return line_set


def load_tum_trajectory(pose_file: Path) -> Tuple[np.ndarray, np.ndarray]:
    positions: List[Sequence[float]] = []
    quaternions: List[Sequence[float]] = []

    with pose_file.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            tokens = stripped.split()
            if len(tokens) < 8:
                continue

            try:
                pose_values = [float(v) for v in tokens[1:]]
            except ValueError:
                continue

            positions.append(pose_values[:3])
            quaternions.append(pose_values[3:7])

    if not positions:
        raise ValueError(f"No valid poses found in {pose_file}")

    return np.asarray(positions), np.asarray(quaternions)


def create_trajectory_line_set(
    positions: np.ndarray, color: Sequence[float]
) -> o3d.geometry.LineSet:
    lines = [(i, i + 1) for i in range(len(positions) - 1)]
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(positions)

    lines_array = (
        np.asarray(lines, dtype=int).reshape((-1, 2))
        if lines
        else np.empty((0, 2), dtype=int)
    )
    colors_array = (
        np.tile(np.asarray(color, dtype=float), (len(lines), 1))
        if lines
        else np.empty((0, 3), dtype=float)
    )

    line_set.lines = o3d.utility.Vector2iVector(lines_array)
    line_set.colors = o3d.utility.Vector3dVector(colors_array)
    return line_set


def create_pose_frames(
    positions: np.ndarray,
    quaternions: np.ndarray,
    every_n: int,
    axis_length: float,
) -> Iterable[o3d.geometry.TriangleMesh]:
    for idx in range(0, len(positions), every_n):
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=axis_length)
        rotation = quaternion_to_rotation_matrix(quaternions[idx])
        frame.rotate(rotation, center=np.zeros(3))
        frame.translate(positions[idx])
        yield frame


def show_geometries(
    geometries: Sequence[o3d.geometry.Geometry],
    window_name: str,
    width: int,
    height: int,
    point_size: float,
) -> None:
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_name, width=width, height=height)
    for geometry in geometries:
        vis.add_geometry(geometry)

    render_option = vis.get_render_option()
    if render_option is not None:
        render_option.point_color_option = o3d.visualization.PointColorOption.Color
        render_option.point_size = point_size
        render_option.line_width = 8.0
        render_option.background_color = np.asarray([1.0, 1.0, 1.0])
        render_option.light_on = False

    vis.reset_view_point(True)

    vis.run()
    vis.destroy_window()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize 3D lines and pose trajectory.")
    parser.add_argument(
        "--line-file",
        type=Path,
        default=Path(
            "/home/longxiaoze/stella_exp/2D-3D-pose-tracking/map_fusion/config/V1_01_easy/line_3d.txt"
        ),
        help="Path to the 3D line file with 'x y z x y z' per line.",
    )
    parser.add_argument(
        "--pose-file",
        type=Path,
        default=Path("/home/longxiaoze/stella_exp/stella_plp_vslam/abs_trajectory_LiDAR.txt"),
        help="Path to the TUM formatted trajectory file.",
    )
    parser.add_argument(
        "--gt-pose",
        type=Path,
        default=None,
        help="Optional path to an additional TUM formatted trajectory file to visualize.",
    )
    parser.add_argument(
        "--dense-pcd",
        type=Path,
        default=None,
        help="Optional path to a dense point cloud file to visualize (e.g., .pcd/.ply).",
    )
    parser.add_argument(
        "--voxel-size",
        type=float,
        default=0.02,
        help="Voxel size used to downsample the dense cloud in metres; use 0 to disable.",
    )
    parser.add_argument(
        "--cloud-crop-margin",
        type=float,
        default=1.5,
        help="Crop the cloud to the trajectory bounding box plus this margin in metres; use 0 to disable.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=2.0,
        help="Rendered point size for trajectories and the dense cloud.",
    )
    parser.add_argument(
        "--line-z-offset",
        type=float,
        default=0.03,
        help="Shift 3D line segments along +Z to reduce overlap.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=50,
        help="Sample step for drawing coordinate frames along the trajectory.",
    )
    parser.add_argument(
        "--frame-size",
        type=float,
        default=0.1,
        help="Axis length for coordinate frames.",
    )
    parser.add_argument(
        "--origin-size",
        type=float,
        default=0.2,
        help="Axis length for the origin coordinate frame (use 0 to disable).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    line_set = load_line_segments(args.line_file, color=(0.13, 0.58, 0.95))
    if args.line_z_offset != 0.0:
        line_points = np.asarray(line_set.points)
        line_points[:, 2] += args.line_z_offset
        line_set.points = o3d.utility.Vector3dVector(line_points)
    positions, quaternions = load_tum_trajectory(args.pose_file)
    view_positions = [positions]

    trajectory_color = (0.94, 0.33, 0.14)
    trajectory_line_set = create_trajectory_line_set(positions, color=trajectory_color)

    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(positions)
    point_cloud.paint_uniform_color(trajectory_color)

    geometries: List[o3d.geometry.Geometry] = [line_set, trajectory_line_set, point_cloud]

    frame_step = max(1, args.frame_step)
    geometries.extend(create_pose_frames(positions, quaternions, frame_step, args.frame_size))

    if args.gt_pose:
        gt_positions, gt_quaternions = load_tum_trajectory(args.gt_pose)
        view_positions.append(gt_positions)
        gt_color = (0.15, 0.75, 0.35)
        gt_line_set = create_trajectory_line_set(gt_positions, color=gt_color)

        gt_point_cloud = o3d.geometry.PointCloud()
        gt_point_cloud.points = o3d.utility.Vector3dVector(gt_positions)
        gt_point_cloud.paint_uniform_color(gt_color)

        geometries.extend((gt_line_set, gt_point_cloud))
        geometries.extend(
            create_pose_frames(gt_positions, gt_quaternions, frame_step, args.frame_size)
        )

    if args.dense_pcd and args.dense_pcd.exists():
        dense_cloud = o3d.io.read_point_cloud(str(args.dense_pcd))
        if dense_cloud.is_empty():
            print(f"[WARN] Dense point cloud is empty: {args.dense_pcd}")
        else:
            original_points = len(dense_cloud.points)
            cropped_points = original_points
            if args.cloud_crop_margin > 0.0:
                all_view_positions = np.vstack(view_positions)
                lower = all_view_positions.min(axis=0) - args.cloud_crop_margin
                upper = all_view_positions.max(axis=0) + args.cloud_crop_margin
                crop_box = o3d.geometry.AxisAlignedBoundingBox(lower, upper)
                dense_cloud = dense_cloud.crop(crop_box)
                cropped_points = len(dense_cloud.points)
            if args.voxel_size > 0.0:
                dense_cloud = dense_cloud.voxel_down_sample(args.voxel_size)
            print(
                f"[INFO] Dense cloud: {original_points} -> {cropped_points} cropped -> "
                f"{len(dense_cloud.points)} displayed points "
                f"(crop_margin={args.cloud_crop_margin:g} m, voxel_size={args.voxel_size:g} m)"
            )
            dense_cloud.colors = o3d.utility.Vector3dVector(
                np.full((len(dense_cloud.points), 3), 0.8, dtype=np.float64)
            )
            dense_colors = np.asarray(dense_cloud.colors)
            if dense_colors.size == 0:
                print("[WARN] Dense point cloud has no colors after painting.")
            else:
                print(
                    "[INFO] Dense point cloud color range:",
                    dense_colors.min(axis=0),
                    dense_colors.max(axis=0),
                )
            geometries.append(dense_cloud)
    elif args.dense_pcd:
        print(f"[WARN] Dense point cloud not found: {args.dense_pcd}")

    if args.origin_size > 0:
        origin_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=args.origin_size)
        geometries.append(origin_frame)

    print("[INFO] Colors: recovered trajectory=orange, GT=green, 3D lines=blue, dense cloud=gray")

    show_geometries(
        geometries,
        window_name="3D Line & Trajectory",
        width=1280,
        height=720,
        point_size=max(1.0, args.point_size),
    )


if __name__ == "__main__":
    main()
