#!/usr/bin/env python3
"""Re-evaluate and summarize the six released EuRoC trajectories."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


SEQUENCES = (
    "V1_01_easy",
    "V1_02_medium",
    "V1_03_difficult",
    "V2_01_easy",
    "V2_02_medium",
    "V2_03_difficult",
)

# Published values from Table 1 of the paper. Each value is the mean APE RMSE
# over ten independent runs, rather than a mean across the six sequences.
PAPER_APE_RMSE_M = {
    "V1_01_easy": (0.095, 0.096, 0.0343, 0.0341),
    "V1_02_medium": (0.064, 0.065, 0.0470, 0.0310),
    "V1_03_difficult": (0.069, 0.069, 0.1020, 0.0810),
    "V2_01_easy": (0.063, 0.059, 0.0317, 0.0224),
    "V2_02_medium": (0.064, 0.057, 0.0265, 0.0252),
    "V2_03_difficult": (0.127, 0.106, 0.1216, 0.0870),
}

# Published values from Table 2 of the paper. A missing value denotes a
# sequence for which the submitted version did not obtain a valid PnL scale.
PAPER_ABSOLUTE_SCALE = {
    "V1_01_easy": 0.945,
    "V1_02_medium": None,
    "V1_03_difficult": None,
    "V2_01_easy": 0.968,
    "V2_02_medium": 0.960,
    "V2_03_difficult": 0.921,
}


def parse_args() -> argparse.Namespace:
    repo_dir = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Recompute the six canonical trajectory evaluations and aggregate them."
    )
    parser.add_argument(
        "--result-root",
        type=Path,
        default=repo_dir / "results" / "scaled_trajs",
        help="directory containing one released result directory per sequence",
    )
    parser.add_argument(
        "--ground-truth-root",
        type=Path,
        default=repo_dir / "results" / "data" / "ground_truth",
        help="directory containing <sequence>.txt TUM ground truth files",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=repo_dir / "evaluation_runs",
        help="independent output directory; released trajectories are never modified",
    )
    return parser.parse_args()


def require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"required input is missing or empty: {path}")


def evaluate_sequence(
    sequence: str,
    result_root: Path,
    ground_truth_root: Path,
    output_root: Path,
    evaluator: Path,
) -> dict[str, float | int | str | None]:
    sequence_root = result_root / sequence
    ground_truth = ground_truth_root / f"{sequence}.txt"
    pnl = sequence_root / "abs_trajectory_LiDAR_pnl.txt"
    aligned = sequence_root / "abs_trajectory_LiDAR_aligned.txt"
    output_dir = output_root / sequence

    for path in (ground_truth, pnl, aligned):
        require_file(path)

    completed = subprocess.run(
        [
            sys.executable,
            str(evaluator),
            "--ground-truth",
            str(ground_truth),
            "--pnl",
            str(pnl),
            "--aligned",
            str(aligned),
            "--output-dir",
            str(output_dir),
        ],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"evaluation failed for {sequence} (status {completed.returncode})\n"
            f"{completed.stdout}"
        )

    evaluation_path = output_dir / "evaluation.json"
    require_file(evaluation_path)
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    openvslam, structure_plp, stellavslam, ours = PAPER_APE_RMSE_M[sequence]
    recovered_alignment = evaluation["paper_style_sim3_diagnostic"]

    return {
        "sequence": sequence,
        "paper_openvslam_ape_rmse_m": openvslam,
        "paper_structure_plp_slam_ape_rmse_m": structure_plp,
        "paper_stellavslam_ape_rmse_m": stellavslam,
        "paper_ours_ape_rmse_m": ours,
        "paper_absolute_scale": PAPER_ABSOLUTE_SCALE[sequence],
        "recovered_pose_gt_alignment_scale": float(recovered_alignment["scale"]),
    }


def markdown_summary(rows: list[dict[str, float | int | str | None]]) -> str:
    lines = [
        "# Six-sequence evaluation summary",
        "",
        "The APE RMSE values below are reproduced directly from Table 1 of the paper. Each table entry is the mean of ten independent runs on that sequence and method; it is not a mean across the six sequences. The paper evaluates monocular trajectories with evo after alignment to ground truth. Lower is better.",
        "",
        "## Published APE RMSE",
        "",
        "| Sequence | OpenVSLAM (m) | Structure PLP-SLAM (m) | StellaVSLAM (m) | Ours (m) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| `{row['sequence']}` | {row['paper_openvslam_ape_rmse_m']:.4g} | "
            f"{row['paper_structure_plp_slam_ape_rmse_m']:.4g} | "
            f"{row['paper_stellavslam_ape_rmse_m']:.4g} | "
            f"{row['paper_ours_ape_rmse_m']:.4g} |"
        )
    lines.extend(
        [
            "",
            "## Absolute scale reported in the paper",
            "",
            "The submitted paper reports the PnL absolute scale below. A dash means that the submitted version did not obtain a valid PnL scale for that sequence.",
            "",
            "| Sequence | Paper absolute scale |",
            "| --- | ---: |",
        ]
    )
    for row in rows:
        paper_scale = row["paper_absolute_scale"]
        lines.append(
            f"| `{row['sequence']}` | "
            f"{paper_scale:.3f} |" if paper_scale is not None
            else f"| `{row['sequence']}` | — |"
        )
    lines.extend(
        [
            "",
            "## Current scale after post-submission optimization",
            "",
            "Development continued after the paper was submitted. The current scale is `Recovered-pose -> GT alignment scale`: the Sim(3) scale multiplier obtained by aligning the latest saved recovered trajectory to GT for evaluation. The target value is 1.0. These values come from the single latest saved result set under `results/scaled_trajs/` and are not ten-run averages.",
            "",
            "| Sequence | Recovered-pose -> GT alignment scale |",
            "| --- | ---: |",
        ]
    )
    for row in rows:
        lines.append(
            f"| `{row['sequence']}` | {row['recovered_pose_gt_alignment_scale']:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    repo_dir = Path(__file__).resolve().parents[1]
    evaluator = repo_dir / "test" / "evaluate_pnl_global_pose.py"
    require_file(evaluator)
    args.output_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for sequence in SEQUENCES:
        print(f"[evaluate] {sequence}", file=sys.stderr)
        rows.append(
            evaluate_sequence(
                sequence,
                args.result_root,
                args.ground_truth_root,
                args.output_root,
                evaluator,
            )
        )

    summary = markdown_summary(rows)
    (args.output_root / "summary.md").write_text(summary, encoding="utf-8")
    (args.output_root / "summary.json").write_text(
        json.dumps(
            {
                "paper_ape_rmse_note": (
                    "published Table 1 values; each entry is the mean of ten "
                    "independent runs for that sequence and method"
                ),
                "paper_scale_note": "published Table 2 PnL absolute-scale values",
                "recovered_pose_gt_alignment_scale_definition": (
                    "Sim(3) scale multiplier obtained by aligning the recovered pose "
                    "trajectory to ground truth for evaluation; diagnostic only"
                ),
                "current_scale_result_set": (
                    "latest saved results/scaled_trajs set after continued "
                    "post-submission optimization; no run averaging"
                ),
                "sequences": rows,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    with (args.output_root / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(summary)
    print(f"Wrote reproducible evaluation to: {args.output_root}", file=sys.stderr)


if __name__ == "__main__":
    main()
